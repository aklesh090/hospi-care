"""MCP client wrapper for agent tool execution with timeout, retry, fault modes, and session sync."""

import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import uuid

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.config import BASE_DIR, get_settings
from app.session import CallSession


def _parse_tool_result(res: Any) -> dict[str, Any]:
    if getattr(res, "structured_content", None):
        return dict(res.structured_content)
    if getattr(res, "content", None):
        return json.loads(res.content[0].text)
    return {"status": "error", "code": "EMPTY_TOOL_RESULT", "data": {}}


class MCPAgentClient:
    """Manages an MCP stdio connection and executes hospital tools on behalf of a CallSession."""

    def __init__(self, database_url: str | None = None):
        self._database_url = database_url
        self._stack: AsyncExitStack | None = None
        self._mcp_session: ClientSession | None = None
        self._tools: list[Any] = []

    async def __aenter__(self) -> "MCPAgentClient":
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._mcp_session is not None:
            return
        env = dict(os.environ)
        if self._database_url:
            env["DATABASE_URL"] = self._database_url

        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            cwd=str(BASE_DIR),
            env=env,
        )
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(server_params))
        self._mcp_session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._mcp_session.initialize()
        listed = await self._mcp_session.list_tools()
        self._tools = list(listed.tools)

    async def close(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._mcp_session = None

    @property
    def raw_tools(self) -> list[Any]:
        return list(self._tools)

    def to_pipecat_tools_schema(self, *, compact: bool = False, include_names: set[str] | None = None):
        """Convert MCP tool definitions into Pipecat ToolsSchema."""
        from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
        from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema

        schemas = []
        for tool in self._tools:
            if include_names is not None and tool.name not in include_names:
                continue
            if compact and include_names is None and tool.name in ("create_callback_request", "get_doctor_schedule"):
                continue
            input_schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}
            raw_props = input_schema.get("properties", {})
            required = list(input_schema.get("required", []))
            if compact:
                skip_keys = {"phone", "dob"} if tool.name in ("verify_patient", "register_patient") else set()
                props = {
                    k: {pk: pv for pk, pv in v.items() if pk in ("type", "enum", "items")}
                    for k, v in raw_props.items()
                    if isinstance(v, dict) and k not in skip_keys
                }
                if tool.name in ("verify_patient", "register_patient"):
                    desc = "Verify/register caller using name & stated age."
                else:
                    desc = (tool.description or "").split(".")[0].strip()
                    if len(desc) > 55:
                        desc = desc[:52].rstrip() + "..."
            else:
                props = raw_props
                desc = tool.description or ""
            schemas.append(
                FunctionSchema(
                    name=tool.name,
                    description=desc,
                    properties=props,
                    required=required,
                )
            )
        return ToolsSchema(standard_tools=schemas)

    def to_genai_tools(self):
        """Convert MCP tool definitions into google.genai.types.Tool list."""
        from google.genai import types

        decls = []
        for tool in self._tools:
            input_schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}
            decls.append(
                types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description or "",
                    parameters_json_schema=input_schema,
                )
            )
        return [types.Tool(function_declarations=decls)]

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Convert MCP tool definitions into OpenAI/Groq/OpenRouter function-calling tool schemas."""
        tools = []
        for tool in self._tools:
            input_schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {"type": "object", "properties": {}}
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": input_schema,
                    },
                }
            )
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
        *,
        session: CallSession,
        timeout_sec: float | None = None,
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        """Execute an MCP tool with timeout + 1 retry (F7) and update CallSession state."""
        if self._mcp_session is None:
            await self.connect()
        assert self._mcp_session is not None

        settings = get_settings()
        timeout = timeout_sec if timeout_sec is not None else settings.tool_timeout_sec
        active_fault = (fault_mode if fault_mode is not None else os.getenv("FAULT_MODE", settings.fault_mode)).strip().lower()
        idempotency_key = uuid.uuid4().hex[:12]

        last_err: str = "TOOL_ERROR"
        for attempt in range(2):
            t0 = time.perf_counter()
            try:
                if active_fault == "timeout":
                    await asyncio.sleep(min(timeout + 0.05, 0.25))
                    raise asyncio.TimeoutError("Injected FAULT_MODE=timeout")
                if active_fault == "error":
                    raise RuntimeError("Injected FAULT_MODE=error")

                args_to_send = dict(arguments or {})
                if name in ("verify_patient", "register_patient"):
                    raw_ph = str(args_to_send.get("phone") or "").strip()
                    ph_digits = "".join(ch for ch in raw_ph if ch.isdigit())
                    if session.caller_phone and ("X" in raw_ph.upper() or len(ph_digits) < 10):
                        args_to_send["phone"] = session.caller_phone

                raw = await asyncio.wait_for(
                    self._mcp_session.call_tool(
                        name,
                        args_to_send,
                        meta={
                            "call_id": session.call_id,
                            "idempotency_key": idempotency_key,
                            "caller_phone": session.caller_phone or "",
                        },
                    ),
                    timeout=timeout,
                )
                parsed = _parse_tool_result(raw)
                session.last_tool_name = name
                session.last_tool_result = parsed

                if name in ("verify_patient", "register_patient") and parsed.get("status") == "ok":
                    data = parsed.get("data", {})
                    session.mark_verified(
                        patient_id=data["patient_id"],
                        name=data.get("name"),
                        phone=args_to_send.get("phone") or session.caller_phone,
                        age=data.get("age") if data.get("age") is not None else args_to_send.get("age"),
                    )
                elif name in ("verify_patient",) and parsed.get("status") == "error":
                    session.record_caller_info(
                        name=args_to_send.get("name"),
                        age=args_to_send.get("age"),
                        phone=args_to_send.get("phone"),
                    )
                    if parsed.get("code") == "VERIFICATION_LOCKED":
                        session.verify_locked = True
                        session.verified_patient_id = None
                        session.handoff_reason = "Verification locked after 3 failed attempts"

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    f"MCP tool={name} status={parsed.get('status')} code={parsed.get('code')} "
                    f"attempt={attempt + 1} ms={elapsed_ms:.1f}"
                )
                return parsed
            except asyncio.TimeoutError:
                last_err = "TOOL_TIMEOUT"
                logger.warning(f"MCP tool={name} timed out on attempt {attempt + 1}")
            except Exception as exc:
                last_err = "TOOL_ERROR"
                logger.warning(f"MCP tool={name} failed on attempt {attempt + 1}: {exc}")

        err_res = {
            "status": "error",
            "code": last_err,
            "data": {"tool": name, "retried": True},
        }
        session.last_tool_name = name
        session.last_tool_result = err_res
        return err_res
