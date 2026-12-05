"""Text-mode Hospicare agent loop using MCP tools, Gemini (or mock driver), and safety guards."""

from dataclasses import dataclass, field
import time
from typing import Any, Callable

from app.agent.handoff import (
    build_handoff_summary,
    execute_handoff_with_timeout,
    is_human_handoff_request,
    update_session_from_user_text,
)
from app.agent.mcp_client import MCPAgentClient
from app.agent.prompts import build_static_system_prompt, build_turn_context_note
from app.agent.response_guard import (
    EMERGENCY_RESPONSE,
    check_response_guard,
    is_emergency_text,
)
from app.agent.router import select_model_for_turn
from app.config import Settings, get_settings
from app.metrics import MetricsLogger
from app.providers.llm import GeminiLLMProvider, OpenAICompatibleLLMProvider, get_llm_provider
from app.session import CallSession


@dataclass
class AgentTurnResult:
    user_text: str
    agent_text: str
    model: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    guard_blocked: bool = False
    emergency_triggered: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class HospicareTextAgent:
    """Turn-based Hospicare agent communicating with business logic strictly via MCPAgentClient."""

    def __init__(
        self,
        mcp_client: MCPAgentClient,
        *,
        session: CallSession | None = None,
        settings: Settings | None = None,
        max_history_turns: int = 10,
        handoff_timeout_sec: float | None = None,
        metrics_logger: MetricsLogger | None = None,
        mock_step_fn: Callable[[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]], dict[str, Any]] | None = None,
    ):
        self.mcp = mcp_client
        self.session = session or CallSession()
        self.settings = settings or get_settings()
        self.max_history_turns = max_history_turns
        self.handoff_timeout_sec = handoff_timeout_sec
        self.metrics_logger = metrics_logger
        self.mock_step_fn = mock_step_fn
        self.messages: list[dict[str, Any]] = []
        self._genai_contents: list[Any] = []
        self._openai_messages: list[dict[str, Any]] = []
        if self.metrics_logger:
            self.metrics_logger.start_call(self.session.call_id)

    def _trim_history(self) -> None:
        """Trim conversation history to last N turns + summary (Section 9)."""
        max_msgs = self.max_history_turns * 2
        if len(self.messages) > max_msgs:
            dropped = self.messages[:-max_msgs]
            summary_bits = [f"{m['role']}: {m['text'][:120]}" for m in dropped]
            self.session.history_summary = " | ".join(summary_bits[-4:])
            self.messages = self.messages[-max_msgs:]
        if len(self._genai_contents) > max_msgs:
            self._genai_contents = self._genai_contents[-max_msgs:]

    async def handle_user_turn(self, user_text: str) -> AgentTurnResult:
        """Process one user turn with Emergency S6 gate, MCP tool calling, and Response Guard S1."""
        t0 = time.perf_counter()
        self.session.turn_no += 1
        self.messages.append({"role": "user", "text": user_text})
        update_session_from_user_text(self.session, user_text)

        # Safety Rule S6: immediate emergency response, never book
        if is_emergency_text(user_text):
            self.messages.append({"role": "agent", "text": EMERGENCY_RESPONSE})
            self._trim_history()
            return AgentTurnResult(
                user_text=user_text,
                agent_text=EMERGENCY_RESPONSE,
                model="safety-rule-s6",
                emergency_triggered=True,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # F6: Explicit human handoff request or 2 consecutive empty/garbled turns
        cleaned = (user_text or "").strip()
        if len(cleaned) < 2:
            self.session.consecutive_misunderstandings += 1
        else:
            self.session.consecutive_misunderstandings = 0

        if is_human_handoff_request(user_text) or self.session.consecutive_misunderstandings >= 2:
            reason = (
                "Caller requested human receptionist"
                if is_human_handoff_request(user_text)
                else "Two consecutive misunderstandings"
            )
            summary = build_handoff_summary(self.session, reason, user_text)
            h_out = await execute_handoff_with_timeout(
                self.mcp,
                self.session,
                summary,
                reason=reason,
                problem_description=self.session.caller_problem or user_text,
                timeout_sec=self.handoff_timeout_sec,
            )
            reply = h_out["message"]
            self.messages.append({"role": "agent", "text": reply})
            self._trim_history()
            return AgentTurnResult(
                user_text=user_text,
                agent_text=reply,
                model="handoff-f6",
                tool_calls=[
                    {"name": "request_human_handoff", "status": "ok", "accepted": h_out["accepted"]}
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        turn_tools: list[tuple[str, dict[str, Any]]] = []
        tool_call_logs: list[dict[str, Any]] = []
        total_in = 0
        total_out = 0
        routing = select_model_for_turn(
            user_text,
            has_active_tool_context=bool(self.session.last_tool_name),
            settings=self.settings,
        )
        model_used = routing.model

        if self.mock_step_fn is not None:
            raw_reply, _ = await self._run_mock_loop(user_text, turn_tools, tool_call_logs)
        elif self.settings.llm_provider.strip().lower() == "gemini":
            raw_reply, model_used, total_in, total_out = await self._run_gemini_loop(
                user_text, turn_tools, tool_call_logs, selected_model=model_used
            )
        else:
            raw_reply, model_used, total_in, total_out = await self._run_openai_compat_loop(
                user_text, turn_tools, tool_call_logs, selected_model=model_used
            )

        guarded = check_response_guard(raw_reply, turn_tools)
        final_text = guarded.text

        self.messages.append({"role": "agent", "text": final_text})
        self._trim_history()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if self.metrics_logger:
            cost = self.metrics_logger.log_turn(
                call_id=self.session.call_id,
                turn_no=self.session.turn_no,
                user_text=user_text,
                agent_text=final_text,
                model=model_used,
                llm_first_token_ms=latency_ms,
                eou_to_first_audio_ms=latency_ms,
                input_tokens=total_in,
                output_tokens=total_out,
                tts_chars=len(final_text),
                tool_calls=tool_call_logs,
            )
            self.session.total_cost += cost

        return AgentTurnResult(
            user_text=user_text,
            agent_text=final_text,
            model=model_used,
            tool_calls=tool_call_logs,
            guard_blocked=guarded.blocked,
            latency_ms=latency_ms,
            input_tokens=total_in,
            output_tokens=total_out,
        )

    async def _run_mock_loop(
        self,
        _user_text: str,
        turn_tools: list[tuple[str, dict[str, Any]]],
        tool_call_logs: list[dict[str, Any]],
    ) -> tuple[str, str]:
        assert self.mock_step_fn is not None
        for _ in range(6):
            decision = self.mock_step_fn(self.messages, turn_tools)
            calls = decision.get("tool_calls") or []
            if calls:
                for call in calls:
                    name = call["name"]
                    args = call.get("arguments") or {}
                    res = await self.mcp.call_tool(name, args, session=self.session)
                    turn_tools.append((name, res))
                    tool_call_logs.append({"name": name, "status": res.get("status"), "code": res.get("code")})
                continue
            return str(decision.get("text", "")), "mock-llm"
        return "Could you please repeat that?", "mock-llm"

    async def _run_gemini_loop(
        self,
        user_text: str,
        turn_tools: list[tuple[str, dict[str, Any]]],
        tool_call_logs: list[dict[str, Any]],
        *,
        selected_model: str | None = None,
    ) -> tuple[str, str, int, int]:
        from google.genai import types

        provider = GeminiLLMProvider(
            api_key=self.settings.gemini_api_key,
            default_model=selected_model or self.settings.llm_main_model,
        )
        client = provider.get_client()
        tools = self.mcp.to_genai_tools()
        # Keep system_instruction static so Gemini prefix caching hits across turns
        system_instruction = build_static_system_prompt()
        ctx_note = build_turn_context_note(history_summary=self.session.history_summary)

        self._genai_contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=f"{ctx_note}\n{user_text}")])
        )

        total_in = 0
        total_out = 0
        model_used = selected_model or self.settings.llm_main_model

        for _ in range(6):
            response = await client.aio.models.generate_content(
                model=model_used,
                contents=self._genai_contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=tools,
                    temperature=0.2,
                ),
            )
            usage = getattr(response, "usage_metadata", None)
            total_in += getattr(usage, "prompt_token_count", 0) or 0
            total_out += getattr(usage, "candidates_token_count", 0) or 0

            candidate = response.candidates[0] if response.candidates else None
            if not candidate or not candidate.content:
                break

            self._genai_contents.append(candidate.content)
            fn_calls = [p.function_call for p in (candidate.content.parts or []) if p.function_call]

            if fn_calls:
                fn_response_parts = []
                for fc in fn_calls:
                    name = fc.name
                    args = dict(fc.args or {})
                    res = await self.mcp.call_tool(name, args, session=self.session)
                    turn_tools.append((name, res))
                    tool_call_logs.append(
                        {"name": name, "status": res.get("status"), "code": res.get("code")}
                    )
                    fn_response_parts.append(
                        types.Part.from_function_response(name=name, response=res)
                    )
                self._genai_contents.append(
                    types.Content(role="user", parts=fn_response_parts)
                )
                continue

            text_parts = [p.text for p in (candidate.content.parts or []) if p.text]
            return " ".join(text_parts).strip(), model_used, total_in, total_out

        return "I'm sorry, I had trouble completing that. Could you repeat?", model_used, total_in, total_out

    async def _run_openai_compat_loop(
        self,
        user_text: str,
        turn_tools: list[tuple[str, dict[str, Any]]],
        tool_call_logs: list[dict[str, Any]],
        *,
        selected_model: str | None = None,
    ) -> tuple[str, str, int, int]:
        import json as _json

        provider = get_llm_provider(self.settings)
        assert isinstance(provider, OpenAICompatibleLLMProvider)
        client = provider.get_async_client()
        tools = self.mcp.to_openai_tools()
        system_instruction = build_static_system_prompt()
        ctx_note = build_turn_context_note(history_summary=self.session.history_summary)

        if not self._openai_messages:
            self._openai_messages.append({"role": "system", "content": system_instruction})
        self._openai_messages.append({"role": "user", "content": f"{ctx_note}\n{user_text}"})

        total_in = 0
        total_out = 0
        model_used = selected_model or self.settings.llm_main_model

        for _ in range(6):
            resp = await client.chat.completions.create(
                model=model_used,
                messages=self._openai_messages,
                tools=tools,
                temperature=0.2,
            )
            usage = resp.usage
            total_in += getattr(usage, "prompt_tokens", 0) or 0
            total_out += getattr(usage, "completion_tokens", 0) or 0

            msg = resp.choices[0].message
            if msg.tool_calls:
                self._openai_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
                for tc in msg.tool_calls:
                    name = tc.function.name
                    args = _json.loads(tc.function.arguments or "{}")
                    res = await self.mcp.call_tool(name, args, session=self.session)
                    turn_tools.append((name, res))
                    tool_call_logs.append(
                        {"name": name, "status": res.get("status"), "code": res.get("code")}
                    )
                    self._openai_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": _json.dumps(res),
                        }
                    )
                continue

            text = (msg.content or "").strip()
            self._openai_messages.append({"role": "assistant", "content": text})
            return text, model_used, total_in, total_out

        return "I'm sorry, I had trouble completing that. Could you repeat?", model_used, total_in, total_out
