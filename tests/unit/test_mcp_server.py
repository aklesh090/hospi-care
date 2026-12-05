"""P3 unit & integration tests for MCP server exposing all 13 hospital tools."""

from datetime import date, timedelta
import json
import os
from pathlib import Path
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.providers.db import Base, create_db_engine, get_session_factory
from mcp_server.server import (
    book_appointment,
    list_my_appointments,
    mcp as mcp_srv,
    reset_sessions,
    verify_patient,
)
from scripts.seed import next_valid_day, seed_database


def _parse(res) -> dict:
    if getattr(res, "structured_content", None):
        return res.structured_content
    return json.loads(res.content[0].text)


def test_mcp_exposes_exactly_13_tools_and_hides_patient_id():
    tools = mcp_srv._tool_manager.list_tools()
    names = {t.name for t in tools}
    expected = {
        "search_kb",
        "list_departments",
        "find_doctors",
        "get_doctor_schedule",
        "check_availability",
        "verify_patient",
        "register_patient",
        "book_appointment",
        "reschedule_appointment",
        "cancel_appointment",
        "list_my_appointments",
        "request_human_handoff",
        "create_callback_request",
    }
    assert names == expected

    # Ensure patient_id / verified_patient_id is never accepted in LLM tool schemas
    for t in tools:
        props = (t.parameters or {}).get("properties", {})
        assert "patient_id" not in props
        assert "verified_patient_id" not in props
        assert "ctx" not in props


def test_verification_lockout_after_3_failed_attempts(tmp_path, monkeypatch):
    db_file = tmp_path / "lockout.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    from app.config import get_settings
    get_settings.cache_clear()
    reset_sessions()

    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(f"sqlite:///{db_file.as_posix()}")
    with SessionLocal() as s:
        seed_database(s, reference_date=date(2026, 12, 3))

    # S2: Unverified call to list_my_appointments fails
    unver = list_my_appointments()
    assert unver["code"] == "NOT_VERIFIED"

    # 3 failed attempts lock out session
    assert verify_patient("9876543210", "2000-01-01")["code"] == "INVALID_CREDENTIALS"
    assert verify_patient("9876543210", "2000-01-02")["code"] == "INVALID_CREDENTIALS"
    assert verify_patient("9876543210", "2000-01-03")["code"] == "VERIFICATION_LOCKED"

    # Even valid credentials after lockout are rejected
    assert verify_patient("9876543210", "1992-05-14")["code"] == "VERIFICATION_LOCKED"
    assert book_appointment(1, "2026-12-04T10:15")["code"] == "NOT_VERIFIED"

    get_settings.cache_clear()
    reset_sessions()


@pytest.mark.asyncio
async def test_mcp_stdio_client_calls_all_13_tools(tmp_path):
    today = date.today()
    target_date = next_valid_day(today + timedelta(days=1), (0, 1, 2, 3, 4, 5)).isoformat()
    db_file = tmp_path / "mcp_e2e.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as s:
        seed_database(s, reference_date=today)

    root = Path(__file__).resolve().parent.parent.parent
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        cwd=str(root),
        env={**os.environ, "DATABASE_URL": db_url},
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            assert len(listed.tools) == 13

            # Unverified booking blocked via MCP
            unver = _parse(
                await session.call_tool(
                    "book_appointment",
                    {"doctor_id": 1, "slot_start": f"{target_date}T10:15"},
                )
            )
            assert unver["status"] == "error"
            assert unver["code"] == "NOT_VERIFIED"

            # Verify existing patient
            ver = _parse(
                await session.call_tool(
                    "verify_patient",
                    {"phone": "9876543210", "dob": "1992-05-14"},
                )
            )
            assert ver["status"] == "ok"

            # Register a second new patient in another call_id via meta
            reg = _parse(
                await session.call_tool(
                    "register_patient",
                    {"name": "Rohan New", "phone": "9800112233", "dob": "1994-04-04"},
                    meta={"call_id": "call-new-reg"},
                )
            )
            assert reg["status"] == "ok"

            # Call remaining tools on default session
            assert _parse(await session.call_tool("search_kb", {"query": "OPD"}))["status"] == "ok"
            assert _parse(await session.call_tool("list_departments", {}))["status"] == "ok"
            docs = _parse(await session.call_tool("find_doctors", {"name": "Mehta"}))
            mehta_id = docs["data"]["doctors"][0]["id"]
            assert _parse(await session.call_tool("get_doctor_schedule", {"doctor_id": mehta_id}))["status"] == "ok"
            assert _parse(await session.call_tool("check_availability", {"doctor_id": mehta_id, "date": target_date}))["status"] == "ok"

            booked = _parse(
                await session.call_tool(
                    "book_appointment",
                    {"doctor_id": mehta_id, "slot_start": f"{target_date}T10:15"},
                )
            )
            assert booked["status"] == "ok"
            appt_id = booked["data"]["appointment_id"]

            mine = _parse(await session.call_tool("list_my_appointments", {}))
            assert any(a["appointment_id"] == appt_id for a in mine["data"]["appointments"])

            resched = _parse(
                await session.call_tool(
                    "reschedule_appointment",
                    {"appointment_id": appt_id, "new_slot_start": f"{target_date}T10:45"},
                )
            )
            assert resched["status"] == "ok"
            new_id = resched["data"]["appointment_id"]

            cancelled = _parse(
                await session.call_tool("cancel_appointment", {"appointment_id": new_id})
            )
            assert cancelled["status"] == "ok"

            handoff = _parse(
                await session.call_tool("request_human_handoff", {"summary": "Caller requested agent"})
            )
            assert handoff["status"] == "ok"

            cb = _parse(
                await session.call_tool("create_callback_request", {"summary": "Operator busy"})
            )
            assert cb["status"] == "ok"
