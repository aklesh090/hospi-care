"""P4 unit & integration tests: ResponseGuard, EmergencyGate, MCPAgentClient, and booking flow."""

import asyncio
from datetime import date, timedelta
import pytest

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from app.agent.mcp_client import MCPAgentClient
from app.agent.response_guard import (
    ResponseGuardProcessor,
    SAFE_UNCONFIRMED_FALLBACK,
    check_response_guard,
    is_emergency_text,
)
from app.agent.text_agent import HospicareTextAgent
from app.providers.db import Base, create_db_engine, get_session_factory
from app.session import CallSession
from hospital_api.models import Appointment
from scripts.seed import seed_database


class _TextCollector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.texts: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            self.texts.append(frame.text)
        await self.push_frame(frame, direction)


def test_response_guard_blocks_false_confirmations_but_allows_questions():
    # Blocked when no tool succeeded
    r1 = check_response_guard("Your appointment is booked for tomorrow at 10:15 AM.", [])
    assert r1.blocked is True
    assert r1.text == SAFE_UNCONFIRMED_FALLBACK

    # Blocked when tool returned error
    r2 = check_response_guard(
        "Your booking is confirmed, appointment ID 99.",
        [("book_appointment", {"status": "error", "code": "SLOT_TAKEN", "data": {}})],
    )
    assert r2.blocked is True

    # Allowed when asking caller for confirmation before mutating
    q1 = check_response_guard("Are you sure you want to cancel your appointment with Dr. Mehta?", [])
    assert q1.blocked is False
    q2 = check_response_guard("Shall I book Dr. Anil Mehta tomorrow at 10:15 AM? The fee is 500 rupees.", [])
    assert q2.blocked is False

    # Allowed when book_appointment succeeded with appointment_id
    ok = check_response_guard(
        "Your appointment is booked with Dr. Anil Mehta. Your appointment ID is 16.",
        [("book_appointment", {"status": "ok", "code": "BOOKED", "data": {"appointment_id": 16}})],
    )
    assert ok.blocked is False
    assert "16" in ok.text


def test_emergency_keyword_detection():
    assert is_emergency_text("My father is having severe chest pain right now") is True
    assert is_emergency_text("Mujhe seene mein dard aur saans lene mein dikkat ho rahi hai") is True
    assert is_emergency_text("I want to book Dr. Mehta for tomorrow morning") is False


@pytest.mark.asyncio
async def test_response_guard_processor_in_pipecat_pipeline():
    turn_results: list[tuple[str, dict]] = []
    guard = ResponseGuardProcessor(turn_tool_results_getter=lambda: turn_results)
    collector = _TextCollector()

    pipeline = Pipeline([guard, collector])
    worker = PipelineWorker(pipeline)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def feed():
        await asyncio.sleep(0.05)
        # Turn 1: no successful tool -> false confirmation blocked
        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                TextFrame(text="Your appointment is "),
                TextFrame(text="confirmed for 10:15 AM."),
                LLMFullResponseEndFrame(),
            ]
        )
        await asyncio.sleep(0.05)
        # Turn 2: valid tool result -> allowed
        turn_results.append(("book_appointment", {"status": "ok", "data": {"appointment_id": 77}}))
        await worker.queue_frames(
            [
                LLMFullResponseStartFrame(),
                TextFrame(text="Your appointment is booked. Your appointment ID is 77."),
                LLMFullResponseEndFrame(),
                EndFrame(),
            ]
        )

    feeder = asyncio.create_task(feed())
    await runner.run()
    await feeder

    assert guard.blocked_count == 1
    assert collector.texts[0] == SAFE_UNCONFIRMED_FALLBACK
    assert "77" in collector.texts[1]


@pytest.mark.asyncio
async def test_mcp_client_schemas_and_fault_recovery(tmp_path):
    db_file = tmp_path / "p4_fault.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as s:
        seed_database(s, reference_date=date(2026, 12, 3))

    session = CallSession(call_id="call-p4-fault")
    async with MCPAgentClient(database_url=db_url) as client:
        tools_schema = client.to_pipecat_tools_schema()
        assert len(tools_schema.standard_tools) == 13
        genai_tools = client.to_genai_tools()
        assert len(genai_tools[0].function_declarations) == 13

        res_timeout = await client.call_tool(
            "list_departments", {}, session=session, timeout_sec=0.1, fault_mode="timeout"
        )
        assert res_timeout["status"] == "error"
        assert res_timeout["code"] == "TOOL_TIMEOUT"

        res_err = await client.call_tool(
            "list_departments", {}, session=session, fault_mode="error"
        )
        assert res_err["status"] == "error"
        assert res_err["code"] == "TOOL_ERROR"


@pytest.mark.asyncio
async def test_text_agent_books_appointment_end_to_end_via_mcp(tmp_path):
    today = date.today()
    target_day = today + timedelta(days=1)
    while target_day.weekday() == 6:  # Dr. Mehta works Mon-Sat
        target_day += timedelta(days=1)
    target_date_str = target_day.isoformat()
    target_slot_str = f"{target_date_str}T10:15"

    db_file = tmp_path / "p4_book.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as s:
        seed_database(s, reference_date=today)

    # Deterministic mock LLM driver exercising real MCP tools end-to-end
    def scripted_llm(messages, turn_tools):
        last_user = [m["text"] for m in messages if m["role"] == "user"][-1].lower()
        if "9876543210" in last_user and not turn_tools:
            return {
                "tool_calls": [
                    {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                    {"name": "find_doctors", "arguments": {"name": "Mehta"}},
                ]
            }
        if "9876543210" in last_user and len(turn_tools) == 2:
            doc_id = turn_tools[1][1]["data"]["doctors"][0]["id"]
            return {
                "tool_calls": [
                    {"name": "check_availability", "arguments": {"doctor_id": doc_id, "date": target_date_str, "preferred_time": "10:15"}}
                ]
            }
        if "9876543210" in last_user and len(turn_tools) >= 3:
            return {
                "text": f"Dr. Anil Mehta is available on {target_date_str} at 10:15 AM, fee 500 rupees. Shall I book it?"
            }
        if last_user == "yes" and not turn_tools:
            return {
                "tool_calls": [
                    {"name": "book_appointment", "arguments": {"doctor_id": 1, "slot_start": target_slot_str}}
                ]
            }
        if last_user == "yes" and turn_tools:
            appt_id = turn_tools[0][1]["data"]["appointment_id"]
            return {
                "text": f"Your appointment is booked with Dr. Anil Mehta at 10:15 AM. Your appointment ID is {appt_id}."
            }
        return {"text": "How can I help you?"}

    session = CallSession(call_id="call-p4-e2e")
    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=session, mock_step_fn=scripted_llm)

        t1 = await agent.handle_user_turn("Book Dr Mehta tomorrow 10:15, phone 9876543210 DOB 1992-05-14")
        assert "500" in t1.agent_text
        assert session.verified_patient_id == 1

        t2 = await agent.handle_user_turn("yes")
        assert t2.guard_blocked is False
        assert "appointment ID is" in t2.agent_text

        # Verify DB row exists
        with SessionLocal() as s:
            booked = (
                s.query(Appointment)
                .filter(Appointment.patient_id == 1, Appointment.status == "booked")
                .all()
            )
            assert any(a.slot_start.isoformat(timespec="minutes") == target_slot_str for a in booked)
            matched = [a for a in booked if a.slot_start.isoformat(timespec="minutes") == target_slot_str][0]
            assert str(matched.id) in t2.agent_text
