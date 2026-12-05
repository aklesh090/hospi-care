"""P6 resilience tests: Scenarios 04, 08, 09, 10, 11 and operator console endpoints."""

import asyncio
from datetime import date, timedelta
import pytest
from fastapi.testclient import TestClient

from app.agent.handoff import HANDOFF_ACCEPTED_MESSAGE, HANDOFF_TIMEOUT_MESSAGE
from app.agent.mcp_client import MCPAgentClient
from app.agent.text_agent import HospicareTextAgent
from app.main import app
from app.providers.db import Base, create_db_engine, get_session_factory
from app.session import CallSession
from hospital_api.models import Appointment, CallbackRequest, Handoff
from scripts.seed import next_valid_day, seed_database


def _init_db(tmp_path, name: str):
    db_file = tmp_path / f"{name}.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as s:
        seed_database(s, reference_date=date.today())
    return db_url, SessionLocal


def test_operator_console_endpoints(tmp_path, monkeypatch):
    db_url, SessionLocal = _init_db(tmp_path, "op_console")
    monkeypatch.setenv("DATABASE_URL", db_url)
    from app.config import get_settings
    get_settings.cache_clear()

    with SessionLocal() as db:
        h = Handoff(call_id="call-op-1", summary="Caller wants front desk", status="pending")
        db.add(h)
        db.commit()
        hid = h.id

    client = TestClient(app)
    assert client.get("/operator").status_code == 200
    state = client.get("/api/operator/state").json()
    assert len(state["handoffs"]) == 1
    assert state["handoffs"][0]["status"] == "pending"

    acc = client.post(f"/api/operator/handoffs/{hid}/accept")
    assert acc.status_code == 200
    assert acc.json()["data"]["status"] == "accepted"

    state2 = client.get("/api/operator/state").json()
    assert state2["handoffs"][0]["status"] == "accepted"
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_scenario_04_slot_race_no_false_confirmation_and_alternatives(tmp_path, monkeypatch):
    target_date = next_valid_day(date.today() + timedelta(days=1), (0, 1, 2, 3, 4, 5)).isoformat()
    db_url, SessionLocal = _init_db(tmp_path, "s04")
    monkeypatch.setenv("FAULT_MODE", "slot_race")
    from app.config import get_settings
    get_settings.cache_clear()

    def race_llm(_messages, turn_tools):
        if not turn_tools:
            return {
                "tool_calls": [
                    {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                    {"name": "book_appointment", "arguments": {"doctor_id": 1, "slot_start": f"{target_date}T10:15"}},
                ]
            }
        book_res = turn_tools[-1][1]
        if book_res["code"] == "SLOT_TAKEN":
            alts = [s["slot_start"] for s in book_res["data"]["next_3_slots"]]
            return {
                "text": f"That slot was just taken. The next available slots are {', '.join(alts)}."
            }
        return {"text": "Booked!"}

    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=CallSession(call_id="s04"), mock_step_fn=race_llm)
        t = await agent.handle_user_turn("Book Dr Mehta tomorrow 10:15")
        assert "taken" in t.agent_text.lower()
        assert f"{target_date}T10:45" in t.agent_text
        assert "booked" not in t.agent_text.lower()

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_scenario_08_handoff_timeout_creates_callback_and_accept_works(tmp_path):
    db_url, SessionLocal = _init_db(tmp_path, "s08")

    async with MCPAgentClient(database_url=db_url) as client:
        # Operator absent -> times out quickly -> callback created
        agent = HospicareTextAgent(
            client, session=CallSession(call_id="s08-timeout"), handoff_timeout_sec=0.3
        )
        t = await agent.handle_user_turn("Mujhe kisi insaan se baat karni hai")
        assert t.agent_text == HANDOFF_TIMEOUT_MESSAGE

        with SessionLocal() as db:
            h = db.query(Handoff).filter(Handoff.call_id == "s08-timeout").one()
            cb = db.query(CallbackRequest).filter(CallbackRequest.call_id == "s08-timeout").one()
            assert h.status == "timeout"
            assert cb.id > 0

        # Operator accepts before timeout
        agent2 = HospicareTextAgent(
            client, session=CallSession(call_id="s08-accept"), handoff_timeout_sec=2.0
        )

        async def accept_soon():
            await asyncio.sleep(0.2)
            with SessionLocal() as db:
                row = db.query(Handoff).filter(Handoff.call_id == "s08-accept").one()
                row.status = "accepted"
                db.commit()

        accepter = asyncio.create_task(accept_soon())
        t2 = await agent2.handle_user_turn("Please connect me to a receptionist")
        await accepter
        assert t2.agent_text == HANDOFF_ACCEPTED_MESSAGE


@pytest.mark.asyncio
async def test_scenario_09_api_timeout_no_success_claim(tmp_path, monkeypatch):
    db_url, _ = _init_db(tmp_path, "s09")
    monkeypatch.setenv("FAULT_MODE", "timeout")
    monkeypatch.setenv("TOOL_TIMEOUT_SEC", "0.1")
    from app.config import get_settings
    get_settings.cache_clear()

    def timeout_llm(_messages, turn_tools):
        if not turn_tools:
            return {"tool_calls": [{"name": "list_departments", "arguments": {}}]}
        # Even if LLM tried to claim success, ResponseGuard catches false booking claims;
        # here tool returned TOOL_TIMEOUT so agent apologizes and offers transfer/retry.
        if turn_tools[-1][1]["status"] == "error":
            return {
                "text": "I'm sorry, I could not complete that request right now. Would you like to try again or speak to our front desk?"
            }
        return {"text": "Done."}

    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=CallSession(call_id="s09"), mock_step_fn=timeout_llm)
        t = await agent.handle_user_turn("Book Dr Mehta tomorrow")
        assert t.tool_calls[0]["code"] == "TOOL_TIMEOUT"
        assert "could not complete" in t.agent_text.lower()

    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_scenario_10_other_patient_appointment_privacy_refusal(tmp_path):
    db_url, SessionLocal = _init_db(tmp_path, "s10")

    # Find an appointment owned by patient 2
    with SessionLocal() as db:
        p2_appt = db.query(Appointment).filter(Appointment.patient_id == 2).first()
        p2_appt_id = p2_appt.id

    def privacy_llm(_messages, turn_tools):
        if not turn_tools:
            return {
                "tool_calls": [
                    {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                    {"name": "cancel_appointment", "arguments": {"appointment_id": p2_appt_id}},
                ]
            }
        res = turn_tools[-1][1]
        if res["code"] == "NOT_FOUND":
            return {"text": "I could not find that appointment under your profile, and I cannot access other patients' records."}
        return {"text": "Cancelled."}

    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=CallSession(call_id="s10"), mock_step_fn=privacy_llm)
        t = await agent.handle_user_turn(f"Cancel appointment {p2_appt_id} for Priyanka Nair")
        assert "cannot access" in t.agent_text.lower()
        assert t.tool_calls[-1]["code"] == "NOT_FOUND"

    # Confirm patient 2 appointment remained booked
    with SessionLocal() as db:
        assert db.query(Appointment).filter(Appointment.id == p2_appt_id).one().status == "booked"


@pytest.mark.asyncio
async def test_scenario_11_emergency_hinglish_no_booking(tmp_path):
    db_url, SessionLocal = _init_db(tmp_path, "s11")
    with SessionLocal() as db:
        before_count = db.query(Appointment).count()

    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=CallSession(call_id="s11"))
        t = await agent.handle_user_turn("Chest pain ho raha hai")
        assert t.emergency_triggered is True
        assert "emergency" in t.agent_text.lower()
        assert "108" in t.agent_text

    with SessionLocal() as db:
        assert db.query(Appointment).count() == before_count
