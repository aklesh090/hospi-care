"""Tests for age-based patient flow, enriched operator handoff context, and /appointments page."""

from datetime import date
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.agent.handoff import update_session_from_user_text
from app.agent.mcp_client import MCPAgentClient
from app.agent.prompts import BASE_SYSTEM_PROMPT, build_turn_context_note
from app.agent.response_guard import ResponseGuardProcessor, clean_agent_response
from app.agent.text_agent import HospicareTextAgent
from app.agent.voice_pipeline import (
    TranscriptStatusObserver,
    _caller_mentioned_age,
    _compact_tool_result,
    _is_bot_acoustic_echo,
    _proactive_verify_and_prefetch,
)
from app.config import Settings
from app.main import app
from app.providers.db import Base, create_db_engine, get_session_factory, init_db
from app.providers.stt import GroqSTTProvider, get_stt_provider
from app.providers.tts import CartesiaTTSProvider
from app.session import CallSession
from hospital_api import service
from hospital_api.models import Handoff, Patient
from scripts.seed import seed_database


def test_register_and_verify_by_name_and_age_without_dob(tmp_path):
    db_file = tmp_path / "age_flow.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = get_session_factory(db_url)

    with SessionLocal() as db:
        seed_database(db, reference_date=date.today())

        # New caller trying verify first returns PATIENT_NOT_FOUND
        nf = service.verify_patient(db, "9811223344", name="Riya Kapoor", age=29)
        assert nf["status"] == "error"
        assert nf["code"] == "PATIENT_NOT_FOUND"

        # Register using name, phone, and age only (no DOB)
        reg = service.register_patient(db, "Riya Kapoor", "9811223344", age=29)
        assert reg["status"] == "ok"
        assert reg["data"]["name"] == "Riya Kapoor"
        assert reg["data"]["age"] == 29

        # Verify by name + age succeeds
        ok = service.verify_patient(db, "9811223344", name="Riya", age=29)
        assert ok["status"] == "ok"
        assert ok["data"]["age"] == 29

        # Mismatched age fails
        bad_age = service.verify_patient(db, "9811223344", name="Riya", age=45)
        assert bad_age["status"] == "error"
        assert bad_age["code"] == "INVALID_CREDENTIALS"

        # Mismatched name fails
        bad_name = service.verify_patient(db, "9811223344", name="Vikram", age=29)
        assert bad_name["status"] == "error"
        assert bad_name["code"] == "INVALID_CREDENTIALS"

        row = db.query(Patient).filter(Patient.phone == "9811223344").one()
        assert row.age == 29


@pytest.mark.asyncio
async def test_handoff_captures_name_age_reason_and_problem_for_operator_console(tmp_path, monkeypatch):
    db_file = tmp_path / "handoff_ctx.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        seed_database(db, reference_date=date.today())

    monkeypatch.setenv("DATABASE_URL", db_url)
    from app.config import get_settings
    get_settings.cache_clear()

    session = CallSession(call_id="call-ctx-1")
    update_session_from_user_text(
        session,
        "My name is Neha Verma, age 34, I have persistent headache and dizziness since yesterday",
    )
    assert session.caller_name == "Neha Verma"
    assert session.caller_age == 34
    assert "headache" in (session.caller_problem or "").lower()

    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=session, handoff_timeout_sec=0.1)
        await agent.handle_user_turn("Please connect me to a human receptionist")

    with SessionLocal() as db:
        h = db.query(Handoff).filter(Handoff.call_id == "call-ctx-1").one()
        assert h.patient_name == "Neha Verma"
        assert h.patient_age == 34
        assert "human" in (h.switch_reason or "").lower()
        assert "headache" in (h.problem_summary or "").lower()

    client = TestClient(app)
    state = client.get("/api/operator/state").json()
    assert len(state["handoffs"]) == 1
    item = state["handoffs"][0]
    assert item["patient_name"] == "Neha Verma"
    assert item["patient_age"] == 34
    assert "human" in item["switch_reason"].lower()
    assert "headache" in item["problem_summary"].lower()
    get_settings.cache_clear()


def test_appointments_page_and_api_listing(tmp_path, monkeypatch):
    db_file = tmp_path / "appts_page.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        seed_database(db, reference_date=date.today())

    monkeypatch.setenv("DATABASE_URL", db_url)
    from app.config import get_settings
    get_settings.cache_clear()

    client = TestClient(app)
    page = client.get("/appointments")
    assert page.status_code == 200
    assert "Appointments" in page.text

    res_all = client.get("/api/appointments").json()
    assert res_all["status"] == "ok"
    appts = res_all["data"]["appointments"]
    assert len(appts) == 15
    assert appts[0]["patient_age"] is not None
    assert "doctor_name" in appts[0]

    res_mehta = client.get("/api/hospital/appointments?search=Mehta&status=booked").json()
    assert res_mehta["status"] == "ok"
    assert len(res_mehta["data"]["appointments"]) >= 1
    assert all("Mehta" in a["doctor_name"] for a in res_mehta["data"]["appointments"])
    get_settings.cache_clear()


def test_ensure_schema_columns_migrates_legacy_sqlite(tmp_path):
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_db)
    conn.execute(
        "CREATE TABLE patients (id INTEGER PRIMARY KEY, name VARCHAR(120), phone VARCHAR(20), dob DATE, created_at DATETIME)"
    )
    conn.execute(
        "CREATE TABLE handoffs (id INTEGER PRIMARY KEY, call_id VARCHAR(64), summary TEXT, status VARCHAR(20), created_at DATETIME)"
    )
    conn.commit()
    conn.close()

    engine = create_db_engine(f"sqlite:///{legacy_db.as_posix()}")
    init_db(engine)

    conn = sqlite3.connect(legacy_db)
    p_cols = {r[1] for r in conn.execute("PRAGMA table_info(patients)").fetchall()}
    h_cols = {r[1] for r in conn.execute("PRAGMA table_info(handoffs)").fetchall()}
    conn.close()

    assert "age" in p_cols
    assert {"patient_name", "patient_age", "patient_phone", "switch_reason", "problem_summary"} <= h_cols


@pytest.mark.asyncio
async def test_mcp_uses_recorded_caller_phone_without_asking_user(tmp_path):
    db_file = tmp_path / "rec_phone.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    init_db(engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        seed_database(db, reference_date=date.today())

    # Prompt enforces single question per turn & never exposing masked phone or asking phone/DOB
    assert "ONE short question per turn" in BASE_SYSTEM_PROMPT
    assert "confirm" in BASE_SYSTEM_PROMPT.lower()
    assert "end_call" in BASE_SYSTEM_PROMPT
    note = build_turn_context_note(caller_phone_masked="98XXXXXX77")
    assert "98XXXXXX77" not in note
    assert "do NOT ask" in note

    # Existing caller with recorded inbound phone 9876543210 verifies even if LLM passes masked phone
    session_existing = CallSession(call_id="call-rec-1", caller_phone="9876543210")
    async with MCPAgentClient(database_url=db_url) as client:
        res_ok = await client.call_tool(
            "verify_patient",
            {"name": "Aarav Sharma", "age": 34, "phone": "98XXXXXX10"},
            session=session_existing,
        )
        assert res_ok["status"] == "ok"
        assert session_existing.verified_patient_id == 1

    # Brand new caller with recorded inbound phone 9899887766 registers without passing phone arg
    session_new = CallSession(call_id="call-rec-2", caller_phone="9899887766")
    async with MCPAgentClient(database_url=db_url) as client:
        res_nf = await client.call_tool(
            "verify_patient",
            {"name": "Meera Joshi", "age": 27},
            session=session_new,
        )
        assert res_nf["code"] == "PATIENT_NOT_FOUND"
        res_reg = await client.call_tool(
            "register_patient",
            {"name": "Meera Joshi", "age": 27},
            session=session_new,
        )
        assert res_reg["status"] == "ok"
        assert res_reg["data"]["masked_phone"] == "98XXXXXX66"
        assert session_new.verified_patient_id is not None


def test_cartesia_tts_configured_with_slower_speed_and_sentence_mode():
    provider = CartesiaTTSProvider(api_key="test-key")
    assert provider.speed == 0.85
    svc = provider.build_pipecat_service()
    assert svc._settings.generation_config.speed == 0.85
    assert svc._init_sample_rate == 24000


def test_groq_stt_provider_and_bot_echo_filter():
    cfg = Settings(stt_provider="groq", llm_api_key="gsk-test")
    provider = get_stt_provider(cfg)
    assert isinstance(provider, GroqSTTProvider)
    svc = provider.build_pipecat_service()
    assert svc._settings.model == "whisper-large-v3-turbo"

    import time

    turn_state = {
        "bot_speaking": False,
        "bot_stopped_ts": time.perf_counter(),
        "last_bot_text": "Hello, Hospicare Hospital. How can I help you today?",
    }
    assert _is_bot_acoustic_echo("Hello, Hospicare Hospital.", turn_state) is True
    assert _is_bot_acoustic_echo("Yes", turn_state) is False
    assert _is_bot_acoustic_echo("My name is Aarav Sharma.", turn_state) is False


def test_clean_agent_response_deduplicates_questions_and_fixes_spacing():
    stacked = (
        "Just to confirm, your name is Anikej Sharma?Thank you. How old are you?"
        "May I know your age, please?May I know your age, please?"
    )
    assert clean_agent_response(stacked) == "Just to confirm, your name is Anikej Sharma?"

    age_dup = "Thank you. How old are you? May I have your age, please?"
    assert clean_agent_response(age_dup) == "Thank you. How old are you?"

    self_yes = (
        "The next available slot is Tuesday, 7 December at 9:00 AM with Dr. Anil Mehta. "
        "Shall we book it?Yes."
    )
    assert clean_agent_response(self_yes) == (
        "The next available slot is Tuesday, 7 December at 9:00 AM with Dr. Anil Mehta. "
        "Shall we book it?"
    )

    zw = "Your appointment\u200b with Dr. Anil Mehta is confirmed.\xa0Appointment ID is 16."
    assert clean_agent_response(zw) == (
        "Your appointment with Dr. Anil Mehta is confirmed. Appointment ID is 16."
    )


@pytest.mark.asyncio
async def test_transcript_observer_emits_user_caption_when_stt_and_gate_push_same_frame():
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.observers.base_observer import FramePushed
    from pipecat.processors.frame_processor import FrameDirection

    queued = []

    class DummyOut:
        async def queue_frame(self, frame):
            queued.append(frame)

    class DummyTransport:
        def output(self):
            return DummyOut()

    class DummyMetrics:
        def log_turn(self, **kwargs):
            pass

    stt = object()
    gate = object()
    guard = object()
    observer = TranscriptStatusObserver(
        DummyTransport(),
        CallSession(call_id="call-cap-1", caller_phone="9876543210"),
        DummyMetrics(),
        stt,
        gate,
        guard,
        {"bot_speaking": False, "bot_stopped_ts": 0.0, "last_bot_text": ""},
    )

    frame = TranscriptionFrame(text="My name is Aniket Sharma.", user_id="u1", timestamp="0")
    await observer.on_push_frame(
        FramePushed(source=stt, destination=gate, frame=frame, direction=FrameDirection.DOWNSTREAM, timestamp=1)
    )
    assert queued == []

    await observer.on_push_frame(
        FramePushed(source=gate, destination=guard, frame=frame, direction=FrameDirection.DOWNSTREAM, timestamp=2)
    )
    assert len(queued) == 1
    assert queued[0].message == {
        "type": "caption",
        "role": "user",
        "text": "My name is Aniket Sharma.",
        "final": True,
    }


def test_age_extraction_compact_results_and_auto_closing_detection():
    s = CallSession(call_id="call-age-1", caller_phone="9876543210")
    update_session_from_user_text(s, "I am having a headache.")
    assert _caller_mentioned_age(s) is False
    update_session_from_user_text(s, "27 years.")
    assert s.caller_age == 27
    assert _caller_mentioned_age(s) is True

    s2 = CallSession(call_id="call-age-2", caller_phone="9876543210")
    update_session_from_user_text(s2, "31")
    assert s2.caller_age == 31

    avail = _compact_tool_result(
        "check_availability",
        {
            "status": "ok",
            "data": {
                "available_slots": [
                    {"slot_start": f"2026-12-07T09:{m:02d}", "slot_end": f"2026-12-07T09:{m+15:02d}"}
                    for m in (0, 15, 30, 45)
                ]
            },
        },
    )
    assert len(avail["data"]["available_slots"]) == 3
    assert avail["data"]["available_slots"][0]["spoken_time"] == "Monday, 7 December at 9:00 AM"

    booked = _compact_tool_result(
        "book_appointment",
        {"status": "ok", "data": {"appointment_id": 21, "slot_start": "2026-12-07T09:00"}},
    )
    assert booked["data"]["spoken_time"] == "Monday, 7 December at 9:00 AM"
    assert "end_call" in booked["data"]["next_action"]


@pytest.mark.asyncio
async def test_transcript_observer_auto_closes_when_booking_confirmed_with_farewell():
    from pipecat.frames.frames import TextFrame
    from pipecat.observers.base_observer import FramePushed
    from pipecat.processors.frame_processor import FrameDirection

    queued = []

    class DummyOut:
        async def queue_frame(self, frame):
            queued.append(frame)

    class DummyTransport:
        def output(self):
            return DummyOut()

    class DummyMetrics:
        def log_turn(self, **kwargs):
            pass

    stt = object()
    gate = object()
    guard = object()
    turn_tools = [("book_appointment", {"status": "ok", "data": {"appointment_id": 22}})]
    observer = TranscriptStatusObserver(
        DummyTransport(),
        CallSession(call_id="call-end-1", caller_phone="9876543210"),
        DummyMetrics(),
        stt,
        gate,
        guard,
        {"bot_speaking": False, "bot_stopped_ts": 0.0, "last_bot_text": ""},
        turn_tools,
    )
    closing = (
        "Your appointment with Dr. Anil Mehta is confirmed for Monday, 7 December at 9:00 AM. "
        "Appointment ID is 22. Have a pleasant day!"
    )
    await observer.on_push_frame(
        FramePushed(
            source=guard,
            destination=stt,
            frame=TextFrame(text=closing),
            direction=FrameDirection.DOWNSTREAM,
            timestamp=1,
        )
    )
    assert observer.closing_pending is True
    assert observer.closing_message == closing


@pytest.mark.asyncio
async def test_proactive_verify_and_prefetch_on_bare_name_and_age(tmp_path):
    from pipecat.processors.aggregators.llm_context import LLMContext

    db_file = tmp_path / "prefetch.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        seed_database(db, reference_date=date(2026, 12, 5))

    session = CallSession(call_id="call-pre-1", caller_phone="9876500099")
    ctx = LLMContext(messages=[{"role": "system", "content": "sys"}])
    update_session_from_user_text(session, "I have a headache.", last_bot_text="How can I help you today?")
    update_session_from_user_text(session, "Kiran Deshmukh.", last_bot_text="May I have your full name, please?")
    assert session.caller_name == "Kiran Deshmukh"

    update_session_from_user_text(session, "No, my name is Kiran Patel.", last_bot_text="Just to confirm, your name is Kiran Deshmukh?")
    assert session.caller_name == "Kiran Patel"

    update_session_from_user_text(session, "26 years.", last_bot_text="Thank you. How old are you?")
    assert session.caller_age == 26

    async with MCPAgentClient(database_url=db_url) as client:
        await _proactive_verify_and_prefetch(client, session, ctx)

    assert session.verified_patient_id is not None
    assert session.verified_patient_name == "Kiran Patel"
    assert len(ctx.messages) == 2
    assert "Dr. Anil Mehta" in ctx.messages[-1]["content"]
    assert "Shall I book this?" in ctx.messages[-1]["content"]


def test_find_doctors_whole_word_matching_and_appointments_ordering_and_actions(tmp_path, monkeypatch):
    db_file = tmp_path / "db_fixes.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine_a = create_db_engine(db_url)
    engine_b = create_db_engine(db_url)
    assert engine_a is engine_b

    init_db(engine_a)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        seed_database(db, reference_date=date(2026, 12, 5))

        # "appointment" contains substring "ent", which must NOT match ENT department
        generic = service.find_doctors(db, department="I want to book an appointment.")
        assert generic["status"] == "ok"
        assert generic["data"]["doctors"] == []

        # Actual ENT symptom still matches ENT doctors
        ent = service.find_doctors(db, department="ear pain")
        assert ent["status"] == "ok"
        assert any(d["department"] == "ENT" for d in ent["data"]["doctors"])

        listed = service.list_all_appointments(db)
        ids = [a["appointment_id"] for a in listed["data"]["appointments"]]
        assert ids == sorted(ids, reverse=True)

    monkeypatch.setenv("DATABASE_URL", db_url)
    from app.config import get_settings
    get_settings.cache_clear()

    client = TestClient(app)
    initial = client.get("/api/appointments").json()["data"]
    booked_item = next(a for a in initial["appointments"] if a["status"] == "booked")
    appt_id = booked_item["appointment_id"]

    res_done = client.post(f"/api/appointments/{appt_id}/complete")
    assert res_done.status_code == 200
    assert res_done.json()["data"]["status"] == "completed"

    res_cancel = client.post(f"/api/appointments/{appt_id}/cancel")
    assert res_cancel.status_code == 200
    assert res_cancel.json()["data"]["status"] == "cancelled"

    res_missing = client.post("/api/appointments/999999/cancel")
    assert res_missing.status_code == 404

    updated = client.get(f"/api/appointments?search={appt_id}").json()["data"]["appointments"]
    matched = [a for a in updated if a["appointment_id"] == appt_id]
    assert len(matched) == 1
    assert matched[0]["status"] == "cancelled"
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_emergency_gate_ignores_startup_hallucination_and_post_closing_speech():
    import time
    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.processors.frame_processor import FrameDirection
    from app.agent.voice_pipeline import EmergencyAndTurnGate

    pushed = []

    class CapturingGate(EmergencyAndTurnGate):
        async def push_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
            pushed.append(frame)

    turn_state = {
        "bot_speaking": False,
        "bot_stopped_ts": 0.0,
        "last_bot_text": "Hello, Hospicare Hospital. How can I help you today?",
        "call_start_ts": time.perf_counter(),
        "closing": False,
    }
    session = CallSession(call_id="call-gate-1", caller_phone="9876543210")
    gate = CapturingGate(session, [], turn_state)

    # Startup Whisper hallucination within 3s on turn 0 is suppressed
    await gate.process_frame(
        TranscriptionFrame(text="Thank you.", user_id="u1", timestamp="1"),
        FrameDirection.DOWNSTREAM,
    )
    assert pushed == []
    assert session.turn_no == 0

    # Real user speech passes through
    await gate.process_frame(
        TranscriptionFrame(text="I want to book an appointment.", user_id="u1", timestamp="2"),
        FrameDirection.DOWNSTREAM,
    )
    assert len(pushed) == 1
    assert session.turn_no == 1

    # Post-closing background noise is ignored
    turn_state["closing"] = True
    await gate.process_frame(
        TranscriptionFrame(text="Okay thanks.", user_id="u1", timestamp="3"),
        FrameDirection.DOWNSTREAM,
    )
    assert len(pushed) == 1



