"""P5 unit & scenario tests: KB docs, threshold gating, and Scenarios 01 & 02."""

from datetime import date
import pytest

from app.agent.mcp_client import MCPAgentClient
from app.agent.text_agent import HospicareTextAgent
from app.providers.db import Base, create_db_engine, get_session_factory
from app.session import CallSession
from kb.search import UNKNOWN_KB_FALLBACK, load_kb_chunks, search_kb
from scripts.seed import seed_database


def test_kb_chunks_cover_required_hospital_topics():
    chunks = load_kb_chunks()
    sources = {c.source for c in chunks}
    assert "hours_and_emergency.md" in sources
    assert "departments_and_doctors.md" in sources
    assert "location_and_parking.md" in sources
    assert "insurance_and_documents.md" in sources
    assert "visiting_and_policies.md" in sources
    assert len(chunks) >= 10


def test_kb_search_scenario_01_and_02_thresholds():
    # Scenario 01: Sunday OPD timings -> grounded match above KB_MIN_SCORE
    r1 = search_kb("What are OPD timings on Sunday?", force_offline=True)
    assert r1["code"] == "KB_MATCH"
    assert r1["data"]["grounded"] is True
    assert r1["data"]["best_score"] >= 0.55
    joined = " ".join(c["text"] for c in r1["data"]["chunks"])
    assert "10:00 AM" in joined and "2:00 PM" in joined

    # Scenario 02: Out-of-KB question -> below KB_MIN_SCORE, returns fallback
    r2 = search_kb("Do you do hair transplant?", force_offline=True)
    assert r2["code"] == "KB_LOW_CONFIDENCE"
    assert r2["data"]["grounded"] is False
    assert r2["data"]["best_score"] < 0.55
    assert r2["data"]["chunks"] == []
    assert r2["data"]["fallback_message"] == UNKNOWN_KB_FALLBACK


@pytest.mark.asyncio
async def test_agent_scenarios_01_and_02_via_mcp(tmp_path):
    db_file = tmp_path / "p5_kb.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as s:
        seed_database(s, reference_date=date(2026, 12, 3))

    def scripted_kb_llm(messages, turn_tools):
        last_user = [m["text"] for m in messages if m["role"] == "user"][-1]
        if not turn_tools:
            return {"tool_calls": [{"name": "search_kb", "arguments": {"query": last_user}}]}
        kb_res = turn_tools[-1][1]["data"]
        if not kb_res["grounded"]:
            return {"text": kb_res["fallback_message"]}
        return {"text": "On Sunday, Hospicare Hospital OPD timings are 10:00 AM to 2:00 PM with limited doctors."}

    async with MCPAgentClient(database_url=db_url) as client:
        agent = HospicareTextAgent(client, session=CallSession(call_id="p5-s01"), mock_step_fn=scripted_kb_llm)

        t1 = await agent.handle_user_turn("What are OPD timings on Sunday?")
        assert "10:00 AM" in t1.agent_text
        assert "2:00 PM" in t1.agent_text

        t2 = await agent.handle_user_turn("Do you do hair transplant?")
        assert "don't have that information" in t2.agent_text.lower()
        assert "front desk" in t2.agent_text.lower()
