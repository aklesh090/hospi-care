"""P9 tests: self-improvement loop (proposal -> tests -> approve -> rollback)."""

from fastapi.testclient import TestClient

from app.main import app
from app.metrics import MetricsLogger
from improve.config_store import ensure_initial_config, get_active_config
from improve.loop import approve_proposal, reject_proposal, rollback_active_config, run_improvement_cycle


def test_self_improvement_proposal_approve_reject_and_rollback(tmp_path, monkeypatch):
    db_file = tmp_path / "improve.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    cfg_dir = tmp_path / "versions"
    active_file = tmp_path / "active_version.json"

    ensure_initial_config(cfg_dir, active_file)
    assert get_active_config(cfg_dir, active_file)["version"] == "v1"

    # Log an escalated call & a KB-gap call
    ml = MetricsLogger(database_url=db_url)
    ml.start_call("call-imp-1")
    ml.log_turn(
        call_id="call-imp-1",
        turn_no=1,
        user_text="What are MRI scan timings?",
        agent_text="I don't have that information. Would you like me to connect you to our front desk?",
        model="gemini-2.5-flash-lite",
    )
    ml.finish_call(call_id="call-imp-1", outcome="resolved", resolution_type="kb_unknown_fallback")

    ml.start_call("call-imp-2")
    ml.log_turn(
        call_id="call-imp-2",
        turn_no=1,
        user_text="Connect me to staff",
        agent_text="Our staff is busy. I've logged a callback request; someone will call you back shortly.",
        model="handoff-f6",
    )
    ml.finish_call(call_id="call-imp-2", outcome="escalated", resolution_type="handoff_timeout_callback")

    # Run improvement cycle -> creates draft proposals without changing active v1
    proposals = run_improvement_cycle(
        database_url=db_url,
        config_dir=cfg_dir,
        active_file=active_file,
        use_gemini=False,
    )
    assert len(proposals) == 2
    assert all(p["status"] == "draft" and p["test_status"] == "passed" for p in proposals)
    assert get_active_config(cfg_dir, active_file)["version"] == "v1"

    # Approve proposal 1 -> activates v2; reject proposal 2
    from app.providers.db import get_session_factory
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        acc = approve_proposal(db, proposals[0]["id"], config_dir=cfg_dir, active_file=active_file)
        assert acc["active_version"] == proposals[0]["config_version"]
        rej = reject_proposal(db, proposals[1]["id"])
        assert rej["status"] == "rejected"
        db.commit()

    assert get_active_config(cfg_dir, active_file)["version"] == proposals[0]["config_version"]

    # Rollback -> restores v1
    rb = rollback_active_config(config_dir=cfg_dir, active_file=active_file)
    assert rb["rolled_back"] is True
    assert rb["active_version"] == "v1"
    assert get_active_config(cfg_dir, active_file)["version"] == "v1"

    # Verify operator console HTTP endpoints work cleanly
    monkeypatch.setenv("DATABASE_URL", db_url)
    from app.config import get_settings
    get_settings.cache_clear()
    client = TestClient(app)
    state = client.get("/api/operator/state").json()
    assert len(state["proposals"]) == 2
    get_settings.cache_clear()
