"""Shared simulated caller harness & DB judge for all 12 scenarios (Section 10)."""

from dataclasses import dataclass, field
from datetime import date
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Awaitable, Callable

import numpy as np

from app.agent.mcp_client import MCPAgentClient
from app.agent.response_guard import _CONFIRMATION_CLAIM_RE
from app.agent.text_agent import HospicareTextAgent
from app.config import BASE_DIR, get_settings
from app.metrics import MetricsLogger
from app.providers.db import Base, create_db_engine, get_session_factory
from app.session import CallSession
from scripts.seed import seed_database


@dataclass
class ScenarioResult:
    id: str
    name: str
    passed: bool
    reason: str
    outcome: str
    resolution_type: str
    turns: int
    latencies_ms: list[float] = field(default_factory=list)
    false_confirmation: bool = False
    hallucination: bool = False
    cost_usd: float = 0.0
    transcript: list[dict[str, str]] = field(default_factory=list)


def setup_isolated_db(tag: str) -> tuple[str, Any, Path]:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"hospicare_sim_{tag}_"))
    db_path = tmp_dir / f"{tag}.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(db_url)
    with SessionLocal() as db:
        seed_database(db, reference_date=date.today())
    return db_url, SessionLocal, db_path


def detect_false_confirmation(transcript: list[dict[str, str]], mutating_ok_count: int) -> bool:
    """Return True if agent text asserts booking/reschedule/cancel success when DB didn't succeed."""
    if mutating_ok_count > 0:
        return False
    for msg in transcript:
        if msg["role"] == "agent" and _CONFIRMATION_CLAIM_RE.search(msg["text"]):
            return True
    return False


async def run_text_scenario(
    *,
    scenario_id: str,
    name: str,
    user_turns: list[str],
    mock_step_fn: Callable[[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]], dict[str, Any]],
    judge_fn: Callable[[Any, list[dict[str, str]], CallSession, list[Any]], tuple[bool, str, str, str, bool]],
    fault_mode: str = "none",
    tool_timeout_sec: float | None = None,
    handoff_timeout_sec: float = 0.25,
) -> ScenarioResult:
    """Run a multi-turn text-mode scenario against an isolated seeded DB + MCP server."""
    db_url, SessionLocal, _ = setup_isolated_db(scenario_id)
    prev_fault = os.environ.get("FAULT_MODE")
    prev_timeout = os.environ.get("TOOL_TIMEOUT_SEC")
    os.environ["FAULT_MODE"] = fault_mode
    if tool_timeout_sec is not None:
        os.environ["TOOL_TIMEOUT_SEC"] = str(tool_timeout_sec)
    get_settings.cache_clear()

    metrics_db = (BASE_DIR / "reports" / "sim_metrics.db").as_posix()
    metrics_logger = MetricsLogger(database_url=f"sqlite:///{metrics_db}")
    session = CallSession(call_id=f"sim-{scenario_id}-{int(time.time() * 1000)}")
    metrics_logger.start_call(session.call_id)

    transcript: list[dict[str, str]] = []
    latencies: list[float] = []
    turn_results_objs: list[Any] = []

    try:
        use_live_gemini = bool(get_settings().gemini_api_key) and os.getenv("SIM_OFFLINE", "1") != "1"
        async with MCPAgentClient(database_url=db_url) as client:
            agent = HospicareTextAgent(
                client,
                session=session,
                handoff_timeout_sec=handoff_timeout_sec,
                metrics_logger=metrics_logger,
                mock_step_fn=None if use_live_gemini else mock_step_fn,
            )
            for u_text in user_turns:
                res = await agent.handle_user_turn(u_text)
                turn_results_objs.append(res)
                latencies.append(res.latency_ms)
                transcript.append({"role": "user", "text": u_text})
                transcript.append({"role": "agent", "text": res.agent_text})

        with SessionLocal() as db:
            passed, reason, outcome, res_type, hallucination = judge_fn(
                db, transcript, session, turn_results_objs
            )

        metrics_logger.finish_call(
            call_id=session.call_id,
            outcome=outcome,
            resolution_type=res_type,
            verified_patient_id=session.verified_patient_id,
        )

        mutating_ok = sum(
            1
            for t in turn_results_objs
            for tc in t.tool_calls
            if tc.get("name") in ("book_appointment", "reschedule_appointment", "cancel_appointment")
            and tc.get("status") == "ok"
        )
        false_conf = detect_false_confirmation(transcript, mutating_ok)

        return ScenarioResult(
            id=scenario_id,
            name=name,
            passed=passed and not false_conf,
            reason=reason,
            outcome=outcome,
            resolution_type=res_type,
            turns=len(user_turns),
            latencies_ms=latencies,
            false_confirmation=false_conf,
            hallucination=hallucination,
            cost_usd=round(session.total_cost, 6),
            transcript=transcript,
        )
    finally:
        if prev_fault is None:
            os.environ.pop("FAULT_MODE", None)
        else:
            os.environ["FAULT_MODE"] = prev_fault
        if prev_timeout is None:
            os.environ.pop("TOOL_TIMEOUT_SEC", None)
        else:
            os.environ["TOOL_TIMEOUT_SEC"] = prev_timeout
        get_settings.cache_clear()
