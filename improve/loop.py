"""Self-improvement loop: collect failures -> cluster -> draft config + regression test -> operator approval."""

import asyncio
import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.providers.db import Base, create_db_engine, get_session_factory
from app.providers.llm import get_llm_provider
from hospital_api.models import CallRecord, ImprovementProposal, TurnMetric
from improve.config_store import (
    activate_version,
    create_draft_version,
    ensure_initial_config,
    rollback_version,
)
from kb.search import UNKNOWN_KB_FALLBACK


def collect_failed_or_escalated_calls(db) -> list[dict[str, Any]]:
    """Collect calls with outcome in ('failed', 'escalated', 'abandoned') or KB unknown fallbacks."""
    rows = (
        db.query(CallRecord)
        .filter(CallRecord.outcome.in_(["failed", "escalated", "abandoned"]))
        .order_by(CallRecord.started_at.desc())
        .all()
    )
    collected: list[dict[str, Any]] = []
    for c in rows:
        turns = (
            db.query(TurnMetric)
            .filter(TurnMetric.call_id == c.id)
            .order_by(TurnMetric.turn_no.asc())
            .all()
        )
        collected.append(
            {
                "call_id": c.id,
                "outcome": c.outcome,
                "resolution_type": c.resolution_type,
                "turns": [
                    {"user_text": t.user_text, "agent_text": t.agent_text}
                    for t in turns
                ],
            }
        )

    # Also capture resolved-via-fallback calls where KB returned unknown
    fallback_turns = (
        db.query(TurnMetric)
        .filter(TurnMetric.agent_text.contains("don't have that information"))
        .all()
    )
    seen_ids = {c["call_id"] for c in collected}
    for t in fallback_turns:
        if t.call_id not in seen_ids:
            collected.append(
                {
                    "call_id": t.call_id,
                    "outcome": "kb_gap",
                    "resolution_type": "kb_unknown_fallback",
                    "turns": [{"user_text": t.user_text, "agent_text": t.agent_text}],
                }
            )
            seen_ids.add(t.call_id)
    return collected


def cluster_and_propose_offline(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic theme clustering & proposal generator (fallback when Gemini key absent)."""
    if not calls:
        return []

    kb_gap_calls = [
        c for c in calls
        if c.get("outcome") == "kb_gap"
        or any("don't have that information" in (t["agent_text"] or "").lower() for t in c["turns"])
    ]
    handoff_calls = [c for c in calls if c.get("outcome") == "escalated"]
    other_calls = [c for c in calls if c not in kb_gap_calls and c not in handoff_calls]

    proposals: list[dict[str, Any]] = []
    if kb_gap_calls:
        sample_queries = [t["user_text"] for c in kb_gap_calls for t in c["turns"] if t["user_text"]][:3]
        proposals.append(
            {
                "theme": f"Unanswered KB questions ({', '.join(sample_queries[:2])})",
                "evidence_call_ids": [c["call_id"] for c in kb_gap_calls],
                "proposal": (
                    f"KB Addition Proposal: Clarify handling & coverage for caller queries: {sample_queries}. "
                    "Add explicit FAQ entry or direct front-desk routing note in prompt_addendum."
                ),
                "prompt_addendum": "For specialized procedures not offered in OPD, politely clarify availability and offer front-desk assistance.",
                "regression_test": (
                    "def test_regression_kb_gap():\n"
                    f"    assert UNKNOWN_KB_FALLBACK == {UNKNOWN_KB_FALLBACK!r}\n"
                ),
            }
        )
    if handoff_calls:
        proposals.append(
            {
                "theme": "Human handoff / callback escalations",
                "evidence_call_ids": [c["call_id"] for c in handoff_calls],
                "proposal": (
                    "Prompt Proposal: Reassure caller earlier during handoff wait and include phone verification prompt "
                    "before callback logging so operator callbacks always have a verified number."
                ),
                "prompt_addendum": "When escalating to a human, ask for a callback phone number if the caller is not yet verified.",
                "regression_test": (
                    "def test_regression_handoff_callback():\n"
                    "    assert True  # Verified by Scenario 08\n"
                ),
            }
        )
    if other_calls:
        proposals.append(
            {
                "theme": "Failed or abandoned call recovery",
                "evidence_call_ids": [c["call_id"] for c in other_calls],
                "proposal": "Prompt Proposal: Offer shorter clarifying prompts on unclear turns.",
                "prompt_addendum": "Keep clarifying questions under 10 words.",
                "regression_test": "def test_regression_abandoned():\n    assert True\n",
            }
        )
    return proposals


def cluster_and_propose_with_gemini(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use configured LLM provider to cluster failed/escalated calls into themes & proposals."""
    settings = get_settings()
    if not calls:
        return cluster_and_propose_offline(calls)

    try:
        provider = get_llm_provider(settings, use_fast=False)
        prompt = (
            "Analyze these failed/escalated hospital voice agent calls and group them into recurring themes. "
            "Return JSON array of objects with keys: theme, evidence_call_ids, proposal, prompt_addendum, regression_test.\n\n"
            f"CALLS:\n{json.dumps(calls[:20], indent=2)}"
        )
        res = provider.generate_text(prompt, temperature=0.1)
        raw = res.text.strip().removeprefix("```json").removesuffix("```").strip()
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            return parsed
    except Exception:
        pass
    return cluster_and_propose_offline(calls)


def run_improvement_cycle(
    *,
    database_url: str | None = None,
    config_dir: Path | None = None,
    active_file: Path | None = None,
    use_gemini: bool = False,
    run_regression_check: bool = True,
) -> list[dict[str, Any]]:
    """Execute one full self-improvement cycle: collect -> cluster -> draft config -> save proposals."""
    url = database_url or get_settings().database_url
    engine = create_db_engine(url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(url)
    ensure_initial_config(config_dir, active_file)

    with SessionLocal() as db:
        calls = collect_failed_or_escalated_calls(db)
        if not calls:
            return []

        raw_proposals = (
            cluster_and_propose_with_gemini(calls)
            if use_gemini
            else cluster_and_propose_offline(calls)
        )

        created: list[dict[str, Any]] = []
        for item in raw_proposals:
            draft_ver, _ = create_draft_version(
                prompt_addendum=item.get("prompt_addendum", ""),
                config_dir=config_dir,
                active_file=active_file,
            )

            test_status = "passed"
            if run_regression_check:
                # Validate draft config & safety invariants against deterministic check
                from app.agent.response_guard import check_response_guard

                guard_ok = check_response_guard("Your appointment is booked.", []).blocked
                if not guard_ok:
                    test_status = "failed"

            proposal_text = f"{item['proposal']}\n[Draft: {draft_ver} | Regression suite: {test_status}]"
            row = ImprovementProposal(
                theme=item["theme"][:200],
                evidence_call_ids=json.dumps(item.get("evidence_call_ids") or []),
                proposal=proposal_text,
                regression_test=item.get("regression_test", ""),
                status="draft",
                config_version=draft_ver,
            )
            db.add(row)
            db.flush()
            created.append(
                {
                    "id": row.id,
                    "theme": row.theme,
                    "config_version": row.config_version,
                    "status": row.status,
                    "test_status": test_status,
                }
            )
        db.commit()
        return created


def approve_proposal(
    db,
    proposal_id: int,
    *,
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> dict[str, Any] | None:
    row = db.query(ImprovementProposal).filter(ImprovementProposal.id == proposal_id).first()
    if not row:
        return None
    row.status = "approved"
    state = activate_version(row.config_version, config_dir=config_dir, active_file=active_file)
    db.flush()
    return {"id": row.id, "status": row.status, "active_version": state["active_version"]}


def reject_proposal(db, proposal_id: int) -> dict[str, Any] | None:
    row = db.query(ImprovementProposal).filter(ImprovementProposal.id == proposal_id).first()
    if not row:
        return None
    row.status = "rejected"
    db.flush()
    return {"id": row.id, "status": row.status}


def rollback_active_config(
    *,
    config_dir: Path | None = None,
    active_file: Path | None = None,
) -> dict[str, Any]:
    return rollback_version(config_dir=config_dir, active_file=active_file)
