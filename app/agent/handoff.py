"""Human handoff orchestration, timeout polling, and callback fallback (Section 6 F6)."""

import asyncio
import os
import re
import time
from typing import Any

from app.agent.mcp_client import MCPAgentClient
from app.config import get_settings
from app.providers.db import get_session_factory
from app.session import CallSession
from hospital_api import service
from hospital_api.models import Handoff

HANDOFF_ACCEPTED_MESSAGE = (
    "I'm connecting you to our receptionist now. Please hold on for a moment."
)
HANDOFF_TIMEOUT_MESSAGE = (
    "Our staff is busy. I've logged a callback request; someone will call you back shortly."
)

_HUMAN_REQUEST_RE = re.compile(
    r"\b(human|person|representative|receptionist|front\s*desk|operator|staff|real\s*agent|insaan|insan|kisi\s+se\s+baat|baat\s+karni\s+hai|agent\s+se\s+baat)\b",
    re.IGNORECASE,
)

_NAME_RE = re.compile(
    r"(?:my name is|i am|this is|name is|mera naam)\s+([A-Za-z][A-Za-z\s]{1,40}?)(?=\s*(?:,|and\b|age\b|my\b|phone\b|number\b|i\s+am\b|\d|$|\.))",
    re.IGNORECASE,
)
_AGE_RE = re.compile(
    r"(?:age(?:\s+is)?\s*[:=]?\s*(\d{1,3})|\b(?:i\s+am|i'm|im|my\s+age\s+is)\s+(\d{1,3})\b|\b(\d{1,3})\s*(?:years?(?:\s*old)?|yrs?\b|saal\b))",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(r"\b(?:\+?91[\s-]?)?([6-9]\d{9})\b")
_NON_NAME_WORDS = {
    "fine",
    "good",
    "okay",
    "ok",
    "yes",
    "no",
    "haan",
    "nahi",
    "hello",
    "hi",
    "hey",
    "calling",
    "looking",
    "having",
    "facing",
    "sick",
    "here",
    "booking",
    "appointment",
    "thanks",
    "thank",
}


def update_session_from_user_text(
    session: CallSession,
    text: str,
    *,
    last_bot_text: str = "",
) -> None:
    """Capture caller name, age, phone, and health problem from natural speech turns."""
    cleaned = (text or "").strip()
    if not cleaned:
        return

    session.turns_history.append({"role": "user", "text": cleaned})
    if len(session.turns_history) > 12:
        session.turns_history = session.turns_history[-12:]

    name_match = _NAME_RE.search(cleaned)
    if name_match:
        cand = " ".join(name_match.group(1).split())
        first_word = cand.split()[0].lower() if cand else ""
        if cand and first_word not in _NON_NAME_WORDS:
            session.caller_name = cand
    elif (
        not session.caller_name
        and re.search(r"\b(name|naam)\b", last_bot_text or "", re.IGNORECASE)
        and not _AGE_RE.search(cleaned)
    ):
        bare = re.sub(r"[.!?,]+$", "", cleaned).strip()
        words = bare.split()
        if (
            1 <= len(words) <= 4
            and all(re.fullmatch(r"[A-Za-z][A-Za-z'-]*", w) for w in words)
            and words[0].lower() not in _NON_NAME_WORDS
        ):
            session.caller_name = " ".join(words)

    age_match = _AGE_RE.search(cleaned)
    raw_age = (
        (age_match.group(1) or age_match.group(2) or age_match.group(3))
        if age_match
        else None
    )
    if not raw_age and re.fullmatch(r"\d{1,3}\.?", cleaned):
        raw_age = cleaned.rstrip(".")
    if raw_age and raw_age.isdigit():
        val = int(raw_age)
        if 0 < val <= 120:
            session.caller_age = val

    phone_match = _PHONE_RE.search(cleaned.replace("-", "").replace(" ", ""))
    if phone_match and not session.caller_phone:
        session.caller_phone = phone_match.group(1)

    low = cleaned.lower()
    if len(cleaned) >= 8 and low not in {"yes", "yes please", "no", "okay", "ok", "haan", "thank you"}:
        # Keep the problem/reason transcript concise for operator assessment
        prev = session.caller_problem or ""
        if cleaned not in prev:
            combined = f"{prev} | {cleaned}".strip(" |") if prev else cleaned
            session.caller_problem = combined[-500:]


def is_human_handoff_request(text: str) -> bool:
    """Detect explicit caller request to speak to a human receptionist (English/Hindi/Hinglish)."""
    if not text:
        return False
    return bool(_HUMAN_REQUEST_RE.search(text))


def build_handoff_summary(
    session: CallSession,
    reason: str,
    recent_user_text: str = "",
    *,
    patient_name: str = "",
    patient_age: int | None = None,
    problem_description: str = "",
) -> str:
    """Generate a concise structured summary for the operator console (F6)."""
    name = (patient_name or session.verified_patient_name or session.caller_name or "").strip()
    age = patient_age if patient_age is not None else (
        session.verified_patient_age if session.verified_patient_age is not None else session.caller_age
    )
    who = f"{name} (ID {session.verified_patient_id})" if (name and session.verified_patient_id) else (name or "Unverified caller")
    age_txt = f"{age} yrs" if age is not None else "Unknown"
    verified_flag = "Yes" if session.verified_patient_id else "No"
    problem = (problem_description or session.caller_problem or recent_user_text or "n/a").strip()
    last_tool = session.last_tool_name or "none"
    last_code = (session.last_tool_result or {}).get("code", "n/a")
    return (
        f"Caller: {who} | Age: {age_txt} | Verified: {verified_flag} | Reason: {reason}. "
        f"Problem: {problem[:220]}. "
        f"Last tool: {last_tool} ({last_code})."
    )


async def execute_handoff_with_timeout(
    mcp_client: MCPAgentClient,
    session: CallSession,
    summary: str,
    *,
    reason: str = "",
    patient_name: str = "",
    patient_age: int | None = None,
    problem_description: str = "",
    timeout_sec: float | None = None,
    poll_interval: float = 0.2,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Create a handoff via MCP, wait up to HANDOFF_TIMEOUT_SEC for operator accept, else create callback."""
    settings = get_settings()
    wait_sec = (
        timeout_sec
        if timeout_sec is not None
        else float(os.getenv("HANDOFF_TIMEOUT_SEC", settings.handoff_timeout_sec))
    )

    resolved_name = (patient_name or session.verified_patient_name or session.caller_name or "").strip()
    resolved_age = patient_age if patient_age is not None else (
        session.verified_patient_age if session.verified_patient_age is not None else session.caller_age
    )
    resolved_reason = (reason or session.handoff_reason or "Caller transferred to operator").strip()
    resolved_problem = (problem_description or session.caller_problem or summary or "").strip()

    handoff_args: dict[str, Any] = {
        "summary": summary,
        "reason": resolved_reason,
        "patient_name": resolved_name,
        "problem_description": resolved_problem,
    }
    if resolved_age is not None:
        handoff_args["patient_age"] = resolved_age

    h_res = await mcp_client.call_tool("request_human_handoff", handoff_args, session=session)
    if h_res.get("status") != "ok":
        return {
            "accepted": False,
            "handoff_id": None,
            "callback_id": None,
            "message": HANDOFF_TIMEOUT_MESSAGE,
        }

    handoff_id = h_res["data"]["handoff_id"]
    SessionLocal = get_session_factory(database_url or mcp_client._database_url)

    deadline = time.monotonic() + max(0.0, wait_sec)
    while time.monotonic() < deadline:
        with SessionLocal() as db:
            row = db.query(Handoff).filter(Handoff.id == handoff_id).first()
            if row and row.status == "accepted":
                session.outcome = "escalated"
                session.resolution_type = "handoff_accepted"
                return {
                    "accepted": True,
                    "handoff_id": handoff_id,
                    "callback_id": None,
                    "message": HANDOFF_ACCEPTED_MESSAGE,
                }
        await asyncio.sleep(min(poll_interval, max(0.01, deadline - time.monotonic())))

    # Timed out -> mark handoff timeout and log callback request via MCP
    with SessionLocal() as db:
        service.timeout_handoff(db, handoff_id)
        db.commit()

    cb_res = await mcp_client.call_tool("create_callback_request", {"summary": summary}, session=session)
    session.outcome = "escalated"
    session.resolution_type = "handoff_timeout_callback"
    return {
        "accepted": False,
        "handoff_id": handoff_id,
        "callback_id": cb_res.get("data", {}).get("callback_id"),
        "message": HANDOFF_TIMEOUT_MESSAGE,
    }
