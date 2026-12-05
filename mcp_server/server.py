"""MCP Server exposing all 13 Hospicare Hospital tools (Section 6 F9).

Business logic is delegated exclusively to hospital_api.service and kb.
Verified patient identity is stored in the per-session CallSession, never accepted
from LLM tool arguments (Section 5 & Safety Rule S2).
"""

from contextlib import contextmanager
import os
from typing import Any, Iterator

from mcp.server.mcpserver import Context, MCPServer
from sqlalchemy.orm import Session

from app.config import get_settings
from app.providers.db import create_db_engine, get_session_factory, init_db
from app.session import CallSession
from hospital_api import service

mcp = MCPServer(
    name="hospicare-hospital",
    instructions="Hospicare Multispeciality Hospital deterministic receptionist tools.",
)

_SESSIONS: dict[str, CallSession] = {}
_ENGINE_INITIALIZED = False


def _ensure_db() -> None:
    global _ENGINE_INITIALIZED
    if not _ENGINE_INITIALIZED:
        engine = create_db_engine()
        init_db(engine)
        _ENGINE_INITIALIZED = True


@contextmanager
def _get_db() -> Iterator[Session]:
    _ensure_db()
    SessionLocal = get_session_factory()
    with SessionLocal() as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


def _extract_meta_field(ctx: Context | None, field: str) -> str | None:
    if ctx is None:
        return None
    try:
        meta = ctx.request_context.meta
        if meta is None:
            return None
        val = meta.get(field) if isinstance(meta, dict) else getattr(meta, field, None)
        if val:
            return str(val)
        if hasattr(meta, "model_extra") and meta.model_extra and field in meta.model_extra:
            extra_val = meta.model_extra[field]
            return str(extra_val) if extra_val else None
    except Exception:
        return None
    return None


def _resolve_session(ctx: Context | None) -> CallSession:
    """Resolve CallSession from MCP meta['call_id'] or 'default' for single-connection stdio."""
    key = _extract_meta_field(ctx, "call_id") or "default"
    if key not in _SESSIONS:
        _SESSIONS[key] = CallSession(call_id=key)
    call_session = _SESSIONS[key]
    meta_phone = _extract_meta_field(ctx, "caller_phone")
    if meta_phone and not call_session.caller_phone:
        call_session.record_caller_info(phone=meta_phone)
    return call_session


def get_call_session(call_id: str) -> CallSession:
    """Access or initialize session state for a call_id (used by tests & pipeline)."""
    if call_id not in _SESSIONS:
        _SESSIONS[call_id] = CallSession(call_id=call_id)
    return _SESSIONS[call_id]


def reset_sessions() -> None:
    _SESSIONS.clear()


@mcp.tool()
def search_kb(query: str) -> dict[str, Any]:
    """Search Hospicare Hospital knowledge base markdown docs and return scored chunks."""
    try:
        from kb.search import search_kb as kb_search_fn

        return kb_search_fn(query)
    except ImportError:
        return service.ok_response(
            "KB_EMPTY",
            {"query": query, "best_score": 0.0, "chunks": [], "grounded": False},
        )


@mcp.tool()
def list_departments() -> dict[str, Any]:
    """List all active departments at Hospicare Multispeciality Hospital."""
    with _get_db() as db:
        return service.list_departments(db)


@mcp.tool()
def find_doctors(name: str | None = None, department: str | None = None) -> dict[str, Any]:
    """Find doctors by fuzzy name, department name, or patient need/symptom keywords."""
    with _get_db() as db:
        return service.find_doctors(db, name=name, department=department)


@mcp.tool()
def get_doctor_schedule(doctor_id: int) -> dict[str, Any]:
    """Get a doctor's weekly OPD timings, slot duration, fee, leaves, and hospital holidays."""
    with _get_db() as db:
        return service.get_doctor_schedule(db, doctor_id)


@mcp.tool()
def check_availability(
    doctor_id: int,
    date: str,
    preferred_time: str | None = None,
) -> dict[str, Any]:
    """Check available appointment slots for a doctor on YYYY-MM-DD, with next 3 alternatives."""
    with _get_db() as db:
        return service.check_availability(db, doctor_id, date, preferred_time=preferred_time)


@mcp.tool()
def verify_patient(
    phone: str | None = None,
    dob: str | None = None,
    name: str | None = None,
    age: int | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Verify caller identity using recorded call phone and age (and name), or optional DOB (YYYY-MM-DD)."""
    call_session = _resolve_session(ctx)
    raw_ph = (phone or "").strip()
    ph_digits = "".join(ch for ch in raw_ph if ch.isdigit())
    session_ph = call_session.verified_phone or call_session.caller_phone or ""
    if ("X" in raw_ph.upper() or len(ph_digits) < 10) and session_ph:
        resolved_phone = session_ph
    else:
        resolved_phone = raw_ph or session_ph
    call_session.record_caller_info(name=name, age=age, phone=resolved_phone or None)
    if call_session.verify_locked:
        return service.err_response(
            "VERIFICATION_LOCKED",
            {"attempts": call_session.failed_verify_attempts},
        )

    if not resolved_phone:
        return service.err_response("PHONE_NOT_RECORDED")

    with _get_db() as db:
        res = service.verify_patient(db, resolved_phone, dob, name=name, age=age)

    if res["status"] == "ok":
        call_session.mark_verified(
            patient_id=res["data"]["patient_id"],
            name=res["data"]["name"],
            phone=resolved_phone,
            age=res["data"].get("age"),
        )
        return res

    if res["code"] in ("PATIENT_NOT_FOUND", "INVALID_AGE", "AGE_REQUIRED"):
        return res

    locked = call_session.record_verify_failure(max_attempts=3)
    if locked:
        call_session.handoff_reason = "Verification locked after 3 failed attempts"
        return service.err_response(
            "VERIFICATION_LOCKED",
            {"attempts": call_session.failed_verify_attempts},
        )
    return service.err_response(
        res["code"],
        {"remaining_attempts": 3 - call_session.failed_verify_attempts},
    )


@mcp.tool()
def register_patient(
    name: str,
    phone: str | None = None,
    age: int | None = None,
    dob: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Register a new patient with full name, age in years (uses recorded caller phone unless overridden) and verify."""
    call_session = _resolve_session(ctx)
    raw_ph = (phone or "").strip()
    ph_digits = "".join(ch for ch in raw_ph if ch.isdigit())
    session_ph = call_session.caller_phone or call_session.verified_phone or ""
    if ("X" in raw_ph.upper() or len(ph_digits) < 10) and session_ph:
        resolved_phone = session_ph
    else:
        resolved_phone = raw_ph or session_ph
    if not resolved_phone:
        return service.err_response("INVALID_PHONE")
    call_session.record_caller_info(name=name, age=age, phone=resolved_phone)
    with _get_db() as db:
        res = service.register_patient(db, name, resolved_phone, dob, age=age)
    if res["status"] == "ok":
        call_session.mark_verified(
            patient_id=res["data"]["patient_id"],
            name=res["data"]["name"],
            phone=resolved_phone,
            age=res["data"].get("age"),
        )
    return res


@mcp.tool()
def book_appointment(doctor_id: int, slot_start: str, ctx: Context | None = None) -> dict[str, Any]:
    """Book an appointment slot (ISO YYYY-MM-DDTHH:MM) for the verified patient in session."""
    call_session = _resolve_session(ctx)
    fault_mode = os.getenv("FAULT_MODE", get_settings().fault_mode).strip().lower()
    with _get_db() as db:
        return service.book_appointment(
            db,
            call_session.verified_patient_id,
            doctor_id,
            slot_start,
            fault_mode=fault_mode,
        )


@mcp.tool()
def reschedule_appointment(
    appointment_id: int,
    new_slot_start: str,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Atomically reschedule a verified patient's booked appointment to a new slot."""
    call_session = _resolve_session(ctx)
    with _get_db() as db:
        return service.reschedule_appointment(
            db,
            call_session.verified_patient_id,
            appointment_id,
            new_slot_start,
        )


@mcp.tool()
def cancel_appointment(appointment_id: int, ctx: Context | None = None) -> dict[str, Any]:
    """Soft-cancel a booked appointment owned by the verified patient in session."""
    call_session = _resolve_session(ctx)
    with _get_db() as db:
        return service.cancel_appointment(
            db,
            call_session.verified_patient_id,
            appointment_id,
        )


@mcp.tool()
def list_my_appointments(ctx: Context | None = None) -> dict[str, Any]:
    """List upcoming booked appointments for the verified patient in session."""
    call_session = _resolve_session(ctx)
    with _get_db() as db:
        return service.list_my_appointments(db, call_session.verified_patient_id)


@mcp.tool()
def request_human_handoff(
    summary: str,
    reason: str = "",
    patient_name: str = "",
    patient_age: int | None = None,
    problem_description: str = "",
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Escalate the call to a human operator with patient name, age, switch reason, and problem assessment notes."""
    call_session = _resolve_session(ctx)
    resolved_name = (patient_name or call_session.verified_patient_name or call_session.caller_name or "").strip() or None
    resolved_age = patient_age if patient_age is not None else (
        call_session.verified_patient_age if call_session.verified_patient_age is not None else call_session.caller_age
    )
    resolved_phone = call_session.verified_phone or call_session.caller_phone or None
    resolved_reason = (reason or call_session.handoff_reason or "").strip() or None
    resolved_problem = (problem_description or call_session.caller_problem or summary or "").strip() or None
    with _get_db() as db:
        return service.create_handoff(
            db,
            call_session.call_id,
            summary,
            patient_name=resolved_name,
            patient_age=resolved_age,
            patient_phone=resolved_phone,
            switch_reason=resolved_reason,
            problem_summary=resolved_problem,
        )


@mcp.tool()
def create_callback_request(summary: str, ctx: Context | None = None) -> dict[str, Any]:
    """Create a callback request when human operators are unavailable or timeout."""
    call_session = _resolve_session(ctx)
    with _get_db() as db:
        return service.create_callback_request(
            db,
            call_session.call_id,
            summary,
            phone=call_session.verified_phone or "",
        )


if __name__ == "__main__":
    mcp.run(transport="stdio")
