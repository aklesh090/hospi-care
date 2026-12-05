"""Per-call session state holding verified identity and turn context (Section 5 & F5)."""

from dataclasses import dataclass, field
import time
from typing import Any
import uuid


@dataclass
class CallSession:
    """Authoritative per-call state. Patient identity lives here, never in LLM arguments."""

    call_id: str = field(default_factory=lambda: f"call-{uuid.uuid4().hex[:12]}")
    verified_patient_id: int | None = None
    verified_patient_name: str | None = None
    verified_patient_age: int | None = None
    verified_phone: str | None = None
    caller_name: str | None = None
    caller_age: int | None = None
    caller_phone: str | None = None
    caller_problem: str | None = None
    handoff_reason: str | None = None
    failed_verify_attempts: int = 0
    verify_locked: bool = False
    consecutive_misunderstandings: int = 0
    last_tool_name: str | None = None
    last_tool_result: dict[str, Any] | None = None
    last_tool_ok_appointment_id: int | None = None
    started_at_ts: float = field(default_factory=time.time)
    turn_no: int = 0
    total_cost: float = 0.0
    outcome: str | None = None
    resolution_type: str | None = None
    history_summary: str = ""
    turns_history: list[dict[str, Any]] = field(default_factory=list)

    def record_verify_failure(self, max_attempts: int = 3) -> bool:
        """Increment failed attempts; return True if now locked."""
        self.failed_verify_attempts += 1
        if self.failed_verify_attempts >= max_attempts:
            self.verify_locked = True
            self.verified_patient_id = None
        return self.verify_locked

    def record_caller_info(
        self,
        *,
        name: str | None = None,
        age: int | None = None,
        phone: str | None = None,
        problem: str | None = None,
        handoff_reason: str | None = None,
    ) -> None:
        if name and name.strip():
            self.caller_name = name.strip()
        if age is not None:
            self.caller_age = age
        if phone and phone.strip():
            self.caller_phone = phone.strip()
        if problem and problem.strip():
            self.caller_problem = problem.strip()
        if handoff_reason and handoff_reason.strip():
            self.handoff_reason = handoff_reason.strip()

    def mark_verified(
        self,
        patient_id: int,
        name: str | None = None,
        phone: str | None = None,
        age: int | None = None,
    ) -> None:
        self.verified_patient_id = patient_id
        self.verified_patient_name = name
        self.verified_patient_age = age
        self.verified_phone = phone
        if name:
            self.caller_name = name
        if age is not None:
            self.caller_age = age
        if phone:
            self.caller_phone = phone
        self.failed_verify_attempts = 0
        self.verify_locked = False
