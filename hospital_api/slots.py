"""Deterministic slot generation & next-available-slot engine."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.config import get_settings
from hospital_api.models import (
    Appointment,
    Doctor,
    DoctorLeave,
    DoctorSchedule,
    HospitalHoliday,
)


def current_hospital_now(tz_name: str | None = None) -> datetime:
    """Return current naive wall-clock datetime in the configured hospital timezone."""
    tz = ZoneInfo(tz_name or get_settings().timezone)
    return datetime.now(tz).replace(tzinfo=None)


def compute_slots_for_date(
    session: Session,
    doctor_id: int,
    target_date: date,
    *,
    now: datetime | None = None,
) -> dict:
    """Compute available slots for a doctor on a given date.

    Availability = weekly schedule windows - leaves - hospital holidays - booked slots - past times.
    Returns dict with keys: available_slots (list[dict]), reason (str | None), holiday_name, leave_reason.
    """
    ref_now = now or current_hospital_now()

    doctor = session.query(Doctor).filter(Doctor.id == doctor_id, Doctor.active.is_(True)).first()
    if not doctor:
        return {
            "available_slots": [],
            "reason": "doctor_not_found",
            "holiday_name": None,
            "leave_reason": None,
        }

    holiday = session.query(HospitalHoliday).filter(HospitalHoliday.date == target_date).first()
    if holiday:
        return {
            "available_slots": [],
            "reason": "hospital_holiday",
            "holiday_name": holiday.name,
            "leave_reason": None,
        }

    leave = (
        session.query(DoctorLeave)
        .filter(
            DoctorLeave.doctor_id == doctor_id,
            DoctorLeave.start_date <= target_date,
            DoctorLeave.end_date >= target_date,
        )
        .first()
    )
    if leave:
        return {
            "available_slots": [],
            "reason": "doctor_on_leave",
            "holiday_name": None,
            "leave_reason": leave.reason,
        }

    weekday = target_date.weekday()
    windows = (
        session.query(DoctorSchedule)
        .filter(DoctorSchedule.doctor_id == doctor_id, DoctorSchedule.weekday == weekday)
        .order_by(DoctorSchedule.start_time.asc())
        .all()
    )
    if not windows:
        return {
            "available_slots": [],
            "reason": "doctor_not_scheduled",
            "holiday_name": None,
            "leave_reason": None,
        }

    day_start = datetime.combine(target_date, time.min)
    day_end = day_start + timedelta(days=1)
    booked_starts = {
        row[0]
        for row in session.query(Appointment.slot_start)
        .filter(
            Appointment.doctor_id == doctor_id,
            Appointment.status == "booked",
            Appointment.slot_start >= day_start,
            Appointment.slot_start < day_end,
        )
        .all()
    }

    slots: list[dict] = []
    for win in windows:
        cursor = datetime.combine(target_date, win.start_time)
        win_end = datetime.combine(target_date, win.end_time)
        delta = timedelta(minutes=win.slot_minutes)
        while cursor + delta <= win_end:
            if cursor > ref_now and cursor not in booked_starts:
                slots.append(
                    {
                        "doctor_id": doctor.id,
                        "doctor_name": doctor.name,
                        "slot_start": cursor.isoformat(timespec="minutes"),
                        "slot_end": (cursor + delta).isoformat(timespec="minutes"),
                        "slot_minutes": win.slot_minutes,
                        "fee": doctor.fee,
                    }
                )
            cursor += delta

    reason = None if slots else "fully_booked_or_past"
    return {
        "available_slots": slots,
        "reason": reason,
        "holiday_name": None,
        "leave_reason": None,
    }


def is_valid_schedule_slot(
    session: Session,
    doctor_id: int,
    slot_start: datetime,
    *,
    now: datetime | None = None,
) -> tuple[bool, datetime | None, str | None]:
    """Verify that slot_start matches an active schedule window, is not past/holiday/leave.

    Returns (is_valid, slot_end, error_code).
    """
    ref_now = now or current_hospital_now()
    if slot_start <= ref_now:
        return False, None, "PAST_SLOT"

    target_date = slot_start.date()
    holiday = session.query(HospitalHoliday).filter(HospitalHoliday.date == target_date).first()
    if holiday:
        return False, None, "HOSPITAL_HOLIDAY"

    leave = (
        session.query(DoctorLeave)
        .filter(
            DoctorLeave.doctor_id == doctor_id,
            DoctorLeave.start_date <= target_date,
            DoctorLeave.end_date >= target_date,
        )
        .first()
    )
    if leave:
        return False, None, "DOCTOR_ON_LEAVE"

    windows = (
        session.query(DoctorSchedule)
        .filter(
            DoctorSchedule.doctor_id == doctor_id,
            DoctorSchedule.weekday == target_date.weekday(),
        )
        .all()
    )
    for win in windows:
        cursor = datetime.combine(target_date, win.start_time)
        win_end = datetime.combine(target_date, win.end_time)
        delta = timedelta(minutes=win.slot_minutes)
        while cursor + delta <= win_end:
            if cursor == slot_start:
                return True, cursor + delta, None
            cursor += delta

    return False, None, "INVALID_SLOT"


def find_next_available_slots(
    session: Session,
    doctor_id: int,
    start_date: date,
    *,
    limit: int = 3,
    horizon_days: int = 14,
    now: datetime | None = None,
    after_dt: datetime | None = None,
) -> list[dict]:
    """Return up to `limit` next available slots: same doctor first, then same department."""
    ref_now = now or current_hospital_now()
    results: list[dict] = []

    # 1. Same doctor first
    for offset in range(horizon_days):
        d = start_date + timedelta(days=offset)
        day_res = compute_slots_for_date(session, doctor_id, d, now=ref_now)
        for slot in day_res["available_slots"]:
            if after_dt and datetime.fromisoformat(slot["slot_start"]) <= after_dt:
                continue
            results.append(slot)
            if len(results) >= limit:
                return results

    # 2. Same department doctors next
    doctor = session.query(Doctor).filter(Doctor.id == doctor_id).first()
    if not doctor:
        return results

    peers = (
        session.query(Doctor)
        .filter(
            Doctor.department_id == doctor.department_id,
            Doctor.id != doctor_id,
            Doctor.active.is_(True),
        )
        .order_by(Doctor.id.asc())
        .all()
    )
    for offset in range(horizon_days):
        d = start_date + timedelta(days=offset)
        for peer in peers:
            day_res = compute_slots_for_date(session, peer.id, d, now=ref_now)
            for slot in day_res["available_slots"]:
                results.append(slot)
                if len(results) >= limit:
                    return results

    return results
