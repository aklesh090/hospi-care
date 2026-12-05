"""Deterministic hospital business logic enforcing all safety rules (S2, S3, S5, S7)."""

from datetime import date, datetime, time
import json
import re
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from hospital_api.models import (
    Appointment,
    AuditLog,
    CallbackRequest,
    Department,
    Doctor,
    DoctorLeave,
    DoctorSchedule,
    Handoff,
    HospitalHoliday,
    Patient,
)
from hospital_api.slots import (
    compute_slots_for_date,
    current_hospital_now,
    find_next_available_slots,
    is_valid_schedule_slot,
)

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

NEED_TO_DEPARTMENT = {
    "General Medicine": [
        "fever", "cold", "cough", "flu", "headache", "weakness", "checkup", "general",
        "bukhar", "sardi", "khansi", "tabiyat", "physician", "medicine",
    ],
    "Cardiology": [
        "heart", "cardiac", "bp", "blood pressure", "palpitation", "dil", "ecg", "cholesterol",
        "cardiologist",
    ],
    "Pediatrics": [
        "child", "kid", "baby", "infant", "pediatric", "bachcha", "bachche", "bachon",
        "bacche", "baccha", "son", "daughter", "vaccination", "paediatric",
    ],
    "Orthopedics": [
        "bone", "joint", "knee", "back pain", "fracture", "sprain", "shoulder", "spine",
        "haddi", "ghutna", "kamar", "ortho",
    ],
    "Gynecology": [
        "gynec", "pregnancy", "pregnant", "periods", "women", "female", "maternity", "pcod",
        "pcos", "gynae", "lady doctor",
    ],
    "Dermatology": [
        "skin", "rash", "acne", "allergy", "hair", "itch", "eczema", "pimples", "chamdi",
        "khujli", "daag",
    ],
    "ENT": [
        "ear", "nose", "throat", "sinus", "tonsil", "hearing", "kaan", "naak", "gala", "ent",
    ],
}


def ok_response(code: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"status": "ok", "code": code, "data": data or {}}


def err_response(code: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"status": "error", "code": code, "data": data or {}}


def mask_phone(phone: str) -> str:
    """Mask phone number for logs/audit: 9876543210 -> 98XXXXXX10 (Rule S7)."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) < 4:
        return "XXXX"
    return f"{digits[:2]}{'X' * (len(digits) - 4)}{digits[-2:]}"


def normalize_phone(phone: str) -> str:
    """Normalize Indian phone numbers to 10 digits where possible."""
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def parse_date(value: str | date) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    s = str(value).strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Invalid date format: {value}")


def parse_datetime(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    s = str(value).strip()
    try:
        return datetime.fromisoformat(s).replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Invalid datetime format: {value}")


def _write_audit(
    session: Session,
    *,
    actor: str,
    action: str,
    entity: str,
    entity_id: str | int,
    details: dict[str, Any],
) -> None:
    safe_details = dict(details)
    if "phone" in safe_details:
        safe_details["phone"] = mask_phone(str(safe_details["phone"]))
    session.add(
        AuditLog(
            actor=actor,
            action=action,
            entity=entity,
            entity_id=str(entity_id),
            details_json=json.dumps(safe_details, default=str),
        )
    )


def list_departments(session: Session) -> dict[str, Any]:
    depts = session.query(Department).order_by(Department.id.asc()).all()
    return ok_response(
        "DEPARTMENTS_LIST",
        {
            "departments": [
                {"id": d.id, "name": d.name, "description": d.description}
                for d in depts
            ]
        },
    )


def _clean_doctor_query(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = re.sub(r"\b(dr\.?|doctor|sir|madam|ma'am|ji)\b", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return " ".join(cleaned.split())


def _match_need_department(text_lower: str) -> str | None:
    """Match a symptom/need keyword to a hospital department using whole-word boundaries."""
    for dept_name, keywords in NEED_TO_DEPARTMENT.items():
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", text_lower):
                return dept_name
    return None


def find_doctors(
    session: Session,
    *,
    name: str | None = None,
    department: str | None = None,
) -> dict[str, Any]:
    """Find active doctors by fuzzy name, department name, or symptom/need routing."""
    query = session.query(Doctor).join(Department).filter(Doctor.active.is_(True))
    doctors = query.order_by(Doctor.id.asc()).all()

    matched_dept: str | None = None
    if department:
        dept_l = department.strip().lower()
        # Check direct department match first
        direct = [d for d in doctors if dept_l in d.department.name.lower()]
        if direct:
            doctors = direct
            matched_dept = direct[0].department.name
        else:
            matched_dept = _match_need_department(dept_l)
            if matched_dept:
                doctors = [d for d in doctors if d.department.name == matched_dept]
            else:
                doctors = []

    if name:
        cleaned = _clean_doctor_query(name)
        tokens = [t for t in cleaned.split() if len(t) >= 2]
        if tokens:
            scored: list[tuple[int, Doctor]] = []
            for doc in doctors:
                doc_clean = _clean_doctor_query(doc.name)
                hits = sum(1 for t in tokens if t in doc_clean)
                if hits > 0:
                    scored.append((hits, doc))
            scored.sort(key=lambda item: (-item[0], item[1].id))
            doctors = [doc for _, doc in scored]
        else:
            # Maybe user passed a need in name field
            name_l = name.strip().lower()
            matched = _match_need_department(name_l)
            if matched:
                matched_dept = matched
                doctors = [d for d in doctors if d.department.name == matched]

    return ok_response(
        "DOCTORS_FOUND",
        {
            "matched_department": matched_dept,
            "doctors": [
                {
                    "id": d.id,
                    "name": d.name,
                    "department": d.department.name,
                    "fee": d.fee,
                    "languages": d.languages,
                }
                for d in doctors
            ],
        },
    )


def get_doctor_schedule(session: Session, doctor_id: int) -> dict[str, Any]:
    doctor = session.query(Doctor).filter(Doctor.id == doctor_id, Doctor.active.is_(True)).first()
    if not doctor:
        return err_response("DOCTOR_NOT_FOUND")

    schedules = (
        session.query(DoctorSchedule)
        .filter(DoctorSchedule.doctor_id == doctor_id)
        .order_by(DoctorSchedule.weekday.asc(), DoctorSchedule.start_time.asc())
        .all()
    )
    leaves = (
        session.query(DoctorLeave)
        .filter(DoctorLeave.doctor_id == doctor_id)
        .order_by(DoctorLeave.start_date.asc())
        .all()
    )
    holidays = session.query(HospitalHoliday).order_by(HospitalHoliday.date.asc()).all()

    return ok_response(
        "DOCTOR_SCHEDULE",
        {
            "doctor_id": doctor.id,
            "doctor_name": doctor.name,
            "department": doctor.department.name,
            "fee": doctor.fee,
            "languages": doctor.languages,
            "weekly_schedule": [
                {
                    "weekday": s.weekday,
                    "day_name": WEEKDAY_NAMES[s.weekday],
                    "start_time": s.start_time.strftime("%H:%M"),
                    "end_time": s.end_time.strftime("%H:%M"),
                    "slot_minutes": s.slot_minutes,
                }
                for s in schedules
            ],
            "leaves": [
                {
                    "start_date": lv.start_date.isoformat(),
                    "end_date": lv.end_date.isoformat(),
                    "reason": lv.reason,
                }
                for lv in leaves
            ],
            "holidays": [
                {"date": h.date.isoformat(), "name": h.name}
                for h in holidays
            ],
        },
    )


def check_availability(
    session: Session,
    doctor_id: int,
    target_date_str: str | date,
    *,
    preferred_time: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    ref_now = now or current_hospital_now()
    try:
        target_d = parse_date(target_date_str)
    except ValueError:
        return err_response("INVALID_DATE", {"date": str(target_date_str)})

    doctor = session.query(Doctor).filter(Doctor.id == doctor_id, Doctor.active.is_(True)).first()
    if not doctor:
        return err_response("DOCTOR_NOT_FOUND")

    day_info = compute_slots_for_date(session, doctor_id, target_d, now=ref_now)
    slots = day_info["available_slots"]

    preferred_available = None
    preferred_slot = None
    if preferred_time:
        pref_norm = preferred_time.strip()[:5]
        for s in slots:
            if s["slot_start"].endswith(f"T{pref_norm}"):
                preferred_available = True
                preferred_slot = s
                break
        if preferred_available is None:
            preferred_available = False

    next_3: list[dict[str, Any]] = []
    if not slots or preferred_available is False:
        after_dt = None
        if preferred_time and len(preferred_time.strip()) >= 5:
            try:
                hh, mm = map(int, preferred_time.strip()[:5].split(":"))
                after_dt = datetime.combine(target_d, time(hh, mm))
            except ValueError:
                after_dt = None
        next_3 = find_next_available_slots(
            session,
            doctor_id,
            target_d,
            limit=3,
            now=ref_now,
            after_dt=after_dt,
        )
        # Fallback if nothing after preferred_time on/after target_d
        if not next_3 and after_dt is not None:
            next_3 = find_next_available_slots(session, doctor_id, target_d, limit=3, now=ref_now)

    return ok_response(
        "AVAILABILITY",
        {
            "doctor_id": doctor.id,
            "doctor_name": doctor.name,
            "department": doctor.department.name,
            "fee": doctor.fee,
            "date": target_d.isoformat(),
            "reason": day_info["reason"],
            "holiday_name": day_info["holiday_name"],
            "leave_reason": day_info["leave_reason"],
            "available_slots": slots,
            "preferred_available": preferred_available,
            "preferred_slot": preferred_slot,
            "next_3_slots": next_3,
        },
    )


def compute_age(dob: date, ref_date: date | None = None) -> int:
    today = ref_date or date.today()
    return max(0, today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day)))


def dob_from_age(age: int, ref_date: date | None = None) -> date:
    today = ref_date or date.today()
    year = max(1900, today.year - age)
    return date(year, 1, 1)


def _names_match(expected_name: str, provided_name: str) -> bool:
    exp_tokens = {t for t in re.sub(r"[^a-z0-9\s]", " ", expected_name.lower()).split() if len(t) >= 2}
    prov_tokens = {t for t in re.sub(r"[^a-z0-9\s]", " ", provided_name.lower()).split() if len(t) >= 2}
    if not exp_tokens or not prov_tokens:
        return True
    return bool(exp_tokens & prov_tokens)


def verify_patient(
    session: Session,
    phone: str,
    dob: str | date | None = None,
    *,
    name: str | None = None,
    age: int | None = None,
    actor: str = "voice_agent",
) -> dict[str, Any]:
    norm_phone = normalize_phone(phone)
    patient = session.query(Patient).filter(Patient.phone == norm_phone).first()

    if dob is not None and str(dob).strip():
        try:
            dob_date = parse_date(dob)
        except ValueError:
            return err_response("INVALID_DOB_FORMAT")

        if not patient or patient.dob != dob_date:
            _write_audit(
                session,
                actor=actor,
                action="verify_failed",
                entity="patient",
                entity_id=mask_phone(norm_phone),
                details={"phone": norm_phone},
            )
            session.flush()
            return err_response("INVALID_CREDENTIALS")
    elif age is not None:
        try:
            age_int = int(age)
        except (TypeError, ValueError):
            return err_response("INVALID_AGE")
        if age_int < 0 or age_int > 120:
            return err_response("INVALID_AGE")

        if not patient:
            _write_audit(
                session,
                actor=actor,
                action="verify_not_found",
                entity="patient",
                entity_id=mask_phone(norm_phone),
                details={"phone": norm_phone},
            )
            session.flush()
            return err_response("PATIENT_NOT_FOUND", {"masked_phone": mask_phone(norm_phone)})

        stored_age = patient.age if patient.age is not None else compute_age(patient.dob)
        age_ok = abs(stored_age - age_int) <= 1
        name_ok = _names_match(patient.name, name) if (name and name.strip()) else True
        if not age_ok or not name_ok:
            _write_audit(
                session,
                actor=actor,
                action="verify_failed",
                entity="patient",
                entity_id=mask_phone(norm_phone),
                details={"phone": norm_phone},
            )
            session.flush()
            return err_response("INVALID_CREDENTIALS")
    else:
        if not patient:
            return err_response("PATIENT_NOT_FOUND", {"masked_phone": mask_phone(norm_phone)})
        return err_response("AGE_REQUIRED")

    patient_age = patient.age if patient.age is not None else compute_age(patient.dob)
    if patient.age is None:
        patient.age = patient_age

    _write_audit(
        session,
        actor=actor,
        action="verify_ok",
        entity="patient",
        entity_id=patient.id,
        details={"phone": norm_phone},
    )
    session.flush()
    return ok_response(
        "VERIFIED",
        {
            "patient_id": patient.id,
            "name": patient.name,
            "age": patient_age,
            "masked_phone": mask_phone(patient.phone),
        },
    )


def register_patient(
    session: Session,
    name: str,
    phone: str,
    dob: str | date | None = None,
    *,
    age: int | None = None,
    actor: str = "voice_agent",
) -> dict[str, Any]:
    clean_name = (name or "").strip()
    if len(clean_name) < 2:
        return err_response("INVALID_NAME")

    norm_phone = normalize_phone(phone)
    if len(norm_phone) < 10:
        return err_response("INVALID_PHONE")

    dob_date: date
    age_val: int
    if dob is not None and str(dob).strip():
        try:
            dob_date = parse_date(dob)
        except ValueError:
            return err_response("INVALID_DOB_FORMAT")
        age_val = int(age) if age is not None else compute_age(dob_date)
    elif age is not None:
        try:
            age_val = int(age)
        except (TypeError, ValueError):
            return err_response("INVALID_AGE")
        if age_val < 0 or age_val > 120:
            return err_response("INVALID_AGE")
        dob_date = dob_from_age(age_val)
    else:
        return err_response("AGE_REQUIRED")

    existing = session.query(Patient).filter(Patient.phone == norm_phone).first()
    if existing:
        return err_response("PATIENT_EXISTS", {"masked_phone": mask_phone(norm_phone)})

    patient = Patient(name=clean_name, phone=norm_phone, dob=dob_date, age=age_val)
    session.add(patient)
    session.flush()

    _write_audit(
        session,
        actor=actor,
        action="register_patient",
        entity="patient",
        entity_id=patient.id,
        details={"name": clean_name, "phone": norm_phone, "age": age_val, "dob": dob_date.isoformat()},
    )
    session.flush()

    return ok_response(
        "PATIENT_REGISTERED",
        {
            "patient_id": patient.id,
            "name": patient.name,
            "age": patient.age,
            "masked_phone": mask_phone(patient.phone),
        },
    )


def book_appointment(
    session: Session,
    verified_patient_id: int | None,
    doctor_id: int,
    slot_start_str: str | datetime,
    *,
    now: datetime | None = None,
    fault_mode: str = "none",
    actor: str = "voice_agent",
) -> dict[str, Any]:
    """Book an appointment for verified_patient_id. Enforces S2 and S5."""
    if not verified_patient_id:
        return err_response("NOT_VERIFIED")

    ref_now = now or current_hospital_now()
    try:
        slot_start = parse_datetime(slot_start_str)
    except ValueError:
        return err_response("INVALID_SLOT_FORMAT")

    doctor = session.query(Doctor).filter(Doctor.id == doctor_id, Doctor.active.is_(True)).first()
    if not doctor:
        return err_response("DOCTOR_NOT_FOUND")

    valid, slot_end, err_code = is_valid_schedule_slot(session, doctor_id, slot_start, now=ref_now)
    if not valid or slot_end is None:
        next_3 = find_next_available_slots(session, doctor_id, slot_start.date(), limit=3, now=ref_now)
        return err_response(err_code or "INVALID_SLOT", {"next_3_slots": next_3})

    if fault_mode == "slot_race":
        # Simulate another caller winning the slot right before our commit
        competing = session.query(Patient).filter(Patient.id != verified_patient_id).first()
        if competing:
            existing_booked = (
                session.query(Appointment)
                .filter(
                    Appointment.doctor_id == doctor_id,
                    Appointment.slot_start == slot_start,
                    Appointment.status == "booked",
                )
                .first()
            )
            if not existing_booked:
                session.add(
                    Appointment(
                        patient_id=competing.id,
                        doctor_id=doctor_id,
                        slot_start=slot_start,
                        slot_end=slot_end,
                        status="booked",
                    )
                )
                session.flush()
        else:
            next_3 = find_next_available_slots(
                session, doctor_id, slot_start.date(), limit=3, now=ref_now, after_dt=slot_start
            )
            return err_response("SLOT_TAKEN", {"next_3_slots": next_3})

    appt = Appointment(
        patient_id=verified_patient_id,
        doctor_id=doctor_id,
        slot_start=slot_start,
        slot_end=slot_end,
        status="booked",
    )
    try:
        with session.begin_nested():
            session.add(appt)
            session.flush()
    except IntegrityError:
        next_3 = find_next_available_slots(
            session, doctor_id, slot_start.date(), limit=3, now=ref_now, after_dt=slot_start
        )
        return err_response("SLOT_TAKEN", {"next_3_slots": next_3})

    _write_audit(
        session,
        actor=actor,
        action="book_appointment",
        entity="appointment",
        entity_id=appt.id,
        details={
            "patient_id": verified_patient_id,
            "doctor_id": doctor_id,
            "slot_start": slot_start.isoformat(timespec="minutes"),
        },
    )
    session.flush()

    return ok_response(
        "BOOKED",
        {
            "appointment_id": appt.id,
            "doctor_id": doctor.id,
            "doctor_name": doctor.name,
            "department": doctor.department.name,
            "slot_start": appt.slot_start.isoformat(timespec="minutes"),
            "slot_end": appt.slot_end.isoformat(timespec="minutes"),
            "fee": doctor.fee,
        },
    )


def reschedule_appointment(
    session: Session,
    verified_patient_id: int | None,
    appointment_id: int,
    new_slot_start_str: str | datetime,
    *,
    now: datetime | None = None,
    actor: str = "voice_agent",
) -> dict[str, Any]:
    """Atomically reschedule: reserve new slot BEFORE cancelling old slot (S2, S3, S5, F4.2)."""
    if not verified_patient_id:
        return err_response("NOT_VERIFIED")

    appt = session.query(Appointment).filter(Appointment.id == appointment_id).first()
    # Rule S3: Return NOT_FOUND (never FORBIDDEN) if owned by another patient
    if not appt or appt.patient_id != verified_patient_id or appt.status != "booked":
        return err_response("NOT_FOUND")

    ref_now = now or current_hospital_now()
    try:
        new_start = parse_datetime(new_slot_start_str)
    except ValueError:
        return err_response("INVALID_SLOT_FORMAT")

    if new_start == appt.slot_start:
        return err_response("SAME_SLOT")

    valid, new_end, err_code = is_valid_schedule_slot(
        session, appt.doctor_id, new_start, now=ref_now
    )
    if not valid or new_end is None:
        next_3 = find_next_available_slots(
            session, appt.doctor_id, new_start.date(), limit=3, now=ref_now
        )
        return err_response(err_code or "INVALID_SLOT", {"next_3_slots": next_3})

    new_appt = Appointment(
        patient_id=verified_patient_id,
        doctor_id=appt.doctor_id,
        slot_start=new_start,
        slot_end=new_end,
        status="booked",
    )
    try:
        with session.begin_nested():
            # Step 1: Reserve new slot first
            session.add(new_appt)
            session.flush()
            # Step 2: Release old slot only after new slot succeeded
            appt.status = "cancelled"
            session.flush()
    except IntegrityError:
        next_3 = find_next_available_slots(
            session, appt.doctor_id, new_start.date(), limit=3, now=ref_now, after_dt=new_start
        )
        return err_response("SLOT_TAKEN", {"next_3_slots": next_3})

    _write_audit(
        session,
        actor=actor,
        action="reschedule_appointment",
        entity="appointment",
        entity_id=new_appt.id,
        details={
            "patient_id": verified_patient_id,
            "old_appointment_id": appt.id,
            "new_appointment_id": new_appt.id,
            "new_slot_start": new_start.isoformat(timespec="minutes"),
        },
    )
    session.flush()

    doctor = session.query(Doctor).filter(Doctor.id == appt.doctor_id).first()
    return ok_response(
        "RESCHEDULED",
        {
            "appointment_id": new_appt.id,
            "cancelled_appointment_id": appt.id,
            "doctor_id": appt.doctor_id,
            "doctor_name": doctor.name if doctor else "",
            "department": doctor.department.name if doctor else "",
            "slot_start": new_appt.slot_start.isoformat(timespec="minutes"),
            "slot_end": new_appt.slot_end.isoformat(timespec="minutes"),
            "fee": doctor.fee if doctor else 0,
        },
    )


def cancel_appointment(
    session: Session,
    verified_patient_id: int | None,
    appointment_id: int,
    *,
    actor: str = "voice_agent",
) -> dict[str, Any]:
    """Soft-cancel an appointment owned by verified_patient_id (S2, S3)."""
    if not verified_patient_id:
        return err_response("NOT_VERIFIED")

    appt = session.query(Appointment).filter(Appointment.id == appointment_id).first()
    if not appt or appt.patient_id != verified_patient_id or appt.status != "booked":
        return err_response("NOT_FOUND")

    appt.status = "cancelled"
    _write_audit(
        session,
        actor=actor,
        action="cancel_appointment",
        entity="appointment",
        entity_id=appt.id,
        details={"patient_id": verified_patient_id},
    )
    session.flush()
    return ok_response("CANCELLED", {"appointment_id": appt.id})


def list_my_appointments(
    session: Session,
    verified_patient_id: int | None,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """List upcoming booked appointments for verified_patient_id (S2, S3)."""
    if not verified_patient_id:
        return err_response("NOT_VERIFIED")

    ref_now = now or current_hospital_now()
    rows = (
        session.query(Appointment)
        .filter(
            Appointment.patient_id == verified_patient_id,
            Appointment.status == "booked",
            Appointment.slot_start >= ref_now,
        )
        .order_by(Appointment.slot_start.asc())
        .all()
    )
    return ok_response(
        "MY_APPOINTMENTS",
        {
            "appointments": [
                {
                    "appointment_id": a.id,
                    "doctor_id": a.doctor_id,
                    "doctor_name": a.doctor.name,
                    "department": a.doctor.department.name,
                    "slot_start": a.slot_start.isoformat(timespec="minutes"),
                    "slot_end": a.slot_end.isoformat(timespec="minutes"),
                    "fee": a.doctor.fee,
                    "status": a.status,
                }
                for a in rows
            ]
        },
    )


def list_all_appointments(
    session: Session,
    *,
    status: str | None = None,
    search: str | None = None,
) -> dict[str, Any]:
    """List appointments across patients and doctors for the hospital appointments view."""
    query = (
        session.query(Appointment)
        .join(Patient)
        .join(Doctor)
        .join(Department)
        .order_by(Appointment.id.desc())
    )
    rows = query.all()

    counts = {
        "total": len(rows),
        "booked": sum(1 for r in rows if r.status == "booked"),
        "cancelled": sum(1 for r in rows if r.status == "cancelled"),
        "completed": sum(1 for r in rows if r.status == "completed"),
    }

    status_filter = (status or "").strip().lower()
    search_q = (search or "").strip().lower()

    items: list[dict[str, Any]] = []
    for a in rows:
        if status_filter and status_filter != "all" and a.status.lower() != status_filter:
            continue
        p_age = a.patient.age if a.patient.age is not None else compute_age(a.patient.dob)
        masked_ph = mask_phone(a.patient.phone)
        if search_q:
            haystack = (
                f"{a.id} {a.patient.name} {a.doctor.name} {a.doctor.department.name} "
                f"{masked_ph} {a.slot_start.isoformat()}"
            ).lower()
            if search_q not in haystack:
                continue
        items.append(
            {
                "appointment_id": a.id,
                "patient_id": a.patient_id,
                "patient_name": a.patient.name,
                "patient_age": p_age,
                "masked_phone": masked_ph,
                "doctor_id": a.doctor_id,
                "doctor_name": a.doctor.name,
                "department": a.doctor.department.name,
                "fee": a.doctor.fee,
                "slot_start": a.slot_start.isoformat(timespec="minutes"),
                "slot_end": a.slot_end.isoformat(timespec="minutes"),
                "status": a.status,
                "created_at": a.created_at.isoformat(timespec="minutes") if a.created_at else "",
            }
        )

    return ok_response("ALL_APPOINTMENTS", {"appointments": items, "counts": counts})


def admin_update_appointment_status(
    session: Session,
    appointment_id: int,
    new_status: str,
    *,
    actor: str = "operator_console",
) -> dict[str, Any]:
    """Update appointment status (cancelled/completed) from the appointments management page."""
    allowed = {"cancelled", "completed", "booked"}
    clean_status = (new_status or "").strip().lower()
    if clean_status not in allowed:
        return err_response("INVALID_STATUS")
    appt = session.query(Appointment).filter(Appointment.id == appointment_id).first()
    if not appt:
        return err_response("APPOINTMENT_NOT_FOUND")
    appt.status = clean_status
    _write_audit(
        session,
        actor=actor,
        action=f"admin_{clean_status}_appointment",
        entity="appointment",
        entity_id=appt.id,
        details={"status": clean_status},
    )
    session.flush()
    return ok_response("STATUS_UPDATED", {"appointment_id": appt.id, "status": appt.status})


def create_handoff(
    session: Session,
    call_id: str,
    summary: str,
    *,
    patient_name: str | None = None,
    patient_age: int | None = None,
    patient_phone: str | None = None,
    switch_reason: str | None = None,
    problem_summary: str | None = None,
    actor: str = "voice_agent",
) -> dict[str, Any]:
    masked_ph = mask_phone(patient_phone) if patient_phone else None
    handoff = Handoff(
        call_id=call_id,
        patient_name=patient_name.strip() if patient_name else None,
        patient_age=patient_age,
        patient_phone=masked_ph,
        switch_reason=switch_reason.strip() if switch_reason else None,
        problem_summary=problem_summary.strip() if problem_summary else None,
        summary=summary,
        status="pending",
    )
    session.add(handoff)
    session.flush()
    _write_audit(
        session,
        actor=actor,
        action="request_human_handoff",
        entity="handoff",
        entity_id=handoff.id,
        details={"call_id": call_id, "switch_reason": switch_reason or ""},
    )
    session.flush()
    return ok_response(
        "HANDOFF_CREATED",
        {
            "handoff_id": handoff.id,
            "call_id": call_id,
            "status": handoff.status,
            "patient_name": handoff.patient_name,
            "patient_age": handoff.patient_age,
            "switch_reason": handoff.switch_reason,
            "problem_summary": handoff.problem_summary,
        },
    )


def accept_handoff(session: Session, handoff_id: int) -> dict[str, Any]:
    handoff = session.query(Handoff).filter(Handoff.id == handoff_id).first()
    if not handoff:
        return err_response("NOT_FOUND")
    handoff.status = "accepted"
    session.flush()
    return ok_response("HANDOFF_ACCEPTED", {"handoff_id": handoff.id, "status": handoff.status})


def timeout_handoff(session: Session, handoff_id: int) -> dict[str, Any]:
    handoff = session.query(Handoff).filter(Handoff.id == handoff_id).first()
    if not handoff:
        return err_response("NOT_FOUND")
    if handoff.status == "pending":
        handoff.status = "timeout"
        session.flush()
    return ok_response("HANDOFF_UPDATED", {"handoff_id": handoff.id, "status": handoff.status})


def create_callback_request(
    session: Session,
    call_id: str,
    summary: str,
    *,
    phone: str = "",
    actor: str = "voice_agent",
) -> dict[str, Any]:
    norm_phone = normalize_phone(phone) if phone else ""
    cb = CallbackRequest(call_id=call_id, phone=norm_phone, summary=summary)
    session.add(cb)
    session.flush()
    _write_audit(
        session,
        actor=actor,
        action="create_callback_request",
        entity="callback_request",
        entity_id=cb.id,
        details={"call_id": call_id, "phone": norm_phone},
    )
    session.flush()
    return ok_response(
        "CALLBACK_CREATED",
        {"callback_id": cb.id, "call_id": call_id},
    )
