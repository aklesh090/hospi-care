"""FastAPI router exposing deterministic Hospital API endpoints (no LLM inside)."""

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.providers.db import get_session_factory
from hospital_api import service

router = APIRouter(prefix="/api/hospital", tags=["hospital"])


def get_db():
    SessionLocal = get_session_factory()
    with SessionLocal() as session:
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise


class VerifyRequest(BaseModel):
    phone: str
    dob: str | None = None
    name: str | None = None
    age: int | None = None


class RegisterRequest(BaseModel):
    name: str
    phone: str
    dob: str | None = None
    age: int | None = None


class BookRequest(BaseModel):
    verified_patient_id: int | None = None
    doctor_id: int
    slot_start: str


class RescheduleRequest(BaseModel):
    verified_patient_id: int | None = None
    appointment_id: int
    new_slot_start: str


class CancelRequest(BaseModel):
    verified_patient_id: int | None = None
    appointment_id: int


@router.get("/departments")
def api_list_departments(db: Session = Depends(get_db)):
    return service.list_departments(db)


@router.get("/doctors")
def api_find_doctors(
    name: str | None = Query(default=None),
    department: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    return service.find_doctors(db, name=name, department=department)


@router.get("/doctors/{doctor_id}/schedule")
def api_doctor_schedule(doctor_id: int, db: Session = Depends(get_db)):
    return service.get_doctor_schedule(db, doctor_id)


@router.get("/doctors/{doctor_id}/availability")
def api_check_availability(
    doctor_id: int,
    date: str = Query(...),
    preferred_time: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    return service.check_availability(db, doctor_id, date, preferred_time=preferred_time)


@router.post("/patients/verify")
def api_verify_patient(payload: VerifyRequest, db: Session = Depends(get_db)):
    return service.verify_patient(db, payload.phone, payload.dob, name=payload.name, age=payload.age)


@router.post("/patients/register")
def api_register_patient(payload: RegisterRequest, db: Session = Depends(get_db)):
    return service.register_patient(db, payload.name, payload.phone, payload.dob, age=payload.age)


@router.post("/appointments/book")
def api_book_appointment(payload: BookRequest, db: Session = Depends(get_db)):
    return service.book_appointment(
        db, payload.verified_patient_id, payload.doctor_id, payload.slot_start
    )


@router.post("/appointments/reschedule")
def api_reschedule_appointment(payload: RescheduleRequest, db: Session = Depends(get_db)):
    return service.reschedule_appointment(
        db, payload.verified_patient_id, payload.appointment_id, payload.new_slot_start
    )


@router.post("/appointments/cancel")
def api_cancel_appointment(payload: CancelRequest, db: Session = Depends(get_db)):
    return service.cancel_appointment(db, payload.verified_patient_id, payload.appointment_id)


@router.get("/appointments/my")
def api_list_my_appointments(
    verified_patient_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
):
    return service.list_my_appointments(db, verified_patient_id)


@router.get("/appointments")
def api_list_all_appointments(
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    return service.list_all_appointments(db, status=status, search=search)
