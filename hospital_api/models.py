"""SQLAlchemy ORM models for Hospicare Multispeciality Hospital (Section 8)."""

from datetime import date, datetime, time, timezone
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Time,
    text,
)
from sqlalchemy.orm import relationship

from app.providers.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Department(Base):
    __tablename__ = "departments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), unique=True, nullable=False)
    description = Column(Text, nullable=False, default="")

    doctors = relationship("Doctor", back_populates="department")


class Doctor(Base):
    __tablename__ = "doctors"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), unique=True, nullable=False)
    department_id = Column(Integer, ForeignKey("departments.id"), nullable=False)
    fee = Column(Integer, nullable=False)
    languages = Column(String(120), nullable=False, default="English, Hindi")
    active = Column(Boolean, nullable=False, default=True)

    department = relationship("Department", back_populates="doctors")
    schedules = relationship("DoctorSchedule", back_populates="doctor", cascade="all, delete-orphan")
    leaves = relationship("DoctorLeave", back_populates="doctor", cascade="all, delete-orphan")
    appointments = relationship("Appointment", back_populates="doctor")


class DoctorSchedule(Base):
    __tablename__ = "doctor_schedules"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doctor_id = Column(Integer, ForeignKey("doctors.id"), nullable=False, index=True)
    weekday = Column(Integer, nullable=False)  # 0=Monday .. 6=Sunday
    start_time = Column(Time, nullable=False)
    end_time = Column(Time, nullable=False)
    slot_minutes = Column(Integer, nullable=False, default=15)

    doctor = relationship("Doctor", back_populates="schedules")


class DoctorLeave(Base):
    __tablename__ = "doctor_leaves"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doctor_id = Column(Integer, ForeignKey("doctors.id"), nullable=False, index=True)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=False)
    reason = Column(String(255), nullable=False, default="Leave")

    doctor = relationship("Doctor", back_populates="leaves")


class HospitalHoliday(Base):
    __tablename__ = "hospital_holidays"

    date = Column(Date, primary_key=True)
    name = Column(String(160), nullable=False)


class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(120), nullable=False)
    phone = Column(String(20), unique=True, nullable=False, index=True)
    dob = Column(Date, nullable=False)
    age = Column(Integer, nullable=True)
    created_at = Column(DateTime, nullable=False, default=utcnow)

    appointments = relationship("Appointment", back_populates="patient")


class Appointment(Base):
    __tablename__ = "appointments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)
    doctor_id = Column(Integer, ForeignKey("doctors.id"), nullable=False, index=True)
    slot_start = Column(DateTime, nullable=False)
    slot_end = Column(DateTime, nullable=False)
    status = Column(String(20), nullable=False, default="booked")  # booked|cancelled|completed
    created_at = Column(DateTime, nullable=False, default=utcnow)
    updated_at = Column(DateTime, nullable=False, default=utcnow, onupdate=utcnow)

    patient = relationship("Patient", back_populates="appointments")
    doctor = relationship("Doctor", back_populates="appointments")

    __table_args__ = (
        Index(
            "uq_active_doctor_slot",
            "doctor_id",
            "slot_start",
            unique=True,
            sqlite_where=text("status = 'booked'"),
            postgresql_where=text("status = 'booked'"),
        ),
    )


class AuditLog(Base):
    __tablename__ = "audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ts = Column(DateTime, nullable=False, default=utcnow)
    actor = Column(String(80), nullable=False)
    action = Column(String(80), nullable=False)
    entity = Column(String(80), nullable=False)
    entity_id = Column(String(80), nullable=False)
    details_json = Column(Text, nullable=False, default="{}")


class CallRecord(Base):
    __tablename__ = "calls"

    id = Column(String(64), primary_key=True)
    started_at = Column(DateTime, nullable=False, default=utcnow)
    ended_at = Column(DateTime, nullable=True)
    outcome = Column(String(32), nullable=True)  # resolved|escalated|abandoned|failed
    resolution_type = Column(String(64), nullable=True)
    total_cost = Column(Float, nullable=False, default=0.0)
    verified_patient_id = Column(Integer, nullable=True)


class TurnMetric(Base):
    __tablename__ = "turns"

    id = Column(Integer, primary_key=True, autoincrement=True)
    call_id = Column(String(64), ForeignKey("calls.id"), nullable=False, index=True)
    turn_no = Column(Integer, nullable=False)
    user_text = Column(Text, nullable=False, default="")
    agent_text = Column(Text, nullable=False, default="")
    model = Column(String(80), nullable=False, default="")
    stt_ms = Column(Float, nullable=False, default=0.0)
    llm_first_token_ms = Column(Float, nullable=False, default=0.0)
    tts_first_byte_ms = Column(Float, nullable=False, default=0.0)
    eou_to_first_audio_ms = Column(Float, nullable=False, default=0.0)
    input_tokens = Column(Integer, nullable=False, default=0)
    output_tokens = Column(Integer, nullable=False, default=0)
    tts_chars = Column(Integer, nullable=False, default=0)
    stt_sec = Column(Float, nullable=False, default=0.0)
    tool_calls_json = Column(Text, nullable=False, default="[]")
    cost = Column(Float, nullable=False, default=0.0)


class Handoff(Base):
    __tablename__ = "handoffs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    call_id = Column(String(64), nullable=False, index=True)
    patient_name = Column(String(120), nullable=True)
    patient_age = Column(Integer, nullable=True)
    patient_phone = Column(String(20), nullable=True)
    switch_reason = Column(String(255), nullable=True)
    problem_summary = Column(Text, nullable=True)
    summary = Column(Text, nullable=False)
    status = Column(String(20), nullable=False, default="pending")  # pending|accepted|timeout
    created_at = Column(DateTime, nullable=False, default=utcnow)


class CallbackRequest(Base):
    __tablename__ = "callback_requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    call_id = Column(String(64), nullable=False, index=True)
    phone = Column(String(20), nullable=False, default="")
    summary = Column(Text, nullable=False)
    created_at = Column(DateTime, nullable=False, default=utcnow)


class ImprovementProposal(Base):
    __tablename__ = "improvement_proposals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    theme = Column(String(200), nullable=False)
    evidence_call_ids = Column(Text, nullable=False, default="[]")
    proposal = Column(Text, nullable=False)
    regression_test = Column(Text, nullable=False, default="")
    status = Column(String(20), nullable=False, default="draft")  # draft|approved|rejected
    config_version = Column(String(40), nullable=False, default="")
