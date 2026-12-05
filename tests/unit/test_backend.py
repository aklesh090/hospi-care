"""P2 unit tests: DB models, seeding, slot engine, safety rules S2/S3/S5/S7, and Hospital API."""

from datetime import date, datetime
import pytest
from sqlalchemy.orm import sessionmaker

from app.providers.db import Base, create_db_engine
from hospital_api import service
from hospital_api.models import Appointment, AuditLog, Doctor, Patient
from hospital_api.slots import compute_slots_for_date
from scripts.seed import seed_database


@pytest.fixture()
def db_session():
    engine = create_db_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    with SessionLocal() as session:
        seed_database(session, reference_date=date(2026, 12, 3))
        yield session


NOW = datetime(2026, 12, 3, 10, 0)


def test_seed_populates_expected_counts(db_session):
    assert db_session.query(Doctor).count() == 8
    assert db_session.query(Patient).count() == 10
    assert db_session.query(Appointment).count() == 15


def test_multi_window_leave_holiday_and_past_slot_filtering(db_session):
    iyer = db_session.query(Doctor).filter(Doctor.name == "Dr. Sneha Iyer").one()
    # Friday 2026-12-04: Dr. Iyer works 10:00-13:00 (12 slots) and 16:00-18:00 (8 slots); 2 seeded booked
    res = compute_slots_for_date(db_session, iyer.id, date(2026, 12, 4), now=NOW)
    starts = [s["slot_start"] for s in res["available_slots"]]
    assert "2026-12-04T10:00" in starts
    assert "2026-12-04T12:45" in starts
    assert "2026-12-04T16:00" in starts
    assert "2026-12-04T17:45" in starts
    assert "2026-12-04T10:30" not in starts  # seeded booked
    assert "2026-12-04T16:15" not in starts  # seeded booked
    assert len(starts) == 18

    # Leave: Dr. Rohan Kulkarni is on leave 2026-12-10..2026-12-12
    kulkarni = db_session.query(Doctor).filter(Doctor.name == "Dr. Rohan Kulkarni").one()
    leave_avail = service.check_availability(db_session, kulkarni.id, "2026-12-10", now=NOW)
    assert leave_avail["data"]["reason"] == "doctor_on_leave"
    assert leave_avail["data"]["available_slots"] == []
    assert len(leave_avail["data"]["next_3_slots"]) == 3
    assert all(s["slot_start"] >= "2026-12-15" for s in leave_avail["data"]["next_3_slots"])

    # Holiday: 2026-12-25 Christmas Day
    mehta = db_session.query(Doctor).filter(Doctor.name == "Dr. Anil Mehta").one()
    hol_avail = service.check_availability(db_session, mehta.id, "2026-12-25", now=NOW)
    assert hol_avail["data"]["reason"] == "hospital_holiday"
    assert hol_avail["data"]["available_slots"] == []

    # Past times: at 2026-12-04 10:30, 09:00..10:30 are filtered out; 10:45+ remain
    midday_now = datetime(2026, 12, 4, 10, 30)
    past_check = compute_slots_for_date(db_session, mehta.id, date(2026, 12, 4), now=midday_now)
    past_starts = [s["slot_start"] for s in past_check["available_slots"]]
    assert "2026-12-04T10:15" not in past_starts
    assert "2026-12-04T10:30" not in past_starts
    assert "2026-12-04T10:45" in past_starts


def test_fuzzy_doctor_and_hinglish_need_routing(db_session):
    res1 = service.find_doctors(db_session, name="Mehta sir")
    assert res1["data"]["doctors"][0]["name"] == "Dr. Anil Mehta"

    res2 = service.find_doctors(db_session, department="bachche ke liye doctor")
    assert res2["data"]["matched_department"] == "Pediatrics"
    assert res2["data"]["doctors"][0]["name"] == "Dr. Sneha Iyer"


def test_verify_register_and_phone_masking_in_audit(db_session):
    bad = service.verify_patient(db_session, "9876543210", "1999-01-01")
    assert bad["status"] == "error"
    assert bad["code"] == "INVALID_CREDENTIALS"

    good = service.verify_patient(db_session, "+91 98765-43210", "1992-05-14")
    assert good["status"] == "ok"
    assert good["data"]["name"] == "Aarav Sharma"

    reg = service.register_patient(db_session, "Riya Kulkarni", "9812345678", "1996-02-14")
    assert reg["status"] == "ok"
    assert reg["data"]["masked_phone"] == "98XXXXXX78"

    # Rule S7: audit log never stores unmasked phone
    logs = db_session.query(AuditLog).all()
    joined = "\n".join(l.details_json for l in logs)
    assert "9876543210" not in joined
    assert "9812345678" not in joined
    assert "98XXXXXX10" in joined
    assert "98XXXXXX78" in joined


def test_booking_double_book_race_and_s2_verification(db_session):
    mehta = db_session.query(Doctor).filter(Doctor.name == "Dr. Anil Mehta").one()

    # S2: Unverified booking rejected
    unver = service.book_appointment(db_session, None, mehta.id, "2026-12-04T10:15", now=NOW)
    assert unver["status"] == "error"
    assert unver["code"] == "NOT_VERIFIED"

    p1 = db_session.query(Patient).filter(Patient.phone == "9876543210").one()
    p2 = db_session.query(Patient).filter(Patient.phone == "9820112233").one()

    # Valid booking succeeds
    b1 = service.book_appointment(db_session, p1.id, mehta.id, "2026-12-04T10:15", now=NOW)
    assert b1["status"] == "ok"
    assert b1["data"]["appointment_id"] > 0

    # S5: Double booking same slot returns SLOT_TAKEN + alternatives
    b2 = service.book_appointment(db_session, p2.id, mehta.id, "2026-12-04T10:15", now=NOW)
    assert b2["status"] == "error"
    assert b2["code"] == "SLOT_TAKEN"
    assert len(b2["data"]["next_3_slots"]) == 3

    # Slot race fault mode simulates concurrent booking winning before commit
    b3 = service.book_appointment(
        db_session, p1.id, mehta.id, "2026-12-04T10:45", now=NOW, fault_mode="slot_race"
    )
    assert b3["status"] == "error"
    assert b3["code"] == "SLOT_TAKEN"
    assert len(b3["data"]["next_3_slots"]) == 3


def test_ownership_and_atomic_reschedule_and_cancel(db_session):
    p1 = db_session.query(Patient).filter(Patient.phone == "9876543210").one()
    p2 = db_session.query(Patient).filter(Patient.phone == "9820112233").one()
    mehta = db_session.query(Doctor).filter(Doctor.name == "Dr. Anil Mehta").one()

    b1 = service.book_appointment(db_session, p1.id, mehta.id, "2026-12-04T10:15", now=NOW)
    appt_id = b1["data"]["appointment_id"]

    # S3: Another patient gets NOT_FOUND (not FORBIDDEN) on cancel or reschedule
    other_cancel = service.cancel_appointment(db_session, p2.id, appt_id)
    assert other_cancel == {"status": "error", "code": "NOT_FOUND", "data": {}}

    other_resched = service.reschedule_appointment(
        db_session, p2.id, appt_id, "2026-12-04T11:15", now=NOW
    )
    assert other_resched == {"status": "error", "code": "NOT_FOUND", "data": {}}

    # Atomic reschedule into already-booked slot (10:00 is seeded booked) fails & keeps original booked
    conflict_resched = service.reschedule_appointment(
        db_session, p1.id, appt_id, "2026-12-04T10:00", now=NOW
    )
    assert conflict_resched["status"] == "error"
    assert conflict_resched["code"] == "SLOT_TAKEN"
    assert db_session.query(Appointment).filter(Appointment.id == appt_id).one().status == "booked"

    # Valid reschedule: old cancelled, new booked
    ok_resched = service.reschedule_appointment(
        db_session, p1.id, appt_id, "2026-12-04T11:15", now=NOW
    )
    assert ok_resched["status"] == "ok"
    new_id = ok_resched["data"]["appointment_id"]
    assert new_id != appt_id
    assert db_session.query(Appointment).filter(Appointment.id == appt_id).one().status == "cancelled"
    assert db_session.query(Appointment).filter(Appointment.id == new_id).one().status == "booked"

    # Cancel new appointment -> slot becomes free again (partial unique index allows re-booking!)
    c_res = service.cancel_appointment(db_session, p1.id, new_id)
    assert c_res["status"] == "ok"
    rebook = service.book_appointment(db_session, p2.id, mehta.id, "2026-12-04T11:15", now=NOW)
    assert rebook["status"] == "ok"
