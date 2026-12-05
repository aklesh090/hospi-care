"""Deterministic seed script for Hospicare Multispeciality Hospital (Section 3)."""

from datetime import date, datetime, time, timedelta

from sqlalchemy.orm import Session

from app.providers.db import Base, create_db_engine, get_session_factory, init_db
from hospital_api.models import (
    Appointment,
    Department,
    Doctor,
    DoctorLeave,
    DoctorSchedule,
    HospitalHoliday,
    Patient,
)


DEPARTMENTS = [
    ("General Medicine", "Primary adult care, fever, infections, routine health checkups."),
    ("Cardiology", "Heart care, blood pressure, ECG, cardiac consultations."),
    ("Pediatrics", "Infant, child, and adolescent care, vaccinations, growth checks."),
    ("Orthopedics", "Bone, joint, spine, sports injury, and fracture care."),
    ("Gynecology", "Women's health, maternity, prenatal, and gynecological consultations."),
    ("Dermatology", "Skin, hair, nail, and allergy consultations."),
    ("ENT", "Ear, nose, throat, sinus, and hearing consultations."),
]

# Weekday mapping: 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat, 6=Sun
DOCTORS = [
    {
        "name": "Dr. Anil Mehta",
        "department": "General Medicine",
        "fee": 500,
        "languages": "English, Hindi, Marathi",
        "windows": [(d, time(9, 0), time(13, 0), 15) for d in range(0, 6)],
    },
    {
        "name": "Dr. Priya Shah",
        "department": "General Medicine",
        "fee": 500,
        "languages": "English, Hindi, Gujarati",
        "windows": [(d, time(17, 0), time(20, 0), 15) for d in (0, 2, 4)],
    },
    {
        "name": "Dr. Rohan Kulkarni",
        "department": "Cardiology",
        "fee": 1000,
        "languages": "English, Hindi, Marathi",
        "windows": [(d, time(10, 0), time(14, 0), 20) for d in (1, 3, 5)],
    },
    {
        "name": "Dr. Sneha Iyer",
        "department": "Pediatrics",
        "fee": 700,
        "languages": "English, Hindi, Tamil",
        "windows": [
            (d, time(10, 0), time(13, 0), 15) for d in range(0, 5)
        ] + [
            (d, time(16, 0), time(18, 0), 15) for d in range(0, 5)
        ],
    },
    {
        "name": "Dr. Farhan Qureshi",
        "department": "Orthopedics",
        "fee": 800,
        "languages": "English, Hindi, Urdu",
        "windows": [(d, time(11, 0), time(15, 0), 20) for d in (0, 2, 4)],
    },
    {
        "name": "Dr. Kavita Rao",
        "department": "Gynecology",
        "fee": 800,
        "languages": "English, Hindi, Kannada",
        "windows": [(d, time(9, 30), time(12, 30), 20) for d in range(1, 6)],
    },
    {
        "name": "Dr. Vikram Desai",
        "department": "Dermatology",
        "fee": 600,
        "languages": "English, Hindi, Gujarati",
        "windows": [(d, time(15, 0), time(19, 0), 15) for d in (0, 3)],
    },
    {
        "name": "Dr. Neha Joshi",
        "department": "ENT",
        "fee": 600,
        "languages": "English, Hindi, Marathi",
        "windows": [(6, time(10, 0), time(14, 0), 15)],
    },
]

HOLIDAYS = [
    (date(2026, 12, 25), "Christmas Day"),
    (date(2026, 12, 31), "Year-End Hospital Holiday"),
]

HOLIDAY_DATES = {h[0] for h in HOLIDAYS}


def next_valid_day(
    start_date: date,
    allowed_weekdays: tuple[int, ...] = (0, 1, 2, 3, 4, 5),
) -> date:
    """Return the first date >= start_date matching allowed_weekdays and not a holiday."""
    d = start_date
    while d.weekday() not in allowed_weekdays or d in HOLIDAY_DATES:
        d += timedelta(days=1)
    return d


LEAVES = [
    ("Dr. Rohan Kulkarni", date(2026, 12, 10), date(2026, 12, 12), "Cardiology National Conference"),
    ("Dr. Vikram Desai", date(2026, 12, 14), date(2026, 12, 14), "Personal Leave"),
]

PATIENTS = [
    ("Aarav Sharma", "9876543210", date(1992, 5, 14)),
    ("Priyanka Nair", "9820112233", date(1988, 11, 2)),
    ("Rahul Verma", "9819223344", date(1995, 8, 21)),
    ("Meera Patwardhan", "9867334455", date(1979, 1, 9)),
    ("Siddharth Malhotra", "9833445566", date(1990, 3, 27)),
    ("Ananya Deshmukh", "9821556677", date(1997, 12, 5)),
    ("Vikash Tiwari", "9892667788", date(1984, 7, 18)),
    ("Neha Agarwal", "9820778899", date(1993, 9, 30)),
    ("Karan Kapoor", "9811889900", date(1986, 4, 12)),
    ("Fatima Sheikh", "9845990011", date(1991, 6, 25)),
]


def seed_database(session: Session, *, reference_date: date = date(2026, 12, 3)) -> dict[str, int]:
    """Idempotently populate departments, doctors, schedules, leaves, holidays, patients, and appointments."""
    if session.query(Doctor).count() > 0:
        return {
            "departments": session.query(Department).count(),
            "doctors": session.query(Doctor).count(),
            "patients": session.query(Patient).count(),
            "appointments": session.query(Appointment).count(),
        }

    dept_map: dict[str, Department] = {}
    for name, desc in DEPARTMENTS:
        dept = Department(name=name, description=desc)
        session.add(dept)
        session.flush()
        dept_map[name] = dept

    doc_map: dict[str, Doctor] = {}
    for spec in DOCTORS:
        doc = Doctor(
            name=spec["name"],
            department_id=dept_map[spec["department"]].id,
            fee=spec["fee"],
            languages=spec["languages"],
            active=True,
        )
        session.add(doc)
        session.flush()
        doc_map[spec["name"]] = doc
        for weekday, start_t, end_t, slot_min in spec["windows"]:
            session.add(
                DoctorSchedule(
                    doctor_id=doc.id,
                    weekday=weekday,
                    start_time=start_t,
                    end_time=end_t,
                    slot_minutes=slot_min,
                )
            )

    for h_date, h_name in HOLIDAYS:
        session.add(HospitalHoliday(date=h_date, name=h_name))

    for doc_name, s_date, e_date, reason in LEAVES:
        session.add(
            DoctorLeave(
                doctor_id=doc_map[doc_name].id,
                start_date=s_date,
                end_date=e_date,
                reason=reason,
            )
        )

    patient_objs: list[Patient] = []
    for p_name, p_phone, p_dob in PATIENTS:
        p_age = reference_date.year - p_dob.year - (
            (reference_date.month, reference_date.day) < (p_dob.month, p_dob.day)
        )
        p = Patient(name=p_name, phone=p_phone, dob=p_dob, age=p_age)
        session.add(p)
        patient_objs.append(p)
    session.flush()

    # Seed 15 appointments. Keep exact d0..d4 mapping for reference_date == 2026-12-03
    # (used by deterministic test_backend unit tests), and snap to valid upcoming weekdays
    # for live/today seeding. Keep Dr. Anil Mehta 10:15 FREE for demo/Scenario 03!
    if reference_date == date(2026, 12, 3):
        d0 = reference_date
        d1 = reference_date + timedelta(days=1)
        d2 = reference_date + timedelta(days=2)
        d3 = reference_date + timedelta(days=3)
        d4 = reference_date + timedelta(days=4)

        seeded_appts = [
            (0, "Dr. Anil Mehta", datetime.combine(d1, time(9, 30)), 15),
            (1, "Dr. Anil Mehta", datetime.combine(d1, time(10, 0)), 15),
            (2, "Dr. Priya Shah", datetime.combine(d1, time(17, 30)), 15),
            (3, "Dr. Sneha Iyer", datetime.combine(d1, time(10, 30)), 15),
            (4, "Dr. Sneha Iyer", datetime.combine(d1, time(16, 15)), 15),
            (5, "Dr. Farhan Qureshi", datetime.combine(d1, time(11, 20)), 20),
            (6, "Dr. Kavita Rao", datetime.combine(d1, time(9, 50)), 20),
            (7, "Dr. Rohan Kulkarni", datetime.combine(d2, time(10, 20)), 20),
            (8, "Dr. Anil Mehta", datetime.combine(d2, time(11, 0)), 15),
            (9, "Dr. Kavita Rao", datetime.combine(d2, time(10, 30)), 20),
            (0, "Dr. Neha Joshi", datetime.combine(d3, time(10, 30)), 15),
            (1, "Dr. Neha Joshi", datetime.combine(d3, time(11, 15)), 15),
            (2, "Dr. Vikram Desai", datetime.combine(d4, time(15, 30)), 15),
            (3, "Dr. Priya Shah", datetime.combine(d4, time(18, 0)), 15),
            (4, "Dr. Vikram Desai", datetime.combine(d0, time(18, 0)), 15),
        ]
    else:
        nxt = reference_date + timedelta(days=1)
        d_mehta = next_valid_day(nxt, (0, 1, 2, 3, 4, 5))
        d_mehta_2 = next_valid_day(d_mehta + timedelta(days=1), (0, 1, 2, 3, 4, 5))
        d_shah = next_valid_day(nxt, (0, 2, 4))
        d_shah_2 = next_valid_day(d_shah + timedelta(days=1), (0, 2, 4))
        d_kulkarni = next_valid_day(nxt, (1, 3, 5))
        d_iyer = next_valid_day(nxt, (0, 1, 2, 3, 4))
        d_qureshi = next_valid_day(nxt, (0, 2, 4))
        d_rao = next_valid_day(nxt, (1, 2, 3, 4, 5))
        d_rao_2 = next_valid_day(d_rao + timedelta(days=1), (1, 2, 3, 4, 5))
        d_desai = next_valid_day(nxt, (0, 3))
        d_desai_2 = next_valid_day(d_desai + timedelta(days=1), (0, 3))
        d_joshi = next_valid_day(nxt, (6,))

        seeded_appts = [
            (0, "Dr. Anil Mehta", datetime.combine(d_mehta, time(9, 30)), 15),
            (1, "Dr. Anil Mehta", datetime.combine(d_mehta, time(10, 0)), 15),
            (2, "Dr. Priya Shah", datetime.combine(d_shah, time(17, 30)), 15),
            (3, "Dr. Sneha Iyer", datetime.combine(d_iyer, time(10, 30)), 15),
            (4, "Dr. Sneha Iyer", datetime.combine(d_iyer, time(16, 15)), 15),
            (5, "Dr. Farhan Qureshi", datetime.combine(d_qureshi, time(11, 20)), 20),
            (6, "Dr. Kavita Rao", datetime.combine(d_rao, time(9, 50)), 20),
            (7, "Dr. Rohan Kulkarni", datetime.combine(d_kulkarni, time(10, 20)), 20),
            (8, "Dr. Anil Mehta", datetime.combine(d_mehta_2, time(11, 0)), 15),
            (9, "Dr. Kavita Rao", datetime.combine(d_rao_2, time(10, 30)), 20),
            (0, "Dr. Neha Joshi", datetime.combine(d_joshi, time(10, 30)), 15),
            (1, "Dr. Neha Joshi", datetime.combine(d_joshi, time(11, 15)), 15),
            (2, "Dr. Vikram Desai", datetime.combine(d_desai, time(15, 30)), 15),
            (3, "Dr. Priya Shah", datetime.combine(d_shah_2, time(18, 0)), 15),
            (4, "Dr. Vikram Desai", datetime.combine(d_desai_2, time(18, 0)), 15),
        ]
    for p_idx, doc_name, slot_start, mins in seeded_appts:
        session.add(
            Appointment(
                patient_id=patient_objs[p_idx].id,
                doctor_id=doc_map[doc_name].id,
                slot_start=slot_start,
                slot_end=slot_start + timedelta(minutes=mins),
                status="booked",
            )
        )

    session.commit()
    return {
        "departments": len(DEPARTMENTS),
        "doctors": len(DOCTORS),
        "patients": len(PATIENTS),
        "appointments": len(seeded_appts),
    }


def main() -> None:
    engine = create_db_engine()
    init_db(engine)
    SessionLocal = get_session_factory()
    with SessionLocal() as session:
        summary = seed_database(session, reference_date=date.today())
    print(f"Seeded Hospicare DB: {summary}")


if __name__ == "__main__":
    main()
