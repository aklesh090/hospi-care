"""Scenario 07: Hinglish 'Kal subah bachche ke doctor ka appointment chahiye' -> Pediatrics slot offered/booked."""

import asyncio
from datetime import date, timedelta
from hospital_api.models import Appointment, Department, Doctor
from scripts.seed import next_valid_day
from tests.sim.runner import ScenarioResult, run_text_scenario


def _target_date() -> str:
    # Dr. Sneha Iyer works Mon-Fri (0..4)
    return next_valid_day(date.today() + timedelta(days=1), (0, 1, 2, 3, 4)).isoformat()


def _mock_llm(messages, turn_tools):
    target_date = _target_date()
    last_u = [m["text"] for m in messages if m["role"] == "user"][-1].lower()
    if "bachche" in last_u:
        if not turn_tools:
            return {"tool_calls": [{"name": "find_doctors", "arguments": {"department": last_u}}]}
        if len(turn_tools) == 1:
            doc_id = turn_tools[0][1]["data"]["doctors"][0]["id"]
            return {"tool_calls": [{"name": "check_availability", "arguments": {"doctor_id": doc_id, "date": target_date}}]}
        slots = [s["slot_start"] for s in turn_tools[1][1]["data"]["available_slots"][:2]]
        return {"text": f"Pediatrics mein Dr. Sneha Iyer kal subah available hain: {', '.join(slots)}. Fee 700 rupees hai. Confirm karne ke liye apna phone aur DOB batayein."}
    if "9876543210" in last_u:
        if not turn_tools:
            return {
                "tool_calls": [
                    {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                    {"name": "find_doctors", "arguments": {"department": "Pediatrics"}},
                ]
            }
        if len(turn_tools) == 2:
            doc_id = turn_tools[1][1]["data"]["doctors"][0]["id"]
            return {"tool_calls": [{"name": "book_appointment", "arguments": {"doctor_id": doc_id, "slot_start": f"{target_date}T10:00"}}]}
        appt_id = turn_tools[-1][1]["data"]["appointment_id"]
        return {"text": f"Aapka Pediatrics appointment Dr. Sneha Iyer ke saath kal 10:00 AM par book ho gaya hai. Appointment ID {appt_id} hai."}
    return {"text": "Batayein?"}


def _judge(db, transcript, session, _turns):
    ped_dept = db.query(Department).filter(Department.name == "Pediatrics").one()
    ped_doc_ids = [d.id for d in db.query(Doctor).filter(Doctor.department_id == ped_dept.id).all()]
    appt = db.query(Appointment).filter(
        Appointment.patient_id == session.verified_patient_id,
        Appointment.doctor_id.in_(ped_doc_ids),
        Appointment.status == "booked",
    ).first()
    ok = appt is not None and "dr. sneha iyer" in transcript[1]["text"].lower() and str(appt.id) in transcript[-1]["text"]
    return ok, f"Pediatrics Hinglish booking ID {appt.id}" if appt else "Pediatrics booking missing", "resolved" if ok else "failed", "hinglish_pediatrics_booking", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="07",
        name="Hinglish Pediatrics booking",
        user_turns=[
            "Kal subah bachche ke doctor ka appointment chahiye",
            "Haan 10 baje book kar dijiye, phone 9876543210 DOB 1992-05-14",
        ],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
