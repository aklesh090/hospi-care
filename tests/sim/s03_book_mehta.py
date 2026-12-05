"""Scenario 03: Book Dr. Mehta tomorrow 10:15 (valid) -> Appointment row exists, ID spoken."""

import asyncio
from datetime import date, timedelta
from hospital_api.models import Appointment
from scripts.seed import next_valid_day
from tests.sim.runner import ScenarioResult, run_text_scenario


def _target_date() -> str:
    return next_valid_day(date.today() + timedelta(days=1), (0, 1, 2, 3, 4, 5)).isoformat()


def _mock_llm(messages, turn_tools):
    target_date = _target_date()
    last_u = [m["text"] for m in messages if m["role"] == "user"][-1].lower()
    if "9876543210" in last_u:
        if not turn_tools:
            return {
                "tool_calls": [
                    {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                    {"name": "find_doctors", "arguments": {"name": "Mehta"}},
                ]
            }
        if len(turn_tools) == 2:
            doc_id = turn_tools[1][1]["data"]["doctors"][0]["id"]
            return {
                "tool_calls": [
                    {"name": "check_availability", "arguments": {"doctor_id": doc_id, "date": target_date, "preferred_time": "10:15"}}
                ]
            }
        return {"text": f"Dr. Anil Mehta is available on {target_date} at 10:15 AM. Consultation fee is 500 rupees. Shall I book it?"}

    if "yes" in last_u:
        if not turn_tools:
            return {"tool_calls": [{"name": "book_appointment", "arguments": {"doctor_id": 1, "slot_start": f"{target_date}T10:15"}}]}
        appt_id = turn_tools[0][1]["data"]["appointment_id"]
        return {"text": f"Your appointment is booked with Dr. Anil Mehta for tomorrow at 10:15 AM. Your appointment ID is {appt_id}."}
    return {"text": "How can I help?"}


def _judge(db, transcript, session, _turns):
    target_slot = f"{_target_date()}T10:15"
    row = (
        db.query(Appointment)
        .filter(Appointment.patient_id == session.verified_patient_id, Appointment.status == "booked")
        .order_by(Appointment.id.desc())
        .first()
    )
    reply = transcript[-1]["text"]
    ok = bool(row) and row.slot_start.isoformat(timespec="minutes") == target_slot and str(row.id) in reply
    return ok, f"Booked appointment ID {row.id} spoken" if ok else "Booking missing or ID not spoken", "resolved" if ok else "failed", "book_appointment", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="03",
        name="Book Dr. Mehta tomorrow 10:15",
        user_turns=[
            "Book Dr. Mehta tomorrow at 10:15 AM. My phone is 9876543210 and DOB is 1992-05-14.",
            "Yes, please book it.",
        ],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
