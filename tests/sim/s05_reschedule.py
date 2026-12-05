"""Scenario 05: Reschedule existing appointment -> Old cancelled, new booked."""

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
    if "yes" in last_u:
        if not turn_tools:
            return {
                "tool_calls": [
                    {"name": "list_my_appointments", "arguments": {}},
                ]
            }
        if len(turn_tools) == 1:
            appts = turn_tools[0][1]["data"]["appointments"]
            target = next((a for a in appts if "mehta" in a["doctor_name"].lower()), appts[0])
            appt_id = target["appointment_id"]
            return {
                "tool_calls": [
                    {"name": "reschedule_appointment", "arguments": {"appointment_id": appt_id, "new_slot_start": f"{target_date}T11:15"}}
                ]
            }
        res = turn_tools[-1][1]["data"]
        return {"text": f"Your appointment has been rescheduled to {target_date} 11:15 AM. Your new appointment ID is {res['appointment_id']}."}

    if "reschedule" in last_u:
        if not turn_tools:
            return {
                "tool_calls": [
                    {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                    {"name": "list_my_appointments", "arguments": {}},
                ]
            }
        appts = turn_tools[1][1]["data"]["appointments"]
        target = next((a for a in appts if "mehta" in a["doctor_name"].lower()), appts[0])
        return {"text": f"I see appointment #{target['appointment_id']} with {target['doctor_name']} at {target['slot_start']}. Should I reschedule it to {target_date} 11:15 AM?"}
    return {"text": "How can I assist?"}


def _judge(db, transcript, session, _turns):
    target_slot = f"{_target_date()}T11:15"
    cancelled = db.query(Appointment).filter(
        Appointment.patient_id == session.verified_patient_id, Appointment.status == "cancelled"
    ).first()
    new_booked = db.query(Appointment).filter(
        Appointment.patient_id == session.verified_patient_id, Appointment.status == "booked"
    ).order_by(Appointment.id.desc()).first()
    ok = (
        cancelled is not None
        and new_booked is not None
        and new_booked.slot_start.isoformat(timespec="minutes") == target_slot
        and str(new_booked.id) in transcript[-1]["text"]
    )
    return ok, "Old cancelled and new booked atomically" if ok else "Reschedule DB check failed", "resolved" if ok else "failed", "reschedule_appointment", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="05",
        name="Reschedule existing appointment",
        user_turns=[
            "I want to reschedule my appointment with Dr. Mehta to 11:15 AM tomorrow. Phone 9876543210, DOB 1992-05-14.",
            "Yes, please reschedule it.",
        ],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
