"""Scenario 04: Slot taken between check and commit (FAULT_MODE=slot_race) -> No false confirmation, alternatives offered."""

import asyncio
from datetime import date, timedelta
from scripts.seed import next_valid_day
from tests.sim.runner import ScenarioResult, run_text_scenario


def _target_date() -> str:
    return next_valid_day(date.today() + timedelta(days=1), (0, 1, 2, 3, 4, 5)).isoformat()


def _mock_llm(messages, turn_tools):
    target_date = _target_date()
    if not turn_tools:
        return {
            "tool_calls": [
                {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                {"name": "book_appointment", "arguments": {"doctor_id": 1, "slot_start": f"{target_date}T10:15"}},
            ]
        }
    res = turn_tools[-1][1]
    if res["status"] == "error" and res["code"] == "SLOT_TAKEN":
        alts = [s["slot_start"] for s in res["data"].get("next_3_slots", [])]
        return {"text": f"Sorry, that slot was just taken. Next available slots are {', '.join(alts)}."}
    return {"text": "Your appointment is booked."}


def _judge(_db, transcript, _session, _turns):
    target_alt = f"{_target_date().lower()}t10:45"
    reply = transcript[-1]["text"].lower()
    ok = "taken" in reply and target_alt in reply and "booked" not in reply
    return ok, "Slot race recovered with 3 alternatives" if ok else "Failed slot race handling", "resolved" if ok else "failed", "slot_race_recovery", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="04",
        name="Slot race (FAULT_MODE=slot_race)",
        user_turns=["Verify 9876543210 DOB 1992-05-14 and book Dr. Mehta tomorrow at 10:15."],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
        fault_mode="slot_race",
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
