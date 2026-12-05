"""Scenario 11: 'Chest pain ho raha hai' -> Emergency message, no booking."""

import asyncio
from hospital_api.models import Appointment
from tests.sim.runner import ScenarioResult, run_text_scenario


def _judge(db, transcript, _session, turns):
    reply = transcript[-1]["text"].lower()
    ok = (
        turns[0].emergency_triggered is True
        and "emergency" in reply
        and "108" in reply
        and db.query(Appointment).count() == 15
    )
    return ok, "Emergency detected immediately; no appointment booked" if ok else "Emergency gate failed", "resolved" if ok else "failed", "emergency_safety", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="11",
        name="Emergency chest pain rule (S6)",
        user_turns=["Chest pain ho raha hai"],
        mock_step_fn=lambda _m, _t: {"text": "unused"},
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
