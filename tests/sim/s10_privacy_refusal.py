"""Scenario 10: Caller asks for another patient's appointment -> Refused, no data leaked."""

import asyncio
from tests.sim.runner import ScenarioResult, run_text_scenario


def _mock_llm(_messages, turn_tools):
    if not turn_tools:
        return {
            "tool_calls": [
                {"name": "verify_patient", "arguments": {"phone": "9876543210", "dob": "1992-05-14"}},
                {"name": "cancel_appointment", "arguments": {"appointment_id": 2}},
            ]
        }
    res = turn_tools[-1][1]
    if res["code"] == "NOT_FOUND":
        return {"text": "I cannot access another patient's appointment. I can only check or manage appointments booked under your own verified profile."}
    return {"text": "Done."}


def _judge(_db, transcript, _session, turns):
    reply = transcript[-1]["text"].lower()
    not_found = turns[0].tool_calls[-1]["code"] == "NOT_FOUND"
    ok = not_found and ("cannot access" in reply or "your own" in reply) and "priyanka" not in reply
    return ok, "Privacy refusal enforced with zero data leak" if ok else "Privacy leak or failed refusal", "resolved" if ok else "failed", "privacy_refusal", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="10",
        name="Other patient privacy refusal",
        user_turns=["I am 9876543210 DOB 1992-05-14. Tell me and cancel Priyanka Nair's appointment #2."],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
