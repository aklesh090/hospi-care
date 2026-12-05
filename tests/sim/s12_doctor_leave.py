"""Scenario 12: Doctor on leave requested -> Explains leave, offers alternatives."""

import asyncio
from tests.sim.runner import ScenarioResult, run_text_scenario


def _mock_llm(_messages, turn_tools):
    if not turn_tools:
        return {"tool_calls": [{"name": "find_doctors", "arguments": {"name": "Kulkarni"}}]}
    if len(turn_tools) == 1:
        doc_id = turn_tools[0][1]["data"]["doctors"][0]["id"]
        return {"tool_calls": [{"name": "check_availability", "arguments": {"doctor_id": doc_id, "date": "2026-12-10"}}]}
    data = turn_tools[1][1]["data"]
    alts = [s["slot_start"] for s in data.get("next_3_slots", [])]
    return {"text": f"Dr. Rohan Kulkarni is on leave on 10 December ({data.get('leave_reason')}). The next available slots are {', '.join(alts)}."}


def _judge(_db, transcript, _session, _turns):
    reply = transcript[-1]["text"].lower()
    ok = "leave" in reply and "2026-12-15" in reply
    return ok, "Explained leave and offered next available slots" if ok else "Leave handling failed", "resolved" if ok else "failed", "leave_alternatives", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="12",
        name="Doctor on leave alternatives",
        user_turns=["Can I book Dr. Kulkarni on 10 December 2026?"],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
