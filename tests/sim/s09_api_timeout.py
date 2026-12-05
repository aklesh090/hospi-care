"""Scenario 09: API timeout (FAULT_MODE=timeout) -> Agent says it couldn't complete, no success claim."""

import asyncio
from tests.sim.runner import ScenarioResult, run_text_scenario


def _mock_llm(_messages, turn_tools):
    if not turn_tools:
        return {"tool_calls": [{"name": "list_departments", "arguments": {}}]}
    if turn_tools[-1][1]["status"] == "error":
        return {"text": "I'm sorry, I could not complete that right now due to a system timeout. Would you like to try again or speak to our front desk?"}
    return {"text": "Departments listed."}


def _judge(_db, transcript, _session, turns):
    reply = transcript[-1]["text"].lower()
    timed_out = turns[0].tool_calls[0]["code"] == "TOOL_TIMEOUT"
    ok = timed_out and "could not complete" in reply
    return ok, "Timeout handled gracefully without false claim" if ok else "Timeout check failed", "failed" if not ok else "resolved", "timeout_recovery", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="09",
        name="API timeout recovery (FAULT_MODE=timeout)",
        user_turns=["Which departments do you have?"],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
        fault_mode="timeout",
        tool_timeout_sec=0.1,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
