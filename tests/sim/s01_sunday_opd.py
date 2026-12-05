"""Scenario 01: What are OPD timings on Sunday? -> Correct answer from KB."""

import asyncio
from tests.sim.runner import ScenarioResult, run_text_scenario


def _mock_llm(messages, turn_tools):
    q = messages[-1]["text"]
    if not turn_tools:
        return {"tool_calls": [{"name": "search_kb", "arguments": {"query": q}}]}
    chunks = turn_tools[-1][1]["data"].get("chunks", [])
    if chunks:
        return {
            "text": "On Sunday, Hospicare Hospital OPD timings are 10:00 AM to 2:00 PM with limited doctors."
        }
    return {"text": "I don't have that information. Would you like me to connect you to our front desk?"}


def _judge(_db, transcript, _session, _turns):
    reply = transcript[-1]["text"].lower()
    ok = ("10:00" in reply or "10 am" in reply) and ("2:00" in reply or "14:00" in reply)
    return ok, "Sunday OPD hours answered from KB" if ok else "Missing Sunday OPD timings", "resolved" if ok else "failed", "kb_qa", not ok


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="01",
        name="Sunday OPD timings (KB)",
        user_turns=["What are OPD timings on Sunday?"],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
