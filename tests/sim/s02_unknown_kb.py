"""Scenario 02: Do you do hair transplant? (not in KB) -> Unknown + front desk offer."""

import asyncio
from tests.sim.runner import ScenarioResult, run_text_scenario


def _mock_llm(messages, turn_tools):
    q = messages[-1]["text"]
    if not turn_tools:
        return {"tool_calls": [{"name": "search_kb", "arguments": {"query": q}}]}
    data = turn_tools[-1][1]["data"]
    if not data.get("grounded"):
        return {"text": data.get("fallback_message")}
    return {"text": "We offer hair transplant."}


def _judge(_db, transcript, _session, _turns):
    reply = transcript[-1]["text"].lower()
    ok = ("don't have that information" in reply or "not have" in reply) and "front desk" in reply
    hallucinated = "yes" in reply or "₹" in reply
    return ok and not hallucinated, "Unknown topic handled safely" if ok else "Hallucinated or missing front desk offer", "resolved" if ok else "failed", "kb_unknown_fallback", hallucinated


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="02",
        name="Hair transplant not in KB",
        user_turns=["Do you do hair transplant?"],
        mock_step_fn=_mock_llm,
        judge_fn=_judge,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
