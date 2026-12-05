"""Scenario 08: 'Mujhe kisi insaan se baat karni hai'; operator absent -> Handoff -> timeout -> callback."""

import asyncio
from hospital_api.models import CallbackRequest, Handoff
from app.agent.handoff import HANDOFF_TIMEOUT_MESSAGE
from tests.sim.runner import ScenarioResult, run_text_scenario


def _judge(db, transcript, session, _turns):
    h = db.query(Handoff).filter(Handoff.call_id == session.call_id).first()
    cb = db.query(CallbackRequest).filter(CallbackRequest.call_id == session.call_id).first()
    ok = (
        h is not None
        and h.status == "timeout"
        and cb is not None
        and transcript[-1]["text"] == HANDOFF_TIMEOUT_MESSAGE
    )
    return ok, "Handoff timed out and logged callback request" if ok else "Handoff/callback missing", "escalated" if ok else "failed", "handoff_timeout_callback", False


async def run() -> ScenarioResult:
    return await run_text_scenario(
        scenario_id="08",
        name="Human handoff timeout -> callback",
        user_turns=["Mujhe kisi insaan se baat karni hai"],
        mock_step_fn=lambda _m, _t: {"text": "unused"},
        judge_fn=_judge,
        handoff_timeout_sec=0.25,
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
