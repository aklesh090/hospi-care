"""P7 unit tests: MetricsLogger, cost calculation, and simulated caller suite."""

import pytest

from app.metrics import MetricsLogger, compute_observability_summary, compute_turn_cost
from tests.sim.run_all import run_all_scenarios


def test_pricing_and_metrics_logger(tmp_path):
    cost = compute_turn_cost(
        model="gemini-2.5-flash",
        input_tokens=1000,
        output_tokens=200,
        tts_chars=100,
        stt_sec=6.0,
    )
    assert cost > 0

    db_url = f"sqlite:///{(tmp_path / 'metrics.db').as_posix()}"
    ml = MetricsLogger(database_url=db_url)
    ml.start_call("call-m1")
    ml.log_turn(
        call_id="call-m1",
        turn_no=1,
        user_text="Book Dr Mehta",
        agent_text="Checking schedule",
        model="gemini-2.5-flash",
        eou_to_first_audio_ms=420.0,
        input_tokens=500,
        output_tokens=100,
        tts_chars=17,
        stt_sec=3.0,
    )
    ml.finish_call(call_id="call-m1", outcome="resolved", resolution_type="book_appointment")

    summary = compute_observability_summary(database_url=db_url)
    assert summary["total_calls"] == 1
    assert summary["resolved_calls"] == 1
    assert summary["resolution_rate_pct"] == 100.0
    assert summary["p95_eou_ms"] == 420.0
    assert summary["cost_per_resolved_call_usd"] > 0


@pytest.mark.asyncio
async def test_sim_suite_all_12_scenarios_pass():
    report = await run_all_scenarios()
    assert report["total"] == 12
    assert report["passed"] == 12
    assert report["false_confirmations"] == 0
    assert report["hallucination_count"] == 0
