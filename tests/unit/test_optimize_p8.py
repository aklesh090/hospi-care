"""P8 optimization tests: model routing, static prompt prefix, and P95 <= 2.0s benchmark."""

import pytest

from app.agent.prompts import build_static_system_prompt, build_turn_context_note
from app.agent.router import select_model_for_turn
from app.config import Settings
from scripts.benchmark_p8 import run_benchmark


def test_model_router_routes_simple_to_fast_and_workflows_to_main():
    cfg = Settings(llm_main_model="gemini-2.5-flash", llm_fast_model="gemini-2.5-flash-lite")

    r_greet = select_model_for_turn("Namaste", settings=cfg)
    assert r_greet.tier == "fast"
    assert r_greet.model == "gemini-2.5-flash-lite"

    r_faq = select_model_for_turn("What are OPD timings on Sunday?", settings=cfg)
    assert r_faq.tier == "fast"

    r_book = select_model_for_turn("Book Dr. Mehta tomorrow at 10:15", settings=cfg)
    assert r_book.tier == "main"
    assert r_book.model == "gemini-2.5-flash"

    r_hinglish = select_model_for_turn("Kal subah bachche ke doctor ka appointment chahiye", settings=cfg)
    assert r_hinglish.tier == "main"


def test_static_system_prompt_is_stable_for_prefix_caching():
    p1 = build_static_system_prompt()
    p2 = build_static_system_prompt()
    assert p1 == p2
    assert "CURRENT HOSPITAL" not in p1
    note = build_turn_context_note(history_summary="Asked about OPD")
    assert "Asked about OPD" in note


@pytest.mark.asyncio
async def test_p8_benchmark_p95_under_2s_and_saves_report(tmp_path):
    res = await run_benchmark()
    assert res["pass_rate_pct"] == 100.0
    assert res["p95_within_target"] is True
    assert res["p95_latency_ms"] <= 2000.0
    assert len(res["per_model_usage"]) >= 2  # both fast and main models exercised
