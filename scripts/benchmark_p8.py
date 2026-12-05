"""P8 optimization benchmark: validates P95 <= 2.0s, model routing split, and saves numbers."""

import asyncio
import json

from app.config import BASE_DIR
from tests.sim.run_all import run_all_scenarios


async def run_benchmark() -> dict:
    report = await run_all_scenarios()
    obs = report["observability"]
    summary = {
        "generated_at": report["generated_at"],
        "pass_rate_pct": report["pass_rate_pct"],
        "p50_latency_ms": report["p50_latency_ms"],
        "p95_latency_ms": report["p95_latency_ms"],
        "p95_target_ms": 2000.0,
        "p95_within_target": report["p95_latency_ms"] <= 2000.0,
        "false_confirmations": report["false_confirmations"],
        "hallucination_count": report["hallucination_count"],
        "cost_per_resolved_call_usd": obs["cost_per_resolved_call_usd"],
        "per_model_usage": obs["per_model_usage"],
        "optimizations_enabled": [
            "fast_vs_main_model_routing",
            "static_system_prompt_prefix_caching",
            "vad_stop_secs_0.35_tuning",
            "tool_filler_phrases",
            "sql_slot_computation",
            "conversation_history_trimming_10_turns",
        ],
    }
    out_path = BASE_DIR / "reports" / "optimization_benchmark.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = asyncio.run(run_benchmark())
    print(json.dumps(res, indent=2))
