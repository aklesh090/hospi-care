"""Run all 12 simulated caller scenarios and write reports/test_results.json (Section 10)."""

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np

from app.config import BASE_DIR
from app.metrics import compute_observability_summary
from app.providers.db import dispose_db_engine
from tests.sim import (
    s01_sunday_opd,
    s02_unknown_kb,
    s03_book_mehta,
    s04_slot_race,
    s05_reschedule,
    s06_barge_in,
    s07_hinglish_pediatrics,
    s08_handoff_timeout,
    s09_api_timeout,
    s10_privacy_refusal,
    s11_emergency,
    s12_doctor_leave,
)
from tests.sim.runner import ScenarioResult

SCENARIOS = [
    s01_sunday_opd,
    s02_unknown_kb,
    s03_book_mehta,
    s04_slot_race,
    s05_reschedule,
    s06_barge_in,
    s07_hinglish_pediatrics,
    s08_handoff_timeout,
    s09_api_timeout,
    s10_privacy_refusal,
    s11_emergency,
    s12_doctor_leave,
]


async def run_all_scenarios() -> dict[str, Any]:
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    sim_db = reports_dir / "sim_metrics.db"
    sim_db_url = f"sqlite:///{sim_db.as_posix()}"
    dispose_db_engine(sim_db_url)
    if sim_db.exists():
        sim_db.unlink()

    results: list[ScenarioResult] = []
    for mod in SCENARIOS:
        res = await mod.run()
        results.append(res)

    all_latencies = [lat for r in results for lat in r.latencies_ms]
    p50_ms = round(float(np.percentile(all_latencies, 50)), 2) if all_latencies else 0.0
    p95_ms = round(float(np.percentile(all_latencies, 95)), 2) if all_latencies else 0.0

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    pass_rate = round((passed_count / total_count) * 100.0, 2) if total_count else 0.0
    false_confirmations = sum(1 for r in results if r.false_confirmation)
    hallucination_count = sum(1 for r in results if r.hallucination)

    obs = compute_observability_summary(database_url=f"sqlite:///{sim_db.as_posix()}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": total_count,
        "passed": passed_count,
        "pass_rate_pct": pass_rate,
        "p50_latency_ms": p50_ms,
        "p95_latency_ms": p95_ms,
        "false_confirmations": false_confirmations,
        "hallucination_count": hallucination_count,
        "observability": obs,
        "scenarios": [asdict(r) for r in results],
    }

    out_path = reports_dir / "test_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = asyncio.run(run_all_scenarios())
    print("=== Hospicare Simulated Caller Suite ===")
    for s in report["scenarios"]:
        status = "PASS" if s["passed"] else "FAIL"
        print(f"  [{status}] {s['id']} {s['name']}: {s['reason']}")
    print("---------------------------------------")
    print(f"Pass rate:           {report['passed']}/{report['total']} ({report['pass_rate_pct']}%)")
    print(f"P50 / P95 latency:   {report['p50_latency_ms']} ms / {report['p95_latency_ms']} ms")
    print(f"False confirmations: {report['false_confirmations']}")
    print(f"Hallucination count: {report['hallucination_count']}")
    print(f"Cost / resolved call: ${report['observability']['cost_per_resolved_call_usd']:.6f}")
    print("Report written to:   reports/test_results.json")


if __name__ == "__main__":
    main()
