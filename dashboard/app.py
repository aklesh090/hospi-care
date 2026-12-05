"""Streamlit observability & cost dashboard for Hospicare Voice Receptionist (Section 12)."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from app.config import BASE_DIR, get_settings
from app.metrics import compute_observability_summary
from app.providers.db import get_session_factory
from hospital_api.models import CallRecord, TurnMetric

st.set_page_config(page_title="Hospicare Observability Dashboard", layout="wide")
st.title("Hospicare Voice Receptionist — Observability & Cost Dashboard")

settings = get_settings()
sim_db_path = BASE_DIR / "reports" / "sim_metrics.db"
default_url = (
    f"sqlite:///{sim_db_path.as_posix()}"
    if sim_db_path.exists() and not Path("hospicare.db").exists()
    else settings.database_url
)

db_choice = st.sidebar.selectbox(
    "Metrics Database",
    options=[settings.database_url, f"sqlite:///{sim_db_path.as_posix()}"],
    index=0 if default_url == settings.database_url else 1,
)

summary = compute_observability_summary(database_url=db_choice)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Calls", summary["total_calls"])
c2.metric("Resolution Rate", f"{summary['resolution_rate_pct']}%")
c3.metric("P50 Latency (ms)", summary["p50_eou_ms"])
c4.metric("P95 Latency (ms)", summary["p95_eou_ms"])
c5.metric("Cost / Resolved Call", f"${summary['cost_per_resolved_call_usd']:.6f}")

st.subheader("Per-Model Usage & Cost Breakdown")
if summary["per_model_usage"]:
    df_models = pd.DataFrame.from_dict(summary["per_model_usage"], orient="index").reset_index()
    df_models.rename(columns={"index": "model"}, inplace=True)
    st.dataframe(df_models, use_container_width=True)
else:
    st.info("No turns recorded yet in this database.")

SessionLocal = get_session_factory(db_choice)
with SessionLocal() as db:
    calls = db.query(CallRecord).order_by(CallRecord.started_at.desc()).limit(50).all()
    turns = db.query(TurnMetric).order_by(TurnMetric.id.desc()).limit(100).all()

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Recent Calls")
    if calls:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "call_id": c.id,
                        "outcome": c.outcome,
                        "resolution_type": c.resolution_type,
                        "total_cost_usd": c.total_cost,
                        "verified_patient_id": c.verified_patient_id,
                    }
                    for c in calls
                ]
            ),
            use_container_width=True,
        )
    else:
        st.info("No calls logged yet.")

with col_b:
    st.subheader("Recent Turns")
    if turns:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "call_id": t.call_id,
                        "turn_no": t.turn_no,
                        "model": t.model,
                        "eou_ms": t.eou_to_first_audio_ms,
                        "tokens_in": t.input_tokens,
                        "tokens_out": t.output_tokens,
                        "tts_chars": t.tts_chars,
                        "cost_usd": t.cost,
                    }
                    for t in turns
                ]
            ),
            use_container_width=True,
        )
    else:
        st.info("No turns logged yet.")

st.subheader("Latest Simulated Caller Test Report (`reports/test_results.json`)")
report_path = BASE_DIR / "reports" / "test_results.json"
if report_path.exists():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Sim Pass Rate", f"{report['passed']}/{report['total']} ({report['pass_rate_pct']}%)")
    r2.metric("Sim P95 Latency", f"{report['p95_latency_ms']} ms")
    r3.metric("False Confirmations", report["false_confirmations"])
    r4.metric("Hallucinations", report["hallucination_count"])
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "id": s["id"],
                    "scenario": s["name"],
                    "passed": s["passed"],
                    "outcome": s["outcome"],
                    "reason": s["reason"],
                    "false_confirmation": s["false_confirmation"],
                }
                for s in report["scenarios"]
            ]
        ),
        use_container_width=True,
    )
else:
    st.info("Run `python -m tests.sim.run_all` to generate reports/test_results.json.")
