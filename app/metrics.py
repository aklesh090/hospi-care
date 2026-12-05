"""Per-turn and per-call observability, latency, and cost tracking (Section 6 F8)."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from app.config import BASE_DIR, get_settings
from app.providers.db import Base, create_db_engine, get_session_factory
from hospital_api.models import CallRecord, TurnMetric

PRICING_PATH = BASE_DIR / "config" / "pricing.yaml"


def load_pricing(path: Path | None = None) -> dict[str, Any]:
    p = path or PRICING_PATH
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def compute_turn_cost(
    *,
    model: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    tts_chars: int = 0,
    stt_sec: float = 0.0,
    stt_provider: str | None = None,
    tts_provider: str | None = None,
    pricing: dict[str, Any] | None = None,
) -> float:
    """Compute USD cost for a single turn from config/pricing.yaml."""
    cfg = get_settings()
    prices = pricing if pricing is not None else load_pricing()

    stt_key = (stt_provider or cfg.stt_provider).lower()
    tts_key = (tts_provider or cfg.tts_provider).lower()

    stt_per_min = float(prices.get("stt", {}).get(stt_key, {}).get("per_minute", 0.0))
    tts_per_1k = float(prices.get("tts", {}).get(tts_key, {}).get("per_1k_chars", 0.0))

    llm_table = prices.get("llm", {})
    model_prices = llm_table.get(model) or llm_table.get("default") or {}
    in_per_1m = float(model_prices.get("input_per_1m_tokens", 0.0))
    out_per_1m = float(model_prices.get("output_per_1m_tokens", 0.0))

    cost = (
        (stt_sec / 60.0) * stt_per_min
        + (tts_chars / 1000.0) * tts_per_1k
        + (input_tokens / 1_000_000.0) * in_per_1m
        + (output_tokens / 1_000_000.0) * out_per_1m
    )
    return round(float(cost), 8)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class MetricsLogger:
    """Persists CallRecord and TurnMetric rows to the configured SQLAlchemy database."""

    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or get_settings().database_url
        engine = create_db_engine(self.database_url)
        Base.metadata.create_all(bind=engine)
        self._SessionLocal = get_session_factory(self.database_url)
        self._pricing = load_pricing()

    def start_call(self, call_id: str) -> None:
        with self._SessionLocal() as db:
            existing = db.query(CallRecord).filter(CallRecord.id == call_id).first()
            if not existing:
                db.add(CallRecord(id=call_id, started_at=_utcnow(), total_cost=0.0))
                db.commit()

    def log_turn(
        self,
        *,
        call_id: str,
        turn_no: int,
        user_text: str,
        agent_text: str,
        model: str,
        stt_ms: float = 0.0,
        llm_first_token_ms: float = 0.0,
        tts_first_byte_ms: float = 0.0,
        eou_to_first_audio_ms: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        tts_chars: int = 0,
        stt_sec: float = 0.0,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> float:
        cost = compute_turn_cost(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tts_chars=tts_chars,
            stt_sec=stt_sec,
            pricing=self._pricing,
        )
        with self._SessionLocal() as db:
            call_row = db.query(CallRecord).filter(CallRecord.id == call_id).first()
            if not call_row:
                call_row = CallRecord(id=call_id, started_at=_utcnow(), total_cost=0.0)
                db.add(call_row)
                db.flush()

            db.add(
                TurnMetric(
                    call_id=call_id,
                    turn_no=turn_no,
                    user_text=user_text,
                    agent_text=agent_text,
                    model=model,
                    stt_ms=round(stt_ms, 2),
                    llm_first_token_ms=round(llm_first_token_ms, 2),
                    tts_first_byte_ms=round(tts_first_byte_ms, 2),
                    eou_to_first_audio_ms=round(eou_to_first_audio_ms, 2),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    tts_chars=tts_chars,
                    stt_sec=round(stt_sec, 3),
                    tool_calls_json=json.dumps(tool_calls or []),
                    cost=cost,
                )
            )
            call_row.total_cost = round(float((call_row.total_cost or 0.0) + cost), 8)
            db.commit()
        return cost

    def finish_call(
        self,
        *,
        call_id: str,
        outcome: str,
        resolution_type: str | None = None,
        verified_patient_id: int | None = None,
    ) -> None:
        with self._SessionLocal() as db:
            call_row = db.query(CallRecord).filter(CallRecord.id == call_id).first()
            if not call_row:
                call_row = CallRecord(id=call_id, started_at=_utcnow(), total_cost=0.0)
                db.add(call_row)
            call_row.ended_at = _utcnow()
            call_row.outcome = outcome
            call_row.resolution_type = resolution_type
            call_row.verified_patient_id = verified_patient_id
            db.commit()


def compute_observability_summary(database_url: str | None = None) -> dict[str, Any]:
    """Compute aggregate metrics incl. P50/P95 latency and Cost per Successfully Resolved Call."""
    url = database_url or get_settings().database_url
    engine = create_db_engine(url)
    Base.metadata.create_all(bind=engine)
    SessionLocal = get_session_factory(url)

    with SessionLocal() as db:
        calls = db.query(CallRecord).all()
        turns = db.query(TurnMetric).all()

    total_calls = len(calls)
    resolved_calls = sum(1 for c in calls if c.outcome == "resolved")
    escalated_calls = sum(1 for c in calls if c.outcome == "escalated")
    failed_calls = sum(1 for c in calls if c.outcome in ("failed", "abandoned"))
    total_cost = round(sum(float(c.total_cost or 0.0) for c in calls), 6)
    cost_per_resolved = round(total_cost / resolved_calls, 6) if resolved_calls > 0 else 0.0
    resolution_rate = round((resolved_calls / total_calls) * 100.0, 2) if total_calls > 0 else 0.0

    latencies = [float(t.eou_to_first_audio_ms) for t in turns if (t.eou_to_first_audio_ms or 0) > 0]
    p50_ms = round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0
    p95_ms = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0

    by_model: dict[str, dict[str, Any]] = {}
    for t in turns:
        m = t.model or "unknown"
        entry = by_model.setdefault(m, {"turns": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0})
        entry["turns"] += 1
        entry["input_tokens"] += int(t.input_tokens or 0)
        entry["output_tokens"] += int(t.output_tokens or 0)
        entry["cost"] = round(entry["cost"] + float(t.cost or 0.0), 6)

    return {
        "total_calls": total_calls,
        "resolved_calls": resolved_calls,
        "escalated_calls": escalated_calls,
        "failed_calls": failed_calls,
        "resolution_rate_pct": resolution_rate,
        "p50_eou_ms": p50_ms,
        "p95_eou_ms": p95_ms,
        "total_cost_usd": total_cost,
        "cost_per_resolved_call_usd": cost_per_resolved,
        "per_model_usage": by_model,
    }
