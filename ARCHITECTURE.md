# Hospicare Voice Receptionist — Architecture

## 1. System Diagram

```text
Caller (Browser Mic / Speaker)
        │  WebRTC audio + DataChannel (transcript/status)
        ▼
┌────────────────────── Pipecat Pipeline ──────────────────────┐
│ SmallWebRTCTransport.input()                                 │
│   → DeepgramSTTService (streaming multilingual: EN/HI/Hinglish)│
│   → EmergencyAndTurnGate (Rule S6 keyword check)             │
│   → LLMUserAggregator (SileroVADAnalyzer, stop_secs=0.35s)   │
│   → GoogleLLMService (Gemini Flash / Flash-Lite)             │
│       │  MCPAgentClient (timeout + 1 retry + fault modes)    │
│       ▼                                                      │
│   → ResponseGuardProcessor (Rule S1 anti-false-confirmation) │
│   → CartesiaTTSService (streaming audio)                     │
│   → SmallWebRTCTransport.output() (barge-in clears queue)    │
└──────────────────────────────────────────────────────────────┘
        │ MCP (stdio / JSON-RPC)
        ▼
MCPServer (mcp_server/server.py — 13 tools, session-scoped CallSession)
        ├──► hospital_api/ (deterministic SQLAlchemy slot engine + transactions)
        │       └──► SQLite (dev) / Postgres (deploy)
        └──► kb/ (Markdown docs → Gemini embeddings + numpy cosine ≥ KB_MIN_SCORE)

Observability & Ops:
  MetricsLogger ──► DB (calls, turns) ──► Streamlit Dashboard (dashboard/app.py)
  Handoff Queue ──► Operator Console (/operator) ──► CallbackRequest fallback
  Self-Improve  ──► improve/ (draft config → tests → Approve/Reject/Rollback)
```

## 2. Safety & Architecture Invariants

1. **Strict MCP Boundary**: The voice/text agent interacts with business logic solely through the 13 MCP tools in `mcp_server/server.py`.
2. **Session-Scoped Identity (Rule S2 & S3)**: `verified_patient_id` is stored in `CallSession` inside the MCP server / session layer and never exposed in tool JSON schemas. Appointments owned by other patients return `NOT_FOUND` (never `FORBIDDEN`).
3. **No Double Booking (Rule S5)**: Enforced by partial unique index `uq_active_doctor_slot` on `(doctor_id, slot_start) WHERE status = 'booked'` inside transactions. Rescheduling reserves the new slot before cancelling the old slot.
4. **No False Confirmations (Rule S1)**: `ResponseGuardProcessor` and `check_response_guard()` block confirmation assertions unless a mutating appointment tool returned `status == "ok"` with an `appointment_id` in the same turn.
5. **Medical Safety (Rule S6)**: `EmergencyAndTurnGate` / `is_emergency_text()` intercepts emergency symptoms in English and Hindi/Hinglish immediately and instructs callers to go to Emergency or call 108 without booking.
6. **Privacy (Rule S7)**: `mask_phone()` masks phone numbers (`98XXXXXX10`) before writing `audit_log`.

## 3. Latency & Cost Optimizations

- **Streaming end-to-end**: WebRTC audio, Deepgram streaming STT, Gemini streaming generation, and Cartesia streaming TTS overlap frame-by-frame.
- **Tuned VAD**: `SileroVADAnalyzer` configured with `start_secs=0.15`, `stop_secs=0.35`, `min_volume=0.5` for fast turn handoff and immediate `InterruptionFrame` cancellation on barge-in.
- **Fast vs Main Model Routing (`app/agent/router.py`)**: Simple greetings and static KB queries route to `LLM_FAST_MODEL` (`gemini-2.5-flash-lite`); multi-step bookings, Hinglish routing, and mutations route to `LLM_MAIN_MODEL` (`gemini-2.5-flash`).
- **Static Prefix Prompt Caching (`app/agent/prompts.py`)**: `BASE_SYSTEM_PROMPT` stays byte-identical across turns; dynamic date/time and history summary sit in a lightweight turn note (`build_turn_context_note`).
- **Filler Phrases**: Context-specific filler (`"One moment, checking the doctor's schedule."`) plays while MCP tools execute.
- **SQL Slot Computation**: All slot availability, leaves, holidays, and past-time exclusions run deterministically in SQLAlchemy (`hospital_api/slots.py`), never in the LLM.
- **History Trimming**: `HospicareTextAgent` trims conversation context to the last 10 turns + rolling summary.

## 4. Provider Swap Instructions

Every external provider lives behind an interface in `app/providers/`:

- **STT (`app/providers/stt.py`)**: Implement `STTProvider.build_pipecat_service()`, register the key in `get_stt_provider()`, and set `STT_PROVIDER=<name>` in `.env`.
- **LLM (`app/providers/llm.py`)**: Implement `LLMProvider` (`build_pipecat_service`, `generate_text`, `embed_texts`), register in `get_llm_provider()`, and set `LLM_PROVIDER=<name>`, `LLM_MAIN_MODEL=...`, `LLM_FAST_MODEL=...` in `.env`.
- **TTS (`app/providers/tts.py`)**: Implement `TTSProvider.build_pipecat_service()`, register in `get_tts_provider()`, and set `TTS_PROVIDER=<name>` in `.env`.
- **Database (`app/providers/db.py`)**: Change `DATABASE_URL` in `.env` from `sqlite:///./hospicare.db` to `postgresql+psycopg://...` (partial unique index supports both SQLite and Postgres).
