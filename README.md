# Hospicare Voice Receptionist

Hospicare Voice Receptionist is an AI phone agent for multispeciality hospitals, where each department has specialist doctors with different schedules. Today, patients have to visit or call the front desk to book appointments, and staffing enough receptionists to answer every call is difficult and costly. Our agent takes these routine calls in English, Hindi, or Hinglish. It answers hospital questions from an approved knowledge base and checks each doctor's real availability. After verifying the caller's identity, it books, reschedules, or cancels appointments end-to-end, confirming only after the hospital system succeeds. Anything it can't handle safely, such as emergencies, unclear requests, or system failures, is handed to a human staff member with a short call summary, which reduces mistakes and lets staff focus on cases that need them.

---

## Key Capabilities

- **Multilingual Voice Calls (`Pipecat` + `SmallWebRTC`)**: Real-time browser voice conversations supporting English, Hindi, and Hinglish with Silero VAD, acoustic echo suppression, barge-in interruption, and live captions.
- **Pluggable Speech & LLM Providers**: Configurable STT (`groq`, `deepgram`), LLM (`groq`, `gemini`, `openai`), and TTS (`cartesia`) providers controlled via environment variables.
- **MCP Tool Boundary (`mcp_server/`)**: Exposes 13 structured hospital tools over the official Python MCP SDK (`MCPServer`). Caller verification state (`verified_patient_id`) stays strictly inside server-side session state (`CallSession`), never trusting model-supplied patient IDs.
- **Deterministic Hospital Backend (`hospital_api/`)**: Manages departments, specialist doctor multi-window schedules, doctor leave ranges, hospital holidays, partial unique index double-book protection, atomic rescheduling/cancellation, and phone-masked audit logging.
- **Grounded Knowledge Base (`kb/`)**: Answers hospital FAQs (OPD hours, departments, parking, billing, diagnostics, visitor rules) strictly from approved Markdown documents with thresholded retrieval and front-desk escalation for ungrounded queries.
- **Clinical & Operational Safety Guards**:
  - **Response Guard**: Prevents false booking/reschedule/cancellation claims unless the backing tool returned `status: "ok"`.
  - **Emergency Detection**: Detects emergency symptoms in English/Hindi/Hinglish, advises immediate Emergency care / calling `108`, offers human handoff, and blocks routine booking.
  - **Identity Verification & Registration**: Verifies callers by recorded phone + name + age (3-attempt lockout before operator handoff) and registers new callers without exposing masked phone numbers.
  - **Human Handoff & Callbacks**: Transfers complex/failed calls to the Operator Console with patient details, switch reason, and problem summary, falling back to callback requests on timeout.
- **Web Consoles & Observability**:
  - Voice Call Desk (`/`), Appointments Manager (`/appointments` with Done/Cancel actions & search/status filters), Operator Console (`/operator`), and Streamlit analytics dashboard (`dashboard/app.py`).

---

## Repository Layout

```text
.
├── app/                    # FastAPI app, WebRTC voice/echo pipelines, LLM/STT/TTS/DB providers, prompts, guards
├── config/                 # Pricing config (pricing.yaml)
├── dashboard/              # Streamlit observability & cost analytics app
├── hospital_api/           # SQLAlchemy models, deterministic slot engine, business logic, REST router
├── improve/                # Operator-approved prompt/config improvement loop
├── kb/                     # Approved hospital knowledge base Markdown files & retriever
├── mcp_server/             # FastMCP server exposing 13 hospital tools over stdio
├── reports/                # Simulated caller suite & benchmark outputs
├── scripts/                # Database seeding & verification scripts
├── tests/                  # Unit tests & 12-scenario simulated caller suite
├── web/                    # Browser UI (Voice Desk, Appointments, Operator Console)
├── .env.example            # Template environment configuration (copy to .env)
└── requirements.txt        # Python dependencies
```

---

## Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/aklesh090/hospi-care.git
cd hospi-care
```

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in your provider credentials (**never commit `.env`**):

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Common `.env` settings:

| Variable | Description | Example |
| --- | --- | --- |
| `APP_MODE` | `voice` for full receptionist, `echo` for local WebRTC audio echo check | `voice` |
| `STT_PROVIDER` | Speech-to-text provider (`groq` or `deepgram`) | `groq` |
| `LLM_PROVIDER` | LLM provider (`groq`, `gemini`, or `openai`) | `groq` |
| `TTS_PROVIDER` | Text-to-speech provider (`cartesia`) | `cartesia` |
| `LLM_MAIN_MODEL` | Primary conversational/tool model | `openai/gpt-oss-120b` |
| `LLM_FAST_MODEL` | Fast routing/simple-turn model | `qwen/qwen3.8-27b` |
| `LLM_API_KEY` | API key for Groq / OpenAI-compatible provider (if used) | *(set in `.env`)* |
| `GEMINI_API_KEY` | Gemini API key (if `LLM_PROVIDER=gemini` or Gemini embeddings) | *(set in `.env`)* |
| `DEEPGRAM_API_KEY` | Deepgram API key (if `STT_PROVIDER=deepgram`) | *(set in `.env`)* |
| `CARTESIA_API_KEY` | Cartesia TTS API key | *(set in `.env`)* |
| `CARTESIA_VOICE_ID` | Optional custom Cartesia voice ID | *(optional)* |
| `DATABASE_URL` | SQLAlchemy database URL | `sqlite:///./hospicare.db` |
| `KB_MIN_SCORE` | Minimum grounding similarity score for KB answers | `0.55` |
| `TOOL_TIMEOUT_SEC` | Timeout in seconds for MCP tool calls | `4` |
| `HANDOFF_TIMEOUT_SEC` | Seconds before unanswered handoff creates a callback | `15` |
| `TIMEZONE` | Hospital local timezone | `Asia/Kolkata` |

### 4. Seed the hospital database

```bash
python -m scripts.seed
```

Seeds 7 hospital departments, 8 doctors with multi-window schedules, leave dates, holidays, sample patients, and sample appointments into `hospicare.db`.

---

## Running the Application

### Start the Voice Receptionist & Web Server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 7860
```

Once running, open:

- **Voice Call Desk:** `http://127.0.0.1:7860/`
- **Appointments Dashboard:** `http://127.0.0.1:7860/appointments`
- **Operator Console:** `http://127.0.0.1:7860/operator`
- **Health Check:** `http://127.0.0.1:7860/health`

### Run the Streamlit Analytics Dashboard (Optional)

```bash
streamlit run dashboard/app.py
```

---

## Testing & Verification

Run the full unit, API, MCP, and simulated caller test suite:

```bash
pytest -v
```

Run the 12-scenario simulated caller suite directly (writes summary output to `reports/test_results.json`):

```bash
python -m tests.sim.run_all
```

Verify all 13 MCP hospital tools over stdio:

```bash
python -m scripts.verify_mcp
```

---

## Deployment Notes

For containerized deployment (see `Dockerfile`), pass secrets via environment/secret manager (`GEMINI_API_KEY`, `DEEPGRAM_API_KEY`, `CARTESIA_API_KEY`, `LLM_API_KEY`) rather than baking `.env` into images.
