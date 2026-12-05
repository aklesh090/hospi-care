"""Full Pipecat voice receptionist pipeline (SmallWebRTC -> Deepgram -> Gemini -> Cartesia)."""

import asyncio
from datetime import datetime
import re
import time
from typing import Any
from zoneinfo import ZoneInfo

from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndTaskFrame,
    Frame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    OutputTransportMessageUrgentFrame,
    TTSSpeakFrame,
    TextFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, FunctionCallResultProperties
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_start import VADUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from app.agent.handoff import (
    build_handoff_summary,
    execute_handoff_with_timeout,
    is_human_handoff_request,
    update_session_from_user_text,
)
from app.agent.mcp_client import MCPAgentClient
from app.agent.prompts import build_static_system_prompt, build_turn_context_note
from app.agent.response_guard import (
    EMERGENCY_RESPONSE,
    ResponseGuardProcessor,
    is_emergency_text,
)
from app.agent.router import select_model_for_turn
from app.config import get_settings
from app.metrics import MetricsLogger
from app.providers.llm import get_llm_provider
from app.providers.stt import get_stt_provider
from app.providers.tts import get_tts_provider
from app.session import CallSession
from hospital_api.service import mask_phone, normalize_phone

FILLER_PHRASES = {
    "check_availability": "One moment, checking the doctor's schedule.",
    "find_doctors": "One moment, checking our doctor directory.",
    "get_doctor_schedule": "One moment, checking the schedule.",
    "book_appointment": "One moment, confirming your appointment slot.",
    "reschedule_appointment": "One moment, updating your appointment.",
    "cancel_appointment": "One moment, processing your cancellation.",
    "list_my_appointments": "One moment, checking your appointments.",
    "search_kb": "One moment, checking hospital information.",
}


_AGE_WORD_RE = re.compile(
    r"\b(\d+|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|years?|yrs?|saal)\b",
    re.IGNORECASE,
)


def _caller_mentioned_age(session: CallSession) -> bool:
    """Return True if the caller actually gave an age or number in the call so far."""
    if session.caller_age is not None or session.verified_patient_age is not None:
        return True
    return any(_AGE_WORD_RE.search(turn.get("text", "")) for turn in session.turns_history if turn.get("role") == "user")


def _is_bot_acoustic_echo(user_text: str, turn_state: dict[str, Any]) -> bool:
    """Return True if a transcription right during/after TTS matches the bot's own spoken output."""
    last_bot = (turn_state.get("last_bot_text") or "").strip().lower()
    if not last_bot:
        return False
    in_echo_window = bool(turn_state.get("bot_speaking")) or (
        (time.perf_counter() - float(turn_state.get("bot_stopped_ts", 0.0))) < 1.2
    )
    if not in_echo_window:
        return False

    u_clean = re.sub(r"[^a-z0-9\s]", " ", user_text.lower()).strip()
    b_clean = re.sub(r"[^a-z0-9\s]", " ", last_bot).strip()
    u_tokens = u_clean.split()
    b_tokens = set(b_clean.split())
    if len(u_tokens) < 2 or not b_tokens:
        return False
    if u_clean in b_clean:
        return True
    overlap = sum(1 for t in u_tokens if t in b_tokens) / len(u_tokens)
    return overlap >= 0.85


def _format_slot_label(iso_slot: str | None) -> str:
    """Format ISO slot YYYY-MM-DDTHH:MM into an exact spoken day/date/time label."""
    if not iso_slot:
        return ""
    try:
        dt = datetime.fromisoformat(iso_slot)
        day = str(dt.day)
        time_txt = dt.strftime("%I:%M %p").lstrip("0")
        return f"{dt.strftime('%A')}, {day} {dt.strftime('%B')} at {time_txt}"
    except ValueError:
        return iso_slot


def _compact_tool_result(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Shrink bulky tool payloads to keep LLM prompts fast and within Groq TPM limits."""
    if not isinstance(result, dict):
        return result
    data = result.get("data")
    if not isinstance(data, dict):
        return result
    out = dict(result)
    compact_data = dict(data)
    if tool_name == "find_doctors" and isinstance(compact_data.get("doctors"), list):
        compact_data["doctors"] = [
            {"id": d.get("id"), "name": d.get("name"), "department": d.get("department"), "fee_rupees": d.get("fee")}
            for d in compact_data["doctors"][:4]
            if isinstance(d, dict)
        ]
    elif tool_name == "check_availability":
        for key in ("available_slots", "next_3_slots"):
            if isinstance(compact_data.get(key), list):
                compact_data[key] = [
                    {
                        "slot_start": s.get("slot_start"),
                        "spoken_time": _format_slot_label(s.get("slot_start")),
                    }
                    for s in compact_data[key][:3]
                    if isinstance(s, dict)
                ]
    elif tool_name in ("book_appointment", "reschedule_appointment", "cancel_appointment") and result.get("status") == "ok":
        if compact_data.get("slot_start"):
            compact_data["spoken_time"] = _format_slot_label(compact_data.get("slot_start"))
        compact_data["next_action"] = (
            "Call end_call(closing_message=...) now stating doctor, spoken_time, fee, appointment_id, and goodbye."
        )
    elif result.get("status") == "ok" and isinstance(compact_data.get("suggested_slot"), dict):
        sug = dict(compact_data["suggested_slot"])
        sug["spoken_time"] = _format_slot_label(sug.get("slot_start"))
        compact_data["suggested_slot"] = sug
        compact_data["next_action"] = (
            "Offer ONLY suggested_slot (doctor_name, spoken_time, fee in rupees) and ask 'Shall I book this?'."
        )
    out["data"] = compact_data
    return out


_SKIP_PREFETCH_RE = re.compile(
    r"\b(cancel|reschedule|status|my\s+appointment|hours|timing|parking|insurance|report)\b",
    re.IGNORECASE,
)


async def _prefetch_slot_for_verified_caller(
    mcp_client: MCPAgentClient,
    session: CallSession,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Attach earliest matching doctor slot when caller already stated symptoms or doctor."""
    problem = (session.caller_problem or "").strip()
    if not problem or _SKIP_PREFETCH_RE.search(problem) or result.get("status") != "ok":
        return result
    try:
        doc_res = await mcp_client.call_tool("find_doctors", {"department": problem}, session=session)
        docs = (doc_res.get("data") or {}).get("doctors") or []
        if not docs:
            doc_res = await mcp_client.call_tool("find_doctors", {"name": problem}, session=session)
            docs = (doc_res.get("data") or {}).get("doctors") or []
        if not docs:
            return result
        top_doc = docs[0]
        tz = ZoneInfo(get_settings().timezone)
        today_str = datetime.now(tz).strftime("%Y-%m-%d")
        avail_res = await mcp_client.call_tool(
            "check_availability",
            {"doctor_id": top_doc["id"], "date": today_str},
            session=session,
        )
        avail_data = avail_res.get("data") or {}
        slots = avail_data.get("available_slots") or avail_data.get("next_3_slots") or []
        if not slots:
            return result
        first_slot = slots[0]
        enriched = dict(result)
        data = dict(enriched.get("data") or {})
        data["suggested_slot"] = {
            "doctor_id": top_doc["id"],
            "doctor_name": top_doc["name"],
            "department": top_doc["department"],
            "fee": top_doc["fee"],
            "slot_start": first_slot.get("slot_start"),
            "slot_end": first_slot.get("slot_end"),
        }
        enriched["data"] = data
        return enriched
    except Exception as exc:
        logger.debug(f"Slot prefetch skipped: {exc}")
        return result


async def _proactive_verify_and_prefetch(
    mcp_client: MCPAgentClient,
    session: CallSession,
    context: LLMContext,
) -> None:
    """Verify/register caller and prefetch matching slot in Python right after name+age are collected."""
    if (
        session.verified_patient_id is not None
        or session.verify_locked
        or not session.caller_name
        or session.caller_age is None
    ):
        return
    call_args = {"name": session.caller_name, "age": session.caller_age}
    res = await mcp_client.call_tool("verify_patient", call_args, session=session)
    if res.get("code") == "PATIENT_NOT_FOUND":
        res = await mcp_client.call_tool("register_patient", call_args, session=session)
    if res.get("status") == "ok":
        res = await _prefetch_slot_for_verified_caller(mcp_client, session, res)
        compact = _compact_tool_result("verify_patient", res)
        data = compact.get("data") or {}
        sug = data.get("suggested_slot")
        if isinstance(sug, dict):
            note = (
                f"[System state: Caller {data.get('name', session.caller_name)} (age {data.get('age', session.caller_age)}) "
                f"is already verified. Earliest matching slot: {sug.get('doctor_name')} ({sug.get('department')}, "
                f"doctor_id={sug.get('doctor_id')}), {sug.get('spoken_time')}, fee {sug.get('fee')} rupees, "
                f"slot_start={sug.get('slot_start')}. Do NOT call verify_patient, find_doctors, or book_appointment yet: "
                "state the doctor, day/time, and fee in one short sentence and ask 'Shall I book this?' first, then wait for explicit yes.]"
            )
        else:
            note = (
                f"[System state: Caller {data.get('name', session.caller_name)} (age {data.get('age', session.caller_age)}) "
                "is already verified in backend. Do NOT call verify_patient again; ask which department, doctor, or help they need.]"
            )
        context.add_message({"role": "system", "content": note})
    elif res.get("code") == "INVALID_CREDENTIALS":
        rem = (res.get("data") or {}).get("remaining_attempts", 0)
        context.add_message(
            {
                "role": "system",
                "content": f"[System state: Age check did not match existing patient record ({rem} attempts left). Politely re-ask age.]",
            }
        )
    elif res.get("code") == "VERIFICATION_LOCKED":
        context.add_message(
            {
                "role": "system",
                "content": "[System state: Verification locked after 3 failed attempts. Offer human transfer and call request_human_handoff if caller agrees.]",
            }
        )


class EmergencyAndTurnGate(FrameProcessor):
    """Filters bot echo, detects emergency symptoms in TranscriptionFrame (S6), and resets turn state."""

    def __init__(
        self,
        session: CallSession,
        turn_tool_results: list[tuple[str, dict[str, Any]]],
        turn_state: dict[str, Any] | None = None,
        on_user_text=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._session = session
        self._turn_tool_results = turn_tool_results
        self._turn_state = turn_state if turn_state is not None else {}
        self._on_user_text = on_user_text

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.text.strip():
            if self._turn_state.get("closing"):
                logger.debug(f"Ignored post-closing transcript: {frame.text!r}")
                return
            if (
                self._session.turn_no == 0
                and (time.perf_counter() - float(self._turn_state.get("call_start_ts", 0.0))) < 3.0
                and re.sub(r"[^a-z]+", "", frame.text.lower()) in {"thankyou", "thanks", "thanksforwatching", "you"}
            ):
                logger.debug(f"Suppressed Whisper startup hallucination: {frame.text!r}")
                return
            if _is_bot_acoustic_echo(frame.text, self._turn_state):
                logger.debug(f"Suppressed bot acoustic echo transcript: {frame.text!r}")
                return
            self._turn_tool_results.clear()
            self._session.turn_no += 1
            update_session_from_user_text(
                self._session,
                frame.text,
                last_bot_text=self._turn_state.get("last_bot_text", ""),
            )
            if is_emergency_text(frame.text):
                self._session.record_caller_info(
                    handoff_reason="Emergency symptoms reported on call",
                    problem=frame.text,
                )
                logger.warning(f"Emergency keyword triggered in call {self._session.call_id}")
                await self.push_frame(TTSSpeakFrame(text=EMERGENCY_RESPONSE), FrameDirection.DOWNSTREAM)
                return
            if self._on_user_text is not None:
                res = self._on_user_text()
                if asyncio.iscoroutine(res):
                    await res
        await self.push_frame(frame, direction)


class TranscriptStatusObserver(BaseObserver):
    """Forwards clean real-time captions/status events and records per-turn latency metrics."""

    def __init__(
        self,
        transport: SmallWebRTCTransport,
        session: CallSession,
        metrics_logger: MetricsLogger,
        stt_processor: FrameProcessor,
        gate_processor: FrameProcessor,
        guard_processor: FrameProcessor,
        turn_state: dict[str, Any],
        turn_tool_results: list[tuple[str, dict[str, Any]]] | None = None,
    ):
        super().__init__()
        self._transport = transport
        self._session = session
        self._metrics = metrics_logger
        self._stt = stt_processor
        self._gate = gate_processor
        self._guard = guard_processor
        self._turn_state = turn_state
        self._turn_tool_results = turn_tool_results if turn_tool_results is not None else []
        self._seen_frames: set[int] = set()
        self._eou_ts: float | None = None
        self._user_start_ts: float | None = None
        self._last_user_text: str = ""
        self._last_agent_text: str = ""
        self._last_interim_text: str = ""
        self._llm_first_token_ms: float = 0.0
        self.closing_pending: bool = False
        self.closing_message: str = ""
        self._worker: PipelineWorker | None = None

    def attach_worker(self, worker: PipelineWorker) -> None:
        self._worker = worker

    async def _finish_call_after_audio(self, out: FrameProcessor, closing_msg: str) -> None:
        await asyncio.sleep(0.5)
        await out.queue_frame(
            OutputTransportMessageUrgentFrame(
                message={"type": "call_ended", "message": closing_msg}
            )
        )
        await asyncio.sleep(0.6)
        if self._worker is not None:
            await self._worker.stop_when_done()

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if isinstance(frame, TranscriptionFrame) and data.source is not self._gate:
            return
        if isinstance(frame, InterimTranscriptionFrame) and data.source is not self._stt:
            return
        if id(frame) in self._seen_frames:
            return
        self._seen_frames.add(id(frame))

        out = self._transport.output()
        now = time.perf_counter()

        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_start_ts = now
            await out.queue_frame(
                OutputTransportMessageUrgentFrame(message={"type": "status", "status": "listening"})
            )
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._eou_ts = now
            await out.queue_frame(
                OutputTransportMessageUrgentFrame(message={"type": "status", "status": "thinking"})
            )
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._turn_state["bot_speaking"] = True
            eou_ms = ((now - self._eou_ts) * 1000.0) if self._eou_ts else 0.0
            stt_sec = max(0.0, (self._eou_ts - self._user_start_ts)) if (self._eou_ts and self._user_start_ts) else 0.0
            if self._last_user_text or self._last_agent_text:
                self._metrics.log_turn(
                    call_id=self._session.call_id,
                    turn_no=max(1, self._session.turn_no),
                    user_text=self._last_user_text,
                    agent_text=self._last_agent_text,
                    model=get_settings().llm_main_model,
                    llm_first_token_ms=self._llm_first_token_ms,
                    eou_to_first_audio_ms=eou_ms,
                    tts_chars=len(self._last_agent_text),
                    stt_sec=stt_sec,
                )
                self._last_user_text = ""
                self._last_agent_text = ""
                self._llm_first_token_ms = 0.0
            await out.queue_frame(
                OutputTransportMessageUrgentFrame(message={"type": "status", "status": "speaking"})
            )
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._turn_state["bot_speaking"] = False
            self._turn_state["bot_stopped_ts"] = now
            await out.queue_frame(
                OutputTransportMessageUrgentFrame(message={"type": "status", "status": "listening"})
            )
            if self.closing_pending:
                self.closing_pending = False
                asyncio.create_task(self._finish_call_after_audio(out, self.closing_message))
        elif isinstance(frame, InterimTranscriptionFrame) and data.source is self._stt:
            text = frame.text.strip()
            if text and text != self._last_interim_text and not _is_bot_acoustic_echo(text, self._turn_state):
                self._last_interim_text = text
                await out.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message={"type": "caption", "role": "user", "text": text, "final": False}
                    )
                )
        elif isinstance(frame, TranscriptionFrame) and data.source is self._gate:
            text = frame.text.strip()
            if text:
                self._last_interim_text = ""
                self._last_user_text = (self._last_user_text + " " + text).strip()
                await out.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message={"type": "caption", "role": "user", "text": text, "final": True}
                    )
                )
        elif isinstance(frame, TextFrame) and data.source is self._guard:
            text = frame.text.strip()
            if text:
                self._turn_state["last_bot_text"] = text
                if self._eou_ts and self._llm_first_token_ms == 0.0:
                    self._llm_first_token_ms = (now - self._eou_ts) * 1000.0
                self._last_agent_text = (self._last_agent_text + " " + text).strip()
                if (
                    not self.closing_pending
                    and not text.endswith("?")
                    and any(
                        t in ("book_appointment", "reschedule_appointment", "cancel_appointment")
                        and isinstance(r, dict)
                        and r.get("status") == "ok"
                        for t, r in self._turn_tool_results
                    )
                    and re.search(r"\b(confirmed|booked|rescheduled|cancell?ed)\b", text, re.I)
                    and re.search(
                        r"\b(goodbye|bye|good day|great day|healthy day|pleasant day|take care|thank you)\b",
                        text,
                        re.I,
                    )
                ):
                    self.closing_pending = True
                    self.closing_message = text
                    self._turn_state["closing"] = True
                await out.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message={"type": "caption", "role": "agent", "text": text, "final": True}
                    )
                )
        elif isinstance(frame, TTSSpeakFrame) and frame.append_to_context:
            text = frame.text.strip()
            if text:
                self._turn_state["last_bot_text"] = text
                await out.queue_frame(
                    OutputTransportMessageUrgentFrame(
                        message={"type": "caption", "role": "agent", "text": text, "final": True}
                    )
                )


async def run_voice_bot(
    webrtc_connection: SmallWebRTCConnection,
    *,
    caller_phone: str | None = None,
) -> None:
    """Run the full Hospicare AI voice receptionist pipeline for one WebRTC call."""
    settings = get_settings()
    recorded_phone = normalize_phone(caller_phone or "")
    if len(recorded_phone) < 10:
        recorded_phone = f"98{str(int(time.time() * 1000))[-8:]}"
    session = CallSession(caller_phone=recorded_phone)
    metrics_logger = MetricsLogger()
    metrics_logger.start_call(session.call_id)
    turn_tool_results: list[tuple[str, dict[str, Any]]] = []

    logger.info(
        f"Starting voice receptionist call_id={session.call_id} "
        f"caller={mask_phone(recorded_phone)} pc_id={webrtc_connection.pc_id}"
    )

    async with MCPAgentClient() as mcp_client:
        tools_schema = mcp_client.to_pipecat_tools_schema(compact=True)
        tools_schema.standard_tools.append(
            FunctionSchema(
                name="end_call",
                description="Speak warm closing statement with appointment details and end call.",
                properties={"closing_message": {"type": "string"}},
                required=["closing_message"],
            )
        )
        system_prompt = build_static_system_prompt()

        transport = SmallWebRTCTransport(
            webrtc_connection=webrtc_connection,
            params=TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=24000,
                audio_in_channels=1,
                audio_out_channels=1,
            ),
        )

        stt = get_stt_provider(settings).build_pipecat_service()
        llm = get_llm_provider(settings, use_fast=False).build_pipecat_service(
            system_instruction=system_prompt
        )
        tts = get_tts_provider(settings).build_pipecat_service()

        context = LLMContext(
            messages=[
                {
                    "role": "system",
                    "content": build_turn_context_note(caller_phone_masked=mask_phone(recorded_phone)),
                },
            ],
            tools=tools_schema,
        )
        use_dual_groq_stage = (
            settings.llm_provider.strip().lower() == "groq"
            and "gpt-oss" in settings.llm_main_model.lower()
        )
        if use_dual_groq_stage:
            llm._settings.model = "qwen/qwen3.8-27b"
            llm.set_full_model_name("qwen/qwen3.8-27b")

        def sync_groq_stage_model() -> None:
            if not use_dual_groq_stage:
                return
            target = (
                settings.llm_main_model
                if (session.verified_patient_id is not None or _caller_mentioned_age(session))
                else "qwen/qwen3.8-27b"
            )
            if llm._settings.model != target:
                llm._settings.model = target
                llm.set_full_model_name(target)
                logger.info(f"Switched active Groq voice model -> {target}")
        async def on_user_turn_ready() -> None:
            await _proactive_verify_and_prefetch(mcp_client, session, context)
            sync_groq_stage_model()

        context_aggregator = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=SileroVADAnalyzer(
                    sample_rate=16000,
                    params=VADParams(confidence=0.55, start_secs=0.22, stop_secs=0.3, min_volume=0.28),
                ),
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy()],
                    stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.1, wait_for_transcript=True)],
                ),
            ),
        )

        async def handle_mcp_tool(params: FunctionCallParams):
            filler = FILLER_PHRASES.get(params.function_name)
            filler_task: asyncio.Task[Any] | None = None
            if filler:
                async def _delayed_filler(msg: str):
                    await asyncio.sleep(0.45)
                    await params.llm.push_frame(TTSSpeakFrame(text=msg, append_to_context=False))

                filler_task = asyncio.create_task(_delayed_filler(filler))

            try:
                if params.function_name in ("verify_patient", "register_patient") and not _caller_mentioned_age(session):
                    result = {
                        "status": "error",
                        "code": "AGE_NOT_PROVIDED_YET",
                        "data": {
                            "message": "Caller has not stated their age yet. Ask 'Thank you. How old are you?' and wait for their reply."
                        },
                    }
                elif params.function_name == "request_human_handoff":
                    args = dict(params.arguments or {})
                    reason = (args.get("reason") or session.handoff_reason or "Caller escalated to operator").strip()
                    patient_name = (args.get("patient_name") or session.verified_patient_name or session.caller_name or "").strip()
                    patient_age = args.get("patient_age") if args.get("patient_age") is not None else (
                        session.verified_patient_age if session.verified_patient_age is not None else session.caller_age
                    )
                    problem_description = (args.get("problem_description") or session.caller_problem or "").strip()
                    summary = (args.get("summary") or "").strip() or build_handoff_summary(
                        session,
                        reason,
                        patient_name=patient_name,
                        patient_age=patient_age,
                        problem_description=problem_description,
                    )
                    h_out = await execute_handoff_with_timeout(
                        mcp_client,
                        session,
                        summary,
                        reason=reason,
                        patient_name=patient_name,
                        patient_age=patient_age,
                        problem_description=problem_description,
                    )
                    result = {"status": "ok", "code": "HANDOFF_RESOLVED", "data": h_out}
                else:
                    call_args = dict(params.arguments or {})
                    if params.function_name in ("verify_patient", "register_patient"):
                        if not call_args.get("name") and session.caller_name:
                            call_args["name"] = session.caller_name
                        if session.caller_age is not None:
                            call_args["age"] = session.caller_age
                    result = await mcp_client.call_tool(
                        params.function_name,
                        call_args,
                        session=session,
                    )
                    if (
                        params.function_name == "verify_patient"
                        and result.get("code") == "PATIENT_NOT_FOUND"
                        and call_args.get("name")
                        and call_args.get("age") is not None
                    ):
                        result = await mcp_client.call_tool(
                            "register_patient",
                            call_args,
                            session=session,
                        )
                    if params.function_name in ("verify_patient", "register_patient"):
                        result = await _prefetch_slot_for_verified_caller(mcp_client, session, result)
                    result = _compact_tool_result(params.function_name, result)
            finally:
                if filler_task and not filler_task.done():
                    filler_task.cancel()
            turn_tool_results.append((params.function_name, result))
            await params.result_callback(result)

        turn_state: dict[str, Any] = {
            "bot_speaking": False,
            "bot_stopped_ts": 0.0,
            "last_bot_text": "",
            "call_start_ts": time.perf_counter(),
            "closing": False,
        }
        gate = EmergencyAndTurnGate(
            session=session,
            turn_tool_results=turn_tool_results,
            turn_state=turn_state,
            on_user_text=on_user_turn_ready,
        )
        guard = ResponseGuardProcessor(turn_tool_results_getter=lambda: turn_tool_results)
        observer = TranscriptStatusObserver(
            transport, session, metrics_logger, stt, gate, guard, turn_state, turn_tool_results
        )

        async def handle_end_call(params: FunctionCallParams):
            closing_msg = (
                (params.arguments or {}).get("closing_message")
                or "Thank you for calling Hospicare Hospital. Take care and goodbye."
            ).strip()
            observer.closing_pending = True
            observer.closing_message = closing_msg
            turn_state["closing"] = True
            session.outcome = session.outcome or "resolved"
            already_buffered = "".join(guard._buffer)
            recent_bot = f"{turn_state.get('last_bot_text', '')} {already_buffered}"
            norm_recent = re.sub(r"[^a-z0-9]+", " ", recent_bot.lower()).strip()
            norm_closing = re.sub(r"[^a-z0-9]+", " ", closing_msg.lower()).strip()
            already_spoken = bool(
                norm_closing and (norm_closing in norm_recent or (norm_recent and norm_recent in norm_closing))
            )
            if already_spoken and not turn_state.get("bot_speaking") and not already_buffered.strip():
                observer.closing_pending = False
                asyncio.create_task(observer._finish_call_after_audio(transport.output(), closing_msg))
            elif not already_spoken:
                await params.llm.push_frame(TTSSpeakFrame(text=closing_msg))
            await params.result_callback(
                {"status": "ok", "ending_call": True},
                properties=FunctionCallResultProperties(run_llm=False),
            )

        llm.register_function("end_call", handle_end_call)
        llm.register_function(None, handle_mcp_tool)

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                gate,
                context_aggregator.user(),
                llm,
                guard,
                tts,
                transport.output(),
                context_aggregator.assistant(),
            ]
        )

        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=16000,
                audio_out_sample_rate=24000,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
            observers=[observer],
        )
        observer.attach_worker(worker)

        greeted = False

        async def _send_greeting() -> None:
            nonlocal greeted
            if greeted:
                return
            greeted = True
            await worker.queue_frame(
                TTSSpeakFrame(text="Hello, Hospicare Hospital. How can I help you today?")
            )

        @worker.event_handler("on_pipeline_started")
        async def on_pipeline_started(_worker, _frame):
            if webrtc_connection.is_connected():
                await _send_greeting()

        @transport.event_handler("on_client_connected")
        async def on_client_connected(_transport, _client):
            await _send_greeting()

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(_transport, _client):
            logger.info(f"Voice call disconnected call_id={session.call_id}")
            await worker.cancel()

        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        try:
            await runner.run()
        finally:
            outcome = session.outcome or ("resolved" if session.turn_no > 0 else "abandoned")
            metrics_logger.finish_call(
                call_id=session.call_id,
                outcome=outcome,
                resolution_type=session.resolution_type,
                verified_patient_id=session.verified_patient_id,
            )
