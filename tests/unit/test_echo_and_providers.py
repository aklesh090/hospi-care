"""P1 unit tests: config, provider interfaces, FastAPI health/page, and echo barge-in."""

import asyncio
import pytest
from fastapi.testclient import TestClient

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from app.agent.echo_bot import EchoProcessor
from app.config import Settings
from app.main import app
from app.providers.db import create_db_engine
from app.providers.llm import GeminiLLMProvider, OpenAICompatibleLLMProvider, get_llm_provider
from app.providers.stt import DeepgramSTTProvider, get_stt_provider
from app.providers.tts import CartesiaTTSProvider, get_tts_provider


class _FrameCollector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


def test_provider_factories_swap_via_settings():
    cfg = Settings(
        gemini_api_key="g-key",
        deepgram_api_key="d-key",
        cartesia_api_key="c-key",
        stt_provider="deepgram",
        llm_provider="gemini",
        tts_provider="cartesia",
        database_url="sqlite:///:memory:",
    )
    assert isinstance(get_stt_provider(cfg), DeepgramSTTProvider)
    assert isinstance(get_llm_provider(cfg), GeminiLLMProvider)
    assert isinstance(get_tts_provider(cfg), CartesiaTTSProvider)

    groq_cfg = Settings(
        llm_provider="groq",
        llm_api_key="gsk-test",
        llm_main_model="llama-3.3-70b-versatile",
    )
    assert isinstance(get_llm_provider(groq_cfg), OpenAICompatibleLLMProvider)
    engine = create_db_engine(cfg.database_url)
    assert engine.url.drivername == "sqlite"
    assert engine.url.database == ":memory:"

    bad = Settings(stt_provider="unknown")
    with pytest.raises(ValueError, match="Unsupported STT_PROVIDER"):
        get_stt_provider(bad)


def test_fastapi_serves_health_and_call_page():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    page = client.get("/")
    assert page.status_code == 200
    assert "Call Hospicare" in page.text


@pytest.mark.asyncio
async def test_echo_processor_echoes_and_interrupts_on_barge_in():
    echo = EchoProcessor(pre_roll_frames=2)
    collector = _FrameCollector()

    pipeline = Pipeline([echo, collector])
    task = PipelineTask(pipeline)
    runner = PipelineRunner(handle_sigint=False)

    chunk = b"\x01\x00" * 160  # 10ms of 16kHz mono 16-bit PCM
    in_frame = InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1)

    async def feed_frames():
        await asyncio.sleep(0.05)
        await task.queue_frames(
            [
                VADUserStartedSpeakingFrame(),
                in_frame,
                VADUserStoppedSpeakingFrame(),
            ]
        )
        await asyncio.sleep(0.05)
        # Barge in while echo is playing
        await task.queue_frames([VADUserStartedSpeakingFrame(), EndFrame()])

    feeder = asyncio.create_task(feed_frames())
    await runner.run(task)
    await feeder

    out_audio = [f for f in collector.frames if isinstance(f, OutputAudioRawFrame)]
    assert len(out_audio) == 1
    assert out_audio[0].audio == chunk

    interruptions = [f for f in collector.frames if isinstance(f, InterruptionFrame)]
    assert len(interruptions) == 1
    assert echo.interruption_count == 1


@pytest.mark.asyncio
async def test_webrtc_offer_returns_answer_and_starts_echo_pipeline(monkeypatch):
    from aiortc import RTCPeerConnection
    from httpx import ASGITransport, AsyncClient
    from app.config import get_settings
    from app.main import _active_bot_tasks, small_webrtc_handler

    monkeypatch.setenv("APP_MODE", "echo")
    get_settings.cache_clear()

    pc = RTCPeerConnection()
    pc.createDataChannel("chat")
    pc.addTransceiver("audio", direction="sendrecv")
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/offer", json={"sdp": offer.sdp, "type": offer.type})
            assert resp.status_code == 200
            data = resp.json()
            assert data["type"] == "answer"
            assert data["pc_id"]
            assert "v=0" in data["sdp"]
            await asyncio.sleep(0.05)
    finally:
        await small_webrtc_handler.close()
        for t in list(_active_bot_tasks):
            t.cancel()
        if _active_bot_tasks:
            await asyncio.gather(*_active_bot_tasks, return_exceptions=True)
        await pc.close()
        get_settings.cache_clear()
