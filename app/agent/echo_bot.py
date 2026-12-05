"""P1 Echo Bot pipeline using Pipecat SmallWebRTCTransport + SileroVAD + Interruption."""

from collections import deque
import time

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport


class EchoProcessor(FrameProcessor):
    """Records user speech between VAD start/stop and echoes it back.

    If the user starts speaking while the echo is playing back, pushes an
    InterruptionFrame downstream so SmallWebRTCOutputTransport drains its
    audio queue immediately.
    """

    def __init__(self, pre_roll_frames: int = 15, **kwargs):
        super().__init__(**kwargs)
        self._pre_roll: deque[InputAudioRawFrame] = deque(maxlen=pre_roll_frames)
        self._buffer: list[InputAudioRawFrame] = []
        self._user_speaking = False
        self._bot_speaking = False
        self.interruption_count = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking = True
            self._buffer = list(self._pre_roll)
            self._pre_roll.clear()

            if self._bot_speaking:
                self.interruption_count += 1
                self._bot_speaking = False
                logger.info("EchoBot: barge-in detected; pushing InterruptionFrame")
                await self.push_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(
                        message={"type": "status", "status": "interrupted", "ts": time.time()}
                    ),
                    FrameDirection.DOWNSTREAM,
                )

            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message={"type": "status", "status": "listening", "ts": time.time()}
                ),
                FrameDirection.DOWNSTREAM,
            )
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
            recorded = self._buffer
            self._buffer = []
            await self.push_frame(frame, direction)

            if recorded:
                self._bot_speaking = True
                await self.push_frame(
                    OutputTransportMessageUrgentFrame(
                        message={"type": "status", "status": "speaking", "ts": time.time()}
                    ),
                    FrameDirection.DOWNSTREAM,
                )
                for in_frame in recorded:
                    out_frame = OutputAudioRawFrame(
                        audio=in_frame.audio,
                        sample_rate=in_frame.sample_rate,
                        num_channels=in_frame.num_channels,
                    )
                    await self.push_frame(out_frame, FrameDirection.DOWNSTREAM)
            return

        if isinstance(frame, InputAudioRawFrame):
            if self._user_speaking:
                self._buffer.append(frame)
            else:
                self._pre_roll.append(frame)
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    message={"type": "status", "status": "idle", "ts": time.time()}
                ),
                FrameDirection.DOWNSTREAM,
            )

        await self.push_frame(frame, direction)


async def run_echo_bot(webrtc_connection: SmallWebRTCConnection) -> None:
    """Run the P1 browser echo bot pipeline for a single WebRTC peer."""
    logger.info(f"Starting P1 Echo Bot for pc_id={webrtc_connection.pc_id}")

    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_in_channels=1,
            audio_out_channels=1,
            audio_out_10ms_chunks=2,
        ),
    )

    vad = VADProcessor(
        vad_analyzer=SileroVADAnalyzer(
            sample_rate=16000,
            params=VADParams(start_secs=0.15, stop_secs=0.4, min_volume=0.5),
        )
    )
    echo = EchoProcessor()

    pipeline = Pipeline(
        [
            transport.input(),
            vad,
            echo,
            transport.output(),
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, client):
        logger.info(f"Echo Bot client connected: {client.pc_id}")
        await task.queue_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript",
                    "role": "system",
                    "text": "Echo Bot ready. Speak into your mic, then interrupt while I echo back.",
                }
            )
        )

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, client):
        logger.info(f"Echo Bot client disconnected: {client.pc_id}")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)
