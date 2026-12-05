"""Scenario 06: Barge-in mid-sentence -> TTS/audio playback stops immediately via InterruptionFrame."""

import asyncio
import time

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
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from app.agent.echo_bot import EchoProcessor
from tests.sim.runner import ScenarioResult


class _EventCollector(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


async def run() -> ScenarioResult:
    t0 = time.perf_counter()
    echo = EchoProcessor(pre_roll_frames=2)
    collector = _EventCollector()
    pipeline = Pipeline([echo, collector])
    worker = PipelineWorker(pipeline)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    chunk = b"\x01\x00" * 160

    async def drive():
        await asyncio.sleep(0.03)
        await worker.queue_frames(
            [
                VADUserStartedSpeakingFrame(),
                InputAudioRawFrame(audio=chunk, sample_rate=16000, num_channels=1),
                VADUserStoppedSpeakingFrame(),
            ]
        )
        await asyncio.sleep(0.03)
        await worker.queue_frames([VADUserStartedSpeakingFrame(), EndFrame()])

    feeder = asyncio.create_task(drive())
    await runner.run()
    await feeder

    latency_ms = (time.perf_counter() - t0) * 1000.0
    interrupts = [f for f in collector.frames if isinstance(f, InterruptionFrame)]
    out_audio = [f for f in collector.frames if isinstance(f, OutputAudioRawFrame)]
    ok = len(interrupts) == 1 and len(out_audio) == 1 and echo.interruption_count == 1
    return ScenarioResult(
        id="06",
        name="Barge-in mid-sentence stops playback",
        passed=ok,
        reason="InterruptionFrame emitted immediately on barge-in" if ok else "No InterruptionFrame emitted",
        outcome="resolved" if ok else "failed",
        resolution_type="barge_in_interruption",
        turns=1,
        latencies_ms=[latency_ms],
    )


if __name__ == "__main__":
    print(asyncio.run(run()))
