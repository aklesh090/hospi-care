"""STT provider interface and implementations (swappable via .env STT_PROVIDER)."""

from abc import ABC, abstractmethod
from typing import Any

from app.config import Settings, get_settings

HOSPITAL_KEYTERMS = [
    "Hospicare",
    "Dr. Anil Mehta",
    "Dr. Priya Shah",
    "Dr. Rohan Kulkarni",
    "Dr. Sneha Iyer",
    "Dr. Farhan Qureshi",
    "Dr. Kavita Rao",
    "Dr. Vikram Desai",
    "Dr. Neha Joshi",
    "Pediatrics",
    "Cardiology",
    "Orthopedics",
    "Gynecology",
    "Dermatology",
    "ENT",
    "OPD",
    "appointment",
    "reschedule",
    "cancel",
    "headache",
    "fever",
    "bukhar",
    "dard",
]


class STTProvider(ABC):
    """Abstract interface for streaming Speech-to-Text providers."""

    @abstractmethod
    def build_pipecat_service(self) -> Any:
        """Return a configured Pipecat STT service processor."""


class DeepgramSTTProvider(STTProvider):
    """Deepgram Nova-3 streaming STT provider tuned for English / Indian English."""

    def __init__(
        self,
        api_key: str,
        model: str = "nova-3",
        language: str = "en",
        language_hint: list[str] | None = None,
    ):
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when STT_PROVIDER=deepgram")
        self.api_key = api_key
        self.model = model
        self.language = language
        self.language_hint = language_hint

    def build_pipecat_service(self) -> Any:
        from pipecat.services.deepgram.stt import DeepgramSTTService, DeepgramSTTSettings

        settings_kwargs: dict[str, Any] = {
            "model": self.model,
            "language": self.language,
            "keyterm": HOSPITAL_KEYTERMS,
            "smart_format": True,
            "interim_results": True,
            "punctuate": True,
            "numerals": True,
            "endpointing": 400,
        }
        if self.language == "multi" and self.language_hint:
            settings_kwargs["language_hint"] = self.language_hint

        return DeepgramSTTService(
            api_key=self.api_key,
            sample_rate=16000,
            settings=DeepgramSTTSettings(**settings_kwargs),
        )


class GroqSTTProvider(STTProvider):
    """Groq Whisper-large-v3-turbo STT provider tuned for Indian English & Indian names."""

    DEFAULT_PROMPT = (
        "Hospicare Multispeciality Hospital, Dr. Anil Mehta, Dr. Priya Shah, "
        "Dr. Rohan Kulkarni, Dr. Sneha Iyer, Dr. Farhan Qureshi, Dr. Kavita Rao, "
        "Dr. Vikram Desai, Dr. Neha Joshi, Aarav Sharma, Cardiology, Pediatrics, "
        "Orthopedics, Gynecology, Dermatology, ENT, appointment, reschedule, cancel."
    )

    def __init__(self, api_key: str, model: str = "whisper-large-v3-turbo"):
        if not api_key:
            raise ValueError("LLM_API_KEY (Groq key) is required when STT_PROVIDER=groq")
        self.api_key = api_key
        self.model = model

    def build_pipecat_service(self) -> Any:
        from pipecat.services.groq.stt import GroqSTTService
        from pipecat.transcriptions.language import Language

        return GroqSTTService(
            api_key=self.api_key,
            settings=GroqSTTService.Settings(
                model=self.model,
                language=Language.EN,
                prompt=self.DEFAULT_PROMPT,
            ),
        )


def get_stt_provider(settings: Settings | None = None) -> STTProvider:
    """Factory returning the configured STT provider from .env."""
    cfg = settings or get_settings()
    provider = cfg.stt_provider.strip().lower()
    if provider == "deepgram":
        return DeepgramSTTProvider(api_key=cfg.deepgram_api_key)
    if provider == "groq":
        return GroqSTTProvider(api_key=cfg.llm_api_key)
    raise ValueError(f"Unsupported STT_PROVIDER: {cfg.stt_provider}")
