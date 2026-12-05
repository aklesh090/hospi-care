"""TTS provider interface and implementations (swappable via .env TTS_PROVIDER)."""

from abc import ABC, abstractmethod
from typing import Any

from app.config import Settings, get_settings


class TTSProvider(ABC):
    """Abstract interface for streaming Text-to-Speech providers."""

    @abstractmethod
    def build_pipecat_service(self) -> Any:
        """Return a configured Pipecat TTS service processor."""


class CartesiaTTSProvider(TTSProvider):
    """Cartesia Sonic streaming TTS provider."""

    DEFAULT_VOICE_ID = "6c6e47ac-862e-45ed-9c18-4b5882baa605"  # Jocelyn - Receptionist

    def __init__(
        self,
        api_key: str,
        voice_id: str | None = None,
        model: str = "sonic-3",
        speed: float = 0.85,
    ):
        if not api_key:
            raise ValueError("CARTESIA_API_KEY is required when TTS_PROVIDER=cartesia")
        self.api_key = api_key
        self.voice_id = voice_id or self.DEFAULT_VOICE_ID
        self.model = model
        self.speed = speed

    def build_pipecat_service(self) -> Any:
        from pipecat.services.cartesia.tts import CartesiaTTSService, CartesiaTTSSettings, GenerationConfig
        from pipecat.services.tts_service import TextAggregationMode

        return CartesiaTTSService(
            api_key=self.api_key,
            sample_rate=24000,
            text_aggregation_mode=TextAggregationMode.SENTENCE,
            settings=CartesiaTTSSettings(
                voice=self.voice_id,
                model=self.model,
                generation_config=GenerationConfig(speed=self.speed),
            ),
        )


def get_tts_provider(settings: Settings | None = None) -> TTSProvider:
    """Factory returning the configured TTS provider from .env."""
    cfg = settings or get_settings()
    provider = cfg.tts_provider.strip().lower()
    if provider == "cartesia":
        return CartesiaTTSProvider(
            api_key=cfg.cartesia_api_key,
            voice_id=cfg.cartesia_voice_id or None,
        )
    raise ValueError(f"Unsupported TTS_PROVIDER: {cfg.tts_provider}")
