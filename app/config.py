"""Application configuration loaded exclusively from environment variables (.env)."""

from functools import lru_cache
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env if present (never commit .env; commit .env.example only)
load_dotenv(override=False)

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    """Runtime settings for Hospicare Voice Receptionist."""

    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    deepgram_api_key: str = Field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", ""))
    cartesia_api_key: str = Field(default_factory=lambda: os.getenv("CARTESIA_API_KEY", ""))
    cartesia_voice_id: str = Field(default_factory=lambda: os.getenv("CARTESIA_VOICE_ID", ""))

    llm_main_model: str = Field(
        default_factory=lambda: os.getenv("LLM_MAIN_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash"
    )
    llm_fast_model: str = Field(
        default_factory=lambda: os.getenv("LLM_FAST_MODEL", "gemini-2.5-flash-lite") or "gemini-2.5-flash-lite"
    )

    stt_provider: str = Field(default_factory=lambda: os.getenv("STT_PROVIDER", "deepgram"))
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini"))
    llm_api_key: str = Field(
        default_factory=lambda: (
            os.getenv("LLM_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
    )
    llm_base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    tts_provider: str = Field(default_factory=lambda: os.getenv("TTS_PROVIDER", "cartesia"))

    database_url: str = Field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./hospicare.db")
    )
    kb_min_score: float = Field(default_factory=lambda: float(os.getenv("KB_MIN_SCORE", "0.55")))
    tool_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("TOOL_TIMEOUT_SEC", "4"))
    )
    handoff_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("HANDOFF_TIMEOUT_SEC", "15"))
    )
    fault_mode: str = Field(default_factory=lambda: os.getenv("FAULT_MODE", "none"))
    timezone: str = Field(default_factory=lambda: os.getenv("TIMEZONE", "Asia/Kolkata"))

    # Pipeline mode: "echo" for P1 browser echo check, "voice" for full receptionist
    app_mode: str = Field(default_factory=lambda: os.getenv("APP_MODE", "echo"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (call cache_clear() in tests if env changes)."""
    load_dotenv(override=False)
    return Settings()
