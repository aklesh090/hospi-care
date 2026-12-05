"""LLM provider interface and implementations (swappable via .env LLM_PROVIDER)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from app.config import Settings, get_settings

PROVIDER_BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://localhost:11434/v1",
    "openai": "https://api.openai.com/v1",
}


@dataclass
class LLMGenerationResult:
    """Normalized text-mode LLM response for routing, tests, and offline workflows."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[dict[str, Any]] | None = None


class LLMProvider(ABC):
    """Abstract interface for LLM providers (Pipecat voice + text-mode clients)."""

    @abstractmethod
    def build_pipecat_service(
        self,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
    ) -> Any:
        """Return a configured Pipecat LLM service processor."""

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> LLMGenerationResult:
        """Synchronous text generation helper (used by router, sim tests, improve loop)."""

    @abstractmethod
    def embed_texts(self, texts: list[str], *, model: str = "gemini-embedding-001") -> list[list[float]]:
        """Generate embedding vectors for a list of strings."""


class GeminiLLMProvider(LLMProvider):
    """Google Gemini LLM provider via google-genai SDK & Pipecat GoogleLLMService."""

    def __init__(self, api_key: str, default_model: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        self.api_key = api_key
        self.default_model = default_model

    def build_pipecat_service(
        self,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
    ) -> Any:
        from pipecat.services.google.llm import GoogleLLMService, GoogleLLMSettings

        selected_model = model or self.default_model
        settings = GoogleLLMSettings(
            model=selected_model,
            system_instruction=system_instruction,
            temperature=0.2,
        )
        return GoogleLLMService(api_key=self.api_key, settings=settings)

    def get_client(self) -> Any:
        from google import genai

        return genai.Client(api_key=self.api_key)

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> LLMGenerationResult:
        from google.genai import types

        client = self.get_client()
        selected_model = model or self.default_model
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        response = client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=config,
        )
        usage = getattr(response, "usage_metadata", None)
        return LLMGenerationResult(
            text=(response.text or "").strip(),
            model=selected_model,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
        )

    def embed_texts(
        self,
        texts: list[str],
        *,
        model: str = "gemini-embedding-001",
    ) -> list[list[float]]:
        client = self.get_client()
        response = client.models.embed_content(model=model, contents=texts)
        return [list(emb.values) for emb in response.embeddings]


class OpenAICompatibleLLMProvider(LLMProvider):
    """OpenAI-compatible provider (Groq, OpenRouter, Ollama, OpenAI) via .env LLM_PROVIDER."""

    def __init__(self, api_key: str, base_url: str, default_model: str, provider_name: str = "openai"):
        if not api_key and provider_name != "ollama":
            raise ValueError(f"LLM_API_KEY (or {provider_name.upper()}_API_KEY) is required when LLM_PROVIDER={provider_name}")
        self.api_key = api_key or "ollama"
        self.base_url = base_url
        self.default_model = default_model
        self.provider_name = provider_name

    def build_pipecat_service(
        self,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
    ) -> Any:
        from pipecat.services.openai.base_llm import OpenAILLMSettings
        from pipecat.services.openai.llm import OpenAILLMService

        selected_model = model or self.default_model
        extra_params: dict[str, Any] = {}
        if self.provider_name == "groq" and "gpt-oss" in selected_model.lower():
            extra_params["reasoning_effort"] = "low"
        settings = OpenAILLMSettings(
            model=selected_model,
            system_instruction=system_instruction,
            temperature=0.2,
            max_completion_tokens=220,
            extra=extra_params,
        )
        return OpenAILLMService(
            api_key=self.api_key,
            base_url=self.base_url,
            settings=settings,
        )

    def get_sync_client(self):
        from openai import OpenAI

        return OpenAI(api_key=self.api_key, base_url=self.base_url)

    def get_async_client(self):
        from openai import AsyncOpenAI

        return AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.2,
    ) -> LLMGenerationResult:
        client = self.get_sync_client()
        selected_model = model or self.default_model
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=selected_model,
            messages=messages,
            temperature=temperature,
        )
        usage = resp.usage
        return LLMGenerationResult(
            text=(resp.choices[0].message.content or "").strip(),
            model=selected_model,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    def embed_texts(self, texts: list[str], *, model: str = "") -> list[list[float]]:
        raise NotImplementedError("Embeddings fallback to local scorer when not using Gemini")


def get_llm_provider(settings: Settings | None = None, *, use_fast: bool = False) -> LLMProvider:
    """Factory returning the configured LLM provider from .env."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider.strip().lower()
    model = cfg.llm_fast_model if use_fast else cfg.llm_main_model
    if provider == "gemini":
        return GeminiLLMProvider(api_key=cfg.gemini_api_key, default_model=model)
    if provider in PROVIDER_BASE_URLS or provider == "openai_compatible":
        base_url = cfg.llm_base_url or PROVIDER_BASE_URLS.get(provider, "")
        if not base_url:
            raise ValueError("LLM_BASE_URL is required when LLM_PROVIDER=openai_compatible")
        return OpenAICompatibleLLMProvider(
            api_key=cfg.llm_api_key,
            base_url=base_url,
            default_model=model,
            provider_name=provider,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider}")
