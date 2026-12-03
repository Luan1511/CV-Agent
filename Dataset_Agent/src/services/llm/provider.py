"""
BaseLLMProvider — Abstract interface for all LLM backends.
Currently implemented: GroqProvider.
"""
from abc import ABC, abstractmethod
from typing import Any

from config import get_settings


class BaseLLMProvider(ABC):
    """Abstract LLM provider interface."""

    @abstractmethod
    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send a prompt and return the model's text response."""
        ...

    @abstractmethod
    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Send a prompt and return a parsed JSON dict response."""
        ...


class GroqProvider(BaseLLMProvider):
    """Groq-backed LLM provider."""

    def __init__(self) -> None:
        from groq import AsyncGroq

        settings = get_settings()
        self._client = AsyncGroq(api_key=settings.groq.api_key)
        self._model = settings.groq.model
        self._temperature = settings.groq.temperature
        self._max_tokens = settings.groq.max_tokens

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = await self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        import json

        json_system = (
            system_prompt
            + "\n\nIMPORTANT: You MUST respond with valid JSON only. No markdown, no explanation."
        )
        raw = await self.complete(json_system, user_prompt)

        # Strip potential markdown code fences
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        return json.loads(raw)


def get_llm_provider() -> BaseLLMProvider:
    """Factory — returns the configured LLM provider."""
    return GroqProvider()
