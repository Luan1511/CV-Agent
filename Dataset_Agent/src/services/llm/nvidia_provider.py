"""Text and JSON completions from the project's NVIDIA NIM endpoint."""
import json
import os
from typing import Any

import httpx

from .provider import BaseLLMProvider

DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
DEFAULT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


class NVIDIAConfigurationError(ValueError):
    """Required NIM configuration is missing."""


class NVIDIAResponseFormatError(ValueError):
    """NIM did not return a usable completion for the requested format."""


class NVIDIAProvider(BaseLLMProvider):
    def __init__(self, *, reasoning_budget: int = 2048, timeout: float = 40) -> None:
        self._api_key = os.getenv("NVIDIA_API_KEY", "").strip()
        if not self._api_key:
            raise NVIDIAConfigurationError("NVIDIA_API_KEY is required.")
        self._model = os.getenv("NVIDIA_REQUIREMENT_MODEL") or os.getenv("NVIDIA_CLASSIFY_MODEL") or DEFAULT_MODEL
        self._reasoning_budget = reasoning_budget
        self._timeout = timeout
        self._url = os.getenv("NVIDIA_INVOKE_URL") or DEFAULT_URL

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "temperature": 0.2,
            "max_tokens": 4096,
            "reasoning_budget": self._reasoning_budget,
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                self._url, json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise NVIDIAResponseFormatError("NVIDIA NIM response exceeded the output budget.")
        # Read only final content; some NIM runtimes put thinking inline.
        answer = (choice["message"].get("content") or "").rsplit("</think>", 1)[-1].strip()
        if not answer:
            raise NVIDIAResponseFormatError("NVIDIA NIM returned no final answer.")
        return answer

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        answer = await self.complete(
            system_prompt + "\nReturn only the JSON object, without markdown.",
            user_prompt,
        )
        try:
            data = json.loads(answer)
        except json.JSONDecodeError as exc:
            # NIM may wrap otherwise valid JSON in a code fence or introductory text.
            start = answer.find("{")
            if start < 0 or answer.lstrip().startswith("["):
                raise NVIDIAResponseFormatError("NVIDIA NIM did not return a JSON object.") from exc
            try:
                data, _ = json.JSONDecoder().raw_decode(answer, start)
            except json.JSONDecodeError as wrapped_exc:
                raise NVIDIAResponseFormatError("NVIDIA NIM returned malformed JSON.") from wrapped_exc
        if not isinstance(data, dict):
            raise NVIDIAResponseFormatError("NVIDIA NIM did not return a JSON object.")
        return data
