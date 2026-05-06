"""LLM client abstraction.

Production note: agents should depend on this interface instead of importing an SDK directly.
"""

import os
from dataclasses import dataclass
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient:
    """Provider-agnostic LLM client with OpenAI fallback and mock mode."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        settings = get_settings()
        self.model = model or settings.openai_model
        self.api_key = api_key or settings.openai_api_key
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
            return self._client
        except Exception as exc:
            raise AgentExecutionError(f"Failed to initialize OpenAI client: {exc}") from exc

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion with retry and token logging."""
        if not self.api_key:
            return self._mock_complete(system_prompt, user_prompt)

        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.7,
            )
            content = response.choices[0].message.content or ""
            usage = response.usage
            input_tokens = usage.prompt_tokens if usage else None
            output_tokens = usage.completion_tokens if usage else None
            cost = self._estimate_cost(input_tokens, output_tokens)
            return LLMResponse(
                content=content,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
            )
        except Exception as exc:
            raise AgentExecutionError(f"LLM completion failed: {exc}") from exc

    def _mock_complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Fallback mock completion when no API key is available."""
        return LLMResponse(
            content=f"[MOCK LLM] System: {system_prompt[:80]}... | User: {user_prompt[:80]}...",
            input_tokens=len(system_prompt.split()) + len(user_prompt.split()),
            output_tokens=20,
            cost_usd=0.0,
        )

    def _estimate_cost(self, input_tokens: int | None, output_tokens: int | None) -> float | None:
        if input_tokens is None or output_tokens is None:
            return None
        # Rough pricing for gpt-4o-mini (as of mid-2024)
        return (input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000
