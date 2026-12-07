import logging

import anthropic

from rag_chatbot.core.exceptions import LLMUnavailableError
from rag_chatbot.domain.models import LLMGenerationResult
from rag_chatbot.rag.prompt_builder import parse_llm_response

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 1024


class ClaudeLLMClient:
    """Anthropic async SDK adapter implementing the LLMClient protocol."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client: anthropic.AsyncAnthropic | None = None

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if not self._api_key:
            raise LLMUnavailableError(
                "Anthropic API key is not configured. Set ANTHROPIC_API_KEY in .env."
            )
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(api_key=self._api_key)
        return self._client

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMGenerationResult:
        """Call Anthropic Messages API and parse structured Turkish RAG output."""
        client = self._get_client()
        try:
            message = await client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
        except (anthropic.APIError, TimeoutError, OSError) as exc:
            logger.warning("Anthropic LLM call failed: %s", type(exc).__name__)
            raise LLMUnavailableError("Upstream LLM service failed or timed out.") from exc

        text_parts = [
            block.text
            for block in message.content
            if isinstance(getattr(block, "text", None), str)
        ]
        raw_text = "\n".join(text_parts).strip()
        if not raw_text:
            raise LLMUnavailableError("Upstream LLM returned an empty response.")
        return parse_llm_response(raw_text)
