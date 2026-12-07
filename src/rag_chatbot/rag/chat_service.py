from time import perf_counter

from rag_chatbot.domain.models import (
    MAX_SNIPPET_LENGTH,
    ChatRequest,
    ChatResponse,
    Citation,
    RetrievedChunk,
)
from rag_chatbot.domain.protocols import LLMClient, VectorStoreRepository
from rag_chatbot.rag.prompt_builder import (
    SYSTEM_PROMPT,
    TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE,
    build_user_prompt,
)

DEFAULT_MIN_RELEVANCE_SCORE = 0.35
ELLIPSIS = "..."


def _truncate_snippet(text: str, max_length: int = MAX_SNIPPET_LENGTH) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - len(ELLIPSIS)].rstrip() + ELLIPSIS


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            review_id=item.chunk.review_id,
            product_id=item.chunk.product_id,
            rating=item.chunk.rating,
            snippet=_truncate_snippet(item.chunk.text),
            score=round(item.score, 4),
        )
        for item in chunks
    ]


class RagChatService:
    """Pipeline/Facade enforcing retrieval gating and strict Turkish RAG grounding."""

    def __init__(
        self,
        *,
        vector_repo: VectorStoreRepository,
        llm_client: LLMClient,
        min_relevance_score: float = DEFAULT_MIN_RELEVANCE_SCORE,
    ) -> None:
        self._vector_repo = vector_repo
        self._llm_client = llm_client
        self._min_relevance_score = min_relevance_score

    async def answer_question(self, request: ChatRequest) -> ChatResponse:
        """Retrieve relevant review chunks, gate low-evidence queries, and generate answer."""
        started = perf_counter()
        retrieved = await self._vector_repo.search(
            query=request.question,
            top_k=request.top_k,
            product_id=request.product_id,
        )

        if not retrieved or max(item.score for item in retrieved) < self._min_relevance_score:
            return ChatResponse(
                answer=TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE,
                sufficient_evidence=False,
                citations=[],
                retrieved_count=len(retrieved),
                latency_ms=round((perf_counter() - started) * 1000.0, 2),
            )

        user_prompt = build_user_prompt(request.question, retrieved)
        generation = await self._llm_client.generate(SYSTEM_PROMPT, user_prompt)
        citations = _build_citations(retrieved) if generation.sufficient_evidence else []

        return ChatResponse(
            answer=generation.answer,
            sufficient_evidence=generation.sufficient_evidence,
            citations=citations,
            retrieved_count=len(retrieved),
            latency_ms=round((perf_counter() - started) * 1000.0, 2),
        )
