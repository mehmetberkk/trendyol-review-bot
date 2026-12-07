from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from rag_chatbot.api.main import create_app
from rag_chatbot.core.config import Settings
from rag_chatbot.domain.models import (
    LLMGenerationResult,
    ProductStat,
    RetrievedChunk,
    ReviewChunk,
    StatsResponse,
)


class InMemoryVectorStore:
    """Offline in-memory VectorStoreRepository test double."""

    def __init__(self) -> None:
        self._chunks: dict[str, ReviewChunk] = {}
        self.ready: bool = True
        self.fixed_score: float | None = None

    async def upsert_chunks(self, chunks: list[ReviewChunk]) -> int:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
        return len(chunks)

    async def search(
        self,
        query: str,
        top_k: int,
        product_id: str | None = None,
    ) -> list[RetrievedChunk]:
        candidates = [
            chunk
            for chunk in self._chunks.values()
            if product_id is None or chunk.product_id == product_id
        ]
        if not candidates:
            return []

        query_tokens = set(query.lower().split())
        scored: list[RetrievedChunk] = []
        for chunk in candidates:
            if self.fixed_score is not None:
                score = self.fixed_score
            else:
                chunk_tokens = set(chunk.text.lower().split())
                if query_tokens and chunk_tokens:
                    overlap = len(query_tokens & chunk_tokens) / len(query_tokens)
                    score = max(0.15, min(1.0, overlap if overlap > 0 else 0.15))
                else:
                    score = 0.15
            scored.append(RetrievedChunk(chunk=chunk, score=score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    async def reset(self) -> None:
        self._chunks.clear()

    async def count(self) -> int:
        return len(self._chunks)

    async def get_stats(self) -> StatsResponse:
        review_ids = {chunk.review_id for chunk in self._chunks.values()}
        product_counts: dict[str, tuple[str, int]] = {}
        for chunk in self._chunks.values():
            existing_name, cnt = product_counts.get(
                chunk.product_id, (chunk.product_name, 0)
            )
            product_counts[chunk.product_id] = (existing_name, cnt + 1)

        products = [
            ProductStat(product_id=pid, product_name=pname, chunk_count=cnt)
            for pid, (pname, cnt) in sorted(
                product_counts.items(), key=lambda item: item[1][1], reverse=True
            )
        ]
        return StatsResponse(
            total_chunks=len(self._chunks),
            total_reviews=len(review_ids),
            products=products,
        )

    async def is_ready(self) -> bool:
        return self.ready


class FakeLLMClient:
    """Offline LLMClient test double recording invocation counts and errors."""

    def __init__(
        self,
        *,
        response: LLMGenerationResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.response = response or LLMGenerationResult(
            answer="Yorumlara göre ürünün kumaş kalitesi beğenilmiş [Kaynak 1].",
            sufficient_evidence=True,
        )
        self.error = error
        self.call_count = 0
        self.last_prompts: tuple[str, str] | None = None

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMGenerationResult:
        self.call_count += 1
        self.last_prompts = (system_prompt, user_prompt)
        if self.error is not None:
            raise self.error
        return self.response


@pytest.fixture
def sample_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


@pytest.fixture
def in_memory_repo() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient()


@pytest.fixture
def test_settings(sample_data_dir: Path, tmp_path: Path) -> Settings:
    return Settings(
        anthropic_api_key="test-fake-key",
        data_dir=str(sample_data_dir),
        chroma_persist_dir=str(tmp_path / "chroma_db"),
        min_relevance_score=0.35,
    )


@pytest.fixture
def test_app(
    test_settings: Settings,
    in_memory_repo: InMemoryVectorStore,
    fake_llm: FakeLLMClient,
) -> FastAPI:
    return create_app(
        test_settings,
        vector_repo=in_memory_repo,
        llm_client=fake_llm,
    )


@pytest.fixture
async def async_client(test_app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    async with (
        test_app.router.lifespan_context(test_app),
        httpx.AsyncClient(
            transport=ASGITransport(app=test_app),
            base_url="http://test",
        ) as client,
    ):
        yield client
