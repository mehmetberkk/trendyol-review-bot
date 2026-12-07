from pathlib import Path

import httpx
from tests.conftest import FakeLLMClient, InMemoryVectorStore

from rag_chatbot.core.exceptions import LLMUnavailableError
from rag_chatbot.domain.models import Review, ReviewChunk


async def test_health_ok_and_503_when_unready(
    async_client: httpx.AsyncClient,
    in_memory_repo: InMemoryVectorStore,
) -> None:
    ok_res = await async_client.get("/api/v1/health")
    assert ok_res.status_code == 200
    assert ok_res.json() == {"status": "ok", "chroma_ready": True, "indexed_chunks": 0}

    in_memory_repo.ready = False
    fail_res = await async_client.get("/api/v1/health")
    assert fail_res.status_code == 503
    assert fail_res.headers["content-type"].startswith("application/problem+json")
    assert fail_res.json()["status"] == 503


async def test_ingest_success_400_and_404_rfc7807(
    async_client: httpx.AsyncClient,
    sample_data_dir: Path,
) -> None:
    dataset = sample_data_dir / "reviews.jsonl"
    rev = Review(
        review_id="api-r1",
        product_id="api-p1",
        product_name="Örnek Kazak",
        rating=5,
        comment="Yumuşak dokulu ve sıcak tutuyor.",
        created_at="2026-02-01T10:00:00Z",
    )
    dataset.write_text(rev.model_dump_json() + "\n", encoding="utf-8")

    ok_res = await async_client.post(
        "/api/v1/ingest",
        json={"file_path": str(dataset), "reset": False},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["indexed_reviews"] == 1
    assert ok_res.json()["total_chunks"] == 1

    traversal_res = await async_client.post(
        "/api/v1/ingest",
        json={"file_path": str(sample_data_dir.parent / ".env"), "reset": False},
    )
    assert traversal_res.status_code == 400
    assert traversal_res.headers["content-type"].startswith("application/problem+json")

    missing_res = await async_client.post(
        "/api/v1/ingest",
        json={"file_path": str(sample_data_dir / "absent.jsonl"), "reset": False},
    )
    assert missing_res.status_code == 404
    assert missing_res.headers["content-type"].startswith("application/problem+json")


async def test_chat_grounded_200(
    async_client: httpx.AsyncClient,
    in_memory_repo: InMemoryVectorStore,
) -> None:
    await in_memory_repo.upsert_chunks(
        [
            ReviewChunk(
                chunk_id="r50__chunk_0",
                review_id="r50",
                product_id="p50",
                product_name="Ceket",
                rating=5,
                chunk_index=0,
                created_at="2026-02-10T10:00:00Z",
                text="Kumaşı kaliteli ve su geçirmiyor.",
            )
        ]
    )
    in_memory_repo.fixed_score = 0.91

    res = await async_client.post(
        "/api/v1/chat",
        json={"question": "Kumaşı nasıl?", "product_id": "p50", "top_k": 5},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["sufficient_evidence"] is True
    assert len(body["citations"]) == 1
    assert body["citations"][0]["review_id"] == "r50"


async def test_chat_validation_422_with_invalid_params(
    async_client: httpx.AsyncClient,
) -> None:
    res = await async_client.post("/api/v1/chat", json={"question": "   "})

    assert res.status_code == 422
    assert res.headers["content-type"].startswith("application/problem+json")
    body = res.json()
    assert body["status"] == 422
    assert isinstance(body.get("invalidParams"), list)
    assert len(body["invalidParams"]) >= 1


async def test_chat_llm_unavailable_503_rfc7807(
    async_client: httpx.AsyncClient,
    in_memory_repo: InMemoryVectorStore,
    fake_llm: FakeLLMClient,
) -> None:
    await in_memory_repo.upsert_chunks(
        [
            ReviewChunk(
                chunk_id="r60__chunk_0",
                review_id="r60",
                product_id="p60",
                product_name="Bot",
                rating=4,
                chunk_index=0,
                created_at="2026-02-11T10:00:00Z",
                text="Tabanı rahat ve sıcak tutuyor.",
            )
        ]
    )
    in_memory_repo.fixed_score = 0.85
    fake_llm.error = LLMUnavailableError("Anthropic API key is missing.")

    res = await async_client.post("/api/v1/chat", json={"question": "Tabanı rahat mı?"})

    assert res.status_code == 503
    assert res.headers["content-type"].startswith("application/problem+json")
    assert res.json()["status"] == 503


async def test_stats_returns_product_breakdown(
    async_client: httpx.AsyncClient,
    in_memory_repo: InMemoryVectorStore,
) -> None:
    await in_memory_repo.upsert_chunks(
        [
            ReviewChunk(
                chunk_id="r70__chunk_0",
                review_id="r70",
                product_id="p70",
                product_name="Pantolon",
                rating=5,
                chunk_index=0,
                created_at="2026-02-12T10:00:00Z",
                text="Kalıbı tam beden.",
            )
        ]
    )

    res = await async_client.get("/api/v1/stats")
    assert res.status_code == 200
    body = res.json()
    assert body["total_chunks"] == 1
    assert body["total_reviews"] == 1
    assert body["products"] == [
        {"product_id": "p70", "product_name": "Pantolon", "chunk_count": 1}
    ]


async def test_root_serves_turkish_chat_html(async_client: httpx.AsyncClient) -> None:
    res = await async_client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Trendyol Yorum Analiz Asistanı" in res.text
