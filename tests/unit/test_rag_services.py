import json
from pathlib import Path

import pytest
from tests.conftest import FakeLLMClient, InMemoryVectorStore

from rag_chatbot.core.exceptions import DatasetNotFoundError, InvalidPathError
from rag_chatbot.domain.models import ChatRequest, LLMGenerationResult, Review, ReviewChunk
from rag_chatbot.rag.chat_service import RagChatService
from rag_chatbot.rag.chunking import SentenceOverlapChunkingStrategy
from rag_chatbot.rag.ingestion_service import IngestionService
from rag_chatbot.rag.prompt_builder import TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE


def _write_jsonl(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def test_ingestion_rejects_path_traversal(
    sample_data_dir: Path,
    in_memory_repo: InMemoryVectorStore,
) -> None:
    service = IngestionService(
        vector_repo=in_memory_repo,
        chunking_strategy=SentenceOverlapChunkingStrategy(),
        data_dir=sample_data_dir,
    )

    with pytest.raises(InvalidPathError):
        await service.ingest_file(file_path=str(sample_data_dir.parent / ".env"))


async def test_ingestion_missing_file_raises_not_found(
    sample_data_dir: Path,
    in_memory_repo: InMemoryVectorStore,
) -> None:
    service = IngestionService(
        vector_repo=in_memory_repo,
        chunking_strategy=SentenceOverlapChunkingStrategy(),
        data_dir=sample_data_dir,
    )

    with pytest.raises(DatasetNotFoundError):
        await service.ingest_file(file_path=str(sample_data_dir / "missing.jsonl"))


async def test_ingestion_idempotent_and_reset_counts(
    sample_data_dir: Path,
    in_memory_repo: InMemoryVectorStore,
) -> None:
    dataset = sample_data_dir / "reviews.jsonl"
    rev1 = Review(
        review_id="r1",
        product_id="p1",
        product_name="Ürün 1",
        rating=5,
        comment="Kumaşı çok kaliteli ve rahat.",
        created_at="2026-01-01T10:00:00Z",
    )
    rev2 = Review(
        review_id="r2",
        product_id="p1",
        product_name="Ürün 1",
        rating=2,
        comment="Kalıbı beklediğimden dar geldi.",
        created_at="2026-01-02T10:00:00Z",
    )
    _write_jsonl(
        dataset,
        [
            rev1.model_dump_json(),
            "",
            "{malformed json",
            rev1.model_dump_json(),  # duplicate review_id
            json.dumps({"review_id": "r3", "product_id": "p1", "product_name": "Ürün 1",
                        "rating": 5, "comment": "   ", "created_at": "2026-01-03T10:00:00Z"}),
            rev2.model_dump_json(),
        ],
    )

    service = IngestionService(
        vector_repo=in_memory_repo,
        chunking_strategy=SentenceOverlapChunkingStrategy(),
        data_dir=sample_data_dir,
        batch_size=1,
    )

    first = await service.ingest_file(file_path=str(dataset), reset=False)
    assert first.total_read == 6
    assert first.indexed_reviews == 2
    assert first.total_chunks == 2
    assert first.skipped_empty == 3
    assert first.skipped_duplicates == 1
    assert await in_memory_repo.count() == 2

    second = await service.ingest_file(file_path=str(dataset), reset=False)
    assert second.indexed_reviews == 2
    assert await in_memory_repo.count() == 2

    _write_jsonl(dataset, [rev1.model_dump_json()])
    reset_stats = await service.ingest_file(file_path=str(dataset), reset=True)
    assert reset_stats.indexed_reviews == 1
    assert await in_memory_repo.count() == 1


async def test_chat_grounded_answer_with_truncated_citations(
    in_memory_repo: InMemoryVectorStore,
) -> None:
    long_text = "Kumaş kalitesi çok iyi ve dikişler sağlam. " * 10  # > 220 chars
    await in_memory_repo.upsert_chunks(
        [
            ReviewChunk(
                chunk_id="r10__chunk_0",
                review_id="r10",
                product_id="p10",
                product_name="Tişört",
                rating=5,
                chunk_index=0,
                created_at="2026-01-05T10:00:00Z",
                text=long_text.strip(),
            )
        ]
    )
    in_memory_repo.fixed_score = 0.88
    llm = FakeLLMClient(
        response=LLMGenerationResult(
            answer="Kullanıcılar kumaş kalitesini ve dikişleri beğenmiş [Kaynak 1].",
            sufficient_evidence=True,
        )
    )
    service = RagChatService(vector_repo=in_memory_repo, llm_client=llm, min_relevance_score=0.35)

    res = await service.answer_question(ChatRequest(question="Kumaş kalitesi nasıl?", top_k=3))

    assert llm.call_count == 1
    assert res.sufficient_evidence is True
    assert res.retrieved_count == 1
    assert len(res.citations) == 1
    assert res.citations[0].review_id == "r10"
    assert len(res.citations[0].snippet) <= 220


async def test_chat_retrieval_gate_and_empty_index_skip_llm(
    in_memory_repo: InMemoryVectorStore,
) -> None:
    llm = FakeLLMClient()
    service = RagChatService(vector_repo=in_memory_repo, llm_client=llm, min_relevance_score=0.35)

    # Empty vector store -> LLM skipped
    empty_res = await service.answer_question(ChatRequest(question="Pil ömrü kaç saat?"))
    assert empty_res.sufficient_evidence is False
    assert empty_res.citations == []
    assert empty_res.answer == TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE
    assert llm.call_count == 0

    # Populated store but relevance below 0.35 -> LLM still skipped
    await in_memory_repo.upsert_chunks(
        [
            ReviewChunk(
                chunk_id="r20__chunk_0",
                review_id="r20",
                product_id="p20",
                product_name="Tişört",
                rating=5,
                chunk_index=0,
                created_at="2026-01-06T10:00:00Z",
                text="Rengi çok canlı.",
            )
        ]
    )
    in_memory_repo.fixed_score = 0.25

    low_res = await service.answer_question(ChatRequest(question="Garanti süresi var mı?"))
    assert low_res.sufficient_evidence is False
    assert low_res.citations == []
    assert low_res.retrieved_count == 1
    assert llm.call_count == 0
