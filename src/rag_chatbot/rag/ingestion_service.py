import json
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from rag_chatbot.core.exceptions import DatasetNotFoundError, InvalidPathError
from rag_chatbot.domain.models import IngestStats, Review, ReviewChunk
from rag_chatbot.domain.protocols import ChunkingStrategy, VectorStoreRepository

DEFAULT_BATCH_SIZE = 128


class IngestionService:
    """Pipeline/Facade orchestrating validated JSONL loading, chunking, and batched upsert."""

    def __init__(
        self,
        *,
        vector_repo: VectorStoreRepository,
        chunking_strategy: ChunkingStrategy,
        data_dir: str | Path,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self._vector_repo = vector_repo
        self._chunking = chunking_strategy
        self._data_dir = Path(data_dir)
        self._batch_size = batch_size

    def _resolve_dataset_path(self, file_path: str) -> Path:
        allowed_dir = self._data_dir.resolve()
        candidate = Path(file_path).resolve()
        if not candidate.is_relative_to(allowed_dir):
            raise InvalidPathError(
                f"Dataset path '{file_path}' must reside inside '{self._data_dir}'."
            )
        if not candidate.is_file():
            raise DatasetNotFoundError(
                f"Dataset file '{file_path}' not found. Run scripts/scrape_reviews.py first."
            )
        return candidate

    async def ingest_file(self, *, file_path: str, reset: bool = False) -> IngestStats:
        """Load reviews from JSONL, chunk, and upsert into the vector store in batches."""
        started = perf_counter()
        dataset_path = self._resolve_dataset_path(file_path)

        total_read = 0
        skipped_empty = 0
        skipped_duplicates = 0
        seen_ids: set[str] = set()
        valid_reviews: list[Review] = []

        with dataset_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                total_read += 1
                stripped = raw_line.strip()
                if not stripped:
                    skipped_empty += 1
                    continue
                try:
                    payload = json.loads(stripped)
                    review = Review.model_validate(payload)
                except (json.JSONDecodeError, ValidationError, TypeError):
                    skipped_empty += 1
                    continue

                if review.review_id in seen_ids:
                    skipped_duplicates += 1
                    continue
                seen_ids.add(review.review_id)
                valid_reviews.append(review)

        if reset:
            await self._vector_repo.reset()

        chunks: list[ReviewChunk] = []
        for review in valid_reviews:
            chunks.extend(self._chunking.chunk(review))

        total_upserted = 0
        for idx in range(0, len(chunks), self._batch_size):
            batch = chunks[idx : idx + self._batch_size]
            total_upserted += await self._vector_repo.upsert_chunks(batch)

        elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
        return IngestStats(
            total_read=total_read,
            indexed_reviews=len(valid_reviews),
            total_chunks=total_upserted,
            skipped_empty=skipped_empty,
            skipped_duplicates=skipped_duplicates,
            duration_ms=elapsed_ms,
        )
