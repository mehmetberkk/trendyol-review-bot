from typing import Protocol, runtime_checkable

from rag_chatbot.domain.models import (
    LLMGenerationResult,
    RetrievedChunk,
    Review,
    ReviewChunk,
    StatsResponse,
)


@runtime_checkable
class ReviewScraper(Protocol):
    """Adapter interface for scraping product reviews."""

    def parse_product_id(self, target: str) -> str:
        """Extract a numeric product ID from a URL or raw ID string."""
        ...

    async def scrape_product(self, target: str, max_reviews: int) -> tuple[list[Review], int]:
        """Fetch normalized reviews and skipped-empty count for a single product target."""
        ...


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Strategy interface for splitting reviews into vectorizable chunks."""

    def chunk(self, review: Review) -> list[ReviewChunk]:
        """Split a Review into one or more ReviewChunk instances."""
        ...


@runtime_checkable
class VectorStoreRepository(Protocol):
    """Repository interface for persistent review chunk storage and similarity search."""

    async def upsert_chunks(self, chunks: list[ReviewChunk]) -> int:
        """Upsert review chunks idempotently and return upserted count."""
        ...

    async def search(
        self,
        query: str,
        top_k: int,
        product_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks ordered by descending similarity score."""
        ...

    async def reset(self) -> None:
        """Clear all stored chunks from the collection."""
        ...

    async def count(self) -> int:
        """Return the total number of indexed chunks."""
        ...

    async def get_stats(self) -> StatsResponse:
        """Return index totals and per-product chunk breakdown."""
        ...

    async def is_ready(self) -> bool:
        """Return True when the vector store is healthy and accessible."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Adapter interface for asynchronous LLM text generation."""

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMGenerationResult:
        """Generate a grounded structured response from system and user prompts."""
        ...
