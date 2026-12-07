from typing import Literal

from pydantic import BaseModel, Field, field_validator

MIN_RATING = 1
MAX_RATING = 5
MIN_QUESTION_LENGTH = 3
MAX_QUESTION_LENGTH = 500
DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 15
MAX_SNIPPET_LENGTH = 220
MIN_SCORE = 0.0
MAX_SCORE = 1.0
DEFAULT_INGEST_FILE_PATH = "data/reviews.jsonl"


class Review(BaseModel):
    """Normalized Trendyol customer review record."""

    review_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    rating: int = Field(ge=MIN_RATING, le=MAX_RATING)
    comment: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    verified_purchase: bool = False
    helpful_count: int = Field(default=0, ge=0)

    @field_validator("comment", mode="before")
    @classmethod
    def strip_comment(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class ReviewChunk(BaseModel):
    """Deterministic text chunk derived from a Review."""

    chunk_id: str = Field(min_length=1)
    review_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    product_name: str = Field(min_length=1)
    rating: int = Field(ge=MIN_RATING, le=MAX_RATING)
    chunk_index: int = Field(ge=0)
    created_at: str = Field(min_length=1)
    text: str = Field(min_length=1)


class RetrievedChunk(BaseModel):
    """Vector search hit pairing a ReviewChunk with a normalized cosine similarity score."""

    chunk: ReviewChunk
    score: float = Field(ge=MIN_SCORE, le=MAX_SCORE)


class ChatRequest(BaseModel):
    """User question request payload for Turkish RAG Q&A."""

    question: str = Field(min_length=MIN_QUESTION_LENGTH, max_length=MAX_QUESTION_LENGTH)
    product_id: str | None = None
    top_k: int = Field(default=DEFAULT_TOP_K, ge=MIN_TOP_K, le=MAX_TOP_K)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("product_id", mode="before")
    @classmethod
    def normalize_product_id(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class Citation(BaseModel):
    """Grounding source citation attached to a ChatResponse."""

    review_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    rating: int = Field(ge=MIN_RATING, le=MAX_RATING)
    snippet: str = Field(max_length=MAX_SNIPPET_LENGTH)
    score: float = Field(ge=MIN_SCORE, le=MAX_SCORE)


class ChatResponse(BaseModel):
    """Grounded Turkish RAG response payload."""

    answer: str
    sufficient_evidence: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieved_count: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)


class IngestRequest(BaseModel):
    """Request payload for triggering JSONL review ingestion."""

    file_path: str = DEFAULT_INGEST_FILE_PATH
    reset: bool = False


class IngestStats(BaseModel):
    """Summary metrics returned by dataset ingestion."""

    total_read: int = Field(ge=0)
    indexed_reviews: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    skipped_empty: int = Field(ge=0)
    skipped_duplicates: int = Field(ge=0)
    duration_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Liveness and vector-store readiness summary."""

    status: Literal["ok", "degraded"]
    chroma_ready: bool
    indexed_chunks: int = Field(ge=0)


class ProductStat(BaseModel):
    """Per-product chunk count breakdown."""

    product_id: str
    product_name: str
    chunk_count: int = Field(ge=0)


class StatsResponse(BaseModel):
    """Vector index overview and product breakdown."""

    total_chunks: int = Field(ge=0)
    total_reviews: int = Field(ge=0)
    products: list[ProductStat] = Field(default_factory=list)


class LLMGenerationResult(BaseModel):
    """Structured answer parsed from the LLM response."""

    answer: str
    sufficient_evidence: bool
