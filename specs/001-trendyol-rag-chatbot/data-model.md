# Data Model & Protocol Contracts

All models live in `src/rag_chatbot/domain/models.py` (pure Pydantic v2) and interfaces in `src/rag_chatbot/domain/protocols.py` (`typing.Protocol`).

## Domain Models (`domain/models.py`)

| Model | Fields & Constraints |
|---|---|
| `Review` | `review_id: str`, `product_id: str`, `product_name: str`, `rating: int` (1..5), `comment: str` (non-empty trimmed), `created_at: str`, `verified_purchase: bool = False`, `helpful_count: int = 0` |
| `ReviewChunk` | `chunk_id: str` (`f"{review_id}__chunk_{chunk_index}"`), `review_id: str`, `product_id: str`, `product_name: str`, `rating: int` (1..5), `chunk_index: int` (>= 0), `created_at: str`, `text: str` |
| `RetrievedChunk` | `chunk: ReviewChunk`, `score: float` (`0.0 <= score <= 1.0`) |
| `ChatRequest` | `question: str` (stripped, `3 <= len <= 500`), `product_id: str \| None = None`, `top_k: int = 5` (`1 <= top_k <= 15`) |
| `Citation` | `review_id: str`, `product_id: str`, `rating: int` (1..5), `snippet: str` (`len <= 220`), `score: float` (`0.0..1.0`) |
| `ChatResponse` | `answer: str`, `sufficient_evidence: bool`, `citations: list[Citation]`, `retrieved_count: int`, `latency_ms: float` |
| `IngestRequest` | `file_path: str = "data/reviews.jsonl"`, `reset: bool = False` |
| `IngestStats` | `total_read: int`, `indexed_reviews: int`, `total_chunks: int`, `skipped_empty: int`, `skipped_duplicates: int`, `duration_ms: float` |
| `HealthResponse` | `status: Literal["ok", "degraded"]`, `chroma_ready: bool`, `indexed_chunks: int` |
| `ProductStat` | `product_id: str`, `product_name: str`, `chunk_count: int` |
| `StatsResponse` | `total_chunks: int`, `total_reviews: int`, `products: list[ProductStat]` |
| `LLMGenerationResult` | `answer: str`, `sufficient_evidence: bool` |

## ChromaDB Collection Metadata (`trendyol_reviews`)
- **ID**: `{review_id}__chunk_{chunk_index}` (deterministic, idempotent upsert)
- **Document**: `ReviewChunk.text`
- **Metadata**: `{"review_id": str, "product_id": str, "product_name": str, "rating": int, "chunk_index": int, "created_at": str}`
- **Space**: `hnsw:space = "cosine"` -> `score = max(0.0, min(1.0, 1.0 - distance))`

## Protocols (`domain/protocols.py`)
- `ReviewScraper`: `async def scrape_product(self, target: str, max_reviews: int) -> tuple[list[Review], int]` (returns reviews and skipped-empty count) + `parse_product_id(target: str) -> str`.
- `ChunkingStrategy`: `def chunk(self, review: Review) -> list[ReviewChunk]`.
- `VectorStoreRepository`: `async def upsert_chunks(self, chunks: list[ReviewChunk]) -> int`, `async def search(self, query: str, top_k: int, product_id: str | None = None) -> list[RetrievedChunk]`, `async def reset(self) -> None`, `async def count(self) -> int`, `async def get_stats(self) -> StatsResponse`, `async def is_ready(self) -> bool`.
- `LLMClient`: `async def generate(self, system_prompt: str, user_prompt: str) -> LLMGenerationResult`.
