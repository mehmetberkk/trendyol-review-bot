# Trendyol Product Review RAG Chatbot

Grounded Turkish Q&A chatbot over Trendyol customer reviews using local multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), persistent ChromaDB, Anthropic Claude, and async FastAPI.

## Architecture

```text
scripts/scrape_reviews.py  ──>  data/reviews.jsonl  ──>  POST /api/v1/ingest
                                                               │
                                                               ▼
static/index.html (/)  ──>  POST /api/v1/chat  ──>  ChromaVectorRepository  ──>  ClaudeLLMClient
```

- `src/rag_chatbot/core/`: `Settings` (`pydantic-settings`), structured JSON logging, domain exceptions, RFC 7807 `ProblemDetail` handlers.
- `src/rag_chatbot/domain/`: Pure Pydantic v2 models & `typing.Protocol` interfaces (`ReviewScraper`, `ChunkingStrategy`, `VectorStoreRepository`, `LLMClient`).
- `src/rag_chatbot/scraper/`: Decoupled `TrendyolReviewScraper` with polite rate limiting, exponential backoff, `review_id` deduplication, and partial save on exhausted retries.
- `src/rag_chatbot/rag/`: `SentenceOverlapChunkingStrategy` (400/60), `ChromaVectorRepository` (`asyncio.to_thread` + cosine similarity), Turkish anti-hallucination prompt builder + `ClaudeLLMClient`, `IngestionService`, and `RagChatService` (retrieval gate + grounded citations).
- `src/rag_chatbot/api/` & `static/index.html`: `/api/v1/{health,ingest,chat,stats}`, Swagger UI (`/docs`), and a zero-build Tailwind/JS Turkish chat demo (`/`).

## Setup

```bash
cp .env.example .env
# Set ANTHROPIC_API_KEY in .env for live /api/v1/chat
pip install -e ".[dev]"
```

## Scrape Trendyol Reviews (Offline Dataset Prep)

```bash
python scripts/scrape_reviews.py \
  --urls "https://www.trendyol.com/...-p-12345678" \
  --output data/reviews.jsonl \
  --max-reviews 1500
```

Or pass a file of product URLs/IDs via `--urls-file urls.txt`. The live API never scrapes Trendyol.

## Run Locally or with Docker

```bash
# Local
uvicorn rag_chatbot.api.main:create_app --factory --host 0.0.0.0 --port 8000

# Docker Compose (persists ./data and chroma_data volume)
docker compose up --build -d
```

- Chat Demo: `http://localhost:8000/`
- Swagger UI: `http://localhost:8000/docs`
- Ingest dataset: `curl -X POST http://localhost:8000/api/v1/ingest -H "Content-Type: application/json" -d '{"file_path":"data/reviews.jsonl","reset":false}'`

## Offline Tests & Lint

All tests run 100% offline with zero network calls, zero model downloads, and zero Anthropic API usage:

```bash
pytest -v
ruff check src tests scripts
```
