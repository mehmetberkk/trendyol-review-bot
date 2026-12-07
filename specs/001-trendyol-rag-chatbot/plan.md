# Implementation Plan: Trendyol Product Review RAG Chatbot

**Branch**: `001-trendyol-rag-chatbot` | **Date**: 2026-12-07 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-trendyol-rag-chatbot/spec.md`

## Summary

Build a layered, async Python 3.11+ FastAPI RAG chatbot over Trendyol product reviews with a decoupled CLI scraper, local multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) persisted in ChromaDB, two-layer Turkish anti-hallucination guardrails (retrieval gate + structured Claude JSON grounding), RFC 7807 error handling, a single-file Tailwind/JS demo UI, multi-stage Docker packaging, and >=16 offline `pytest` tests.

## Technical Context

**Language/Version**: Python 3.11+ (`pyproject.toml`, `src/` layout)
**Primary Dependencies**: `fastapi`, `uvicorn[standard]`, `pydantic>=2.7`, `pydantic-settings`, `httpx`, `chromadb`, `sentence-transformers`, `anthropic`; dev: `pytest`, `pytest-asyncio`, `ruff`
**Storage**: Persistent ChromaDB (`chroma_db/`, `hnsw:space="cosine"`) + normalized UTF-8 JSONL under `data/`
**Testing**: `pytest` + `pytest-asyncio` + `httpx.AsyncClient(ASGITransport)` + `httpx.MockTransport` (100% offline, >=16 tests)
**Target Platform**: Linux (Docker multi-stage CPU-only PyTorch) & Windows/macOS local dev
**Project Type**: Async web service + decoupled CLI scraper + single-file HTML/Tailwind/JS demo
**Performance Goals**: Batched ingestion (`batch_size=128`) handling 1,000+ reviews without OOM; non-blocking event loop via `asyncio.to_thread`
**Constraints**: Zero paid embedding APIs; zero live scraping during API requests; zero global mutable singletons; zero hardcoded secrets
**Scale/Scope**: 1,000+ product reviews across a brand catalog, 4 `/api/v1` endpoints + `/` UI + `/docs`

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **I. Layered Architecture & Protocol Boundaries**: PASS — Strict `core/`, `domain/`, `scraper/`, `rag/`, `api/` layers under `src/rag_chatbot/`; pure Pydantic v2 models + 4 `Protocol`s in `domain/`; DI via `app.state` + FastAPI `Depends` (no global singletons).
- **II. Strict Grounding & Anti-Hallucination**: PASS — Layer-1 retrieval gate (`min_relevance_score=0.35`, empty index short-circuit) + Layer-2 Turkish system prompt with numbered `[Kaynak N | review_id=... | puan=.../5]` blocks, JSON `{answer, sufficient_evidence}`, and `Citation` objects (`snippet <= 220`).
- **III. Clean Code & Pragmatic Patterns**: PASS — Strict Python 3.11+ typing, guard clauses, typed settings/constants, pragmatic Strategy/Repository/Adapter/Pipeline-Facade patterns only.
- **IV. Decoupled Scraper & Local RAG Pipeline**: PASS — Standalone `scripts/scrape_reviews.py` + `TrendyolReviewScraper`, local `paraphrase-multilingual-MiniLM-L12-v2` + `ChromaVectorRepository`, `ClaudeLLMClient` via `anthropic.AsyncAnthropic`.
- **V. Offline Testing & Secret Hygiene**: PASS — 16 isolated offline tests (exceeds >=12) via `InMemoryVectorStore`, `FakeLLMClient`, `httpx.MockTransport`, and `app.dependency_overrides`; secrets via `.env` / `.env.example`.

*Post-Phase-1 Re-check*: PASS — `data-model.md` and `contracts/api.md` preserve all protocol boundaries, RFC 7807 error contracts, and zero-violation simplicity.

## Project Structure

### Documentation (this feature)

```text
specs/001-trendyol-rag-chatbot/
├── plan.md              # This file (/speckit-plan output)
├── research.md          # Phase 0 architectural decisions
├── data-model.md        # Phase 1 Pydantic models & Protocols
├── quickstart.md        # Phase 1 run & verification guide
├── contracts/
│   └── api.md           # Phase 1 HTTP API, RFC 7807 & CLI contracts
└── checklists/
    └── requirements.md  # Spec quality checklist
```

### Source Code (repository root)

```text
pyproject.toml
.env.example
Dockerfile
docker-compose.yml
scripts/
└── scrape_reviews.py
data/                               # Mounted volume for reviews.jsonl
src/rag_chatbot/
├── core/
│   ├── config.py                   # Settings(BaseSettings)
│   ├── logging.py                  # Structured JSON logging
│   ├── exceptions.py               # InvalidPathError, DatasetNotFoundError, LLMUnavailableError, VectorStoreError
│   └── error_handlers.py           # RFC 7807 ProblemDetail handlers
├── domain/
│   ├── models.py                   # Pure Pydantic v2 models
│   └── protocols.py                # ReviewScraper, ChunkingStrategy, VectorStoreRepository, LLMClient
├── scraper/
│   └── trendyol.py                 # TrendyolReviewScraper (httpx.AsyncClient, retries, dedup, partial save)
├── rag/
│   ├── chunking.py                 # SentenceOverlapChunkingStrategy (400/60, deterministic IDs)
│   ├── chroma_repository.py        # ChromaVectorRepository (PersistentClient, cosine, asyncio.to_thread)
│   ├── prompt_builder.py           # Turkish anti-hallucination prompt + JSON/fallback parser
│   ├── claude_client.py            # ClaudeLLMClient (AsyncAnthropic, 503 on missing key/errors)
│   ├── ingestion_service.py        # IngestionService (path guard, stats, batch upsert, reset)
│   └── chat_service.py             # RagChatService (retrieval gate, LLM call, citations, latency_ms)
├── api/
│   ├── dependencies.py             # FastAPI Depends reading request.app.state
│   ├── main.py                     # create_app(settings), lifespan, routers, static /
│   └── routes/
│       ├── health.py               # GET /api/v1/health
│       ├── ingest.py               # POST /api/v1/ingest
│       ├── chat.py                 # POST /api/v1/chat
│       └── stats.py                # GET /api/v1/stats
└── static/
    └── index.html                  # Single-file Tailwind CDN + vanilla JS Turkish chat UI
tests/
├── conftest.py                     # InMemoryVectorStore, FakeLLMClient, AsyncClient + dependency_overrides
├── unit/
│   ├── test_scraper.py             # 4 tests (URL/ID parse, pagination/dedup/empty-skip, 429 retry, partial save)
│   ├── test_chunking.py            # 3 tests (short=1 chunk, long overlap+deterministic IDs, empty=0 chunks)
│   └── test_rag_services.py        # 4 tests (path traversal/404/idempotent ingest, grounded chat, gate refusal, empty-index refusal)
└── api/
    └── test_endpoints.py           # 5 tests (/health 200/503, /ingest 200/404, /chat 200/422/503, /stats 200, / HTML)
```

**Structure Decision**: Matches the existing repository folders (`src/rag_chatbot/{core,domain,scraper,rag,api/routes,static}`, `scripts/`, `data/`, `tests/{unit,api}`) with a clean `src/` layout configured in `pyproject.toml`.

## Key Configuration (`core/config.py`)

`Settings(BaseSettings)` loads `.env` (`ANTHROPIC_API_KEY: str | None = None` so `/health`, `/ingest`, `/stats` run without it; `CLAUDE_MODEL = "claude-sonnet-4-20250514"`; `CLAUDE_TEMPERATURE = 0.1`; `CHROMA_PERSIST_DIR = "chroma_db"`; `CHROMA_COLLECTION = "trendyol_reviews"`; `EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"`; `DATA_DIR = "data"`; `MIN_RELEVANCE_SCORE = 0.35`; `CHUNK_MAX_CHARS = 400`; `CHUNK_OVERLAP_CHARS = 60`; `INGEST_BATCH_SIZE = 128`; `SCRAPER_BASE_URL`; `SCRAPER_DELAY_SECONDS = 1.0`; `SCRAPER_MAX_RETRIES = 3`).

## Complexity Tracking

No Constitution violations; table intentionally empty.
