---

description: "Execution-ready task list for Trendyol Product Review RAG Chatbot"
---

# Tasks: Trendyol Product Review RAG Chatbot

**Input**: Design documents from `/specs/001-trendyol-rag-chatbot/`
**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/api.md`, `.specify/memory/constitution.md`

## Format: `- [ ] [TaskID] [P?] [Story?] Description with exact file path`

- **[P]**: Parallelizable (distinct files, no dependency on incomplete tasks)
- **[Story]**: Maps to `spec.md` stories (`US1` Grounded Turkish Q&A, `US2` Ingestion & Vectorization, `US3` Scraper CLI, `US4` FastAPI & Web UI)

---

## Phase 1: Packaging, Core, Domain & Decoupled Scraper

**Purpose**: Establish Python 3.11+ `src/` packaging, typed settings/logging/RFC 7807 error handlers, pure Pydantic v2 domain models & protocols, and the decoupled Trendyol CLI scraper.

- [X] T001 Create project packaging and lint/test config in `pyproject.toml` (Python 3.11+, `src/rag_chatbot` layout, deps + dev deps `pytest`, `pytest-asyncio`, `ruff`, `pytest` `asyncio_mode = "auto"`), `.env.example`, `.gitignore`, and package `__init__.py` files under `src/rag_chatbot/`
- [X] T002 [P] Implement `Settings(BaseSettings)` (`ANTHROPIC_API_KEY: str | None = None` and all typed defaults from `plan.md`) in `src/rag_chatbot/core/config.py`, structured JSON logging in `src/rag_chatbot/core/logging.py`, domain exceptions (`InvalidPathError`, `DatasetNotFoundError`, `LLMUnavailableError`, `VectorStoreError`) in `src/rag_chatbot/core/exceptions.py`, and RFC 7807 `ProblemDetail` (`application/problem+json` with `type`, `title`, `status`, `detail`, `instance`, and `invalidParams` on `RequestValidationError` -> 422) in `src/rag_chatbot/core/error_handlers.py`
- [X] T003 [P] Implement pure Pydantic v2 models in `src/rag_chatbot/domain/models.py` enforcing all canonical constraints in `data-model.md` (`Review.review_id`, `Review.product_id`, `Review.product_name`, `Review.rating`, `Review.comment`, `Review.created_at`, `Review.verified_purchase`, `Review.helpful_count`; `ReviewChunk.chunk_id`, `ReviewChunk.review_id`, `ReviewChunk.product_id`, `ReviewChunk.product_name`, `ReviewChunk.rating`, `ReviewChunk.chunk_index`, `ReviewChunk.created_at`, `ReviewChunk.text`; `RetrievedChunk.chunk`, `RetrievedChunk.score`; `ChatRequest.question`, `ChatRequest.product_id`, `ChatRequest.top_k`; `Citation.review_id`, `Citation.product_id`, `Citation.rating`, `Citation.snippet`, `Citation.score`; `ChatResponse.answer`, `ChatResponse.sufficient_evidence`, `ChatResponse.citations`, `ChatResponse.retrieved_count`, `ChatResponse.latency_ms`; `IngestRequest.file_path`, `IngestRequest.reset`; `IngestStats.total_read`, `IngestStats.indexed_reviews`, `IngestStats.total_chunks`, `IngestStats.skipped_empty`, `IngestStats.skipped_duplicates`, `IngestStats.duration_ms`; `HealthResponse.status`, `HealthResponse.chroma_ready`, `HealthResponse.indexed_chunks`; `ProductStat.product_id`, `ProductStat.product_name`, `ProductStat.chunk_count`; `StatsResponse.total_chunks`, `StatsResponse.total_reviews`, `StatsResponse.products`; `LLMGenerationResult.answer`, `LLMGenerationResult.sufficient_evidence`) and `typing.Protocol` interfaces (`ReviewScraper`, `ChunkingStrategy`, `VectorStoreRepository`, `LLMClient`) in `src/rag_chatbot/domain/protocols.py`
- [X] T004 [US3] Implement `TrendyolReviewScraper` (`ReviewScraper` protocol) in `src/rag_chatbot/scraper/trendyol.py` with compiled regex `-p-(\d+)` / numeric ID parsing, injectable `httpx.AsyncClient`/transport, realistic browser headers, polite delay (`SCRAPER_DELAY_SECONDS`), exponential backoff on `429`/`5xx`/timeouts, `review_id` deduplication, trimmed/empty-comment skipping with counts, and graceful partial-result return on exhausted retries
- [X] T005 [US3] Implement decoupled scraper CLI in `scripts/scrape_reviews.py` (`--urls`, `--urls-file`, `--output data/reviews.jsonl`, `--max-reviews 1500`) exporting normalized UTF-8 JSONL with partial save on failure and summary counts per `contracts/api.md`

**Checkpoint**: Core/domain contracts and standalone scraper CLI complete; scraper is independently testable offline.

---

## Phase 2: RAG Pipeline, Async FastAPI, Single-File UI & Docker

**Purpose**: Build local multilingual chunking/vectorization, two-layer Turkish anti-hallucination RAG chat, `/api/v1` async endpoints with DI, lightweight HTML/Tailwind/JS chat UI, and multi-stage Docker packaging.

- [X] T006 [P] [US2] Implement `SentenceOverlapChunkingStrategy` (`ChunkingStrategy` protocol) in `src/rag_chatbot/rag/chunking.py` (`<= 400` chars 1 chunk; `> 400` chars split on sentence/word boundaries with `max_chars=400`, `overlap=60`; deterministic `ReviewChunk.chunk_id = f"{review_id}__chunk_{chunk_index}"` per `data-model.md`)
- [X] T007 [P] [US2] Implement `ChromaVectorRepository` (`VectorStoreRepository` protocol) in `src/rag_chatbot/rag/chroma_repository.py` using `chromadb.PersistentClient`, `hnsw:space="cosine"`, `SentenceTransformerEmbeddingFunction("paraphrase-multilingual-MiniLM-L12-v2")`, normalized `RetrievedChunk.score = max(0.0, min(1.0, 1.0 - distance))`, `asyncio.to_thread` wrappers for all blocking calls, and `upsert_chunks`, `search`, `reset`, `count`, `get_stats`, `is_ready`
- [X] T008 [P] [US1] Implement strict Turkish anti-hallucination system prompt, numbered `[Kaynak N | review_id=... | puan=.../5]` context formatter, and JSON `{"answer","sufficient_evidence"}` parser with safe non-JSON fallback in `src/rag_chatbot/rag/prompt_builder.py`, plus `ClaudeLLMClient` (`LLMClient` protocol via `anthropic.AsyncAnthropic`, `temperature=0.1`, raising `LLMUnavailableError` 503 on missing key/API/timeout errors without leaking secrets) in `src/rag_chatbot/rag/claude_client.py`
- [X] T009 [US2] Implement `IngestionService` in `src/rag_chatbot/rag/ingestion_service.py` with strict `DATA_DIR.resolve()` path traversal guard (`InvalidPathError` 400), missing-file check (`DatasetNotFoundError` 404), empty/malformed/duplicate counters, optional `reset()`, batched upsert (`batch_size=128`), and `duration_ms` returning `IngestStats`
- [X] T010 [US1] Implement `RagChatService` in `src/rag_chatbot/rag/chat_service.py` with Layer-1 Retrieval Gate (empty index or max score `< 0.35` -> skip LLM, return Turkish refusal with `sufficient_evidence=False`, `citations=[]`), Layer-2 LLM call, `Citation` list (`Citation.snippet <= 220` per `data-model.md`, `citations=[]` when `sufficient_evidence=False`), and `latency_ms` returning `ChatResponse`
- [X] T011 [US4] Wire FastAPI `Depends` providers reading `request.app.state` in `src/rag_chatbot/api/dependencies.py`, async routers (`GET /api/v1/health`, `POST /api/v1/ingest` accepting optional body via `Body(default_factory=IngestRequest)`, `POST /api/v1/chat`, `GET /api/v1/stats` per `contracts/api.md`) in `src/rag_chatbot/api/routes/health.py`, `src/rag_chatbot/api/routes/ingest.py`, `src/rag_chatbot/api/routes/chat.py`, `src/rag_chatbot/api/routes/stats.py`, and `create_app(settings, vector_repo=None, llm_client=None)` with `lifespan` (bypassing Chroma/model loading when injected fakes are passed), RFC 7807 handlers, `/api/v1` routers, and `GET /` serving `static/index.html` in `src/rag_chatbot/api/main.py`
- [X] T012 [P] [US4] Create self-contained single-file Turkish chat UI (Tailwind CDN + vanilla JS: product dropdown from `/api/v1/stats`, sample Turkish question chips, chat list with collapsible citation cards showing stars/snippet/`review_id`, loading indicator, RFC 7807 error banner) in `src/rag_chatbot/static/index.html`, plus multi-stage CPU-only PyTorch (`https://download.pytorch.org/whl/cpu`) `Dockerfile` and `docker-compose.yml` (`./data:/app/data`, `chroma_data:/app/chroma_db`)

**Checkpoint**: Full RAG pipeline, async API, single-file UI, and Docker packaging implemented.

---

## Phase 3: Offline Pytest Suite (16+), Lint & Documentation

**Purpose**: Verify all stories 100% offline with zero live Trendyol, Anthropic, or model-download calls, document usage, and pass all Constitution V quality gates.

- [X] T013 Create shared offline test doubles (`InMemoryVectorStore`, `FakeLLMClient`) and async `httpx.AsyncClient(transport=ASGITransport(app=app))` fixture using `create_app` with injected fakes / `app.dependency_overrides` in `tests/conftest.py`
- [X] T014 [P] [US3] Write 4 offline scraper unit tests (URL/ID parsing, pagination + deduplication + empty-comment skip, `429` retry backoff recovery, partial save on exhausted retries via `httpx.MockTransport`) in `tests/unit/test_scraper.py`
- [X] T015 [P] [US2] Write 3 offline chunking unit tests (short review stays 1 chunk, long review splits with overlap + deterministic `chunk_id`, empty/whitespace review produces 0 chunks) in `tests/unit/test_chunking.py`
- [X] T016 [P] [US1] Write 4+ offline RAG service unit tests (ingestion path traversal 400, missing file 404, idempotent re-ingest counts, grounded chat with `snippet <= 220` citations, retrieval-gate refusal `< 0.35` skipping LLM, empty-index refusal skipping LLM) in `tests/unit/test_rag_services.py` and 5+ offline API endpoint tests (`/api/v1/health` 200/503, `/api/v1/ingest` 200/400/404, `/api/v1/chat` 200/422 `invalidParams`/503, `/api/v1/stats` 200, `GET /` HTML) in `tests/api/test_endpoints.py`
- [X] T017 Write concise `README.md` (architecture, scraper CLI usage for real Trendyol brand URLs, local & Docker run, offline test verification) and run final quality gate: `pytest -v` (100% offline pass, >=16 tests) and `ruff check src tests scripts`

---

## Dependencies & Execution Order

- **Phase 1**: `T001` -> `T002` & `T003` (parallel) -> `T004` -> `T005`.
- **Phase 2**: Depends on `T002` & `T003`. `T006`, `T007`, `T008`, `T012` run in parallel -> `T009` (depends on `T006`, `T007`) & `T010` (depends on `T007`, `T008`) -> `T011` (depends on `T009`, `T010`).
- **Phase 3**: Depends on Phase 1 & Phase 2. `T013` -> `T014`, `T015`, `T016` (parallel) -> `T017`.

## Parallel Execution Examples

- **Phase 1**: Run `T002` (`core/*`) and `T003` (`domain/*`) in parallel after `T001`.
- **Phase 2**: Run `T006` (`chunking.py`), `T007` (`chroma_repository.py`), `T008` (`prompt_builder.py` + `claude_client.py`), and `T012` (`static/index.html` + Docker files) in parallel.
- **Phase 3**: Run `T014` (`test_scraper.py`), `T015` (`test_chunking.py`), and `T016` (`test_rag_services.py` + `test_endpoints.py`) in parallel after `T013`.

## Implementation Strategy

- **MVP Slice**: Phase 1 (`T001`–`T003`) + Phase 2 (`T006`–`T011`) + `T013`/`T016` delivers end-to-end grounded Turkish RAG Q&A (US1 + US2 + US4) verified offline.
- **Full Delivery**: Add decoupled scraper CLI (`T004`–`T005`, `T014`), single-file UI & Docker (`T012`), remaining unit tests (`T015`), and docs/gates (`T017`).
