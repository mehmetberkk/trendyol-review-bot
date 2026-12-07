# Feature Specification: Trendyol Product Review RAG Chatbot

**Feature Branch**: `001-trendyol-rag-chatbot`

**Created**: 2026-12-07

**Status**: Draft

**Input**: User description: "Trendyol Product Review RAG Chatbot — decoupled scraper CLI, local multilingual ingestion/vectorization pipeline, grounded Turkish RAG chat with anti-hallucination guardrails, async FastAPI `/api/v1` endpoints, and lightweight single-file HTML/Tailwind/JS chat demo."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Grounded Turkish Q&A over Product Reviews (Priority: P1)

A shopper or analyst asks a Turkish question about one or more Trendyol products (optionally filtered by `product_id`) and receives a neutral, grounded Turkish answer citing the exact customer reviews used, or an explicit Turkish refusal when reviews lack sufficient evidence.

**Why this priority**: Core end-user value and primary anti-hallucination requirement (Constitution Principle II).

**Independent Test**: Seed `VectorStoreRepository` with sample review chunks and an offline fake `LLMClient`; verify grounded Turkish answers with `Citation` metadata, retrieval-gate refusal below `min_relevance_score`, and empty-index refusal without calling the LLM.

**Acceptance Scenarios**:

1. **Given** indexed review chunks with similarity score `>= 0.35`, **When** a user sends `ChatRequest` (`question` 3..500 chars, optional `product_id`, optional `top_k` 1..15 default 5), **Then** `RagChatService` retrieves top-k chunks, builds numbered Turkish context blocks (`[Kaynak N | review_id=... | puan=.../5]`), calls `ClaudeLLMClient` (`temperature=0.1`), and returns `ChatResponse` with `answer`, `sufficient_evidence=true`, `citations` (`review_id`, `product_id`, `rating`, `snippet` <= 220 chars, `score` in `[0.0, 1.0]`), `retrieved_count`, and `latency_ms`.
2. **Given** an empty vector store or all retrieved chunks scoring `< 0.35`, **When** a user submits a valid question, **Then** `RagChatService` skips the LLM call and returns `200 OK` with `sufficient_evidence=false`, `citations=[]`, and a clear Turkish refusal message stating reviews lack sufficient evidence.
3. **Given** retrieved chunks exist but do not answer the question, **When** `ClaudeLLMClient` evaluates the prompt, **Then** the Turkish system prompt enforces neutral synthesis without fabricating specs, prices, or medical claims and explicitly states insufficiency.

---

### User Story 2 - Idempotent Review Ingestion & Vector Indexing (Priority: P1)

An operator ingests a normalized `data/reviews.jsonl` file into the local persistent ChromaDB vector store so reviews become searchable without duplicate vectors on re-runs.

**Why this priority**: Required data pipeline feeding the RAG chat service; enables 1,000+ review scale locally without paid embedding APIs.

**Independent Test**: Run `IngestionService` against a fixture JSONL containing short, long, empty, malformed, and duplicate lines; verify `IngestStats` counts, deterministic chunk IDs (`{review_id}__chunk_{chunk_index}`), and zero duplicate vectors across repeated runs.

**Acceptance Scenarios**:

1. **Given** a valid JSONL file inside `data/`, **When** ingestion runs with `reset=false`, **Then** `IngestionService` skips empty/malformed lines (counted in stats), chunks reviews via `SentenceOverlapChunkingStrategy` (`<= 400` chars stays 1 chunk; longer reviews split on sentence/word boundaries with `max_chars=400`, `overlap=60`), embeds locally with `paraphrase-multilingual-MiniLM-L12-v2`, and upserts in batches (`batch_size=128`) into `ChromaVectorRepository` using deterministic IDs `{review_id}__chunk_{chunk_index}` and metadata (`review_id`, `product_id`, `product_name`, `rating`, `chunk_index`, `created_at`).
2. **Given** an already-populated collection, **When** ingestion runs again with `reset=false`, **Then** existing chunks are upserted idempotently without increasing vector count.
3. **Given** an already-populated collection, **When** ingestion runs with `reset=true`, **Then** the existing ChromaDB collection is cleared before indexing.

---

### User Story 3 - Decoupled Trendyol Review Scraper CLI (Priority: P2)

An operator collects 1,000+ customer reviews from one or more Trendyol product URLs or numeric content IDs via CLI into a clean UTF-8 JSONL dataset without coupling scraping to the live API.

**Why this priority**: Supplies real Trendyol review datasets offline while keeping runtime chat completely decoupled from live scraping.

**Independent Test**: Run `TrendyolReviewScraper` against mocked `httpx` responses covering URL/ID parsing, pagination, `429`/`5xx` retries, duplicate IDs, and rating-only reviews; verify normalized JSONL output and skip/dedup counts.

**Acceptance Scenarios**:

1. **Given** `--urls ...` or `--urls-file path.txt` containing Trendyol URLs (`...-p-12345678?...`) or raw numeric `contentId`s, `--output data/reviews.jsonl`, and `--max-reviews` (default `1500`), **When** `scripts/scrape_reviews.py` runs, **Then** it fetches paginated review JSON via `httpx.AsyncClient` with realistic browser headers, polite delay (`SCRAPER_DELAY_SECONDS`), and exponential backoff retries on `429`/`5xx`/timeouts.
2. **Given** fetched reviews include duplicate `review_id`s, surrounding whitespace, or empty/rating-only comments, **When** normalizing records, **Then** the scraper deduplicates by `review_id`, trims text, skips empty comments (recording skip count), and writes UTF-8 JSONL matching the `Review` schema.
3. **Given** an unrecoverable rate limit mid-run, **When** retries are exhausted, **Then** the scraper gracefully saves all already-collected normalized reviews to the output JSONL file.

---

### User Story 4 - Async FastAPI Endpoints & Lightweight Turkish Web Demo (Priority: P2)

Developers and end users interact with the system through documented `/api/v1` REST endpoints (`/docs` Swagger UI) and a single-file Turkish chat UI at `/` with no Node/React build step.

**Why this priority**: Exposes ingestion, health, stats, and grounded chat over HTTP with standardized RFC 7807 error contracts and an immediate demo interface.

**Independent Test**: Exercise all endpoints via `httpx.AsyncClient` with FastAPI dependency overrides injecting fakes; verify status codes, payloads, and RFC 7807 error responses offline.

**Acceptance Scenarios**:

1. **Given** the FastAPI app is running, **When** clients call `/api/v1/health`, `/api/v1/ingest`, `/api/v1/chat`, `/api/v1/stats`, `/`, and `/docs`, **Then** each endpoint adheres to the API contract table below and returns RFC 7807 `ProblemDetail` on errors.
2. **Given** a user opens `/` (`static/index.html`), **When** the page loads, **Then** the product dropdown populates from `/api/v1/stats`, quick Turkish sample question chips are clickable, submitted questions display a loading indicator, responses render collapsible citation cards (`rating` stars, `snippet`, `review_id`), and API errors render in an RFC 7807 error banner.

---

### Edge Cases

- **Invalid question input**: Empty, whitespace-only, `< 3` chars, or `> 500` chars `question` on `POST /api/v1/chat` -> `422 Unprocessable Entity` RFC 7807 `ProblemDetail` with `invalidParams`.
- **Path traversal on ingest**: `file_path` escaping the allowed `data/` directory (e.g., `../.env`) -> `400 Bad Request` RFC 7807.
- **Missing JSONL file**: `POST /api/v1/ingest` when target file does not exist -> `404 Not Found` RFC 7807 with an actionable message instructing the user to run `scripts/scrape_reviews.py` first.
- **LLM unavailable / missing key**: Missing `ANTHROPIC_API_KEY` or Anthropic SDK timeout/error during `POST /api/v1/chat` -> `503 Service Unavailable` RFC 7807 without leaking secrets or stack traces.
- **Empty vector store**: `POST /api/v1/chat` against an empty index -> `200 OK` with `sufficient_evidence=false`, `citations=[]`, and Turkish refusal message (no LLM call).
- **Reset vs. idempotent upsert**: `reset=true` clears the ChromaDB collection prior to indexing; `reset=false` performs idempotent upsert by deterministic chunk ID.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: `scripts/scrape_reviews.py` (backed by `TrendyolReviewScraper`) MUST accept `--urls` or `--urls-file`, `--output` (default `data/reviews.jsonl`), and `--max-reviews` (default `1500`), parse `contentId` from Trendyol URLs or numeric IDs, enforce polite rate limiting (`SCRAPER_DELAY_SECONDS`) and exponential backoff on `429`/`5xx`/timeouts, deduplicate by `review_id`, skip empty comments with counts, and save partial progress on unrecoverable rate limits.
- **FR-002**: The FastAPI runtime MUST NEVER scrape Trendyol live during `/api/v1/chat` or any request lifecycle.
- **FR-003**: `IngestionService` MUST validate that the requested JSONL path resolves inside `data/`, skip empty/malformed lines (recorded in `IngestStats`), chunk reviews via `SentenceOverlapChunkingStrategy` (`<= 400` chars single chunk; `> 400` chars split on sentence/word boundaries with `max_chars=400`, `overlap=60`), embed locally using `paraphrase-multilingual-MiniLM-L12-v2`, and upsert in batches (`batch_size=128`) with deterministic IDs `{review_id}__chunk_{chunk_index}`.
- **FR-004**: `RagChatService` MUST validate `ChatRequest` (`question` 3..500 chars trimmed, optional `product_id`, optional `top_k` 1..15 default 5), retrieve top-k `RetrievedChunk`s with normalized similarity scores in `[0.0, 1.0]`, and short-circuit without calling the LLM when the index is empty or max score `< min_relevance_score` (`0.35`).
- **FR-005**: When evidence passes the retrieval gate, `RagChatService` MUST format numbered Turkish context blocks (`[Kaynak N | review_id=... | puan=.../5]`) and call `ClaudeLLMClient` (Anthropic async SDK, `temperature=0.1`, configurable model e.g. `claude-sonnet-4-20250514`) with a strict Turkish grounding system prompt forbidding fabricated claims and requiring source references and neutral synthesis.
- **FR-006**: `RagChatService` MUST return `ChatResponse` containing `answer`, `sufficient_evidence`, `citations` (each with `review_id`, `product_id`, `rating`, `snippet` truncated to max 220 chars, `score`), `retrieved_count`, and `latency_ms`.
- **FR-007**: The API MUST expose the following endpoints under `/api/v1` plus `/` and `/docs`, returning RFC 7807 `ProblemDetail` for all error responses:

| Method & Path | Purpose | Request | Success | Error Codes (RFC 7807) |
|---|---|---|---|---|
| `GET /api/v1/health` | Liveness & Chroma/config readiness check | — | `200` (`status`, `chroma_ready`, `indexed_chunks`) | `503` |
| `POST /api/v1/ingest` | Trigger chunking & vector indexing from JSONL | Optional `{ "file_path": "data/reviews.jsonl", "reset": false }` | `200` `IngestStats` (`total_read`, `indexed_reviews`, `total_chunks`, `skipped_empty`, `skipped_duplicates`, `duration_ms`) | `400`, `404`, `422` |
| `POST /api/v1/chat` | Ask a Turkish question over indexed product reviews | `ChatRequest` | `200` `ChatResponse` | `400`, `422`, `503` |
| `GET /api/v1/stats` | Index overview & product breakdown for UI selector | — | `200` (`total_chunks`, `total_reviews`, `products: [{product_id, product_name, chunk_count}]`) | `500` |
| `GET /` | Serves `static/index.html` single-file Turkish chat UI | — | `200` HTML | — |

- **FR-008**: `static/index.html` MUST be a self-contained single file (Tailwind CDN + vanilla JS, no Node/React build step) providing a product filter dropdown from `/api/v1/stats`, sample Turkish question chips, chat transcript with collapsible citation cards (`rating` stars, `snippet`, `review_id`), loading indicator, and RFC 7807 error banner.
- **FR-009**: Deployment MUST provide a multi-stage `Dockerfile` and `docker-compose.yml` mounting persistent volumes for ChromaDB storage and `data/`.

### Key Entities *(include if feature involves data)*

- **Domain Models (`src/rag_chatbot/domain/` — pure Pydantic v2)**:
  - `Review`: `review_id`, `product_id`, `product_name`, `rating` (1..5), `comment`, `created_at`, `verified_purchase`, `helpful_count`.
  - `ReviewChunk`: deterministic `chunk_id` (`{review_id}__chunk_{chunk_index}`), `text`, and metadata (`review_id`, `product_id`, `product_name`, `rating`, `chunk_index`, `created_at`).
  - `RetrievedChunk`: `ReviewChunk` payload plus normalized similarity `score` in `[0.0, 1.0]`.
  - `ChatRequest`: `question` (3..500 chars), optional `product_id`, optional `top_k` (1..15, default 5).
  - `Citation`: `review_id`, `product_id`, `rating`, `snippet` (max 220 chars), `score`.
  - `ChatResponse`: `answer`, `sufficient_evidence`, `citations`, `retrieved_count`, `latency_ms`.
  - `IngestStats`: `total_read`, `indexed_reviews`, `total_chunks`, `skipped_empty`, `skipped_duplicates`, `duration_ms`.
- **Protocols (`src/rag_chatbot/domain/` — `typing.Protocol`)**:
  - `ReviewScraper`, `ChunkingStrategy`, `VectorStoreRepository`, `LLMClient`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Ingestion processes 1,000+ reviews through chunking and batched vector upsert cleanly without out-of-memory errors and produces 0 duplicate vectors on repeated `reset=false` runs.
- **SC-002**: 100% of chat queries against an empty index or with all retrieved scores `< 0.35` return `sufficient_evidence=false` and `citations=[]` without invoking the LLM.
- **SC-003**: 100% of grounded chat responses return Turkish answers accompanied by `Citation` objects (`review_id`, `product_id`, `rating`, `snippet` <= 220 chars, `score`) matching retrieved chunks.
- **SC-004**: At least 12 isolated `pytest` + `pytest-asyncio` tests (`tests/unit/` and `tests/api/`) pass 100% offline with zero live Trendyol requests and zero real Anthropic API calls, covering scraper URL parsing/dedup/empty-skip, chunking short/long/overlap, RAG grounded answer + retrieval-gate refusal + empty-index refusal, and all 4 `/api/v1` endpoints including RFC 7807 `404`/`422`/`503`.
- **SC-005**: The containerized application builds and starts cleanly via `Dockerfile` + `docker-compose.yml` with ChromaDB and `data/` persisted across container restarts.

## Assumptions

- `ANTHROPIC_API_KEY` is provided via `.env` (documented in `.env.example`) for live chat; local embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) require no external API key.
- Single-tenant local/demo deployment without user authentication is sufficient for v1.
- Trendyol review responses remain accessible via paginated public product review JSON endpoints when called with polite delays and standard browser headers; scraping failures are isolated to the CLI.
