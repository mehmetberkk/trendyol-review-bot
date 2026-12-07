# Interface Contracts: HTTP API & Scraper CLI

## HTTP Endpoints (`/api/v1` + `/`)

### `GET /api/v1/health`
- **200**: `{"status": "ok", "chroma_ready": true, "indexed_chunks": 1240}`
- **503**: RFC 7807 `ProblemDetail` when ChromaDB is unavailable.

### `POST /api/v1/ingest`
- **Request** (optional body): `{"file_path": "data/reviews.jsonl", "reset": false}`
- **200**: `IngestStats` (`total_read`, `indexed_reviews`, `total_chunks`, `skipped_empty`, `skipped_duplicates`, `duration_ms`).
- **400**: `InvalidPathError` (`file_path` escapes `DATA_DIR`).
- **404**: `DatasetNotFoundError` (file missing; instructs running `scripts/scrape_reviews.py`).
- **422**: Invalid request body (`invalidParams`).

### `POST /api/v1/chat`
- **Request**: `{"question": "Kumaşı kaliteli mi?", "product_id": "12345678", "top_k": 5}`
- **200**: `ChatResponse` (`answer`, `sufficient_evidence`, `citations`, `retrieved_count`, `latency_ms`). Empty index or max score `< 0.35` returns `200` with `sufficient_evidence: false`, `citations: []`.
- **422**: Blank/`<3`/`>500` char question or out-of-range `top_k` (`invalidParams`).
- **503**: `LLMUnavailableError` (missing `ANTHROPIC_API_KEY` or Anthropic SDK/timeout failure; never leaks secrets).

### `GET /api/v1/stats`
- **200**: `{"total_chunks": 1240, "total_reviews": 1050, "products": [{"product_id": "12345678", "product_name": "...", "chunk_count": 620}]}`
- **500**: Unexpected repository error.

### `GET /` & `GET /docs`
- `GET /`: Serves `src/rag_chatbot/static/index.html` (`text/html`).
- `GET /docs`: FastAPI Swagger UI.

## RFC 7807 Error Format (`application/problem+json`)
```json
{
  "type": "urn:rag-chatbot:error:<code_slug>",
  "title": "Human-readable error title",
  "status": 422,
  "detail": "Safe, actionable description without secrets or stack traces.",
  "instance": "/api/v1/chat",
  "invalidParams": [{"name": "body.question", "reason": "String should have at least 3 characters"}]
}
```
(`invalidParams` included on `422 RequestValidationError`.)

## Scraper CLI (`scripts/scrape_reviews.py`)
- Arguments: `--urls <url_or_id ...>` or `--urls-file <path>`, `--output data/reviews.jsonl`, `--max-reviews 1500`.
- Output: UTF-8 JSONL of `Review` objects; prints summary counts (collected, duplicates skipped, empty skipped, partial-save status).
