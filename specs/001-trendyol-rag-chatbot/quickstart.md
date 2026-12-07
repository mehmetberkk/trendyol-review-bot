# Quickstart & Validation Guide

## Prerequisites
- Python 3.11+ (or Docker + Docker Compose)
- `ANTHROPIC_API_KEY` in `.env` (copied from `.env.example`) for live `/api/v1/chat`

## 1. Install & Run Offline Test Suite (Zero Network / API Calls)
```bash
pip install -e ".[dev]"
pytest -v
ruff check src tests scripts
```
**Expected**: >=16 isolated unit & API tests pass 100% offline with zero live Trendyol or Anthropic calls.

## 2. Scrape Trendyol Reviews (Decoupled CLI)
```bash
python scripts/scrape_reviews.py --urls "https://www.trendyol.com/...-p-12345678" --output data/reviews.jsonl --max-reviews 1500
```
**Expected**: Deduplicated UTF-8 JSONL written to `data/reviews.jsonl` (see `contracts/api.md`).

## 3. Run API & Web Demo Locally
```bash
uvicorn rag_chatbot.api.main:create_app --factory --host 0.0.0.0 --port 8000
```
- Open `http://localhost:8000/` for the single-file Turkish chat UI and `http://localhost:8000/docs` for Swagger UI.
- Trigger ingestion: `POST /api/v1/ingest` with `{"file_path": "data/reviews.jsonl", "reset": false}`.
- Verify `/api/v1/health`, `/api/v1/stats`, and `/api/v1/chat` (grounded Turkish answer + citations; off-topic query returns `sufficient_evidence: false`).

## 4. Docker Validation
```bash
docker compose up --build -d
```
**Expected**: Multi-stage CPU-only image builds cleanly; `./data` and named volume `chroma_data` persist across `docker compose restart`.
