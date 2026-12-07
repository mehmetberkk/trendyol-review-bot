# Technical Research: Trendyol Product Review RAG Chatbot

## 1. Local Multilingual Embeddings
- **Decision**: Use `sentence-transformers` with `paraphrase-multilingual-MiniLM-L12-v2` via ChromaDB's `SentenceTransformerEmbeddingFunction` and `hnsw:space="cosine"`.
- **Rationale**: Strong Turkish semantic similarity, zero paid API keys, runs locally on CPU, and aligns with Constitution Principle IV.
- **Alternatives considered**: Paid embedding APIs (forbidden by Constitution IV); default English-only `all-MiniLM-L6-v2` (weak Turkish recall).

## 2. Async Safety for Blocking ChromaDB Calls
- **Decision**: Wrap synchronous `chromadb.PersistentClient` operations (`upsert`, `query`, `count`, `get`, `delete_collection`) in `asyncio.to_thread(...)` inside `ChromaVectorRepository` and normalize cosine distance as `max(0.0, min(1.0, 1.0 - distance))`.
- **Rationale**: Prevents blocking the FastAPI event loop during batched ingestion (`batch_size=128`) and search while keeping cosine similarity strictly in `[0.0, 1.0]`.
- **Alternatives considered**: Running blocking calls directly in async routes (stalls event loop); external Chroma HTTP server (unnecessary container complexity for single-node deployment).

## 3. Two-Layer Anti-Hallucination & Structured Claude Output
- **Decision**: Enforce Layer 1 Retrieval Gate (`max_score < 0.35` or empty index -> skip LLM, return Turkish refusal) and Layer 2 Turkish system prompt commanding `ClaudeLLMClient` (`temperature=0.1`) to emit JSON `{"answer": "...", "sufficient_evidence": true/false}` with a safe non-JSON text fallback parser.
- **Rationale**: Deterministically avoids LLM calls when evidence is missing and maps model-detected insufficiency cleanly into `ChatResponse.sufficient_evidence`.
- **Alternatives considered**: Free-text parsing with regex heuristics (brittle); Anthropic tool-use schema (extra token overhead for a 2-field payload).

## 4. Decoupled Scraper & Offline Testability
- **Decision**: Implement `TrendyolReviewScraper` with `httpx.AsyncClient` accepting an optional injected client/transport (`httpx.MockTransport` in tests), compiled regex `-p-(\d+)` / raw digit parsing, polite delay (`SCRAPER_DELAY_SECONDS`), exponential backoff on `429`/`5xx`/timeouts, and partial JSONL flush on exhausted retries.
- **Rationale**: Keeps scraping completely decoupled from FastAPI runtime and enables 100% offline unit tests without network calls.
- **Alternatives considered**: Selenium/Playwright browser scraping (heavy runtime footprint, fragile in CI).

## 5. FastAPI DI & Container Size Optimization
- **Decision**: Initialize services in `create_app(settings)` `lifespan` onto `app.state` and expose them via `api/dependencies.py` `Depends` providers; use multi-stage `Dockerfile` installing CPU-only PyTorch wheel index (`https://download.pytorch.org/whl/cpu`) before `sentence-transformers`.
- **Rationale**: Eliminates global mutable singletons, makes `app.dependency_overrides` trivial in tests, and avoids multi-GB CUDA layers in Docker images.
- **Alternatives considered**: Module-level global singletons (forbidden by Constitution I); default CUDA PyTorch wheel (bloated container image).
