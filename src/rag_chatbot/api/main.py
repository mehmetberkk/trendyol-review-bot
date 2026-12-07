from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from rag_chatbot.api.routes import chat, health, ingest, stats
from rag_chatbot.core.config import Settings, load_settings
from rag_chatbot.core.error_handlers import register_exception_handlers
from rag_chatbot.core.logging import configure_logging
from rag_chatbot.domain.protocols import LLMClient, VectorStoreRepository
from rag_chatbot.rag.chat_service import RagChatService
from rag_chatbot.rag.chunking import SentenceOverlapChunkingStrategy
from rag_chatbot.rag.claude_client import ClaudeLLMClient
from rag_chatbot.rag.ingestion_service import IngestionService

API_V1_PREFIX = "/api/v1"
STATIC_INDEX_PATH = Path(__file__).resolve().parent.parent / "static" / "index.html"


def create_app(
    settings: Settings | None = None,
    *,
    vector_repo: VectorStoreRepository | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injected or runtime services."""
    resolved_settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level)

        if vector_repo is not None:
            resolved_vector_repo = vector_repo
        else:
            from rag_chatbot.rag.chroma_repository import ChromaVectorRepository

            resolved_vector_repo = ChromaVectorRepository(
                persist_dir=resolved_settings.chroma_persist_dir,
                collection_name=resolved_settings.chroma_collection,
                embedding_model=resolved_settings.embedding_model,
            )

        resolved_llm_client = llm_client or ClaudeLLMClient(
            api_key=resolved_settings.anthropic_api_key,
            model=resolved_settings.claude_model,
            temperature=resolved_settings.claude_temperature,
        )

        chunking_strategy = SentenceOverlapChunkingStrategy(
            max_chars=resolved_settings.chunk_max_chars,
            overlap_chars=resolved_settings.chunk_overlap_chars,
        )

        app.state.settings = resolved_settings
        app.state.vector_repo = resolved_vector_repo
        app.state.llm_client = resolved_llm_client
        app.state.ingestion_service = IngestionService(
            vector_repo=resolved_vector_repo,
            chunking_strategy=chunking_strategy,
            data_dir=resolved_settings.data_dir,
            batch_size=resolved_settings.ingest_batch_size,
        )
        app.state.chat_service = RagChatService(
            vector_repo=resolved_vector_repo,
            llm_client=resolved_llm_client,
            min_relevance_score=resolved_settings.min_relevance_score,
        )
        yield

    app = FastAPI(
        title="Trendyol Product Review RAG Chatbot",
        version="0.1.0",
        description="Grounded Turkish Q&A over Trendyol customer reviews.",
        lifespan=lifespan,
    )
    register_exception_handlers(app)

    app.include_router(health.router, prefix=API_V1_PREFIX)
    app.include_router(ingest.router, prefix=API_V1_PREFIX)
    app.include_router(chat.router, prefix=API_V1_PREFIX)
    app.include_router(stats.router, prefix=API_V1_PREFIX)

    @app.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        return FileResponse(STATIC_INDEX_PATH, media_type="text/html; charset=utf-8")

    return app
