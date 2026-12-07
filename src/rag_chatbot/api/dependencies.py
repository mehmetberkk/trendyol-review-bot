from fastapi import Request

from rag_chatbot.core.config import Settings
from rag_chatbot.domain.protocols import VectorStoreRepository
from rag_chatbot.rag.chat_service import RagChatService
from rag_chatbot.rag.ingestion_service import IngestionService


def get_settings(request: Request) -> Settings:
    """Provide application Settings from FastAPI app state."""
    return request.app.state.settings


def get_vector_repo(request: Request) -> VectorStoreRepository:
    """Provide VectorStoreRepository from FastAPI app state."""
    return request.app.state.vector_repo


def get_ingestion_service(request: Request) -> IngestionService:
    """Provide IngestionService from FastAPI app state."""
    return request.app.state.ingestion_service


def get_chat_service(request: Request) -> RagChatService:
    """Provide RagChatService from FastAPI app state."""
    return request.app.state.chat_service
