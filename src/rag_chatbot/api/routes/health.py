from typing import Annotated

from fastapi import APIRouter, Depends

from rag_chatbot.api.dependencies import get_vector_repo
from rag_chatbot.core.exceptions import VectorStoreError
from rag_chatbot.domain.models import HealthResponse
from rag_chatbot.domain.protocols import VectorStoreRepository

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(
    vector_repo: Annotated[VectorStoreRepository, Depends(get_vector_repo)],
) -> HealthResponse:
    """Check vector store readiness and return indexed chunk count."""
    ready = await vector_repo.is_ready()
    if not ready:
        raise VectorStoreError("Vector store is not ready.")
    indexed_chunks = await vector_repo.count()
    return HealthResponse(
        status="ok",
        chroma_ready=True,
        indexed_chunks=indexed_chunks,
    )
