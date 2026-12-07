from typing import Annotated

from fastapi import APIRouter, Depends

from rag_chatbot.api.dependencies import get_vector_repo
from rag_chatbot.domain.models import StatsResponse
from rag_chatbot.domain.protocols import VectorStoreRepository

router = APIRouter(tags=["stats"])


@router.get("/stats", response_model=StatsResponse)
async def get_index_stats(
    vector_repo: Annotated[VectorStoreRepository, Depends(get_vector_repo)],
) -> StatsResponse:
    """Return total chunk/review counts and per-product breakdown."""
    return await vector_repo.get_stats()
