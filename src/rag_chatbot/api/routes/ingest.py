from typing import Annotated

from fastapi import APIRouter, Body, Depends

from rag_chatbot.api.dependencies import get_ingestion_service
from rag_chatbot.domain.models import IngestRequest, IngestStats
from rag_chatbot.rag.ingestion_service import IngestionService

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestStats)
async def ingest_reviews(
    ingestion_service: Annotated[IngestionService, Depends(get_ingestion_service)],
    payload: Annotated[IngestRequest | None, Body()] = None,
) -> IngestStats:
    """Chunk and upsert reviews from a validated JSONL dataset inside data/."""
    resolved = payload or IngestRequest()
    return await ingestion_service.ingest_file(
        file_path=resolved.file_path,
        reset=resolved.reset,
    )
