from typing import Annotated

from fastapi import APIRouter, Depends

from rag_chatbot.api.dependencies import get_chat_service
from rag_chatbot.domain.models import ChatRequest, ChatResponse
from rag_chatbot.rag.chat_service import RagChatService

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat_with_reviews(
    payload: ChatRequest,
    chat_service: Annotated[RagChatService, Depends(get_chat_service)],
) -> ChatResponse:
    """Answer a Turkish question strictly grounded in indexed Trendyol reviews."""
    return await chat_service.answer_question(payload)
