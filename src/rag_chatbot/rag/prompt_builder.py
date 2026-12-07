import json
import re
from collections.abc import Sequence

from rag_chatbot.domain.models import LLMGenerationResult, RetrievedChunk

TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "İncelenen ürün yorumlarında bu soruyu güvenilir şekilde yanıtlamak için "
    "yeterli kanıt bulunmamaktadır."
)

SYSTEM_PROMPT = (
    "Sen Trendyol müşteri yorumlarına dayalı çalışan, "
    "kesinlikle kaynak odaklı bir Türkçe ürün analiz asistanısın.\n\n"
    "ZORUNLU KURALLAR:\n"
    "1. SADECE sana verilen [Kaynak N | ...] yorum parçalarındaki bilgilere "
    "dayanarak Türkçe yanıt ver.\n"
    "2. Yorumlarda açıkça geçmeyen teknik özellik, fiyat, garanti, kargo süresi "
    "veya tıbbi/sağlık iddiası ASLA uydurma.\n"
    "3. Olumlu ve olumsuz müşteri deneyimlerini tarafsız şekilde özetle; yanıtında "
    "dayandığın kaynak numaralarını belirt (ör. [Kaynak 1], [Kaynak 2]).\n"
    "4. Eğer verilen yorumlar soruyu yanıtlamak için yetersiz veya ilgisizse, "
    "yeterli kanıt olmadığını açıkça belirt ve `sufficient_evidence` değerini "
    "`false` yap.\n"
    "5. Yanıtını YALNIZCA geçerli bir JSON nesnesi olarak döndür:\n"
    '{"answer": "<Türkçe yanıt>", "sufficient_evidence": true veya false}'
)

JSON_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def build_user_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    """Format the user question and numbered Turkish review context blocks."""
    context_blocks = [
        (
            f"[Kaynak {idx} | review_id={item.chunk.review_id} | "
            f"puan={item.chunk.rating}/5]\n{item.chunk.text}"
        )
        for idx, item in enumerate(chunks, start=1)
    ]
    joined_context = "\n\n".join(context_blocks)
    return (
        f"Müşteri Sorusu: {question.strip()}\n\n"
        f"İlgili Ürün Yorumları:\n{joined_context}\n\n"
        "Sadece yukarıdaki yorumlara dayanarak JSON formatında yanıt ver."
    )


def parse_llm_response(raw_text: str) -> LLMGenerationResult:
    """Parse structured JSON LLM output with a safe fallback for plain-text replies."""
    cleaned = JSON_FENCE_PATTERN.sub("", raw_text.strip()).strip()
    if not cleaned:
        return LLMGenerationResult(
            answer=TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE,
            sufficient_evidence=False,
        )

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
            answer = parsed["answer"].strip() or TURKISH_INSUFFICIENT_EVIDENCE_MESSAGE
            sufficient = bool(parsed.get("sufficient_evidence", False))
            return LLMGenerationResult(answer=answer, sufficient_evidence=sufficient)
    except json.JSONDecodeError:
        pass

    return LLMGenerationResult(answer=cleaned, sufficient_evidence=True)
