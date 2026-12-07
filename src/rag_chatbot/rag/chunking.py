from rag_chatbot.domain.models import Review, ReviewChunk

DEFAULT_CHUNK_MAX_CHARS = 400
DEFAULT_CHUNK_OVERLAP_CHARS = 60
SENTENCE_ENDINGS = frozenset({".", "!", "?", "\n"})
MIN_SENTENCE_SPLIT_RATIO = 3


class SentenceOverlapChunkingStrategy:
    """Splits reviews on sentence/word boundaries with configurable character overlap."""

    def __init__(
        self,
        *,
        max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
        overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    ) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive.")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must be >= 0 and < max_chars.")
        self._max_chars = max_chars
        self._overlap_chars = overlap_chars

    def chunk(self, review: Review) -> list[ReviewChunk]:
        """Split a Review into deterministic ReviewChunk instances."""
        text = review.comment.strip()
        if not text:
            return []

        segments = self._split_text(text)
        return [
            ReviewChunk(
                chunk_id=f"{review.review_id}__chunk_{idx}",
                review_id=review.review_id,
                product_id=review.product_id,
                product_name=review.product_name,
                rating=review.rating,
                chunk_index=idx,
                created_at=review.created_at,
                text=segment,
            )
            for idx, segment in enumerate(segments)
        ]

    def _split_text(self, text: str) -> list[str]:
        if len(text) <= self._max_chars:
            return [text]

        segments: list[str] = []
        total_len = len(text)
        start = 0

        while start < total_len:
            end = min(start + self._max_chars, total_len)
            split_at = self._find_split_point(text, start, end, total_len)
            segment = text[start:split_at].strip()
            if segment:
                segments.append(segment)

            if split_at >= total_len:
                break

            next_start = max(split_at - self._overlap_chars, start + 1)
            while next_start < split_at and text[next_start].isspace():
                next_start += 1
            start = next_start

        return segments

    def _find_split_point(self, text: str, start: int, end: int, total_len: int) -> int:
        if end >= total_len:
            return total_len

        min_sentence_idx = start + (self._max_chars // MIN_SENTENCE_SPLIT_RATIO)
        for idx in range(end - 1, min_sentence_idx - 1, -1):
            if text[idx] in SENTENCE_ENDINGS:
                return idx + 1

        for idx in range(end - 1, start, -1):
            if text[idx].isspace():
                return idx

        return end
