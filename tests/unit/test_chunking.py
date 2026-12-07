from rag_chatbot.domain.models import Review
from rag_chatbot.rag.chunking import SentenceOverlapChunkingStrategy


def _make_review(comment: str, review_id: str = "rev-1") -> Review:
    return Review(
        review_id=review_id,
        product_id="prod-1",
        product_name="Örnek Ürün",
        rating=5,
        comment=comment,
        created_at="2026-01-15T10:00:00Z",
    )


def test_short_review_stays_single_chunk() -> None:
    strategy = SentenceOverlapChunkingStrategy(max_chars=400, overlap_chars=60)
    review = _make_review("Kumaşı gayet kaliteli, dikişleri düzgün ve tam beden geldi.")

    chunks = strategy.chunk(review)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "rev-1__chunk_0"
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == review.comment


def test_long_review_splits_with_overlap_and_deterministic_ids() -> None:
    strategy = SentenceOverlapChunkingStrategy(max_chars=400, overlap_chars=60)
    sentence = (
        "Ürünün kumaş dokusu oldukça yumuşak, yıkama sonrası çekme yapmadı "
        "ve rengi solmadı. "
    )
    long_comment = sentence * 12  # > 900 chars
    review = _make_review(long_comment, review_id="rev-long")

    chunks = strategy.chunk(review)

    assert len(chunks) >= 3
    assert [c.chunk_id for c in chunks] == [f"rev-long__chunk_{i}" for i in range(len(chunks))]
    assert all(len(c.text) <= 400 for c in chunks)
    # Verify boundary overlap preserves shared trailing/leading text across adjacent chunks
    assert chunks[0].text[-20:] in chunks[1].text


def test_empty_or_whitespace_review_produces_zero_chunks() -> None:
    strategy = SentenceOverlapChunkingStrategy(max_chars=400, overlap_chars=60)
    blank_review = Review.model_construct(
        review_id="rev-empty",
        product_id="prod-1",
        product_name="Örnek Ürün",
        rating=4,
        comment="   \n\t  ",
        created_at="2026-01-15T10:00:00Z",
        verified_purchase=False,
        helpful_count=0,
    )

    assert strategy.chunk(blank_review) == []
