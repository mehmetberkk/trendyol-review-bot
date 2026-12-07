import json
from pathlib import Path

import httpx
import pytest

from rag_chatbot.scraper.trendyol import TrendyolReviewScraper, write_reviews_jsonl


async def _noop_sleep(_: float) -> None:
    return None


def test_parse_product_id_from_url_and_raw_digits() -> None:
    scraper = TrendyolReviewScraper(sleep_fn=_noop_sleep)

    url = "https://www.trendyol.com/marka/pamuklu-tisort-p-12345678?boutiqueId=61"
    assert scraper.parse_product_id(url) == "12345678"
    assert scraper.parse_product_id("  987654321  ") == "987654321"

    with pytest.raises(ValueError):
        scraper.parse_product_id("https://www.trendyol.com/invalid-url")


async def test_scrape_pagination_dedup_and_empty_skip() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", "0"))
        if page == 0:
            payload = {
                "result": {
                    "product": {"name": "Pamuklu Tişört"},
                    "productReviews": {
                        "totalPages": 2,
                        "content": [
                            {
                                "id": 101,
                                "rate": 5,
                                "comment": "  Kumaşı çok yumuşak ve rahat.  ",
                                "commentDateISOtype": "2026-01-10T12:00:00Z",
                                "verifiedPurchase": True,
                                "reviewLikeCount": 4,
                            },
                            {
                                "id": 102,
                                "rate": 4,
                                "comment": "   ",
                                "commentDateISOtype": "2026-01-11T12:00:00Z",
                            },
                        ],
                    },
                }
            }
        else:
            payload = {
                "result": {
                    "product": {"name": "Pamuklu Tişört"},
                    "productReviews": {
                        "totalPages": 2,
                        "content": [
                            {
                                "id": 101,
                                "rate": 5,
                                "comment": "Tekrar eden yorum.",
                                "commentDateISOtype": "2026-01-10T12:00:00Z",
                            },
                            {
                                "id": 103,
                                "rate": 3,
                                "comment": "Kalıbı biraz dar ama rengi güzel.",
                                "commentDateISOtype": "2026-01-12T12:00:00Z",
                            },
                        ],
                    },
                }
            }
        return httpx.Response(200, json=payload)

    scraper = TrendyolReviewScraper(
        transport=httpx.MockTransport(handler),
        delay_seconds=0.0,
        sleep_fn=_noop_sleep,
    )
    reviews, skipped_empty = await scraper.scrape_product("12345678", max_reviews=100)

    assert [r.review_id for r in reviews] == ["101", "103"]
    assert reviews[0].comment == "Kumaşı çok yumuşak ve rahat."
    assert reviews[0].product_name == "Pamuklu Tişört"
    assert skipped_empty == 1
    assert scraper.last_run_stats.skipped_duplicates == 1
    assert scraper.last_run_stats.partial_save is False


async def test_scrape_retries_on_429_and_recovers() -> None:
    attempts = 0
    sleep_calls: list[float] = []

    async def track_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.5"})
        return httpx.Response(
            200,
            json={
                "result": {
                    "productReviews": {
                        "totalPages": 1,
                        "content": [
                            {
                                "id": 201,
                                "rate": 5,
                                "comment": "Hızlı kargo ve kaliteli paketleme.",
                                "commentDateISOtype": "2026-02-01T10:00:00Z",
                            }
                        ],
                    }
                }
            },
        )

    scraper = TrendyolReviewScraper(
        transport=httpx.MockTransport(handler),
        delay_seconds=0.1,
        max_retries=2,
        sleep_fn=track_sleep,
    )
    reviews, _ = await scraper.scrape_product("55555", max_reviews=50)

    assert attempts == 2
    assert len(reviews) == 1
    assert reviews[0].review_id == "201"
    assert sleep_calls == [0.5]


async def test_scrape_partial_save_when_retries_exhausted(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("page", "0"))
        if page == 0:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "productReviews": {
                            "totalPages": 2,
                            "content": [
                                {
                                    "id": 301,
                                    "rate": 5,
                                    "comment": "İlk sayfadan gelen geçerli yorum.",
                                    "commentDateISOtype": "2026-02-02T09:00:00Z",
                                }
                            ],
                        }
                    }
                },
            )
        return httpx.Response(429)

    scraper = TrendyolReviewScraper(
        transport=httpx.MockTransport(handler),
        delay_seconds=0.0,
        max_retries=1,
        sleep_fn=_noop_sleep,
    )
    reviews, _ = await scraper.scrape_product("77777", max_reviews=100)

    assert len(reviews) == 1
    assert reviews[0].review_id == "301"
    assert scraper.last_run_stats.partial_save is True

    output_file = tmp_path / "reviews.jsonl"
    written = write_reviews_jsonl(reviews, output_file)
    assert written == 1
    lines = output_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["review_id"] == "301"
