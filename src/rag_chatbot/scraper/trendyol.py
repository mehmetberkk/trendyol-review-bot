import asyncio
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import Any

import httpx

from rag_chatbot.core.config import DEFAULT_SCRAPER_BASE_URL
from rag_chatbot.domain.models import MAX_RATING, MIN_RATING, Review

logger = logging.getLogger(__name__)

PRODUCT_ID_URL_PATTERN = re.compile(r"-p-(\d+)")
NUMERIC_ID_PATTERN = re.compile(r"^\d+$")

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset(
    {
        HTTPStatus.TOO_MANY_REQUESTS,
        HTTPStatus.INTERNAL_SERVER_ERROR,
        HTTPStatus.BAD_GATEWAY,
        HTTPStatus.SERVICE_UNAVAILABLE,
        HTTPStatus.GATEWAY_TIMEOUT,
    }
)
DEFAULT_PAGE_SIZE = 50
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
MILLISECOND_TIMESTAMP_THRESHOLD = 10_000_000_000
DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}

SleepFn = Callable[[float], Awaitable[None]]


@dataclass(slots=True)
class ScrapeRunStats:
    """Detailed counts captured during a scrape run."""

    collected: int = 0
    skipped_empty: int = 0
    skipped_duplicates: int = 0
    partial_save: bool = False


def _normalize_timestamp(raw_value: object) -> str:
    """Convert epoch seconds/milliseconds or ISO strings into an ISO-8601 UTC string."""
    if isinstance(raw_value, int | float):
        seconds = (
            raw_value / 1000.0 if raw_value > MILLISECOND_TIMESTAMP_THRESHOLD else float(raw_value)
        )
        return datetime.fromtimestamp(seconds, tz=UTC).isoformat()
    if isinstance(raw_value, str) and raw_value.strip():
        return raw_value.strip()
    return datetime.now(tz=UTC).isoformat()


def _extract_reviews_payload(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Extract review items, totalPages, and optional product name from Trendyol JSON."""
    result = payload.get("result")
    container: dict[str, Any] = result if isinstance(result, dict) else payload

    product_reviews = container.get("productReviews")
    if isinstance(product_reviews, dict):
        items = product_reviews.get("content")
        total_pages = product_reviews.get("totalPages", 1)
    else:
        items = container.get("content")
        total_pages = container.get("totalPages", 1)

    product_name: str | None = None
    product_info = container.get("product")
    if isinstance(product_info, dict) and isinstance(product_info.get("name"), str):
        product_name = product_info["name"].strip() or None

    raw_items = (
        [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    )
    parsed_pages = int(total_pages) if isinstance(total_pages, int) and total_pages > 0 else 1
    return raw_items, parsed_pages, product_name


def _parse_review_item(
    item: dict[str, Any],
    *,
    product_id: str,
    fallback_product_name: str,
) -> Review | None:
    """Convert a raw Trendyol review dictionary into a Review, or None if comment is empty."""
    raw_comment = item.get("comment")
    comment = raw_comment.strip() if isinstance(raw_comment, str) else ""
    if not comment:
        return None

    raw_id = item.get("id") if item.get("id") is not None else item.get("reviewId")
    if raw_id is None:
        return None

    raw_rating = item.get("rate") if item.get("rate") is not None else item.get("rating", 5)
    try:
        rating = max(MIN_RATING, min(MAX_RATING, int(raw_rating)))
    except (TypeError, ValueError):
        return None

    raw_name = item.get("productName")
    product_name = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else fallback_product_name
    )
    raw_date = (
        item.get("commentDateISOtype")
        or item.get("createdDate")
        or item.get("lastModifiedDate")
        or item.get("created_at")
    )
    raw_helpful = item.get("reviewLikeCount")
    if raw_helpful is None:
        raw_helpful = item.get("helpfulCount", 0)

    return Review(
        review_id=str(raw_id),
        product_id=product_id,
        product_name=product_name,
        rating=rating,
        comment=comment,
        created_at=_normalize_timestamp(raw_date),
        verified_purchase=bool(item.get("verifiedPurchase", False)),
        helpful_count=max(0, int(raw_helpful or 0)),
    )


def write_reviews_jsonl(reviews: Sequence[Review], output_path: Path) -> int:
    """Write normalized Review objects as UTF-8 JSONL and return count written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for review in reviews:
            handle.write(review.model_dump_json() + "\n")
    return len(reviews)


class TrendyolReviewScraper:
    """Decoupled async Trendyol product review scraper with retries and deduplication."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_SCRAPER_BASE_URL,
        delay_seconds: float = 1.0,
        max_retries: int = 3,
        timeout_seconds: float = 15.0,
        page_size: int = DEFAULT_PAGE_SIZE,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: SleepFn = asyncio.sleep,
    ) -> None:
        self._base_url = base_url
        self._delay_seconds = delay_seconds
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._page_size = page_size
        self._external_client = client
        self._transport = transport
        self._sleep = sleep_fn
        self.last_run_stats = ScrapeRunStats()

    def parse_product_id(self, target: str) -> str:
        """Extract numeric Trendyol contentId from a product URL or raw numeric string."""
        cleaned = target.strip()
        if not cleaned:
            raise ValueError("Target product URL or ID cannot be empty.")
        if NUMERIC_ID_PATTERN.match(cleaned):
            return cleaned
        match = PRODUCT_ID_URL_PATTERN.search(cleaned)
        if match:
            return match.group(1)
        raise ValueError(f"Could not extract Trendyol numeric contentId from: {target}")

    async def scrape_product(self, target: str, max_reviews: int) -> tuple[list[Review], int]:
        """Fetch paginated reviews for one product and return (reviews, skipped_empty)."""
        if max_reviews <= 0:
            self.last_run_stats = ScrapeRunStats()
            return [], 0

        product_id = self.parse_product_id(target)
        stats = ScrapeRunStats()
        reviews: list[Review] = []
        seen_ids: set[str] = set()

        owns_client = self._external_client is None
        client = self._external_client or httpx.AsyncClient(
            headers=DEFAULT_HEADERS,
            timeout=self._timeout_seconds,
            transport=self._transport,
        )

        try:
            page = 0
            total_pages = 1
            while page < total_pages and len(reviews) < max_reviews:
                if page > 0 and self._delay_seconds > 0:
                    await self._sleep(self._delay_seconds)

                payload = await self._fetch_page_with_retries(client, product_id, page)
                if payload is None:
                    stats.partial_save = True
                    break

                raw_items, total_pages, payload_product_name = _extract_reviews_payload(payload)
                if not raw_items:
                    break

                fallback_name = payload_product_name or f"Trendyol Product {product_id}"
                for item in raw_items:
                    if len(reviews) >= max_reviews:
                        break
                    parsed = _parse_review_item(
                        item,
                        product_id=product_id,
                        fallback_product_name=fallback_name,
                    )
                    if parsed is None:
                        stats.skipped_empty += 1
                        continue
                    if parsed.review_id in seen_ids:
                        stats.skipped_duplicates += 1
                        continue
                    seen_ids.add(parsed.review_id)
                    reviews.append(parsed)

                page += 1
        finally:
            if owns_client:
                await client.aclose()

        stats.collected = len(reviews)
        self.last_run_stats = stats
        return reviews, stats.skipped_empty

    async def _fetch_page_with_retries(
        self,
        client: httpx.AsyncClient,
        product_id: str,
        page: int,
    ) -> dict[str, Any] | None:
        """Fetch one page with exponential backoff; returns None if retries are exhausted."""
        url = self._base_url.format(content_id=product_id)
        params: dict[str, int] = {"page": page, "size": self._page_size}

        for attempt in range(self._max_retries + 1):
            try:
                response = await client.get(url, params=params)
                if response.status_code == HTTPStatus.OK:
                    data = response.json()
                    return data if isinstance(data, dict) else None
                if response.status_code not in RETRYABLE_STATUS_CODES:
                    logger.warning(
                        "Non-retryable status %s for product=%s page=%s",
                        response.status_code,
                        product_id,
                        page,
                    )
                    return None
                wait_seconds = self._compute_backoff(attempt, response.headers.get("Retry-After"))
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                logger.warning(
                    "Scraper request error on product=%s page=%s attempt=%s: %s",
                    product_id,
                    page,
                    attempt + 1,
                    exc,
                )
                wait_seconds = self._compute_backoff(attempt, None)

            if attempt >= self._max_retries:
                logger.warning(
                    "Exhausted retries for product=%s page=%s; saving partial results.",
                    product_id,
                    page,
                )
                return None
            await self._sleep(wait_seconds)

        return None

    def _compute_backoff(self, attempt: int, retry_after_header: str | None) -> float:
        if retry_after_header is not None:
            try:
                parsed = float(retry_after_header)
                if parsed >= 0:
                    return parsed
            except ValueError:
                pass
        base = self._delay_seconds if self._delay_seconds > 0 else DEFAULT_BACKOFF_BASE_SECONDS
        return float(base * (2**attempt))
