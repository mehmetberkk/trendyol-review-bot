import argparse
import asyncio
import sys
from pathlib import Path

from rag_chatbot.core.config import load_settings
from rag_chatbot.core.logging import configure_logging
from rag_chatbot.domain.models import Review
from rag_chatbot.scraper.trendyol import TrendyolReviewScraper, write_reviews_jsonl

DEFAULT_OUTPUT_PATH = Path("data/reviews.jsonl")
DEFAULT_MAX_REVIEWS = 1500


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Trendyol review scraper."""
    parser = argparse.ArgumentParser(
        description="Scrape normalized Trendyol product reviews into UTF-8 JSONL.",
    )
    parser.add_argument(
        "--urls",
        nargs="+",
        default=[],
        help="One or more Trendyol product URLs or numeric content IDs.",
    )
    parser.add_argument(
        "--urls-file",
        type=Path,
        default=None,
        help="Path to a text file containing one Trendyol URL or content ID per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination JSONL path (default: data/reviews.jsonl).",
    )
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=DEFAULT_MAX_REVIEWS,
        help="Maximum total reviews to collect across all targets (default: 1500).",
    )
    return parser.parse_args(argv)


def load_targets(urls: list[str], urls_file: Path | None) -> list[str]:
    """Collect and deduplicate non-empty target URLs/IDs from CLI flags."""
    targets: list[str] = [item.strip() for item in urls if item.strip()]
    if urls_file is not None:
        if not urls_file.is_file():
            raise FileNotFoundError(f"URLs file not found: {urls_file}")
        lines = urls_file.read_text(encoding="utf-8").splitlines()
        targets.extend(line.strip() for line in lines if line.strip() and not line.startswith("#"))
    return list(dict.fromkeys(targets))


async def run_scrape(args: argparse.Namespace) -> int:
    """Execute scraping across targets and write UTF-8 JSONL output."""
    settings = load_settings()
    configure_logging(settings.log_level)

    targets = load_targets(args.urls, args.urls_file)
    if not targets:
        print(
            "Error: provide --urls or --urls-file with at least one product target.",
            file=sys.stderr,
        )
        return 2

    scraper = TrendyolReviewScraper(
        base_url=settings.scraper_base_url,
        delay_seconds=settings.scraper_delay_seconds,
        max_retries=settings.scraper_max_retries,
        timeout_seconds=settings.scraper_timeout_seconds,
    )

    collected: list[Review] = []
    seen_ids: set[str] = set()
    total_skipped_empty = 0
    total_skipped_duplicates = 0
    partial_save = False

    for target in targets:
        remaining = args.max_reviews - len(collected)
        if remaining <= 0:
            break
        batch, skipped_empty = await scraper.scrape_product(target, max_reviews=remaining)
        total_skipped_empty += skipped_empty
        total_skipped_duplicates += scraper.last_run_stats.skipped_duplicates
        partial_save = partial_save or scraper.last_run_stats.partial_save

        for review in batch:
            if review.review_id in seen_ids:
                total_skipped_duplicates += 1
                continue
            seen_ids.add(review.review_id)
            collected.append(review)

    written = write_reviews_jsonl(collected, args.output)
    print(
        f"Scrape complete | collected={written} | "
        f"skipped_duplicates={total_skipped_duplicates} | "
        f"skipped_empty={total_skipped_empty} | "
        f"partial_save={partial_save} | output={args.output}"
    )
    return 0


def main() -> int:
    args = parse_args()
    return asyncio.run(run_scrape(args))


if __name__ == "__main__":
    raise SystemExit(main())
