"""Ingestion pipeline: fetch prices + news, screen everything, store, return items."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from src.data.news import fetch_news
from src.data.prices import fetch_prices
from src.ingest.screen import screen
from src.models import EvidenceDoc, ScreeningResult, normalize_symbol
from src.store import EvidenceStore

logger = logging.getLogger(__name__)


def ingest(
    symbol: str,
    llm: Any = None,
    store: EvidenceStore | None = None,
    fetch_prices_fn: Callable[[str], EvidenceDoc] | None = None,
    fetch_news_fn: Callable[[str], list[EvidenceDoc]] | None = None,
) -> list[tuple[EvidenceDoc, ScreeningResult]]:
    """Fetch, screen and store all items for one symbol. Returns stored (doc, screening) pairs.

    A price-fetch failure logs a warning and continues to news; a news-fetch
    failure likewise returns whatever was already stored.
    """
    ticker_symbol = normalize_symbol(symbol)
    if not ticker_symbol:
        raise ValueError("symbol is required")

    active_store = store or EvidenceStore()
    price_fetcher = fetch_prices_fn or fetch_prices
    news_fetcher = fetch_news_fn or fetch_news

    stored: list[tuple[EvidenceDoc, ScreeningResult]] = []

    try:
        price_doc = price_fetcher(ticker_symbol)
    except Exception as exc:
        logger.warning("Price fetch failed for %s: %s", ticker_symbol, exc)
    else:
        price_screening = screen(price_doc, llm=llm)
        active_store.save_item(price_doc, price_screening)
        stored.append((price_doc, price_screening))

    try:
        news_docs = news_fetcher(ticker_symbol)
    except Exception as exc:
        logger.warning("News fetch failed for %s: %s", ticker_symbol, exc)
        news_docs = []

    for news_doc in news_docs:
        news_screening = screen(news_doc, llm=llm)
        active_store.save_item(news_doc, news_screening)
        stored.append((news_doc, news_screening))

    logger.info("Ingested %d item(s) for %s", len(stored), ticker_symbol)
    return stored
