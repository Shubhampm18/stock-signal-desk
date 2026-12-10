"""RSS news ingestion with a JSON fixture fallback (kind='fixture')."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import feedparser
import requests

from src.models import EvidenceDoc, make_news_id, normalize_symbol, utc_now

logger = logging.getLogger(__name__)

FEEDS: list[tuple[str, str]] = [
    ("Economic Times Markets", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Moneycontrol", "https://www.moneycontrol.com/rss/MCtopnews.xml"),
]

ALIASES: dict[str, list[str]] = {
    "HDFCBANK": ["HDFC Bank", "HDFCBANK"],
    "ICICIBANK": ["ICICI Bank", "ICICIBANK"],
    "SBIN": ["State Bank of India", "SBI", "SBIN"],
    "TCS": ["Tata Consultancy Services", "Tata Consultancy", "TCS"],
    "INFY": ["Infosys", "INFY"],
    "RELIANCE": ["Reliance Industries", "Reliance", "RELIANCE"],
    "ONGC": ["ONGC", "Oil and Natural Gas Corporation"],
    "TATAMOTORS": ["Tata Motors", "TATAMOTORS"],
}

FIXTURE_PATH = Path("data/fixtures/news.json")
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", text)).strip()


def _cap_passages(passages: list[str]) -> list[str]:
    return [passage[:300] for passage in passages]


def _matches_symbol(text: str, symbol: str) -> bool:
    haystack = text.lower()
    for candidate in [symbol, *ALIASES.get(symbol, [])]:
        if len(candidate) <= 4:
            if re.search(rf"\b{re.escape(candidate)}\b", haystack, re.IGNORECASE):
                return True
        elif candidate.lower() in haystack:
            return True
    return False


def _entry_published_at(entry: Any) -> datetime | None:
    parsed = entry.get("published_parsed")
    if not parsed:
        return None
    return datetime(*parsed[:6], tzinfo=timezone.utc)


def _doc_from_entry(entry: Any, source_name: str, symbol: str) -> EvidenceDoc | None:
    link = str(entry.get("link", "")).strip()
    title = _clean_text(str(entry.get("title", "")))
    summary = _clean_text(str(entry.get("summary", "")))
    if not title and not summary:
        return None
    if not _matches_symbol(f"{title} {summary}", symbol):
        return None
    return EvidenceDoc(
        id=make_news_id(link or f"{title}:{entry.get('published', '')}"),
        kind="news",
        symbol=symbol,
        source_name=source_name,
        source_url=link,
        published_at=_entry_published_at(entry),
        title=title,
        passages=_cap_passages([summary] if summary else [title]),
        ingested_at=utc_now(),
    )


def _parse_iso(value: str) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        logger.warning("Bad fixture published_at value: %s", value)
        return None


def _fixture_docs(symbol: str, fixture_path: Path) -> list[EvidenceDoc]:
    if not fixture_path.exists():
        logger.warning("Fixture file not found: %s", fixture_path)
        return []
    try:
        raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read fixtures %s: %s", fixture_path, exc)
        return []
    if not isinstance(raw, list):
        logger.warning("Fixtures %s must be a JSON list", fixture_path)
        return []

    docs: list[EvidenceDoc] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title", ""))
        passages = [str(p) for p in item.get("passages", [])]
        item_symbol = normalize_symbol(str(item.get("symbol", "")))
        if item_symbol != symbol and not _matches_symbol(
            f"{title} {' '.join(passages)}", symbol
        ):
            continue
        source_url = str(item.get("source_url", ""))
        docs.append(
            EvidenceDoc(
                id=make_news_id(source_url or title),
                kind="fixture",
                symbol=item_symbol or symbol,
                source_name=str(item.get("source_name", "Fixture (synthetic test)")),
                source_url=source_url,
                published_at=_parse_iso(str(item.get("published_at", ""))),
                title=title,
                passages=_cap_passages(passages),
                ingested_at=utc_now(),
            )
        )
    return docs


def fetch_news(
    symbol: str,
    feeds: list[tuple[str, str]] | None = None,
    fixture_path: str | Path | None = None,
) -> list[EvidenceDoc]:
    """Fetch matching RSS items; fall back to fixtures when feeds yield nothing."""
    ticker_symbol = normalize_symbol(symbol)
    if not ticker_symbol:
        raise ValueError("symbol is required")

    docs: list[EvidenceDoc] = []
    seen: set[str] = set()
    for source_name, url in FEEDS if feeds is None else feeds:
        try:
            response = requests.get(
                url,
                timeout=10,
                headers={"User-Agent": "StockSignalDesk/0.1 (paper-trading research)"},
            )
            response.raise_for_status()
            parsed = feedparser.parse(response.content)
        except requests.RequestException as exc:
            logger.warning("RSS fetch failed for %s (%s): %s", source_name, url, exc)
            continue

        for entry in parsed.entries:
            doc = _doc_from_entry(entry, source_name, ticker_symbol)
            if doc is not None and doc.id not in seen:
                seen.add(doc.id)
                docs.append(doc)

    if not docs:
        logger.info("No RSS items for %s; using fixture fallback", ticker_symbol)
        docs = _fixture_docs(ticker_symbol, Path(fixture_path or FIXTURE_PATH))

    logger.info("News for %s: %d item(s)", ticker_symbol, len(docs))
    return docs
