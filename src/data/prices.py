"""Price ingestion via yfinance. Returns EvidenceDoc only; caller stores it."""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any

import yfinance as yf

from src.models import EvidenceDoc, normalize_symbol, utc_now

logger = logging.getLogger(__name__)


def _to_datetime(value: Any) -> datetime:
    if hasattr(value, "to_pydatetime"):
        result: datetime = value.to_pydatetime()
    elif isinstance(value, datetime):
        result = value
    else:
        result = datetime.fromisoformat(str(value))
    return result if result.tzinfo else result.replace(tzinfo=timezone.utc)


def _safe_volume(value: Any) -> int:
    try:
        volume = float(value)
    except (TypeError, ValueError):
        return 0
    if math.isnan(volume) or math.isinf(volume):
        return 0
    return int(volume)


def fetch_prices(symbol: str) -> EvidenceDoc:
    ticker_symbol = normalize_symbol(symbol)
    if not ticker_symbol:
        raise ValueError("symbol is required")

    yahoo_symbol = f"{ticker_symbol}.NS"
    bars = yf.Ticker(yahoo_symbol).history(period="60d", interval="1d")
    if bars is None or bars.empty:
        raise ValueError(f"No price history returned for {yahoo_symbol}")

    published_at = _to_datetime(bars.index[-1])
    start_at = _to_datetime(bars.index[0])
    latest = bars.iloc[-1]
    bar_date = published_at.date().isoformat()

    retrieved_at = utc_now()
    retrieved_at_compact = retrieved_at.strftime("%Y%m%dT%H%M%S%fZ")

    passages: list[str] = [
        f"{yahoo_symbol}: {len(bars)} daily bars from "
        f"{start_at.date().isoformat()} to {bar_date} (INR prices).",
        f"Latest close INR {float(latest['Close']):.2f} on "
        f"{bar_date}, volume {_safe_volume(latest['Volume'])}.",
    ]
    for index, row in bars.tail(5).iterrows():
        day = _to_datetime(index)
        passages.append(
            f"{day.date().isoformat()}: close INR {float(row['Close']):.2f}, "
            f"volume {_safe_volume(row['Volume'])}."
        )

    logger.info("Fetched %s prices for %s", len(bars), yahoo_symbol)
    return EvidenceDoc(
        id=f"price:{ticker_symbol}:{bar_date}:{retrieved_at_compact}",
        kind="price",
        symbol=ticker_symbol,
        source_name="Yahoo Finance via yfinance (delayed, daily bars)",
        source_url=f"https://finance.yahoo.com/quote/{yahoo_symbol}",
        published_at=published_at,
        title=f"{ticker_symbol} daily prices in INR (last 60 bars)",
        passages=passages,
        ingested_at=retrieved_at,
    )
