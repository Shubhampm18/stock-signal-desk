"""Shared data models for Stock Signal Desk.

Education and paper trading only. Not investment advice.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Literal, Protocol

from pydantic import BaseModel, Field

EvidenceKind = Literal["price", "news", "fixture", "user_injected"]
ScreeningStatus = Literal["verified", "unverified", "quarantined"]
Stance = Literal["bullish", "bearish", "neutral"]
Direction = Literal["up", "down", "flat"]

DISCLAIMER = (
    "Educational research only. Not investment advice. "
    "Paper trades only. Past data does not predict future returns."
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_symbol(symbol: str) -> str:
    """Return a bare NSE ticker, e.g. 'RELIANCE.NS' -> 'RELIANCE'."""
    cleaned = symbol.strip().upper()
    return cleaned[:-3] if cleaned.endswith(".NS") else cleaned


def make_news_id(url_or_key: str) -> str:
    digest = hashlib.sha1(url_or_key.encode("utf-8")).hexdigest()
    return f"news:{digest}"


class EvidenceDoc(BaseModel):
    id: str
    kind: EvidenceKind
    symbol: str
    source_name: str = ""
    source_url: str = ""
    published_at: datetime | None = None
    title: str = ""
    passages: list[str] = Field(default_factory=list)
    ingested_at: datetime = Field(default_factory=utc_now)


class ScreeningResult(BaseModel):
    status: ScreeningStatus
    flags: list[str] = Field(default_factory=list)
    rationale: str = ""


class Claim(BaseModel):
    text: str
    evidence_ids: list[str] = Field(min_length=1)
    stance: Stance
    confidence: float = Field(ge=0.0, le=1.0)


class Forecast(BaseModel):
    symbol: str
    direction: Direction
    probability: float = Field(ge=0.5, le=1.0)
    horizon_weeks: int = Field(default=4, gt=0)
    key_drivers: list[Claim] = Field(default_factory=list)
    weakest_rejected_argument: str = ""
    what_would_change_my_mind: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


class EvidenceStoreProtocol(Protocol):
    def exists(self, evidence_id: str) -> bool:
        ...

    def get(self, doc_id: str) -> EvidenceDoc | None:
        ...


def validate_citations(forecast: Forecast, store: EvidenceStoreProtocol) -> None:
    """Raise ValueError if any cited evidence_id is not in the store."""
    missing: list[str] = []
    for claim in forecast.key_drivers:
        for evidence_id in claim.evidence_ids:
            if evidence_id not in missing and not store.exists(evidence_id):
                missing.append(evidence_id)
    if missing:
        raise ValueError(f"Unknown evidence_id(s): {', '.join(missing)}")
