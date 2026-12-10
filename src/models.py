"""Shared data models for Stock Signal Desk.

Education and paper trading only. Not investment advice.
"""

from __future__ import annotations

import hashlib
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Literal, Protocol

from pydantic import BaseModel, Field, model_validator

EvidenceKind = Literal["price", "news", "fixture", "user_injected"]
ScreeningStatus = Literal["verified", "unverified", "quarantined"]
Stance = Literal["bullish", "bearish", "neutral"]
ForecastDirection = Literal["up", "down", "no_call"]
Direction = ForecastDirection
AgentName = Literal["bull", "bear", "quant"]
ViewStatus = Literal["ok", "failed"]

DISCLAIMER = (
    "Educational research only. Not investment advice. "
    "Paper trades only. Past data does not predict future returns."
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def make_run_id() -> str:
    return uuid.uuid4().hex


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
    """One debater assertion. `doc_id`/`passage` may be blank before validation;
    the debate agents drop (and count) any claim that stays ungrounded."""

    text: str
    doc_id: str = ""
    passage: str = ""
    stance: Stance
    confidence: float = Field(ge=0.0, le=1.0)


class Forecast(BaseModel):
    symbol: str
    direction: ForecastDirection
    probability: float = Field(ge=0.5, le=0.95)
    horizon_weeks: int = Field(default=4, gt=0)
    benchmark: str = "^NSEI"
    key_drivers: list[Claim] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    rationale: str = ""
    weakest_rejected_argument: str = ""
    what_would_change_my_mind: list[str] = Field(default_factory=list)
    risk_disclosure: str = DISCLAIMER

    @model_validator(mode="after")
    def _check_direction_probability(self) -> Forecast:
        if self.direction == "no_call" and self.probability != 0.5:
            raise ValueError("no_call forecasts must have probability 0.5")
        if self.direction != "no_call" and self.probability <= 0.5:
            raise ValueError("directional forecasts must have probability above 0.5")
        if not self.citations:
            seen: list[str] = []
            for claim in self.key_drivers:
                if claim.doc_id and claim.doc_id not in seen:
                    seen.append(claim.doc_id)
            self.citations = seen
        return self


class DebateView(BaseModel):
    agent: AgentName
    thesis: str = ""
    claims: list[Claim] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: ViewStatus = "ok"
    error: str = ""
    dropped_claims: int = Field(default=0, ge=0)


class RunRecord(BaseModel):
    run_id: str
    symbol: str
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    docs_in: int = Field(default=0, ge=0)
    docs_screened_out: int = Field(default=0, ge=0)
    claims_dropped: int = Field(default=0, ge=0)
    agent_failures: list[str] = Field(default_factory=list)
    debate_views: list[DebateView] = Field(default_factory=list)
    forecast: Forecast | None = None


class EvidenceStoreProtocol(Protocol):
    def exists(self, evidence_id: str) -> bool:
        ...

    def get(self, doc_id: str) -> EvidenceDoc | None:
        ...


_QUOTE_MAP = {
    "\u2018": "'", "\u2019": "'",          # curly single quotes
    "\u201c": '"', "\u201d": '"',          # curly double quotes
    "\u2013": "-", "\u2014": "-",          # en/em dashes
    "\u00a0": " ",                          # non-breaking space
}


def normalize_for_match(text: str) -> str:
    """Unicode/whitespace-insensitive form for verbatim-ish matching."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in _QUOTE_MAP.items():
        text = text.replace(src, dst)
    return " ".join(text.split()).lower()


def passage_in_doc(doc: EvidenceDoc, passage: str) -> bool:
    """True iff `passage` matches one passage or adjacent passages joined, ignoring case/whitespace/quote style."""
    if not passage:
        return False
    needle = normalize_for_match(passage)
    if not needle:
        return False
    haystack = normalize_for_match("\n".join(doc.passages))
    return needle in haystack


def validate_citations(forecast: Forecast, store: EvidenceStoreProtocol) -> None:
    """Raise ValueError if any key-driver claim is missing, unknown, or ungrounded."""
    missing: list[str] = []
    for claim in forecast.key_drivers:
        if not claim.doc_id or not claim.passage:
            missing.append(claim.doc_id or "<missing doc_id/passage>")
            continue
        if claim.doc_id in missing:
            continue
        if not store.exists(claim.doc_id):
            missing.append(claim.doc_id)
            continue
        doc = store.get(claim.doc_id)
        if doc is None:
            missing.append(claim.doc_id)
        elif not passage_in_doc(doc, claim.passage):
            raise ValueError(
                f"Ungrounded passage for doc_id {claim.doc_id!r}: passage not found verbatim"
            )
    if missing:
        raise ValueError(f"Unknown evidence_id(s): {', '.join(missing)}")
