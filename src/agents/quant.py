"""Deterministic quantitative assessment from daily price bars.

Computes a 20-bar return, 20-day volatility, and return relative to the
^NSEI benchmark. Each metric is packaged as a cited claim whose passage
appears verbatim in a generated price evidence document.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from statistics import stdev

from src.data.prices import PriceBar
from src.models import Claim, DebateView, EvidenceDoc, Stance, normalize_symbol


@dataclass(frozen=True)
class QuantMetrics:
    symbol: str
    bars_available: int
    latest_date: datetime
    latest_close: float
    return_20bar: float
    volatility_20d: float
    benchmark_return_20bar: float | None = None
    relative_return: float | None = None


@dataclass(frozen=True)
class QuantOutput:
    doc: EvidenceDoc | None
    view: DebateView
    metrics: QuantMetrics | None = None


def _stance(value: float) -> Stance:
    if value > 0:
        return "bullish"
    if value < 0:
        return "bearish"
    return "neutral"


def _sorted_bars(bars: Sequence[PriceBar]) -> list[PriceBar]:
    return sorted(bars, key=lambda bar: bar.date)


def compute_quant_metrics(
    symbol: str,
    bars: Sequence[PriceBar],
    benchmark_bars: Sequence[PriceBar] = (),
) -> QuantMetrics:
    """Compute deterministic metrics. Raises ValueError with <21 bars."""
    symbol_clean = normalize_symbol(symbol)
    bars_sorted = _sorted_bars(bars)
    if len(bars_sorted) < 21:
        raise ValueError(
            f"insufficient price bars for {symbol_clean}: "
            f"need at least 21, got {len(bars_sorted)}"
        )

    closes = [bar.close for bar in bars_sorted]
    return_20bar = closes[-1] / closes[-21] - 1.0
    log_returns = [
        math.log(closes[i] / closes[i - 1])
        for i in range(len(closes) - 20, len(closes))
    ]
    volatility_20d = stdev(log_returns) if len(log_returns) > 1 else 0.0

    benchmark_return_20bar: float | None = None
    relative_return: float | None = None
    bench_sorted = _sorted_bars(benchmark_bars)
    bench_eligible = [
        bar for bar in bench_sorted if bar.date.date() <= bars_sorted[-1].date.date()
    ]
    if len(bench_eligible) >= 21:
        benchmark_return_20bar = bench_eligible[-1].close / bench_eligible[-21].close - 1.0
        relative_return = return_20bar - benchmark_return_20bar

    return QuantMetrics(
        symbol=symbol_clean,
        bars_available=len(bars_sorted),
        latest_date=bars_sorted[-1].date,
        latest_close=closes[-1],
        return_20bar=return_20bar,
        volatility_20d=volatility_20d,
        benchmark_return_20bar=benchmark_return_20bar,
        relative_return=relative_return,
    )


def build_quant_evidence(metrics: QuantMetrics) -> EvidenceDoc:
    """Build the citable price document for the computed metrics."""
    latest_date = metrics.latest_date.date().isoformat()
    passages: list[str] = [
        f"{metrics.symbol} 20-bar return {metrics.return_20bar * 100:+.2f}% "
        f"(close {metrics.latest_close:.2f} on {latest_date} vs the close 20 bars earlier).",
        f"{metrics.symbol} 20-day volatility is {metrics.volatility_20d * 100:.2f}% "
        "(standard deviation of daily log returns over 20 bars).",
    ]
    if metrics.relative_return is None or metrics.benchmark_return_20bar is None:
        passages.append(
            f"Relative return versus ^NSEI is unavailable for {metrics.symbol} "
            "(insufficient benchmark bars)."
        )
    else:
        passages.append(
            f"{metrics.symbol} relative return is {metrics.relative_return * 100:+.2f}% "
            f"versus ^NSEI over the comparable 20-bar window "
            f"(benchmark {metrics.benchmark_return_20bar * 100:+.2f}%)."
        )

    return EvidenceDoc(
        id=f"prices:{metrics.symbol}",
        kind="price",
        symbol=metrics.symbol,
        source_name="Computed from daily price bars",
        source_url="",
        published_at=metrics.latest_date,
        title=f"{metrics.symbol} quantitative price metrics",
        passages=passages,
    )


def run_quant_agent(
    symbol: str,
    bars: Sequence[PriceBar],
    benchmark_bars: Sequence[PriceBar] = (),
) -> QuantOutput:
    """Run the deterministic quant view; failures return a failed DebateView."""
    try:
        metrics = compute_quant_metrics(symbol, bars, benchmark_bars)
    except ValueError as exc:
        return QuantOutput(
            doc=None,
            view=DebateView(agent="quant", status="failed", error=str(exc)),
            metrics=None,
        )

    doc = build_quant_evidence(metrics)
    stance = _stance(metrics.return_20bar)
    if stance == "neutral":
        confidence = 0.4
    else:
        confidence = min(0.85, 0.55 + abs(metrics.return_20bar) * 2.0)
    if (
        metrics.relative_return is not None
        and stance != "neutral"
        and _stance(metrics.relative_return) != stance
    ):
        confidence = min(confidence, 0.55)

    claims: list[Claim] = [
        Claim(
            text=doc.passages[0],
            doc_id=doc.id,
            passage=doc.passages[0],
            stance=stance,
            confidence=confidence,
        ),
        Claim(
            text=doc.passages[1],
            doc_id=doc.id,
            passage=doc.passages[1],
            stance="neutral",
            confidence=0.5,
        ),
    ]
    if metrics.relative_return is not None:
        claims.append(
            Claim(
                text=doc.passages[2],
                doc_id=doc.id,
                passage=doc.passages[2],
                stance=_stance(metrics.relative_return),
                confidence=confidence,
            )
        )

    if metrics.relative_return is None:
        relative_segment = "unavailable versus ^NSEI"
    else:
        relative_segment = f"{metrics.relative_return * 100:+.2f}% versus ^NSEI"
    thesis = (
        f"Quantitative stance is {stance}: 20-bar return "
        f"{metrics.return_20bar * 100:+.2f}%, 20-day volatility "
        f"{metrics.volatility_20d * 100:.2f}%, relative return {relative_segment}."
    )

    return QuantOutput(
        doc=doc,
        view=DebateView(
            agent="quant",
            thesis=thesis,
            claims=claims,
            confidence=confidence,
            status="ok",
        ),
        metrics=metrics,
    )
