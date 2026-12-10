"""Debate orchestration: ingest, quant, bull/bear debate, judge, persist.

Flow: ingest and screen evidence, run the deterministic quant agent and
save its price document, run bull and bear debaters over screened evidence,
then judge with store-backed citation validation, and persist one
RunRecord. Agent failures are recorded on the run and force a no_call
forecast through the judge guardrails instead of crashing the pipeline.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal

from src.agents.bull_bear import make_debate_llm, run_bear_agent, run_bull_agent
from src.agents.judge import run_judge
from src.agents.quant import QuantOutput, run_quant_agent
from src.data.prices import PriceBar, fetch_benchmark_bars, fetch_price_bars
from src.models import (
    DebateView,
    EvidenceDoc,
    RunRecord,
    ScreeningResult,
    make_run_id,
    normalize_symbol,
    utc_now,
)
from src.pipeline import ingest
from src.store import EvidenceStore

logger = logging.getLogger(__name__)

IngestFn = Callable[..., list[tuple[EvidenceDoc, ScreeningResult]]]


def _run_quant_safe(
    symbol: str,
    bars: Sequence[PriceBar],
    benchmark_bars: Sequence[PriceBar],
) -> QuantOutput:
    try:
        return run_quant_agent(symbol, bars, benchmark_bars)
    except Exception as exc:
        logger.warning("Quant agent failed for %s: %s", symbol, exc)
        return QuantOutput(
            doc=None,
            view=DebateView(agent="quant", status="failed", error=str(exc)),
        )


def _run_debater_safe(
    agent: Literal["bull", "bear"],
    fn: Callable[..., DebateView],
    symbol: str,
    screened_items: Sequence[tuple[EvidenceDoc, ScreeningResult]],
    llm: Any,
) -> DebateView:
    try:
        return fn(symbol, screened_items, llm=llm)
    except Exception as exc:
        logger.warning("%s agent failed for %s: %s", agent, symbol, exc)
        return DebateView(agent=agent, status="failed", error=str(exc))


def run_debate(
    symbol: str,
    store: EvidenceStore | None = None,
    llm: Any = None,
    *,
    screened_items: Sequence[tuple[EvidenceDoc, ScreeningResult]] | None = None,
    price_bars: Sequence[PriceBar] | None = None,
    benchmark_bars: Sequence[PriceBar] | None = None,
    ingest_fn: IngestFn | None = None,
) -> RunRecord:
    """Run one full debate for a symbol and persist its RunRecord.

    With no LLM supplied, debaters and judge use their deterministic
    fallback paths. Pass a live or fake LLM explicitly to exercise them.
    Injected `screened_items`/`price_bars` make the run fully offline.
    """
    symbol_clean = normalize_symbol(symbol)
    if not symbol_clean:
        raise ValueError("symbol is required")

    started_at = utc_now()
    run_id = make_run_id()
    active_store = store or EvidenceStore()

    if screened_items is not None:
        all_items = list(screened_items)
        for doc, screening in all_items:
            active_store.save_item(doc, screening)
    else:
        active_ingest = ingest_fn or ingest
        all_items = list(active_ingest(symbol_clean, llm=llm, store=active_store))

    docs_screened_out = sum(1 for _, s in all_items if s.status == "quarantined")

    if price_bars is None:
        try:
            bars = fetch_price_bars(symbol_clean)
        except Exception as exc:
            logger.warning("Structured price bars unavailable for %s: %s", symbol_clean, exc)
            bars = []
    else:
        bars = list(price_bars)

    if benchmark_bars is None:
        try:
            bench_bars = fetch_benchmark_bars()
        except Exception as exc:
            logger.warning("Benchmark bars unavailable for %s: %s", symbol_clean, exc)
            bench_bars = []
    else:
        bench_bars = list(benchmark_bars)

    quant_output = _run_quant_safe(symbol_clean, bars, bench_bars)
    if quant_output.doc is not None:
        try:
            active_store.save_item(quant_output.doc, None)
        except Exception as exc:
            logger.warning("Could not persist quant document for %s: %s", symbol_clean, exc)

    bull_view = _run_debater_safe("bull", run_bull_agent, symbol_clean, all_items, llm)
    bear_view = _run_debater_safe("bear", run_bear_agent, symbol_clean, all_items, llm)
    quant_view = quant_output.view

    debate_views = [bull_view, bear_view, quant_view]
    forecast = run_judge(symbol_clean, debate_views, llm=llm, store=active_store)

    record = RunRecord(
        run_id=run_id,
        symbol=symbol_clean,
        started_at=started_at,
        finished_at=utc_now(),
        docs_in=len(all_items),
        docs_screened_out=docs_screened_out,
        claims_dropped=sum(view.dropped_claims for view in debate_views),
        agent_failures=[view.agent for view in debate_views if view.status != "ok"],
        debate_views=debate_views,
        forecast=forecast,
    )
    active_store.save_run(record)
    logger.info(
        "Completed run %s for %s: direction=%s probability=%.2f",
        record.run_id,
        record.symbol,
        forecast.direction,
        forecast.probability,
    )
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Stock Signal Desk debate.")
    parser.add_argument("symbol", help="NSE symbol, for example RELIANCE")
    parser.add_argument("--db", default="data/signal.db", help="SQLite store path")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run without an LLM: quant still runs, debaters fail honestly, "
        "and the judge forces a no_call forecast.",
    )
    args = parser.parse_args(argv)

    if args.offline:
        llm = None
    else:
        try:
            llm = make_debate_llm()
        except Exception as exc:
            print(f"error: {exc}")
            return 2

    record = run_debate(args.symbol, store=EvidenceStore(args.db), llm=llm)
    forecast = record.forecast
    print(f"run_id: {record.run_id}")
    print(f"symbol: {record.symbol}")
    if forecast is None:
        print("forecast: none")
    else:
        print(f"direction: {forecast.direction}")
        print(f"probability: {forecast.probability:.2f}")
        print(f"citations: {len(forecast.citations)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
