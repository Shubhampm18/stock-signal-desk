"""Session-only paper book: applies deterministic risk decisions to a book.

No persistence and no LLM. Pure logic so the Streamlit tab stays thin.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from src.models import normalize_symbol
from src.risk import PortfolioState, RiskConfig, RiskDecision, evaluate_trade

IST = timezone(timedelta(hours=5, minutes=30))


@dataclass
class PaperBook:
    cash_inr: float = 0.0
    shares: dict[str, int] = field(default_factory=dict)
    last_price: dict[str, float] = field(default_factory=dict)
    sector: dict[str, str] = field(default_factory=dict)
    peak_equity_inr: float = 0.0
    log: list[dict[str, Any]] = field(default_factory=list)

    def copy(self) -> "PaperBook":
        return PaperBook(
            cash_inr=self.cash_inr,
            shares=dict(self.shares),
            last_price=dict(self.last_price),
            sector=dict(self.sector),
            peak_equity_inr=self.peak_equity_inr,
            log=list(self.log),
        )


def to_state(book: PaperBook) -> PortfolioState:
    holdings: dict[str, float] = {}
    for symbol, n in book.shares.items():
        if n > 0:
            holdings[symbol] = round(n * book.last_price.get(symbol, 0.0), 2)
    sectors: dict[str, float] = {}
    for symbol, value in holdings.items():
        label = book.sector.get(symbol, "other")
        sectors[label] = sectors.get(label, 0.0) + value
    equity = book.cash_inr + sum(holdings.values())
    drawdown = equity / book.peak_equity_inr - 1.0 if book.peak_equity_inr > 0 else 0.0
    return PortfolioState(
        cash_inr=book.cash_inr,
        holdings_inr=holdings,
        sector_inr=sectors,
        drawdown_pct=drawdown,
    )


def book_from_rows(cash_inr: float, rows: list[dict[str, Any]]) -> PaperBook:
    """Build a book from the editor rows (symbol, shares, price_inr, sector)."""
    book = PaperBook(cash_inr=float(cash_inr))
    for row in rows:
        raw_symbol = row.get("symbol")
        sym = normalize_symbol(raw_symbol) if isinstance(raw_symbol, str) else ""
        try:
            shares = int(float(row.get("shares") or 0))
            price = float(row.get("price_inr") or 0)
        except (TypeError, ValueError):
            continue
        # Written as "not > 0" so NaN is skipped too.
        if not sym or not shares > 0 or not price > 0:
            continue
        raw_sector = row.get("sector")
        if isinstance(raw_sector, str) and raw_sector.strip():
            sector = raw_sector.strip().lower()
        else:
            sector = "other"
        book.shares[sym] = book.shares.get(sym, 0) + shares
        book.last_price[sym] = price
        book.sector[sym] = sector
    book.peak_equity_inr = to_state(book).total_inr
    return book


def apply_signal(
    book: PaperBook,
    forecast: Any,
    *,
    symbol: str,
    price_inr: float,
    sector: str = "other",
    # Safe as a shared default because RiskConfig is frozen (immutable).
    config: RiskConfig = RiskConfig(),
) -> RiskDecision:
    """Apply one forecast to the book. Mutates book only on valid input."""
    sym = normalize_symbol(symbol or "")
    price = float(price_inr)
    label = (sector or "other").strip().lower() or "other"

    if not sym or not price > 0:
        return RiskDecision(
            symbol=sym,
            action="no_trade",
            current_position_pct=0.0,
            target_position_pct=0.0,
            trade_value_inr=0.0,
            shares=0,
            rationale="No trade: symbol or price is missing or invalid.",
        )

    f_sym = normalize_symbol(str(getattr(forecast, "symbol", "")))
    if f_sym and f_sym != sym:
        if hasattr(forecast, "model_copy"):
            forecast = forecast.model_copy(update={"symbol": sym})
        elif hasattr(forecast, "__dict__"):
            forecast = type(forecast)(**{**vars(forecast), "symbol": sym})

    # Evaluate on a copy so a failure cannot leave the book half-updated.
    work = book.copy()
    work.last_price[sym] = price
    work.sector[sym] = label
    state = to_state(work)
    decision = evaluate_trade(forecast, state, price_inr=price, sector=label, config=config)

    # Commit: mark the symbol, then apply the trade if there is one.
    book.last_price[sym] = price
    book.sector[sym] = label
    if decision.action == "buy":
        book.cash_inr = round(book.cash_inr - decision.trade_value_inr, 2)
        book.shares[sym] = book.shares.get(sym, 0) + decision.shares
    elif decision.action == "sell":
        book.cash_inr = round(book.cash_inr + decision.trade_value_inr, 2)
        left = book.shares.get(sym, 0) - decision.shares
        if left > 0:
            book.shares[sym] = left
        else:
            book.shares.pop(sym, None)

    book.peak_equity_inr = max(book.peak_equity_inr, to_state(book).total_inr)
    book.log.insert(
        0,
        {
            "time_ist": datetime.now(IST).strftime("%Y-%m-%d %H:%M"),
            "symbol": sym,
            "action": decision.action,
            "shares": decision.shares,
            "price_inr": price,
            "trade_value_inr": decision.trade_value_inr,
            "probability": round(float(forecast.probability), 2),
            "drawdown_pct": round(state.drawdown_pct, 4),
            "rationale": decision.rationale,
        },
    )
    return decision
