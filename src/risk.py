"""Deterministic paper-trade risk manager.

Sizes trades from a Forecast and the current book using fixed rules only:
no trades on no_call forecasts, conviction sizing from probability,
single-position and sector caps, a cash constraint, integer shares, no
shorting, and a drawdown stop that blocks new buys. Also provides
deterministic stress tests over the current book. No LLM is involved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.models import Forecast, normalize_symbol

RiskAction = Literal["buy", "sell", "hold", "no_trade"]

# Assumed sector impacts of a +50 bps rate hike, keyed by the same sector
# labels used in PortfolioState.sector_inr. Callers may override these in
# stress_test(sector_sensitivities=...).
_RATE_HIKE_SECTOR_SHOCKS: dict[str, float] = {
    "banking": -0.04,
    "financial services": -0.05,
    "realty": -0.06,
    "auto": -0.03,
    "infrastructure": -0.02,
    "it": -0.01,
    "pharma": 0.0,
    "fmcg": 0.0,
}


@dataclass(frozen=True)
class RiskConfig:
    max_position_pct: float = 0.10
    max_sector_pct: float = 0.30
    kelly_scale: float = 0.5
    min_probability: float = 0.55
    drawdown_stop_pct: float = -0.10


@dataclass(frozen=True)
class PortfolioState:
    cash_inr: float = 0.0
    holdings_inr: dict[str, float] = field(default_factory=dict)
    sector_inr: dict[str, float] = field(default_factory=dict)
    drawdown_pct: float = 0.0

    @property
    def total_inr(self) -> float:
        return self.cash_inr + sum(self.holdings_inr.values())

    def position_pct(self, symbol: str) -> float:
        total = self.total_inr
        if total <= 0:
            return 0.0
        return self.holdings_inr.get(normalize_symbol(symbol), 0.0) / total

    def sector_pct(self, sector: str) -> float:
        total = self.total_inr
        if total <= 0:
            return 0.0
        return self.sector_inr.get(sector, 0.0) / total


@dataclass(frozen=True)
class RiskDecision:
    symbol: str
    action: RiskAction
    current_position_pct: float
    target_position_pct: float
    trade_value_inr: float
    shares: int
    rationale: str


@dataclass(frozen=True)
class StressResult:
    scenario: str
    starting_value_inr: float
    shocked_value_inr: float
    pnl_inr: float
    drawdown_pct: float  # fraction, e.g. -0.10 means -10%


def _unchanged(
    symbol: str,
    portfolio: PortfolioState,
    current_pct: float,
    rationale: str,
) -> RiskDecision:
    action: RiskAction = "hold" if portfolio.holdings_inr.get(symbol, 0.0) > 0 else "no_trade"
    return RiskDecision(
        symbol=symbol,
        action=action,
        current_position_pct=current_pct,
        target_position_pct=current_pct,
        trade_value_inr=0.0,
        shares=0,
        rationale=rationale,
    )


def evaluate_trade(
    forecast: Forecast,
    portfolio: PortfolioState,
    *,
    price_inr: float,
    sector: str = "other",
    # Safe as a shared default because RiskConfig is frozen (immutable).
    config: RiskConfig = RiskConfig(),
) -> RiskDecision:
    """Return the deterministic paper-trade decision for one forecast."""
    symbol = normalize_symbol(forecast.symbol)
    current_pct = portfolio.position_pct(symbol)

    if forecast.direction == "no_call":
        return _unchanged(symbol, portfolio, current_pct, "No trade: forecast is no_call.")
    if forecast.probability < config.min_probability:
        return _unchanged(
            symbol,
            portfolio,
            current_pct,
            f"No trade: probability {forecast.probability:.2f} is below the "
            f"{config.min_probability:.2f} minimum for a directional trade.",
        )
    if price_inr <= 0:
        return _unchanged(symbol, portfolio, current_pct, "No trade: invalid price.")

    total = portfolio.total_inr

    if forecast.direction == "down":
        held_value = portfolio.holdings_inr.get(symbol, 0.0)
        if held_value <= 0:
            return _unchanged(
                symbol,
                portfolio,
                current_pct,
                "No trade: bearish forecast but no position to sell (no shorting).",
            )
        shares = int(round(held_value / price_inr, 6))
        if shares <= 0:
            return _unchanged(symbol, portfolio, current_pct, "Hold: position is below one share.")
        trade_value = shares * price_inr
        return RiskDecision(
            symbol=symbol,
            action="sell",
            current_position_pct=current_pct,
            target_position_pct=max(0.0, current_pct - trade_value / total) if total > 0 else 0.0,
            trade_value_inr=trade_value,
            shares=shares,
            rationale=(
                f"Sell: bearish forecast at probability {forecast.probability:.2f} "
                "exits the position; no shorting."
            ),
        )

    # direction == "up"
    if portfolio.drawdown_pct <= config.drawdown_stop_pct:
        return _unchanged(
            symbol,
            portfolio,
            current_pct,
            f"No new buys: drawdown {portfolio.drawdown_pct:.1%} is at or below "
            f"the {config.drawdown_stop_pct:.1%} stop.",
        )
    if total <= 0 or portfolio.cash_inr <= 0:
        return _unchanged(symbol, portfolio, current_pct, "No trade: no cash available.")

    kelly = max(0.0, 2.0 * forecast.probability - 1.0)
    desired_pct = min(config.max_position_pct, config.kelly_scale * kelly)
    sector_room = max(0.0, config.max_sector_pct - portfolio.sector_pct(sector))
    desired_pct = min(desired_pct, current_pct + sector_room)
    if desired_pct <= current_pct:
        return _unchanged(
            symbol,
            portfolio,
            current_pct,
            "Hold: current position is already at or above the "
            "conviction, position-cap, or sector-cap target.",
        )

    trade_value = min((desired_pct - current_pct) * total, portfolio.cash_inr)
    trade_value = round(trade_value, 2)  # paise-round: kill float dust before flooring
    shares = int(trade_value // price_inr)
    if shares <= 0:
        return _unchanged(symbol, portfolio, current_pct, "Hold: less than one share affordable.")
    actual_value = shares * price_inr
    return RiskDecision(
        symbol=symbol,
        action="buy",
        current_position_pct=current_pct,
        target_position_pct=current_pct + actual_value / total,
        trade_value_inr=actual_value,
        shares=shares,
        rationale=(
            f"Buy: probability {forecast.probability:.2f} conviction sizing "
            f"targets {desired_pct:.1%} of the portfolio, bounded by the "
            "position cap, sector cap, and available cash."
        ),
    )


def _stress_result(name: str, before: float, after: float) -> StressResult:
    pnl = after - before
    return StressResult(
        scenario=name,
        starting_value_inr=before,
        shocked_value_inr=after,
        pnl_inr=pnl,
        drawdown_pct=pnl / before if before > 0 else 0.0,
    )


def _sector_shocked_holdings_inr(
    portfolio: PortfolioState,
    sector_shocks: dict[str, float],
) -> float:
    """Holdings value after sector shocks; unscored residual stays flat."""
    sector_total = sum(portfolio.sector_inr.values())
    residual = max(0.0, sum(portfolio.holdings_inr.values()) - sector_total)
    shocked_sectors = sum(
        max(0.0, value * (1.0 + sector_shocks.get(sector, 0.0)))
        for sector, value in portfolio.sector_inr.items()
    )
    return residual + shocked_sectors


def stress_test(
    portfolio: PortfolioState,
    sector_sensitivities: dict[str, float] | None = None,
    *,
    single_stock_shock: float = -0.30,
    index_shock: float = -0.10,
) -> list[StressResult]:
    """Stress the current book under three deterministic scenarios.

    Scenarios (cash is held flat in all of them):
    - rate_hike_50bps: sector exposures take the given fractional shocks
      (defaults in _RATE_HIKE_SECTOR_SHOCKS; keys must match sector labels).
    - largest_single_stock_drop: the largest holding falls by the shock.
    - broad_index_drop: all holdings fall by the index shock.

    `sector_inr` should sum to the holdings total for exact accounting.
    Returns one StressResult per scenario, in the order above.
    """
    before = portfolio.total_inr
    holdings_total = sum(portfolio.holdings_inr.values())
    results: list[StressResult] = []

    rate_shocks = dict(_RATE_HIKE_SECTOR_SHOCKS if sector_sensitivities is None else sector_sensitivities)
    rate_after = portfolio.cash_inr + _sector_shocked_holdings_inr(portfolio, rate_shocks)
    results.append(_stress_result("rate_hike_50bps", before, rate_after))

    if portfolio.holdings_inr:
        largest_symbol = max(
            portfolio.holdings_inr,
            key=lambda symbol: portfolio.holdings_inr[symbol],
        )
        single_after = (
            before + portfolio.holdings_inr[largest_symbol] * single_stock_shock
        )
    else:
        single_after = before
    results.append(_stress_result("largest_single_stock_drop", before, single_after))

    index_after = portfolio.cash_inr + max(0.0, holdings_total * (1.0 + index_shock))
    results.append(_stress_result("broad_index_drop", before, index_after))

    return results
