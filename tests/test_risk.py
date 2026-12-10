"""Offline risk manager tests: deterministic rules and stress scenarios."""

import pytest

from src.models import Forecast
from src.risk import PortfolioState, evaluate_trade, stress_test


def forecast(direction: str, probability: float, symbol: str = "RELIANCE") -> Forecast:
    return Forecast(symbol=symbol, direction=direction, probability=probability)  # type: ignore[arg-type]


def test_no_call_forecast_means_no_trade() -> None:
    portfolio = PortfolioState(cash_inr=100_000)
    decision = evaluate_trade(forecast("no_call", 0.5), portfolio, price_inr=100)
    assert decision.action == "no_trade"
    assert decision.shares == 0
    assert decision.trade_value_inr == 0


def test_below_minimum_conviction_means_no_trade() -> None:
    portfolio = PortfolioState(cash_inr=100_000)
    decision = evaluate_trade(forecast("up", 0.54), portfolio, price_inr=100)
    assert decision.action == "no_trade"
    assert decision.shares == 0
    assert "below" in decision.rationale


def test_sector_cap_binds_trade_size() -> None:
    portfolio = PortfolioState(
        cash_inr=72_000,
        holdings_inr={"OTHER": 28_000},
        sector_inr={"banking": 28_000},
    )
    decision = evaluate_trade(
        forecast("up", 0.9),
        portfolio,
        price_inr=100,
        sector="banking",
    )
    # 28% sector exposure leaves only 2% room under the 30% cap.
    assert decision.action == "buy"
    assert decision.shares == 20
    assert decision.trade_value_inr == pytest.approx(2_000)
    assert decision.target_position_pct == pytest.approx(0.02)


def test_drawdown_stop_blocks_new_buys() -> None:
    portfolio = PortfolioState(cash_inr=100_000, drawdown_pct=-0.10)
    decision = evaluate_trade(forecast("up", 0.9), portfolio, price_inr=100)
    assert decision.action == "no_trade"
    assert decision.shares == 0
    assert "drawdown" in decision.rationale.lower()


def test_bearish_forecast_without_position_never_shorts() -> None:
    portfolio = PortfolioState(cash_inr=100_000)
    decision = evaluate_trade(forecast("down", 0.8), portfolio, price_inr=100)
    assert decision.action == "no_trade"
    assert decision.shares == 0


def test_affordable_shares_are_floored_to_integers() -> None:
    portfolio = PortfolioState(cash_inr=100_000)
    decision = evaluate_trade(forecast("up", 0.72), portfolio, price_inr=300)
    # 10% position cap on 100,000 is 10,000; at 300/share that floors to 33.
    assert decision.action == "buy"
    assert decision.shares == 33
    assert decision.trade_value_inr == pytest.approx(9_900)
    assert decision.target_position_pct == pytest.approx(0.099)


def test_bearish_forecast_exits_existing_position() -> None:
    portfolio = PortfolioState(
        cash_inr=90_000,
        holdings_inr={"RELIANCE": 10_000},
        sector_inr={"energy": 10_000},
    )
    decision = evaluate_trade(forecast("down", 0.8), portfolio, price_inr=250)
    assert decision.action == "sell"
    assert decision.shares == 40
    assert decision.trade_value_inr == pytest.approx(10_000)
    assert decision.target_position_pct == pytest.approx(0.0)


def test_stress_test_scenarios() -> None:
    portfolio = PortfolioState(
        cash_inr=20_000,
        holdings_inr={"RELIANCE": 60_000, "HDFCBANK": 40_000},
        sector_inr={"energy": 60_000, "banking": 40_000},
    )
    results = {result.scenario: result for result in stress_test(portfolio)}

    rate = results["rate_hike_50bps"]  # banking -4% by default, energy unscored
    assert rate.starting_value_inr == pytest.approx(120_000)
    assert rate.shocked_value_inr == pytest.approx(118_400)
    assert rate.pnl_inr == pytest.approx(-1_600)
    assert rate.drawdown_pct == pytest.approx(-1_600 / 120_000)

    single = results["largest_single_stock_drop"]  # RELIANCE 60,000 falls 30%
    assert single.shocked_value_inr == pytest.approx(102_000)
    assert single.drawdown_pct == pytest.approx(-0.15)

    broad = results["broad_index_drop"]  # all holdings fall 10%, cash flat
    assert broad.shocked_value_inr == pytest.approx(110_000)
    assert broad.drawdown_pct == pytest.approx(-10_000 / 120_000)
