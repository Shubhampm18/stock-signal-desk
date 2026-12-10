from types import SimpleNamespace

from src.paper_book import PaperBook, apply_signal, to_state


def _forecast(direction="up", probability=0.70, symbol="RELIANCE"):
    # evaluate_trade only reads symbol, direction and probability.
    return SimpleNamespace(symbol=symbol, direction=direction, probability=probability)


def _book(cash=1_000_000.0):
    return PaperBook(cash_inr=cash, peak_equity_inr=cash)


def test_buy_reduces_cash_and_adds_shares():
    book = _book()
    decision = apply_signal(
        book, _forecast(probability=0.70), symbol="RELIANCE", price_inr=1000.0, sector="energy"
    )
    assert decision.action == "buy"
    assert decision.shares > 0
    assert book.shares["RELIANCE"] == decision.shares
    assert book.cash_inr == round(1_000_000.0 - decision.trade_value_inr, 2)
    assert book.log[0]["action"] == "buy"


def test_sell_credits_cash_and_clears_position():
    book = PaperBook(
        cash_inr=990_000.0,
        shares={"RELIANCE": 10},
        last_price={"RELIANCE": 1000.0},
        sector={"RELIANCE": "energy"},
        peak_equity_inr=1_000_000.0,
    )
    decision = apply_signal(
        book, _forecast(direction="down", probability=0.70),
        symbol="RELIANCE", price_inr=1000.0, sector="energy",
    )
    assert decision.action == "sell"
    assert "RELIANCE" not in book.shares
    assert book.cash_inr == 1_000_000.0


def test_no_call_and_low_probability_leave_book_unchanged_but_log():
    book = _book()
    d1 = apply_signal(
        book, _forecast(direction="no_call", probability=0.90),
        symbol="RELIANCE", price_inr=1000.0, sector="energy",
    )
    d2 = apply_signal(
        book, _forecast(probability=0.50),
        symbol="RELIANCE", price_inr=1000.0, sector="energy",
    )
    assert d1.action == "no_trade"
    assert d2.action == "no_trade"
    assert book.shares == {}
    assert book.cash_inr == 1_000_000.0
    assert len(book.log) == 2


def test_drawdown_stop_blocks_buys_but_allows_sells():
    # Equity 850k against a 1M peak is -15%, past the -10% stop.
    book = PaperBook(
        cash_inr=840_000.0,
        shares={"RELIANCE": 10},
        last_price={"RELIANCE": 1000.0},
        sector={"RELIANCE": "energy"},
        peak_equity_inr=1_000_000.0,
    )
    buy = apply_signal(
        book, _forecast(probability=0.70, symbol="TCS"), symbol="TCS", price_inr=1000.0, sector="it"
    )
    assert buy.action == "no_trade"
    sell = apply_signal(
        book, _forecast(direction="down", probability=0.70),
        symbol="RELIANCE", price_inr=1000.0, sector="energy",
    )
    assert sell.action == "sell"
    assert book.shares == {}


def test_invalid_price_leaves_book_unchanged():
    book = _book()
    decision = apply_signal(
        book, _forecast(), symbol="RELIANCE", price_inr=0.0, sector="energy"
    )
    assert decision.action == "no_trade"
    assert book.log == []
    assert book.cash_inr == 1_000_000.0


def test_sector_cap_limits_same_sector_buys():
    book = _book()
    for sym in ["ONGC", "BPCL", "IOC"]:
        d = apply_signal(
            book, _forecast(symbol=sym, probability=0.70),
            symbol=sym, price_inr=1000.0, sector="energy",
        )
        assert d.action == "buy"
    fourth = apply_signal(
        book, _forecast(symbol="COALINDIA", probability=0.70),
        symbol="COALINDIA", price_inr=1000.0, sector="energy",
    )
    assert fourth.action == "no_trade"
    assert to_state(book).sector_pct("energy") <= 0.30 + 1e-9
