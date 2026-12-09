"""Stock Signal Desk — entry point.

Fetches live NSE data via yfinance and initialises the evidence store.
The agent pipeline (ingestion screening -> debate -> judge -> portfolio)
builds on this in the next commits.
"""
import sys

import yfinance as yf


def fetch_quote(symbol: str) -> dict:
    """Fetch a live quote for an NSE ticker and return it as evidence."""
    symbol = symbol.removesuffix(".NS") 
    ticker = yf.Ticker(f"{symbol}.NS")
    hist = ticker.history(period="5d")
    if hist.empty:
        raise RuntimeError(f"No data returned for {symbol}.NS")
    last = hist.iloc[-1]
    volume = last["Volume"]
    return {
        "evidence_id": f"price:{symbol}",
        "source": "yfinance (NSE, .NS suffix)",
        "fetched_at": str(last.name),
        "close": round(float(last["Close"]), 2),
        "volume": int(volume) if volume == volume else 0,  # NaN-safe
    }


def main(symbols: list[str] | None = None) -> None:
    symbols = symbols or ["RELIANCE", "TCS", "INFY"]
    print("Stock Signal Desk — evidence store")
    print("=" * 40)
    for sym in symbols:
        try:
            ev = fetch_quote(sym)
            print(f"[{ev['evidence_id']}] {ev['source']} close={ev['close']} vol={ev['volume']} at {ev['fetched_at']}")
        except Exception as e:  # keep the pipeline alive if one ticker fails
            print(f"[price:{sym}] FETCH FAILED: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
