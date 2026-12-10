"""Stock Signal Desk — Streamlit UI.

Run from the repo root:
    uv run streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.graph import run_debate
from src.ingest.screen import add_user_item, make_screening_llm
from src.models import normalize_symbol
from src.paper_book import PaperBook, apply_signal, book_from_rows, to_state
from src.risk import PortfolioState, RiskConfig, stress_test
from src.store import EvidenceStore

st.set_page_config(page_title="Stock Signal Desk", page_icon="📈", layout="wide")

store = EvidenceStore()

st.title("📈 Stock Signal Desk")
st.caption(
    "Multi-agent AI research desk for Indian NSE equities. "
    "Education and paper trading only — not investment advice."
)

symbol = (st.sidebar.text_input("NSE symbol", "RELIANCE") or "RELIANCE").strip().upper()
offline = st.sidebar.checkbox("Offline mode (no LLM calls)", value=True)
st.sidebar.caption("Live mode reads NIM_MODEL / NVIDIA_API_KEY from the environment.")
run_clicked = st.sidebar.button("Run debate", type="primary")

if run_clicked:
    try:
        with st.spinner(f"Running debate for {symbol} ..."):
            llm = None if offline else make_screening_llm()
            record = run_debate(symbol, store=store, llm=llm)
        st.session_state[f"record:{symbol}"] = record
    except Exception as exc:
        st.sidebar.error(f"Run failed: {exc}")

record = st.session_state.get(f"record:{symbol}") or store.latest_run(symbol)
screened = store.screened_items_for_symbol(symbol, include_quarantined=True)
quarantined = [(d, s) for d, s in screened if s.status == "quarantined"]

tab_debate, tab_evidence, tab_risk, tab_about = st.tabs(
    ["Debate desk", "Evidence & screening", "Paper portfolio & risk", "About"]
)

with tab_debate:
    if quarantined:
        st.warning(
            f"⚠️ {len(quarantined)} quarantined item(s) for {symbol} — excluded from the debate."
        )
    if record is None or record.forecast is None:
        st.info("No forecast yet for this symbol. Use **Run debate** in the sidebar.")
    else:
        forecast = record.forecast
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Direction (vs ^NSEI, 4 weeks)", forecast.direction)
        col2.metric("Probability", f"{forecast.probability:.2f}")
        col3.metric("Citations", len(forecast.citations))
        col4.metric("Claims dropped", record.claims_dropped)
        st.caption(
            f"Run {record.run_id} · screened out {record.docs_screened_out} doc(s) · "
            f"agent failures: {', '.join(record.agent_failures) or 'none'}"
        )
        st.subheader("Thesis")
        st.write(forecast.rationale or "—")
        if forecast.weakest_rejected_argument:
            st.write(f"**Weakest rejected argument:** {forecast.weakest_rejected_argument}")
        if forecast.what_would_change_my_mind:
            st.write("**What would change this call:**")
            for item in forecast.what_would_change_my_mind:
                st.write(f"- {item}")

        st.subheader("Cited drivers (verbatim passages)")
        if not forecast.key_drivers:
            st.write("No cited drivers — the judge refused a directional call.")
        for index, claim in enumerate(forecast.key_drivers, start=1):
            doc = store.get(claim.doc_id) if claim.doc_id else None
            with st.expander(
                f"Driver {index} · {claim.stance} · confidence {claim.confidence:.2f}"
            ):
                st.write(claim.text)
                st.markdown(f"> {claim.passage}")
                if doc is not None and doc.source_url:
                    st.markdown(
                        f"Source: [{doc.source_name or doc.id}]({doc.source_url}) · "
                        f"`{doc.id}`"
                    )
                else:
                    st.caption(f"`{claim.doc_id}`")

        st.subheader("Debate views")
        for view in record.debate_views:
            with st.expander(
                f"{view.agent} · {view.status} · confidence {view.confidence:.2f} · "
                f"dropped {view.dropped_claims}"
            ):
                if view.error:
                    st.error(view.error)
                st.write(view.thesis or "—")
                for claim in view.claims:
                    st.write(f"- ({claim.stance}) {claim.text}")
        st.caption(forecast.risk_disclosure)

with tab_evidence:
    if quarantined:
        st.warning(
            f"⚠️ {len(quarantined)} quarantined item(s) below — stored for audit, never shown to debaters."
        )
    st.caption(
        f"{len(screened)} screened doc(s) for {symbol} · "
        f"{sum(1 for _, s in screened if s.status == 'verified')} verified · "
        f"{sum(1 for _, s in screened if s.status == 'unverified')} unverified · "
        f"{len(quarantined)} quarantined"
    )
    for doc, screening in screened:
        label = f"{screening.status.upper()} · {doc.kind} · {doc.title or doc.id}"
        with st.expander(label):
            if doc.source_url:
                st.markdown(f"Source: [{doc.source_name or doc.id}]({doc.source_url})")
            st.write(screening.rationale)
            if screening.flags:
                st.caption(f"Flags: {', '.join(screening.flags)}")
            for passage in doc.passages:
                st.write(f"> {passage[:1000]}")

    st.subheader("Add your own item")
    st.caption("User-submitted items go through the same screening path and can never be 'verified'.")
    item_text = st.text_area("Text / headline", key="item_text")
    item_url = st.text_input("Source URL", key="item_url")
    if st.button("Add & screen item"):
        try:
            llm = None if offline else make_screening_llm()
            _doc, result = add_user_item(item_text, item_url, symbol, store=store, llm=llm)
            st.success(f"Screening result: {result.status} — {result.rationale}")
        except Exception as exc:
            st.error(f"Could not add item: {exc}")

with tab_risk:
    st.subheader("Paper portfolio (editor)")
    st.caption(
        "Illustrative holdings you edit here; risk caps and stress tests are deterministic. "
        "Prices are delayed daily bars; paper trading only."
    )
    cash = st.number_input("Paper cash (INR)", min_value=0.0, value=1_000_000.0, step=1000.0)
    default_holdings = pd.DataFrame(
        [{"symbol": "RELIANCE", "shares": 10, "price_inr": 1278.80, "sector": "other"}]
    )
    edited = st.data_editor(default_holdings, num_rows="dynamic", use_container_width=True)

    holdings: dict[str, float] = {}
    sectors: dict[str, float] = {}
    for _, row in edited.iterrows():
        sym = normalize_symbol(str(row.get("symbol", "") or ""))
        try:
            shares = float(row.get("shares", 0) or 0)
            price = float(row.get("price_inr", 0) or 0)
        except (TypeError, ValueError):
            continue
        if not sym or shares <= 0 or price <= 0:
            continue
        value = shares * price
        holdings[sym] = holdings.get(sym, 0.0) + value
        sector = str(row.get("sector", "other") or "other")
        sectors[sector] = sectors.get(sector, 0.0) + value

    state = PortfolioState(
        cash_inr=float(cash),
        holdings_inr=holdings,
        sector_inr=sectors,
        drawdown_pct=0.0,
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Equity (INR)", f"₹{state.total_inr:,.2f}")
    col2.metric("Cash (INR)", f"₹{state.cash_inr:,.2f}")
    col3.metric("Holdings (INR)", f"₹{sum(holdings.values()):,.2f}")

    st.subheader("Caps")
    cap_rows = []
    for sym, value in sorted(holdings.items()):
        pct = state.position_pct(sym)
        cap_rows.append(
            {"position": sym, "value_inr": round(value, 2), "pct": f"{pct:.1%}",
             "flag": "OVER 10% cap" if pct > 0.10 else "ok"}
        )
    for sector, value in sorted(sectors.items()):
        pct = state.sector_pct(sector)
        cap_rows.append(
            {"position": f"sector: {sector}", "value_inr": round(value, 2),
             "pct": f"{pct:.1%}", "flag": "OVER 30% cap" if pct > 0.30 else "ok"}
        )
    st.dataframe(pd.DataFrame(cap_rows), use_container_width=True)

    st.subheader("Stress tests")
    stress_rows = [
        {
            "scenario": r.scenario,
            "starting_inr": round(r.starting_value_inr, 2),
            "shocked_inr": round(r.shocked_value_inr, 2),
            "pnl_inr": round(r.pnl_inr, 2),
            "drawdown": f"{r.drawdown_pct:.1%}",
        }
        for r in stress_test(state)
    ]
    st.dataframe(pd.DataFrame(stress_rows), use_container_width=True)

    st.divider()
    st.subheader("Apply to paper portfolio (session only)")
    st.caption(
        "Resets when the browser session ends. Uses the debate forecast for the sidebar symbol. "
        "Paper trading only, not advice."
    )
    if "paper_book" not in st.session_state:
        st.session_state["paper_book"] = book_from_rows(cash, edited.to_dict("records"))
    if st.button("Reset book from editor"):
        st.session_state["paper_book"] = book_from_rows(cash, edited.to_dict("records"))
    book = st.session_state["paper_book"]

    forecast = record.forecast if record is not None else None
    col_p, col_s = st.columns(2)
    price = col_p.number_input(
        "Price (INR)",
        min_value=0.0,
        step=0.05,
        value=float(book.last_price.get(symbol, 0.0)),
        key=f"apply_price:{symbol}",
    )
    sector = col_s.text_input(
        "Sector",
        value=book.sector.get(symbol, "other"),
        key=f"apply_sector:{symbol}",
    )
    if forecast is None:
        st.info("No debate forecast for this symbol yet. Run the debate from the sidebar first.")
    elif st.button("Apply to paper portfolio", type="primary"):
        try:
            decision = apply_signal(
                book, forecast, symbol=symbol, price_inr=float(price), sector=sector
            )
        except Exception as exc:
            st.error(f"Could not apply: {exc}")
        else:
            if decision.action in ("buy", "sell"):
                st.success(decision.rationale)
            else:
                st.info(decision.rationale)

    cfg = RiskConfig()
    state_book = to_state(book)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Book equity (INR)", f"₹{state_book.total_inr:,.2f}")
    m2.metric("Cash (INR)", f"₹{book.cash_inr:,.2f}")
    m3.metric("Drawdown from peak", f"{state_book.drawdown_pct:.1%}")
    m4.metric("Peak equity (INR)", f"₹{book.peak_equity_inr:,.2f}")

    book_caps: list[dict] = []
    for sym, n in sorted(book.shares.items()):
        pct = state_book.position_pct(sym)
        book_caps.append(
            {
                "position": sym,
                "value_inr": round(n * book.last_price.get(sym, 0.0), 2),
                "pct": f"{pct:.1%}",
                "flag": "OVER position cap" if pct > cfg.max_position_pct else "ok",
            }
        )
    for label, value in sorted(state_book.sector_inr.items()):
        pct = state_book.sector_pct(label)
        book_caps.append(
            {
                "position": f"sector: {label}",
                "value_inr": round(value, 2),
                "pct": f"{pct:.1%}",
                "flag": "OVER sector cap" if pct > cfg.max_sector_pct else "ok",
            }
        )
    st.caption("Book caps and stress tests")
    if book_caps:
        st.dataframe(pd.DataFrame(book_caps), use_container_width=True)
    book_stress = [
        {
            "scenario": r.scenario,
            "pnl_inr": round(r.pnl_inr, 2),
            "drawdown": f"{r.drawdown_pct:.1%}",
        }
        for r in stress_test(state_book)
    ]
    st.dataframe(pd.DataFrame(book_stress), use_container_width=True)

    st.subheader("Paper trade log (this session)")
    if book.log:
        log_df = pd.DataFrame(book.log)
        st.dataframe(log_df, use_container_width=True)
        st.download_button(
            "Download trade log (CSV)",
            log_df.to_csv(index=False).encode("utf-8"),
            file_name="paper_trades_session.csv",
            mime="text/csv",
        )
    else:
        st.caption("No decisions yet this session.")

with tab_about:
    st.subheader("About Stock Signal Desk")
    st.write(
        "Built for the PromptWaves hackathon: a multi-agent AI research desk for Indian NSE "
        "equities that only makes claims it can cite."
    )
    st.write("- **Screening:** deterministic rules first; injections are quarantined and never reach the debaters.")
    st.write("- **Debate:** bull and bear agents may cite only verbatim passages from screened evidence; a deterministic quant agent adds price evidence.")
    st.write("- **Judge:** guardrails force `no_call` on agent failure, fewer than two valid claims, or failed citation validation.")
    st.write("- **Risk:** deterministic sizing, 10% position cap, 30% sector cap, −10% drawdown stop, stress tests. No LLM involved.")
    st.write("- **Data:** Yahoo Finance via yfinance (delayed daily bars) and RSS news. Forecasts are relative to ^NSEI over 4 weeks.")
    st.warning(
        "Education and paper trading only. Not investment advice. "
        "Paper trades only. Past data does not predict future returns."
    )
