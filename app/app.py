"""Streamlit UI for the research desk.

The judge-facing feed (add an item, re-run analysis) builds on this.
"""
import streamlit as st

st.set_page_config(page_title="Stock Signal Desk", page_icon="📈", layout="wide")

st.title("Stock Signal Desk")
st.caption("Multi-agent research desk · cited · manipulation-resistant · paper trading only")

st.markdown(
    """
    **Pipeline status**
    1. Feed ingestion + manipulation screening — *building*
    2. Debate agents (bull / bear / quant) — *building*
    3. Judge (probabilistic forecast with citations) — *building*
    4. Risk-managed paper portfolio — *building*
    5. Plain-language explainer — *building*
    """
)
st.info("Research and education only — not investment advice. Paper trades only, no real money.")
