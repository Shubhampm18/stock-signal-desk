# Stock Signal Desk

My submission for PromptWaves, a 2-day online hackathon by jsmyn.labs
(9–10 December). The problem statement: most AI "research" tools for
investing can't be trusted with real decisions. They hallucinate numbers,
never show where a claim came from, and get quietly steered by planted
rumours. This repo is my attempt at the alternative: a research desk that
is right, sourced, and hard to fool.

Demo video: https://drive.google.com/file/d/1h8voOjpeKi7RGbX47NedCcrvpNSR-Q4B/view?usp=sharing

## What it does

An autonomous multi-agent pipeline that researches Indian equities on live
market data:

1. **Ingest** — pulls prices and news into an evidence store. Every item is
   screened on arrival for rumour patterns, coordinated hype, and prompt
   injection. Screened-out items are quarantined, not silently dropped, so
   the system can show *why* it ignored something.
2. **Debate** — bull, bear, and quant agents argue over the evidence. A judge
   agent weighs the arguments and settles the thesis.
3. **Forecast** — the judge commits to a direction *with a probability and a
   horizon* (e.g. "62% chance of beating the index over 4 weeks"). Vague calls
   are rejected by schema validation, not by hope.
4. **Cite** — every claim in the output must reference an evidence ID from the
   store. A claim with no source isn't shown with a warning; it doesn't get
   generated at all.
5. **Risk** — a deterministic (non-LLM) portfolio manager enforces position
   limits, sector caps, and a drawdown stop, and stress-tests the book against
   scenarios like rate shocks.
6. **Explain** — the whole thing is summarised in plain language for someone
   who has never invested, with risk disclosures throughout.

Paper trading only. Nothing here is investment advice.

## Why the design looks like this

The two design decisions I'd defend in a Q&A:

- **Citations are enforced in code, not prompted.** Agents can only cite
  evidence IDs that exist in the store. LLMs asked nicely to "please cite
  sources" will eventually make one up.
- **Manipulation screening happens at ingestion**, before any agent sees the
  document. By the time a poisoned document reaches a debate, it's too late
  to un-see it.

## Data sources

- Market data: [yfinance](https://pypi.org/project/yfinance/) — NSE tickers (`.NS` suffix)
- News: public RSS feeds of Indian business news outlets
- LLM: [NVIDIA NIM](https://build.nvidia.com/) — `nvidia/nemotron-3.5-lightning-30b-a3b` via `NIM_MODEL`

## Stack

Python with plain-function agent orchestration, Pydantic models, SQLite evidence store, NVIDIA NIM via an OpenAI-compatible LangChain client, yfinance/RSS ingestion, Streamlit UI, uv packaging.

## AI coding assistant disclosure

Scaffolding and debugging were done with [opencode](https://opencode.ai/)
under my direction. Architecture, design decisions, and code review are mine.

## Running it

You'll need [uv](https://docs.astral.sh/uv/) and Python 3.12+. Set `NVIDIA_API_KEY` and `NIM_MODEL` in your environment (or in a `.env` file), then:

```bash
uv sync
uv run pytest -q
uv run python -m src.graph RELIANCE
uv run streamlit run app/app.py
```

Offline/degraded demo without an LLM (quant still runs, debate forces `no_call`, and the run record persists):

```bash
uv run python -m src.graph RELIANCE --offline
```

## Status

- [x] Project setup and architecture
- [x] Feed ingestion + manipulation screening
- [x] Debate agents + judge (cited, probabilistic forecasts)
- [x] Risk-managed paper portfolio
- [x] Streamlit UI with live feed (judges can add an item and re-run)

Built in two days during the hackathon, so treat the roadmap above as
honest rather than aspirational.

## Disclaimer

This project is for research and education only. It is not investment
advice, it makes no promises about returns, and it never places real
trades or connects to a brokerage. Market data belongs to its providers.
