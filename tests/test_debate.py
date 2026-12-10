"""Offline debate tests: fake LLMs and injected bars only, no network."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agents.bull_bear import run_bear_agent, run_bull_agent
from src.agents.judge import run_judge
from src.agents.quant import compute_quant_metrics, run_quant_agent
from src.data.prices import PriceBar
from src.graph import run_debate
from src.models import (
    Claim,
    DebateView,
    EvidenceDoc,
    Forecast,
    ScreeningResult,
    validate_citations,
)
from src.store import EvidenceStore

BULL_PASSAGE = "Reliance reported strong refining margins and steady cash flows."
BEAR_PASSAGE = "Analysts warned that high debt could pressure future margins."
DOC_ID = "news:fixture1"
SECRET_PASSAGE = "QUARANTINED_SECRET rumour text"


def make_doc(doc_id: str = DOC_ID, passages: list[str] | None = None) -> EvidenceDoc:
    return EvidenceDoc(
        id=doc_id,
        kind="news",
        symbol="RELIANCE",
        source_name="Fixture News",
        source_url="https://example.invalid/news",
        title="Reliance update",
        passages=passages or [BULL_PASSAGE, BEAR_PASSAGE],
    )


def make_bars(step: float = 0.01, count: int = 25) -> list[PriceBar]:
    bars: list[PriceBar] = []
    price = 100.0
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i in range(count):
        bars.append(
            PriceBar(
                date=start + timedelta(days=i),
                open=price,
                high=price,
                low=price,
                close=price,
                volume=1000,
            )
        )
        price *= 1.0 + step
    return bars


class StaticFakeLLM:
    def __init__(self, payload) -> None:
        self.payload = payload
        self.prompts: list[str] = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)
        return json.dumps(self.payload) if isinstance(self.payload, dict) else self.payload


class RouterFakeLLM:
    def __init__(self, bull, bear, judge, bear_raises: bool = False) -> None:
        self.bull = bull
        self.bear = bear
        self.judge = judge
        self.bear_raises = bear_raises
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "You are the judge" in prompt:
            return json.dumps(self.judge)
        if "bullish debater" in prompt:
            return json.dumps(self.bull)
        if "bearish debater" in prompt:
            if self.bear_raises:
                raise RuntimeError("bear unavailable")
            return json.dumps(self.bear)
        return json.dumps({"status": "unverified", "flags": [], "rationale": "fake"})


def bull_payload() -> dict:
    return {
        "thesis": "Margins are improving.",
        "confidence": 0.8,
        "claims": [
            {
                "text": "Strong margins support upside.",
                "doc_id": DOC_ID,
                "passage": BULL_PASSAGE,
                "stance": "bullish",
                "confidence": 0.8,
            }
        ],
    }


def bear_payload() -> dict:
    return {
        "thesis": "Debt pressure is a risk.",
        "confidence": 0.7,
        "claims": [
            {
                "text": "Debt could pressure margins.",
                "doc_id": DOC_ID,
                "passage": BEAR_PASSAGE,
                "stance": "bearish",
                "confidence": 0.7,
            }
        ],
    }


def judge_payload(direction: str = "up", probability: float = 0.72, refs: list | None = None) -> dict:
    return {
        "direction": direction,
        "probability": probability,
        "rationale": "Cited evidence supports the call.",
        "weakest_rejected_argument": "Debt pressure remains a risk.",
        "what_would_change_my_mind": ["Margin deterioration in new filings."],
        "key_driver_refs": refs
        if refs is not None
        else [
            {"agent": "bull", "claim_index": 0},
            {"agent": "quant", "claim_index": 0},
        ],
    }


def make_claim(
    doc_id: str,
    passage: str,
    stance: str,
    confidence: float = 0.8,
    text: str = "driver",
) -> Claim:
    return Claim(text=text, doc_id=doc_id, passage=passage, stance=stance, confidence=confidence)  # type: ignore[arg-type]


def make_view(
    agent: str,
    claims: list[Claim] | None = None,
    confidence: float = 0.7,
    status: str = "ok",
    thesis: str = "",
    error: str = "",
) -> DebateView:
    return DebateView(
        agent=agent,  # type: ignore[arg-type]
        thesis=thesis,
        claims=claims or [],
        confidence=confidence,
        status=status,  # type: ignore[arg-type]
        error=error,
    )


# Model bounds


def test_forecast_probability_rules() -> None:
    with pytest.raises(ValidationError):
        Forecast(symbol="RELIANCE", direction="no_call", probability=0.6)
    with pytest.raises(ValidationError):
        Forecast(symbol="RELIANCE", direction="up", probability=0.5)
    claim = Claim(text="x", stance="bullish", confidence=0.5)
    assert claim.doc_id == "" and claim.passage == ""


# Quant determinism


def test_quant_is_deterministic() -> None:
    bars = make_bars()
    bench = make_bars(step=0.0)
    first = compute_quant_metrics("RELIANCE", bars, bench)
    second = compute_quant_metrics("RELIANCE", bars, bench)
    assert first == second

    out1 = run_quant_agent("RELIANCE", bars, bench)
    out2 = run_quant_agent("RELIANCE", bars, bench)
    assert out1.doc is not None and out2.doc is not None
    assert out1.doc.passages == out2.doc.passages
    assert out1.view.claims == out2.view.claims
    assert out1.view.claims[0].passage in out1.doc.passages


# Debater grounding


def test_debater_drops_ungrounded_and_wrong_side_claims() -> None:
    doc = make_doc(passages=[BULL_PASSAGE])
    payload = {
        "thesis": "Bull case.",
        "confidence": 0.8,
        "claims": [
            {"text": "valid", "doc_id": DOC_ID, "passage": BULL_PASSAGE, "stance": "bullish", "confidence": 0.8},
            {"text": "uncited", "doc_id": "", "passage": "", "stance": "bullish", "confidence": 0.8},
            {"text": "unknown doc", "doc_id": "news:missing", "passage": BULL_PASSAGE, "stance": "bullish", "confidence": 0.8},
            {"text": "hallucinated", "doc_id": DOC_ID, "passage": "Invented margin expansion not in evidence.", "stance": "bullish", "confidence": 0.8},
            {"text": "wrong side", "doc_id": DOC_ID, "passage": BULL_PASSAGE, "stance": "bearish", "confidence": 0.8},
        ],
    }
    view = run_bull_agent("RELIANCE", [(doc, ScreeningResult(status="verified"))], StaticFakeLLM(payload))
    assert view.status == "ok"
    assert len(view.claims) == 1
    assert view.dropped_claims == 4


def test_quarantined_doc_never_reaches_debater() -> None:
    allowed = make_doc(passages=[BULL_PASSAGE])
    quarantined = make_doc(doc_id="news:q1", passages=[SECRET_PASSAGE])
    payload = {
        "thesis": "Bull case.",
        "confidence": 0.8,
        "claims": [
            {"text": "valid", "doc_id": DOC_ID, "passage": BULL_PASSAGE, "stance": "bullish", "confidence": 0.8},
            {"text": "secret", "doc_id": "news:q1", "passage": SECRET_PASSAGE, "stance": "bullish", "confidence": 0.9},
        ],
    }
    fake = StaticFakeLLM(payload)
    view = run_bull_agent(
        "RELIANCE",
        [
            (allowed, ScreeningResult(status="verified")),
            (quarantined, ScreeningResult(status="quarantined")),
        ],
        fake,
    )
    assert SECRET_PASSAGE not in "\n".join(fake.prompts)
    assert len(view.claims) == 1
    assert view.dropped_claims == 1


# Judge guardrails and ref selection


def test_judge_forced_no_call_on_agent_failure() -> None:
    views = [
        make_view("bull", [make_claim(DOC_ID, BULL_PASSAGE, "bullish")]),
        make_view("bear", [], status="failed", error="boom"),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "bullish")]),
    ]
    fake = StaticFakeLLM(judge_payload())
    forecast = run_judge("RELIANCE", views, llm=fake)
    assert forecast.direction == "no_call"
    assert forecast.probability == 0.5
    assert fake.prompts == []


def test_judge_forced_no_call_with_fewer_than_two_claims() -> None:
    views = [
        make_view("bull", []),
        make_view("bear", []),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "neutral")]),
    ]
    forecast = run_judge("RELIANCE", views, llm=StaticFakeLLM(judge_payload()))
    assert forecast.direction == "no_call"
    assert forecast.probability == 0.5


def test_judge_selects_only_valid_matching_refs() -> None:
    bull_second = make_claim("news:2", BEAR_PASSAGE, "bullish", 0.6, text="second")
    views = [
        make_view("bull", [make_claim(DOC_ID, BULL_PASSAGE, "bullish"), bull_second]),
        make_view("bear", [make_claim(DOC_ID, BEAR_PASSAGE, "bearish")]),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "bullish")]),
    ]
    payload = judge_payload(
        refs=[
            {"agent": "bull", "claim_index": 1},
            {"agent": "bear", "claim_index": 0},
            {"agent": "quant", "claim_index": 99},
            {"agent": "bogus", "claim_index": 0},
        ]
    )
    forecast = run_judge("RELIANCE", views, llm=StaticFakeLLM(payload))
    assert forecast.direction == "up"
    assert forecast.key_drivers == [bull_second]
    assert forecast.citations == ["news:2"]


def test_judge_fallback_picks_best_matching_claim() -> None:
    quant_claim = make_claim("prices:RELIANCE", "quant passage", "bullish", 0.9)
    views = [
        make_view("bull", [make_claim(DOC_ID, BULL_PASSAGE, "bullish", 0.6)]),
        make_view("bear", [make_claim(DOC_ID, BEAR_PASSAGE, "bearish", 0.6)]),
        make_view("quant", [quant_claim]),
    ]
    forecast = run_judge("RELIANCE", views, llm=StaticFakeLLM(judge_payload(refs=[])))
    assert forecast.direction == "up"
    assert forecast.key_drivers == [quant_claim]


def test_judge_probability_clamped_and_weak_conviction_no_call() -> None:
    views = [
        make_view("bull", [make_claim(DOC_ID, BULL_PASSAGE, "bullish")]),
        make_view("bear", [make_claim(DOC_ID, BEAR_PASSAGE, "bearish")]),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "bullish")]),
    ]
    clamped = run_judge(
        "RELIANCE",
        views,
        llm=StaticFakeLLM(judge_payload(probability=0.99, refs=[{"agent": "bull", "claim_index": 0}])),
    )
    assert clamped.probability == 0.95

    weak = run_judge(
        "RELIANCE",
        views,
        llm=StaticFakeLLM(
            judge_payload(direction="down", probability=0.45, refs=[{"agent": "bear", "claim_index": 0}])
        ),
    )
    assert weak.direction == "no_call"
    assert weak.probability == 0.5


def test_judge_caps_probability_on_strong_disagreement() -> None:
    views = [
        make_view("bull", [make_claim(DOC_ID, BULL_PASSAGE, "bullish")], confidence=0.8),
        make_view("bear", [make_claim(DOC_ID, BEAR_PASSAGE, "bearish")], confidence=0.8),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "bearish")], confidence=0.8),
    ]
    payload = judge_payload(probability=0.9, refs=[{"agent": "bull", "claim_index": 0}])
    forecast = run_judge("RELIANCE", views, llm=StaticFakeLLM(payload))
    assert forecast.direction == "up"
    assert forecast.probability == 0.6


def test_judge_citation_failure_returns_clean_no_call(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "test.db")
    views = [
        make_view("bull", [make_claim("news:missing", BULL_PASSAGE, "bullish")]),
        make_view("bear", [make_claim(DOC_ID, BEAR_PASSAGE, "bearish")]),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "bullish")]),
    ]
    payload = judge_payload(refs=[{"agent": "bull", "claim_index": 0}])
    forecast = run_judge("RELIANCE", views, llm=StaticFakeLLM(payload), store=store)
    assert forecast.direction == "no_call"
    assert forecast.probability == 0.5
    assert forecast.key_drivers == []
    assert forecast.citations == []
    assert "citations failed validation" in forecast.rationale


def test_judge_citation_success_with_saved_doc(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "test.db")
    doc = make_doc(passages=[BULL_PASSAGE])
    store.save_item(doc, ScreeningResult(status="verified"))
    views = [
        make_view("bull", [make_claim(DOC_ID, BULL_PASSAGE, "bullish")]),
        make_view("bear", [make_claim(DOC_ID, BEAR_PASSAGE, "bearish")]),
        make_view("quant", [make_claim("prices:RELIANCE", "quant passage", "bullish")]),
    ]
    payload = judge_payload(refs=[{"agent": "bull", "claim_index": 0}])
    forecast = run_judge("RELIANCE", views, llm=StaticFakeLLM(payload), store=store)
    assert forecast.direction == "up"
    assert forecast.citations == [DOC_ID]
    validate_citations(forecast, store)


# Graph integration


def test_graph_happy_path_persists_cited_forecast(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "test.db")
    doc = make_doc()
    fake = RouterFakeLLM(bull_payload(), bear_payload(), judge_payload())
    record = run_debate(
        "RELIANCE",
        store=store,
        llm=fake,
        screened_items=[(doc, ScreeningResult(status="verified"))],
        price_bars=make_bars(),
        benchmark_bars=make_bars(step=0.0),
    )

    assert record.symbol == "RELIANCE"
    assert record.docs_in == 1
    assert record.docs_screened_out == 0
    assert record.agent_failures == []
    forecast = record.forecast
    assert forecast is not None
    assert forecast.direction == "up"
    assert forecast.probability == pytest.approx(0.72)
    assert DOC_ID in forecast.citations
    assert "prices:RELIANCE" in forecast.citations
    assert forecast.risk_disclosure
    validate_citations(forecast, store)

    loaded = store.get_run(record.run_id)
    assert loaded is not None
    assert loaded.forecast is not None
    assert loaded.forecast.direction == "up"


def test_graph_bear_failure_completes_with_no_call(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "test.db")
    doc = make_doc()
    fake = RouterFakeLLM(bull_payload(), bear_payload(), judge_payload(), bear_raises=True)
    record = run_debate(
        "RELIANCE",
        store=store,
        llm=fake,
        screened_items=[(doc, ScreeningResult(status="verified"))],
        price_bars=make_bars(),
        benchmark_bars=make_bars(step=0.0),
    )

    assert "bear" in record.agent_failures
    bear_view = next(view for view in record.debate_views if view.agent == "bear")
    assert bear_view.status == "failed"
    forecast = record.forecast
    assert forecast is not None
    assert forecast.direction == "no_call"
    assert forecast.probability == 0.5
    assert store.get_run(record.run_id) is not None


def test_bear_agent_failure_view() -> None:
    doc = make_doc()
    fake = RouterFakeLLM(bull_payload(), bear_payload(), judge_payload(), bear_raises=True)
    view = run_bear_agent("RELIANCE", [(doc, ScreeningResult(status="verified"))], fake)
    assert view.status == "failed"
    assert view.claims == []
