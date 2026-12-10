"""Offline tests for passage matching in src.models."""

from src.models import EvidenceDoc, passage_in_doc


def _doc(passages: list[str]) -> EvidenceDoc:
    return EvidenceDoc(
        id="news:test",
        kind="news",
        symbol="RELIANCE",
        passages=passages,
    )


def test_passage_match_survives_whitespace_and_quotes() -> None:
    doc = _doc(passages=["Reliance reported  steady earnings - margins are stable."])
    claim = "Reliance reported steady earnings \u2014 margins are stable."
    assert passage_in_doc(doc, claim)


def test_passage_match_still_rejects_invented_text() -> None:
    doc = _doc(passages=["Reliance reported steady earnings."])
    assert not passage_in_doc(doc, "Reliance reported record quarterly profits.")



def test_passage_match_spans_adjacent_passages() -> None:
    doc = _doc(
        passages=[
            "2026-12-04: close INR 1341.60",
            "2026-12-07: close INR 1330.00",
        ]
    )
    claim = "2026-12-04: close INR 1341.60 2026-12-07: close INR 1330.00"
    assert passage_in_doc(doc, claim)
