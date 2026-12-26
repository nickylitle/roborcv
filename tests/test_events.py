"""Tests of roborcv/events.py."""
from roborcv import events


def test_transcript_claims_and_attribution():
    lines = [{"t0": 75.0, "text": "More smoke is starting to come out of Larg."},
             {"t0": 84.0, "text": "It's given up the ghost!"},
             {"t0": 120.0, "text": "Supernova's weapon is still spinning."},
             {"t0": 127.0, "text": "Count him out, that's a knockout."}]
    ev = events.transcript_evidence(lines, ["Larg", "Supernova"])
    kinds = {(e.kind, e.slot, e.strength > 0) for e in ev}
    assert ("smoke", 0, True) in kinds
    assert ("weapon_down", 0, True) in kinds           # follow-up within 15 s of the line naming Larg
    assert ("weapon_down", 1, False) in kinds          # negation
    assert any(k == "knockout" for k, _, _ in kinds)
