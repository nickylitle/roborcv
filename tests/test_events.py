"""Tests of roborcv/events.py."""
from types import SimpleNamespace

import numpy as np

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


def test_a_line_naming_both_robots_is_not_given_to_the_one_named_before():
    lines = [{"t0": 10.0, "text": "Larg is looking good."}, {"t0": 12.0, "text": "Larg and Supernova, someone is smoking."},
             {"t0": 14.0, "text": "It's on fire!"}]
    ev = events.transcript_evidence(lines, ["Larg", "Supernova"])
    assert {(e.kind, e.slot) for e in ev} == {("smoke", None), ("fire", 0)}


def test_what_a_robot_cannot_do_and_common_words_in_names():
    say = lambda text, names=("Larg", "Supernova"): [(e.kind, e.slot, e.strength) for e in
                                                     events.transcript_evidence([{"t0": 1.0, "text": text}], names)]
    assert say("Larg can't spin up.") == [("weapon_down", 0, 1.0)]
    assert say("Larg spins back up.") == [("weapon_down", 0, -1.0)]
    assert say("Still no flames out of Larg.") == [("fire", 0, -1.0)]
    assert say("That's on fire!", ("That's a lot of TPU", "Larg")) == [("fire", None, 1.0)]


def test_a_moment_that_names_the_actor_is_about_the_other_robot():
    slot = lambda kind, label, player=0: events.moment_evidence([dict(kind=kind, t=5.0, label=label, player=player)],
                                                                ["Larg", "Supernova"])[0].slot
    assert slot("launch", "LARG LAUNCHES TPU") == 1 and slot("launch", "LARG THROWN INTO CORNER") == 0
    assert slot("pin", "LARG PINS AT THE BOX") == 1 and slot("launch", "BIG LAUNCH") == 1
    assert slot("knockout", "LARG WINS BY KO") == 1 and slot("knockout", "SUPERNOVA COUNTED OUT") == 1
    assert slot("fire", "LARG FIRES FLAMETHROWER") is None and slot("fire", "SUPERNOVA CATCHES FIRE") == 1
    assert slot("tap_out", "LARG TAPS OUT") == 0


def test_one_fire_and_one_stopped_weapon_count_once_however_often_they_are_seen():
    def p(source, kind, strengths):
        return events.combine([events.Evidence(source, kind, 10.0 + i, None, s) for i, s in enumerate(strengths)])[0]
    flicker = p("vision", "fire", [0.3, 0.4, 0.3, 0.2])
    assert flicker.probability == p("vision", "fire", [0.4]).probability < 0.5 and len(flicker.evidence) == 4
    assert p("audio", "weapon_down", [1.0, 1.0]).probability == p("audio", "weapon_down", [1.0]).probability < 0.5
    assert p("transcript", "fire", [1.0, 1.0]).probability > p("transcript", "fire", [1.0]).probability


def test_harmonics_of_one_weapon_are_not_a_second_weapon():
    t = np.arange(0, 40, 0.1)
    tone = lambda f: SimpleNamespace(t=t, f=np.full(len(t), f), start=t[0], end=t[-1])
    one = [tone(f) for f in (200.0, 400.0, 800.0)]
    assert events.dominant_fundamentals(one, 0, 40) == [200.0]
    two = events.dominant_fundamentals(one + [tone(330.0)], 0, 40)
    assert two[0] == 200.0 and len(two) == 2 and round(330.0 / two[1], 3) % 1 == 0


def test_house_bot_counts_as_moving_only_while_it_moves():
    t = np.arange(0, 40, 1 / 30)
    xy = np.c_[np.interp(t, [20, 24], [0.0, 1.5]), np.zeros(len(t))]        # seen parked, drives from 20 to 24 s
    ev, moving = events.house_bot_evidence(t, xy)
    assert len(ev) == 1 and 18.5 < ev[0].t <= 20.5
    assert moving[(t > 20.5) & (t < 23.5)].all() and not moving[(t < 18.5) | (t > 25.5)].any()
