"""Tests of roborcv/report.py."""


def test_report_gives_the_reason_a_robot_was_not_measured_not_how_the_hit_was_timed():
    """Flags that say how a hit was measured (through the contact, timed from the audio click) are not
    the reason a robot went unmeasured: the report gives the real reason, or says the robot was not
    tracked cleanly when there is none."""
    from types import SimpleNamespace
    from roborcv.report import fight_text
    rec = SimpleNamespace(names=["A", "B"], weight_class=12, cage=1, win_method="KO", winner_slot=0)
    info = ["measured through the contact, at first touch", "impact time from the audio click: 3.000 s (sd 2 ms)"]
    hits = [dict(t=3.0, result=SimpleNamespace(quantities={}, diagnostics=dict(flags=list(info)))),
            dict(t=5.0, result=SimpleNamespace(quantities={}, diagnostics=dict(flags=["not seen after the contact"] + info)))]
    text = fight_text(SimpleNamespace(record=rec, tracks={}, notes=[], hits=hits, events=[]))
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith(("A:", "B:"))]
    assert lines[0] == "A: not measured (robot not tracked cleanly before and after)", lines
    assert lines[2] == "A: not measured (not seen after the contact)", lines
