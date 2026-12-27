"""Tests of roborcv/ask.py."""


def test_rpm_attribution_follows_the_recurring_tone():
    from roborcv.ask import FightTones, rpm_answer
    fam = lambda hz, on: dict(f0_hz=hz, full_hz=hz, full_lo_hz=hz * 0.97, full_hi_hz=hz * 1.02, seconds_on=on, n_points=50)
    fights = [FightTones("t1", "g1", "A", [fam(400.0, 60), fam(250.0, 80)]),
              FightTones("t2", "g2", "B", [fam(405.0, 50), fam(610.0, 90)]),
              FightTones("t3", "g3", "C", [fam(810.0, 40)])]          # only the 2nd harmonic caught here
    ans = rpm_answer("X", fights)
    assert ans["weapon"]["fights"] == 3
    assert abs(ans["weapon"]["rpm"] - 405 * 60) < 0.03 * 405 * 60
    # one tooth: a tone an octave below in most fights is the rotation, the loud one its 2nd harmonic
    low = [FightTones(f"t{i}", f"g{i}", "O", [fam(400.0 + i, 60), fam(200.0 + i, 20)]) for i in range(3)]
    assert abs(rpm_answer("X", low)["weapon"]["rpm"] - 401 * 60) < 0.03 * 401 * 60
    assert abs(rpm_answer("X", low, teeth=1)["weapon"]["rpm"] - 200.5 * 60) < 0.03 * 200 * 60


def _tone(hz, t0=0.0, t1=60.0):
    from types import SimpleNamespace
    import numpy as np
    t = np.arange(t0, t1, 0.1)
    return SimpleNamespace(t=t, f=np.full(len(t), hz), f_sd=np.ones(len(t)), start=t0, end=t1)


def test_two_weapons_in_one_fight_keep_their_own_speeds(monkeypatch):
    """The faster weapon's tone lies within the slower one's window: it must not raise the slower speed."""
    import numpy as np
    from roborcv import ask, media
    monkeypatch.setattr(media, "read_audio", lambda *a: (8000, np.zeros(8), np.zeros(8)))
    monkeypatch.setattr(ask.audio_mod, "weapon_tones", lambda *a: (None, [_tone(200.0), _tone(222.0)]))
    got = sorted(f["full_hz"] for f in ask.fight_weapon_tones(None, "", 0.0, 60.0))
    assert np.allclose(got, [200.0, 222.0])


def test_a_tone_joins_the_nearest_group():
    from roborcv.ask import FightTones, attribute
    fam = lambda hz, on: dict(full_hz=hz, full_lo_hz=hz, full_hi_hz=hz, seconds_on=on)
    groups = attribute([FightTones("t", "1", "A", [fam(200.0, 90), fam(225.0, 80)]), FightTones("t", "2", "B", [fam(222.0, 50)])])
    assert {round(g["ref_hz"]): sorted(g["fights"]) for g in groups} == {225: [0, 1], 200: [0]}


def test_fights_are_newest_first_whatever_the_order_of_the_list():
    from types import SimpleNamespace
    from roborcv.ask import find_robot_fights
    events = [dict(tournamentID="nhrl_jan26_12lb", createTime="2026-01-02", endTime="2026-01-20"),
              dict(tournamentID="nhrl_dec26_12lb", createTime="2026-11-20", endTime="0000-00-00"),      # still open
              dict(tournamentID="nhrl_mar26_12lb_", createTime="2026-03-01", endTime="2026-03-20"),
              dict(tournamentID="nhrl_jun26_12lb", createTime="2026-05-20", endTime="2026-06-20"),
              dict(tournamentID="nhrl_jun26_3lb", createTime="2026-05-20", endTime="2026-06-20")]
    bz = SimpleNamespace(tournaments=lambda: dict(tournaments=events),
                         tournament_fights=lambda t: dict(fights=[dict(id="W-1", player1="Cutter", player2="B")]))
    got = [f["tournament"] for f in find_robot_fights(bz, "cutter", 12)]
    assert got == ["nhrl_dec26_12lb", "nhrl_jun26_12lb", "nhrl_mar26_12lb_", "nhrl_jan26_12lb"]
