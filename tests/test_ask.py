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
