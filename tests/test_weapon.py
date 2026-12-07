"""Weapon speed from audio, on synthetic tones with known drops and spin-ups."""
import numpy as np
import pytest

from roborcv import weapon

RATE = 16000


def speed(t, plateau, hits, tau, t_on=1.0):
    """Fundamental (Hz) of a weapon that spins up from rest at t_on with time constant tau and drops
    to ratio r of its speed at each (t_hit, r), then climbs back with the same law."""
    f = np.zeros_like(t)
    t_last, f_last = t_on, 0.0
    for t_hit, r in list(hits) + [(np.inf, 1.0)]:
        m = (t >= t_last) & (t < t_hit)
        f[m] = plateau - (plateau - f_last) * np.exp(-(t[m] - t_last) / tau)
        if np.isfinite(t_hit):
            f_last = r * (plateau - (plateau - f_last) * np.exp(-(t_hit - t_last) / tau))
            t_last = t_hit
    return f


def tone(f, amps=(1.0, 0.8, 0.6, 0.5, 0.4, 0.3), mute=()):
    """Harmonic family with fundamental f[t] (0 = silent); mute = (t0, t1) spans with no sound."""
    t = np.arange(len(f)) / RATE
    phase = 2 * np.pi * np.cumsum(f) / RATE
    x = sum(a * np.sin(h * phase) for h, a in enumerate(amps, start=1))
    x[f < 30.0] = 0.0                       # a weapon this slow is not heard
    for a, b in mute:
        x[(t >= a) & (t < b)] = 0.0
    return x


def fight(weapons, dur=24.0, noise=1.0, seed=0, mute=()):
    """weapons: list of (plateau, hits, tau). White noise at about the level of one harmonic."""
    t = np.arange(int(dur * RATE)) / RATE
    x = np.random.default_rng(seed).normal(0, noise, len(t))
    for plateau, hits, tau in weapons:
        x += tone(speed(t, plateau, hits, tau), mute=mute)
    return x.astype(np.float32)


def covers(q, truth, lo=2.5, hi=97.5):
    return q.pct(lo) <= truth <= q.pct(hi)


ONE = (210.0, [(8.0, 0.6), (14.0, 0.85), (19.0, 0.3)], 0.7)


@pytest.fixture(scope="module")
def one():
    return weapon.analyse(fight([ONE]), RATE, 0.0, [8.05, 13.9, 19.0, 22.0])


def test_timeline_follows_the_fundamental(one):
    assert len(one.timelines) == 1
    tl = one.timelines[0]
    assert tl.plateau_hz == pytest.approx(210.0, rel=0.01)
    truth = speed(tl.t, *ONE)
    err = np.abs(tl.f - truth)[tl.heard & (truth > 60)]
    assert np.median(err) < 0.5 and np.percentile(err, 95) < 6.0          # Hz
    m = tl.heard & (tl.t > 10) & (tl.t < 13)                               # on the plateau: sd is honest
    assert np.mean(np.abs(tl.f - truth)[m] < 3 * tl.f_sd[m]) > 0.9
    assert np.median(tl.conf[m]) > 0.5


def test_hit_ratio_and_energy(one):
    for h, r in zip(one.hits, (0.6, 0.85, 0.3)):
        d = h["weapons"][0]
        assert d["status"] == "ok" and d["sudden"]
        assert d["speed_ratio"].median == pytest.approx(r, abs=0.04)
        assert covers(d["speed_ratio"], r)
        assert covers(d["ke_lost"], 1 - r ** 2)
        assert d["speed_ratio"].pct(97.5) - d["speed_ratio"].pct(2.5) < 0.25
        assert "plateau 2" in d["speed_ratio"].notes


def test_no_drop_gives_ratio_one(one):
    d = one.hits[3]["weapons"][0]                                         # a hit that did not touch the weapon
    assert d["status"] == "ok" and not d["sudden"]
    assert d["speed_ratio"].median == pytest.approx(1.0, abs=0.01)
    assert covers(d["speed_ratio"], 1.0)


def test_spin_ups(one):
    ups = one.spinups
    assert [round(s["t_start"]) for s in ups] == [1, 8, 19]                # the 15% drop at 14 s is no spin-up
    for s in ups:
        assert s["tau_s"].median == pytest.approx(0.7, rel=0.15)
        assert covers(s["tau_s"], 0.7)
        assert covers(s["t90_s"], 0.7 * np.log(10))
        assert s["plateau_hz"] == pytest.approx(210.0, rel=0.02)


def test_two_weapons_keep_their_identity():
    a = (150.0, [(9.0, 0.5)], 1.0)
    b = (262.0, [(13.0, 0.7), (17.0, 0.4)], 0.5)
    an = weapon.analyse(fight([a, b], seed=1), RATE, 0.0, [9.0, 13.0, 17.0])
    assert len(an.timelines) == 2
    by = {round(tl.plateau_hz, -1): tl for tl in an.timelines}
    assert set(by) == {150.0, 260.0}
    t = an.timelines[0].t
    for plateau, w in ((150.0, a), (260.0, b)):
        tl, truth = by[plateau], speed(t, *w)
        m = tl.heard & (truth > 60)
        assert m.sum() * 0.02 > 15.0                                       # heard for most of the fight
        assert np.mean(np.abs(tl.f - truth)[m] < 0.03 * truth[m]) > 0.9
        other = speed(t, *(b if w is a else a))
        apart = m & (np.abs(other - truth) > 0.1 * truth)                  # the speeds cross while one climbs
        assert not np.any(np.abs(tl.f - other)[apart] < 0.03 * other[apart])   # never on the other weapon
    for h, (owner, other, r) in zip(an.hits, ((150.0, 260.0, 0.5), (260.0, 150.0, 0.7), (260.0, 150.0, 0.4))):
        res = {round(d["plateau_hz"], -1): d for d in h["weapons"]}
        assert res[owner]["speed_ratio"].median == pytest.approx(r, abs=0.05)
        assert covers(res[owner]["speed_ratio"], r)
        assert res[other]["speed_ratio"].median == pytest.approx(1.0, abs=0.02)   # the other weapon kept its speed


def test_tone_lost_at_the_impact():
    """The tone vanishes for 0.3 s at the hit: the after value is extrapolated back over the gap."""
    w = (200.0, [(8.0, 0.5)], 0.8)
    an = weapon.analyse(fight([w], dur=14.0, seed=2, mute=[(8.0, 8.3)]), RATE, 0.0, [8.0])
    d = an.hits[0]["weapons"][0]
    assert d["status"] == "ok"
    assert d["t_drop"][1] - d["t_drop"][0] > 0.25
    assert covers(d["speed_ratio"], 0.5)
    assert d["speed_ratio"].median == pytest.approx(0.5, abs=0.08)


def test_long_silence_gives_an_upper_limit():
    w = (200.0, [(8.0, 0.2)], 0.8)
    an = weapon.analyse(fight([w], dur=14.0, seed=3, mute=[(8.0, 9.5)]), RATE, 0.0, [8.0])
    d = an.hits[0]["weapons"][0]
    assert d["status"].startswith("unresolved")
    assert "unresolved" in d["speed_ratio"].notes                          # store.pooled_samples leaves these out
    assert d["speed_ratio"].pct(5) > 0.2                                   # an upper limit, above the truth


def test_weapon_not_heard():
    x = fight([(200.0, [], 0.8)], dur=12.0, seed=4, mute=[(6.0, 12.0)])    # weapon dies at 6 s
    an = weapon.analyse(x, RATE, 0.0, [9.0])
    assert an.hits[0]["weapons"][0]["status"] == "not heard around the hit"
    noise = np.random.default_rng(5).normal(0, 1, 10 * RATE).astype(np.float32)
    an = weapon.analyse(noise, RATE, 0.0, [5.0])
    assert an.timelines == [] and an.hits[0]["weapons"] == [] and an.spinups == []


def test_other_sample_rate_and_family_hook():
    x48 = np.repeat(fight([(180.0, [], 0.6)], dur=8.0, seed=6), 3)         # crude 48 kHz copy
    tls = weapon.timelines(x48, 3 * RATE, t0=-2.0)
    assert len(tls) == 1 and tls[0].t[0] > -2.0
    fam = weapon.families(tls)[0]
    assert fam["full_lo_hz"] <= 180.0 <= fam["full_hi_hz"] and fam["weapon"] == "A"
    from roborcv.ask import FightTones, attribute
    groups = attribute([FightTones("t", "g", "x", families=[fam])])
    assert groups[0]["ref_hz"] == pytest.approx(180.0, rel=0.01)


def test_pipeline_hook_and_storage(one, tmp_path):
    """Per-hit weapon numbers ride with the hit quantities; timelines and spin-ups get their own tables."""
    from types import SimpleNamespace
    from roborcv import store
    from roborcv.hits import HitResult
    hits = [dict(t=h["t"], coarse_dv=1.0, result=HitResult(h["t"], (0.0, 0.0))) for h in one.hits]
    weapon.attach(one, hits)
    assert hits[0]["result"].quantities["weapon_A.speed_ratio"].median == pytest.approx(0.6, abs=0.04)
    rec = SimpleNamespace(fight_id="t/g", tournament_id="t", game_id="g", weight_class=12, cage="1", names=("a", "b"),
                          clean=("a", "b"), win_method="KO", winner_slot=0, start_unix=0.0, stop_unix=24.0, timer_s=24.0)
    res = SimpleNamespace(record=rec, hits=hits, events=[], tones=[], tracks={}, notes=[], weapons=one)
    con = store.connect(tmp_path / "w.sqlite")
    store.save_fight(con, res)
    store.save_fight(con, res)                                             # saving again replaces, not doubles
    rows = con.execute("SELECT name, slot, robot, p50, notes FROM quantities WHERE name LIKE 'weapon_A.%'").fetchall()
    assert len(rows) == 16 and all(r[1] is None and r[2] is None and "plateau" in r[4] for r in rows)
    assert len(store.pooled_samples(con, "weapon_A.ke_lost_fraction")) == 4
    label, plateau, f = con.execute("SELECT label, plateau_hz, f_series FROM weapons").fetchone()
    assert label == "A" and plateau == pytest.approx(210.0, rel=0.01) and len(store.samples_from_blob(f)) == len(one.timelines[0].t)
    taus = [r[0] for r in con.execute("SELECT tau_p50 FROM spinups ORDER BY t_start")]
    assert len(taus) == 3 and taus[0] == pytest.approx(0.7, rel=0.15)
    con.close()
