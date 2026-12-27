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
        silent = d["t_drop"][1] - d["t_drop"][0] > 0.15            # the deep drop is lost for 0.5 s: wider, see hit_drop
        assert d["speed_ratio"].median == pytest.approx(r, abs=0.12 if silent else 0.04)
        assert covers(d["speed_ratio"], r)
        assert covers(d["ke_lost"], 1 - r ** 2)
        assert d["speed_ratio"].pct(97.5) - d["speed_ratio"].pct(2.5) < (0.45 if silent else 0.25)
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
        assert res[owner]["speed_ratio"].median == pytest.approx(r, abs=0.1 if r == 0.4 else 0.05)   # 0.4: silent 0.3 s
        assert covers(res[owner]["speed_ratio"], r)
        assert res[other]["speed_ratio"].median == pytest.approx(1.0, abs=0.02)   # the other weapon kept its speed


def test_tone_lost_at_the_impact():
    """The tone vanishes for 0.3 s at the hit: the after value lies between a free climb through the
    gap (the truth here) and the first speed heard again."""
    w = (200.0, [(8.0, 0.5)], 0.8)
    an = weapon.analyse(fight([w], dur=14.0, seed=2, mute=[(8.0, 8.3)]), RATE, 0.0, [8.0])
    d = an.hits[0]["weapons"][0]
    assert d["status"] == "ok"
    assert d["t_drop"][1] - d["t_drop"][0] > 0.25
    q, first = d["speed_ratio"], speed(np.array([8.3]), *w)[0] / 200.0
    assert q.pct(1) < 0.5 + 0.01 and q.median == pytest.approx(0.5, abs=0.08) and q.pct(99) < first + 0.03


def test_hit_while_still_climbing_and_drops_without_a_video_hit():
    """A second hit 0.6 s after the first, with the weapon at 60% of full speed and climbing: measured
    from the speed it had reached. impacts() lists every drop, with or without a video hit."""
    w = (220.0, [(8.0, 0.5), (8.6, 0.7), (14.0, 0.8)], 0.8)
    an = weapon.analyse(fight([w], dur=18.0, seed=7), RATE, 0.0, [8.6])
    d = an.hits[0]["weapons"][0]
    truth_pre = speed(np.array([8.5999]), *w)[0]
    assert d["status"] == "ok" and d["climbing"]
    assert d["speed_pre"].median == pytest.approx(truth_pre, rel=0.03) and truth_pre < 0.8 * 220
    assert covers(d["speed_ratio"], 0.7) and d["speed_ratio"].median == pytest.approx(0.7, abs=0.05)
    falls = {round(f["t_drop"][0]): f for f in an.impacts}
    assert set(falls) == {8, 9, 14}
    assert falls[9]["hit_t"] == 8.6 and falls[8]["hit_t"] is None and falls[14]["hit_t"] is None
    assert covers(falls[14]["speed_ratio"], 0.8) and falls[8]["speed_ratio"].median == pytest.approx(0.5, abs=0.06)


def test_third_family_does_not_break_a_weapon():
    """A louder third tone starts below a steady weapon: the weapon's track must not go down to it
    (a false drop), and the two main weapons are the ones returned."""
    t = np.arange(int(20 * RATE)) / RATE
    x = fight([(250.0, [(12.0, 0.6)], 0.6), (330.0, [], 0.9)], dur=20.0, seed=8)
    third = np.where((t > 6.0) & (t < 9.0), 170.0, 0.0)
    x = x + 2.5 * tone(third).astype(np.float32)
    an = weapon.analyse(x, RATE, 0.0, [7.0, 12.0])
    assert sorted(round(tl.plateau_hz, -1) for tl in an.timelines) == [250.0, 330.0]
    tl = min(an.timelines, key=lambda w: w.plateau_hz)
    m = tl.heard & (tl.t > 5.5) & (tl.t < 9.5)
    assert np.all(np.abs(tl.f[m] - 250.0) < 8.0)                           # never on the 170 Hz tone
    by = {round(d["plateau_hz"], -1): d for d in an.hits[1]["weapons"]}
    assert by[250.0]["speed_ratio"].median == pytest.approx(0.6, abs=0.05)
    assert not [f for f in an.impacts if 5.5 < f["t_drop"][0] < 9.5 and "speed_ratio" in f and f["speed_ratio"].pct(95) < 0.95]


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
    # scripts/redo_weapon_drops.py measures the same numbers from the stored timelines alone
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("redo", Path(__file__).parents[1] / "scripts" / "redo_weapon_drops.py")
    redo = importlib.util.module_from_spec(spec); spec.loader.exec_module(redo)
    *changes, count = redo.plan(con)
    assert count["readings before"] == count["readings after"] == 4 and not any(changes)
    con.close()


def test_visit_to_another_family_is_removed():
    """The track falls to 137 Hz for 2 s while the 182 Hz tone it left sounds on: not this weapon.
    The same fall with the old tone gone (a hit) is kept."""
    df, n = 7.8125, 400
    f = np.full(n, 182.0)
    f[100:200] = 137.0
    L = np.zeros((260, n), np.float32)
    for h in (1, 2, 3, 4):
        L[int(round(h * 182.0 / df)), :] = 20.0                           # the 182 Hz family never stops
    g = f.copy()
    weapon._drop_visits(g, L, df)
    assert np.all(np.isnan(g[100:200])) and np.all(g[:100] == 182.0) and np.all(g[200:] == 182.0)
    L[:, 100:200] = 0.0                                                    # now it does stop: a real drop
    g = f.copy()
    weapon._drop_visits(g, L, df)
    assert np.all(g == f)


def test_a_fall_well_before_the_hit_is_not_its_drop():
    """Falls unrelated to a hit come about 0.1 per second, so hit_drop only takes a fall starting within
    0.3 s of the hit time; one 0.8 s earlier is left out and the two sides are compared at the hit."""
    from roborcv.weapon import WeaponTimeline, hit_drop
    t = np.arange(0, 20, 0.02)
    for t_fall, sudden in ((9.2, False), (9.9, True)):
        f = np.where(t < t_fall, 200.0, 160.0)
        tl = WeaponTimeline(label="A", t=t, f=f, f_sd=np.full(len(t), 1.0), conf=np.ones(len(t)), plateau_hz=200.0)
        d = hit_drop(tl, 10.0, n=100)
        assert d["sudden"] is sudden
        assert d["speed_ratio"].median == pytest.approx(1.0 if not sudden else 0.8, abs=0.03)


def test_weapon_loudness_follows_the_robot_that_owns_it():
    """A tone whose level falls 20 dB per decade of one robot's distance to the microphone is weighted
    about 1 on that robot and about 0 on the other, even while the other robot moves too."""
    from roborcv.weapon import WeaponTimeline, loudness_evidence, RATE
    rng = np.random.default_rng(3)
    T = 40.0
    t = np.arange(0, T, 1 / RATE)
    tp = np.arange(0, T, 1 / 60)
    d0 = 2.5 + 1.5 * np.sin(2 * np.pi * tp / 7.0)            # the owner drives toward and away from the mic
    d1 = 3.0 + 1.2 * np.sin(2 * np.pi * tp / 5.3 + 1.0)
    amp = 1.0 / np.interp(t, tp, d0)
    x = sum(amp * np.sin(2 * np.pi * k * 200.0 * t) / k for k in (1, 2, 3)) + 0.02 * rng.normal(size=t.size)
    tf = np.arange(0, T, 0.02)
    tl = WeaponTimeline("A", tf, np.full(tf.size, 200.0), np.full(tf.size, 0.5), np.ones(tf.size), 200.0)
    r = loudness_evidence(x.astype(np.float32), RATE, 0.0, [tl], tp, np.stack([d0, d1], 1))[0]
    w = r["abs"]["w"]
    assert 0.8 < w[0] < 1.2 and abs(w[1]) < 0.2 and r["abs"]["p_slot0"] > 0.95
    assert r["frames"] > 1500 and r["seconds"] >= 35


FRAMES = np.arange(0, 30, 0.02)


def drawn(label="A", falls=(), silent=()):
    """A timeline drawn by hand: 200 Hz, at 200 r Hz for 2 s after each (t, r), not heard in the (t0, t1) spans."""
    f = np.full(FRAMES.size, 200.0)
    for t, r in falls:
        f[(FRAMES > t - 0.01) & (FRAMES < t + 2.0)] = 200.0 * r
    for a, b in silent:
        f[(FRAMES > a - 0.01) & (FRAMES < b - 0.01)] = np.nan
    return weapon.WeaponTimeline(label, FRAMES, f, np.full(f.size, 0.5), np.where(np.isfinite(f), 1.0, 0.0), 200.0)


@pytest.mark.parametrize("silence", [0.0, 0.8])
def test_climb_back_to_a_standstill_gives_an_upper_limit(silence):
    """A climb so steep that it starts from a standstill at the hit says only how fast the weapon can have been."""
    tl = drawn()
    t = FRAMES - 10.0 - silence
    tl.f[FRAMES > 9.99] = np.nan
    climb = (t > -0.01) & (t < (0.23 if silence else 3.0))        # 12 frames: too few for the climb law
    tl.f[climb] = 150.0 + 250.0 * t[climb] if silence else 200.0 - 195.0 * np.exp(-(t[climb] + 0.02) / 0.1)
    d = weapon.hit_drop(tl, 10.0)
    assert d["status"].startswith("unresolved") and "unresolved" in d["ke_lost"].notes
    assert d["speed_post"].pct(5) > 0


def test_spin_up_with_a_short_silence_is_listed_once():
    tl = drawn()
    tl.f[:] = np.where(FRAMES > 1.1, 200.0 - 200.0 * np.exp(-(FRAMES - 1.0) / 0.7), np.nan)
    tl.f[(FRAMES > 1.3) & (FRAMES < 1.7)] = np.nan
    assert len(weapon.spin_ups(tl)) == 1


def test_two_weapons_heard_together_are_not_merged():
    """A slower weapon that starts 1 s before the faster one stops is its own weapon. One that overlaps by
    under a window is the same weapon, at a fall."""
    def weapons(start):
        paths = []
        for a, b, hz in ((0, 500, 400.0), (start, 1000, 210.0)):
            f = np.full(1000, np.nan)
            f[a:b] = hz
            on = np.isfinite(f)
            paths.append(dict(f=f, sd=np.where(on, 1.0, np.nan), s=30.0 * on, lev=np.zeros((12, 1000), np.float32)))
        return [w for w in weapon._weapons(paths, 0.02) if np.isfinite(w["f"]).any()]
    assert len(weapons(450)) == 2
    assert len(weapons(496)) == 1


def test_shared_drop_is_noted_when_it_is_no_clear_fall():
    """Two hits that share a drop count it once, also where it is a wobble of the track, not listed as a fall."""
    tl = drawn()
    tl.f[(FRAMES > 9.99) & (FRAMES < 10.05)] = 190.0
    an = weapon.analyse(None, 0, 0.0, [9.9, 10.2], tls=[tl])
    first, second = (h["weapons"][0] for h in an.hits)
    assert not an.impacts and first["t_drop"] == second["t_drop"]
    assert second["same_drop_as"] == 9.9 and "same drop as" in second["ke_lost"].notes
    assert "same drop as" not in first["ke_lost"].notes


def test_redo_corrects_stored_weapon_numbers(tmp_path):
    """scripts/redo_weapon_drops.py on a database with each fault it corrects; a second run changes nothing."""
    import importlib.util
    from pathlib import Path
    from roborcv import store
    from roborcv.uncertainty import Quantity
    spec = importlib.util.spec_from_file_location("redo", Path(__file__).parents[1] / "scripts" / "redo_weapon_drops.py")
    redo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(redo)
    con = store.connect(tmp_path / "r.sqlite")
    for tl in (drawn("A", [(10.0, 0.6), (20.0, 0.7)]), drawn("B")):
        con.execute("INSERT INTO weapons VALUES (?,?,?,?,?,?,?,?,?)", ("f", tl.label, None, 200.0, 30.0, *(
            store._blob(x) for x in (tl.t, tl.f, tl.f_sd, tl.conf))))
    flags = {5.0: "[]", 9.98: '["heard, not seen: weapon A fell with the robots together"]',
             20.4: '["found by its sound: weapon A fell at 19.98 s with the robots together"]'}
    for t, fl in flags.items():                  # every hit has both weapons, none losing speed, and one bad note
        hid = con.execute("INSERT INTO hits (fight_id, t, valid, flags) VALUES ('f',?,1,?)", (t, fl)).lastrowid
        for name in redo.NAMES:
            q = Quantity(name, "-", np.zeros(4), notes="not valid: launch of x: airborne, floor-plane fit not valid; weapon")
            con.execute("INSERT INTO quantities (fight_id, hit_id, name, p5, p50, p95, samples, notes) VALUES (?,?,?,?,?,?,?,?)",
                        ("f", hid, name, 0.0, 0.0, 0.0, store._blob(q.samples), q.notes))
    for t0, t1 in ((1.0, 4.0), (1.7, 4.0), (6.0, 8.0)):
        con.execute("INSERT INTO spinups (fight_id, label, t_start, t_end) VALUES ('f','A',?,?)", (t0, t1))
    con.commit()
    delete, insert, renote, twice, _ = redo.plan(con)
    assert redo.backup(con, tmp_path / "bak.sqlite", delete + [q for _, q in renote], twice) == 24 + 1
    redo.apply(con, delete, insert, renote, twice)
    ke = {(t, n[7]): (p50, notes) for t, n, p50, notes in con.execute(
        "SELECT h.t, q.name, q.p50, q.notes FROM quantities q JOIN hits h USING (hit_id) WHERE q.name LIKE '%ke_lost_fraction'")}
    assert set(ke) == {(5.0, "A"), (5.0, "B"), (9.98, "A"), (20.4, "A"), (20.4, "B")}      # B did not fall at 9.98 s
    assert ke[9.98, "A"][0] == pytest.approx(0.64, abs=0.02) and ke[20.4, "A"][0] == pytest.approx(0.51, abs=0.02)
    assert not any("not valid" in notes for _, notes in ke.values())
    assert [r[0] for r in con.execute("SELECT t_start FROM spinups ORDER BY t_start")] == [1.0, 6.0]
    assert not any(redo.plan(con)[:4])
    con.close()
