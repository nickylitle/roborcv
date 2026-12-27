"""Drive-side detector on synthetic tank-drive tracks with known answers (no video)."""
import numpy as np

from roborcv import driveside as ds

B = 0.24                     # track width (m); the robot is 0.28 m wide


def tank(T, dead=None, inverted=None, stopped=None, fps=60.0, seed=0, sigma=0.015):
    """A driver flicking between straight runs, arcs, spins on the spot and pauses, for T seconds.
    dead(t) -> True while the left side's wheels are dead; inverted(t) -> True while the robot is upside
    down (seen from above its dead side is then on the right); stopped(t) -> no drive at all.
    Returns t (F,), centroid positions (F, 2) with centroid noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, 1 / fps)
    x = np.zeros((len(t), 3))
    vL = vR = 0.0
    nxt = 0.0
    for i in range(1, len(t)):
        if t[i] >= nxt:
            nxt = t[i] + rng.uniform(0.4, 1.5)
            m = rng.choice(["straight", "arc", "spin", "pause"], p=[0.35, 0.3, 0.15, 0.2])
            v = rng.choice([-1, 1], p=[0.25, 0.75]) * rng.uniform(0.5, 1.6)
            vL, vR = {"straight": (v, v), "arc": (v, v * rng.uniform(0.3, 0.8)) if rng.random() < 0.5 else
                      (v * rng.uniform(0.3, 0.8), v), "spin": (v, -v), "pause": (0.0, 0.0)}[m]
        l, r = vL, vR
        if stopped is not None and stopped(t[i]):
            l = r = 0.0
        elif dead is not None and dead(t[i]):
            if inverted is not None and inverted(t[i]):
                r = 0.0          # upside down: the dead side shows on the right from above
            else:
                l = 0.0
        dt = t[i] - t[i - 1]
        th = x[i - 1, 2]
        x[i] = x[i - 1] + dt * np.array([0.5 * (l + r) * np.cos(th), 0.5 * (l + r) * np.sin(th), (r - l) / B])
    c = x[:, :2] + 0.02 * np.c_[np.cos(x[:, 2]), np.sin(x[:, 2])]      # the centroid sits 2 cm ahead of the axle
    return t, c + rng.normal(0, sigma, c.shape)


def test_healthy_drive_is_never_called_one_sided():
    for seed in range(3):
        t, p = tank(150, seed=seed)
        r = ds.detect(t, p, width_m=0.28)
        assert r["judged"] and r["down"] == [], (seed, r["down"])
        assert r["p_down"] < 0.5


def test_one_side_dies_and_comes_back_through_an_upside_down_stretch():
    t, p = tank(150, dead=lambda x: 40 <= x < 100, inverted=lambda x: 60 <= x < 75, seed=1)
    r = ds.detect(t, p, width_m=0.28)
    assert r["judged"]
    covered = sum(min(b, 100) - max(a, 40) for a, b, _ in r["down"] if b > 40 and a < 100)
    assert covered > 0.8 * 60, r["down"]                                  # the whole stretch, upside down too
    assert all(35 <= a and b <= 105 for a, b, _ in r["down"]), r["down"]  # and nothing outside it
    assert abs(r["first_lost_s"] - 40) < 5 and abs(r["recovered_s"] - 100) < 5
    assert all(p_ > 0.5 for _, _, p_ in r["down"])
    assert 45 < r["down_s"] < 75


def test_a_side_that_goes_down_twice_gives_two_intervals():
    t, p = tank(160, dead=lambda x: 20 <= x < 60 or 100 <= x < 140, seed=2)
    r = ds.detect(t, p, width_m=0.28)
    starts = [a for a, b, _ in r["down"] if b - a > 10]
    assert len(starts) == 2 and abs(starts[0] - 20) < 6 and abs(starts[1] - 100) < 6, r["down"]


def test_a_robot_that_stops_dead_is_immobile_not_one_sided():
    t, p = tank(150, stopped=lambda x: x >= 70, seed=3)
    r = ds.detect(t, p, width_m=0.28)
    assert r["down"] == []
    assert any(a < 80 and b > 140 for a, b, _ in r["immobile"]), r["immobile"]


def test_contact_and_too_little_travel_say_nothing_and_meltybrains_are_not_judged():
    t, p = tank(150, dead=lambda x: x >= 30, seed=4)
    r = ds.detect(t, p, other=p + 0.1, width_m=0.28)          # always touching the other robot
    assert not r["judged"] and "steps of travel" in r["why"]
    r = ds.detect(t, p, width_m=0.28, family="meltybrain")
    assert not r["judged"] and r["down"] == []


def test_flicker_between_two_blobs_is_not_read_as_turning():
    t = np.arange(0, 120, 1 / 60)
    p = np.zeros((len(t), 2))
    p[(np.arange(len(t)) // 7) % 2 == 1] = (0.4, 0.0)           # the track hops between two spots
    g, kind, sp, turn = ds.observations(t, p)
    assert not (kind == 2).any()


def test_fight_wrapper_and_evidence():
    t, p0 = tank(120, dead=lambda x: x >= 30, seed=5)
    _, p1 = tank(120, seed=6)
    pos = np.stack([p0, p1 + 50.0], 1)                             # far apart: no contact
    vel = np.gradient(pos, t, axis=0)
    fight = dict(duration_s=120.0, weight_class=12, winner_slot=1, win_method="JD")
    res = ds.fight_drive(fight, t, pos, vel, np.zeros((len(t), 2), bool))
    assert res[0]["down"] and not res[1]["down"] and res[0]["judged_to_s"] == 120.0
    ev = ds.evidence(res)
    assert ev and all(e.kind == "drive_down" and e.slot == 0 and e.source == "vision" for e in ev)


def test_a_drive_side_interval_becomes_an_event_of_about_its_probability():
    """The detector's intervals are votes in events.combine; alone, an interval of P=0.8 reads as a
    drive_down event of about 0.8 for that robot, starting where the side went down."""
    from roborcv import driveside, events
    res = [dict(down=[(12.0, 30.0, 0.8)]), dict(down=[])]
    ev = events.combine(driveside.evidence(res))
    assert len(ev) == 1 and ev[0].kind == "drive_down" and ev[0].slot == 0 and ev[0].t_start == 12.0
    assert 0.7 < ev[0].probability < 0.9


def test_a_robot_missing_from_the_table_keeps_the_family_it_was_processed_with(tmp_path, monkeypatch):
    """Without a family a meltybrain (no tank drive) would be judged. And the table has empty cells, not "nan"."""
    import csv
    from types import SimpleNamespace
    from roborcv import behaviour
    t, p = tank(60, seed=2)
    pos = np.stack([p, p + 50.0], 1)
    fight = dict(slot0="Spinny", slot1="Tank", weight_class=12, winner_slot=1, win_method="JD", duration_s=60.0)
    track = SimpleNamespace(footprint=np.full((len(t), 2, 2), np.nan), merged=np.zeros((len(t), 2), bool))
    monkeypatch.setattr(behaviour, "load_fight", lambda *a: dict(
        fight=fight, track=track, t=t, pos=pos, vel=np.gradient(pos, t, axis=0),
        summary=dict(robots=[dict(family="meltybrain", weapon_text="Meltybrain"), dict(family="vertical", weapon_text="Drum")])))
    a, b = ds.fight_drive_side("", families={"Tank": "horizontal"})["robots"]
    assert a["family"] == "meltybrain" and not a["judged"] and b["family"] == "horizontal" and b["judged"]
    monkeypatch.setattr(behaviour, "newest_exports", lambda outbox: {"e/W-1": "job"})
    ds.pool("", tmp_path / "side.csv", tmp_path / "none.csv")
    cells = [v for r in csv.DictReader(open(tmp_path / "side.csv", encoding="utf-8")) for v in r.values()]
    assert "" in cells and "nan" not in cells
