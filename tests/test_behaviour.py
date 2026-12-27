"""Driving metrics on small synthetic tracks with known answers (no video, no calibration)."""
import numpy as np
import pytest

from roborcv.behaviour import (drive_metrics, heading_from_contacts, hit_metrics, hit_summary, kinematics,
                               summary_text)

FLOOR = (4.8768, 4.8768)
T = np.arange(0, 20, 1 / 60)


def tracks(p0, p1):
    """Two position functions of time -> t, xy (F, 2, 2), clean (F, 2)."""
    xy = np.stack([np.array([p0(x) for x in T]), np.array([p1(x) for x in T])], 1).astype(float)
    return T, xy, np.ones((len(T), 2), bool)


def charge():
    """Slot 0 drives at 2 m/s along +x at slot 1, which sits still at (1.5, 0); they touch at t = 1.5 s
    and slot 0 then stops there."""
    return tracks(lambda x: (-1.5 + 2.0 * min(x, 1.5), 0.0), lambda x: (1.5, 0.0))


def test_speed_and_closing_of_a_robot_driving_straight_at_a_still_one():
    t, xy, clean = tracks(lambda x: (-2.0 + 0.2 * x, 0.5), lambda x: (2.2, 0.5))    # 0.2 m/s for 20 s, no touch
    pos, vel = kinematics(t, xy, clean)
    a, b = drive_metrics(t, pos, vel, FLOOR)
    assert abs(a["speed_p50"] - 0.2) < 0.01 and b["speed_p90"] < 0.01
    assert a["fast_share"] == 0 and abs(a["track_s"] - 20) < 0.1
    t, xy, clean = tracks(lambda x: (-2.0 + 1.5 * min(x, 2.4), 0.0), lambda x: (2.0, 0.0))
    pos, vel = kinematics(t, xy, clean)
    a, b = drive_metrics(t, pos, vel, FLOOR)
    assert abs(a["fast_share"] - 2.4 / 20) < 0.02                      # fast for the 2.4 s of the run
    assert abs(a["closing_share"] - 2.4 / 20) < 0.02 and b["closing_share"] == 0
    assert abs(a["closing_speed_p50"] - 1.5) < 0.02 and a["retreat_share"] == 0
    assert abs(a["near_share"] - (20 - 2.4) / 20) < 0.02               # stops 0.4 m short and stays there
    assert a["centre_share"] < 0.2 < 0.8 < b["centre_share"] or a["centre_share"] > 0.8   # one of them holds it
    assert a["accel_p90"] < 0.5


def test_wall_hugger_and_cage_control():
    half = FLOOR[0] / 2
    t, xy, clean = tracks(lambda x: (-2.0 + 0.2 * x, half - 0.15), lambda x: (0.3 * np.cos(x), 0.3 * np.sin(x)))
    pos, vel = kinematics(t, xy, clean)
    a, b = drive_metrics(t, pos, vel, FLOOR)
    assert a["wall_share"] == 1.0 and b["wall_share"] == 0.0
    assert a["centre_share"] == 0.0 and b["centre_share"] == 1.0
    assert a["near_share"] == 0.0


def test_gaps_short_ones_bridged_long_ones_left_empty_and_thin_data_is_nan():
    t, xy, clean = tracks(lambda x: (-2.0 + 0.2 * x, 0.0), lambda x: (2.0, 1.0))
    clean[(t > 5) & (t < 5.2), 0] = False        # 0.2 s: bridged
    clean[(t > 10) & (t < 13), 0] = False        # 3 s: not
    pos, vel = kinematics(t, xy, clean)
    assert np.isfinite(pos[(t > 5) & (t < 5.2), 0]).all() and np.isnan(pos[(t > 10.1) & (t < 12.9), 0]).all()
    assert np.allclose(pos[(t > 5) & (t < 5.2), 0, 0], -2.0 + 0.2 * t[(t > 5) & (t < 5.2)], atol=1e-6)
    a, _ = drive_metrics(t, pos, vel, FLOOR)
    assert 16.5 < a["track_s"] < 17.2
    clean[t > 4, 0] = False                      # 4 s of track: under the 10 s a fight metric needs
    pos, vel = kinematics(t, xy, clean)
    a, b = drive_metrics(t, pos, vel, FLOOR)
    assert np.isnan(a["speed_p50"]) and np.isnan(a["closing_share"]) and np.isnan(a["wall_share"])
    assert np.isfinite(b["speed_p50"]) and np.isnan(b["centre_share"])


def test_a_held_robot_sits_where_it_was_last_seen_and_merged_frames_count_as_near():
    t, xy, clean = tracks(lambda x: (1.0, 1.0), lambda x: (-1.0, -1.0))
    held = np.zeros_like(clean)
    lost = t > 8
    clean[lost, 0], held[lost, 0] = False, True
    xy[lost, 0] = np.nan
    pos, vel = kinematics(t, xy, clean, held)
    assert np.allclose(pos[lost, 0], (1.0, 1.0)) and np.allclose(vel[lost, 0][5:-10], 0)
    t, xy, clean = tracks(lambda x: (1.0, 1.0), lambda x: (-1.0, -1.0))     # apart, then one blob from 15 s
    merged = t > 15
    clean[merged] = False
    pos, vel = kinematics(t, xy, clean)
    a, _ = drive_metrics(t, pos, vel, FLOOR, merged)
    assert abs(a["near_share"] - 0.25) < 0.02 and abs(a["near_s"] - 5) < 0.3 and abs(a["pair_s"] - 15) < 0.3


def test_hit_initiative_speed_and_attack_angle():
    t, xy, clean = charge()
    pos, vel = kinematics(t, xy, clean)
    heading = np.zeros((len(t), 2))              # both fronts point along +x: slot 1 has its back to slot 0
    a, b = hit_metrics(t, pos, vel, FLOOR, [1.5], heading)
    assert a["initiator"] == 1 and b["initiator"] == 0
    assert abs(a["toward"] - 2.0) < 0.05 and abs(b["toward"]) < 0.05 and abs(a["speed_in"] - 2.0) < 0.05
    assert abs(a["off_front_deg"]) < 1 and abs(b["off_front_deg"] - 180) < 1
    assert a["at_wall"] == 0 and a["pinned"] == 0 and abs(a["wall_m"] - (FLOOR[0] / 2 - 1.5)) < 0.05
    heading[:, 0] = np.pi / 2                    # slot 0's front along +y: the opponent is 90 degrees to its right
    a, _ = hit_metrics(t, pos, vel, FLOOR, [1.5], heading)
    assert abs(a["bearing_deg"] + 90) < 1 and a["off_front_deg"] > 89
    heading[:] = np.nan                          # front not known: no angle, the rest still measured
    a, _ = hit_metrics(t, pos, vel, FLOOR, [1.5], heading)
    assert np.isnan(a["bearing_deg"]) and a["initiator"] == 1
    a, _ = hit_metrics(t, pos, vel, FLOOR, [50.0], heading)      # no track there
    assert np.isnan(a["initiator"]) and np.isnan(a["speed_in"]) and np.isnan(a["wall_m"])


def test_two_robots_driving_at_each_other_alike_have_no_initiator():
    t, xy, clean = tracks(lambda x: (-1.5 + 1.0 * min(x, 1.5), 0.0), lambda x: (1.5 - 1.0 * min(x, 1.5), 0.0))
    pos, vel = kinematics(t, xy, clean)
    a, b = hit_metrics(t, pos, vel, FLOOR, [1.5])
    assert np.isnan(a["initiator"]) and np.isnan(b["initiator"]) and abs(a["toward"] - 1.0) < 0.05


def test_the_wall_side_robot_of_a_hit_at_the_wall_is_the_pinned_one():
    half = FLOOR[0] / 2
    t, xy, clean = tracks(lambda x: (half - 2.0 + 1.0 * min(x, 1.5), 0.0), lambda x: (half - 0.1, 0.0))
    pos, vel = kinematics(t, xy, clean)
    a, b = hit_metrics(t, pos, vel, FLOOR, [1.5])
    assert b["at_wall"] == 1 and b["pinned"] == 1 and abs(b["wall_m"] - 0.1) < 0.01
    assert a["at_wall"] == 0 and a["pinned"] == 0
    s = hit_summary([b])
    assert s["n_hits"] == 1 and s["pinned_share"] == 1.0 and s["initiated_share"] == 0.0 and s["n_bearing"] == 0


def test_summary_counts_fights_and_names_the_winner_side():
    row = lambda fid, won, sp: dict(fight_id=fid, won=won, family="horizontal" if won else "vertical", speed_p50=sp)
    rows = [row("a", 1, 2.0), row("a", 0, 1.0), row("b", 1, 1.5), row("b", 0, 1.8), row("c", 1, 1.0), row("c", 0, np.nan)]
    text = summary_text(rows, [])
    line = next(x for x in text.splitlines() if x.startswith("speed_p50"))
    assert "1 of 2 fights" in line and "1.75" in line and "1.40" in line      # fight c has no pair
    assert "3 fights, 6 robot-fights, 0 valid hits" in text


def test_last_driven_stops_at_a_knocked_out_robots_last_drive():
    """A loser that drives until 20 s and then sits still for the count reads 20 s, not the fight's end."""
    from roborcv.behaviour import last_driven
    t = np.arange(0, 40, 0.02)
    vel = np.zeros((len(t), 2, 2))
    vel[:, 0, 0] = 1.0                                 # the winner drives the whole fight
    vel[t < 20, 1, 0] = 0.8
    vel[(t > 30) & (t < 30.1), 1, 0] = 2.0            # shoved for 0.1 s: too short to count as driving
    assert abs(last_driven(t, vel, 1, 40.0) - 20.0) < 0.05
    assert abs(last_driven(t, vel, 0, 35.0) - 35.0) < 0.05
    assert np.isnan(last_driven(t, np.zeros_like(vel), 1, 40.0))


@pytest.mark.parametrize("event", ["nhrl_oct26_12lb", "nhrl_jan99_12lb"])   # the second has no repo calibration
def test_a_fight_exported_with_its_own_refitted_camera_is_measured_with_it(tmp_path, monkeypatch, event):
    """The pipeline refits each camera to the fight's cage edges; the export now carries that calibration
    (<fight>__<camera>.calib.yaml) and the driving metrics use it rather than the event's."""
    import json
    from roborcv import camera
    from roborcv.behaviour import fight_behaviour
    from roborcv.track import TrackResult
    cam = "Cage-1-Overhead-High"
    cal = camera.Calibration.load(f"calibrations/nhrl_oct26_cage1/{cam}.yaml")
    cal.save(tmp_path / f"{event}__W-1__{cam}.calib.yaml")
    t = np.arange(0, 30, 1 / 30)
    F = len(t)
    xy = np.stack([np.c_[np.sin(t / 3), np.zeros(F)], np.c_[np.zeros(F), np.cos(t / 4)]], 1)   # metres
    uv = np.stack([cal.to_image(np.c_[xy[:, s], np.full(F, 0.06)])[:, :2] for s in range(2)], 1)
    z2, z1 = np.zeros((F, 2)), np.zeros(F)
    TrackResult(cam, t, uv, z2 + 100, np.zeros((F, 2), bool), np.zeros((F, 2), bool), z2, z2, z2, z2, z2, z2,
                np.full((F, 2, 2), np.nan), z1, cal.width, cal.height).save(tmp_path / f"{event}__W-1__{cam}.npz")
    fight = dict(fight_id=f"{event}/W-1", tournament_id=event, game_id="W-1", weight_class=12,
                 cage="1", slot0="A", slot1="B", winner_slot=0, win_method="JD", duration_s=30.0)
    (tmp_path / "summary.json").write_text(json.dumps(dict(fight=fight, hits=[], events=[], robots=[])))
    loaded = []
    real = camera.Calibration.load.__func__
    monkeypatch.setattr(camera.Calibration, "load", classmethod(lambda cls, p: loaded.append(str(p)) or real(cls, p)))
    b = fight_behaviour(tmp_path)
    assert b is not None and any(p.endswith(".calib.yaml") for p in loaded)
    assert 0.2 < b["robots"][0]["speed_p50"] < 0.4                    # |d/dt sin(t/3)| is at most 1/3 m/s
    w = fight_behaviour(tmp_path, window=(0.0, 10.0))                  # only the first 10 s are measured
    assert abs(w["robots"][0]["track_s"] - 10.0) < 0.5 and b["robots"][0]["track_s"] > 25.0


def test_merged_frames_get_the_contact_resolvers_positions():
    """Where the track lost a robot inside a contact, the resolver's floor positions fill it; frames the
    resolver did not see clearly, or outside its window, stay empty."""
    from roborcv.behaviour import fill_from_contacts
    t = np.arange(0, 2, 0.02)
    xy = np.zeros((len(t), 2, 2)); xy[:, 1, 0] = 1.0
    clean = np.ones((len(t), 2), bool)
    lost = (t > 0.8) & (t < 1.2)
    clean[lost, 0] = False; xy[lost, 0] = np.nan
    tc = np.arange(0.7, 1.3, 1 / 60)
    xc = np.zeros((len(tc), 2, 2)); xc[:, 0, 0] = 0.5 * tc; xc[:, 1, 0] = 1.0
    ok = np.ones((len(tc), 2), bool)
    w = {"contact@0.700.t": tc, "contact@0.700.xy": xc, "contact@0.700.ok": ok, "contact@0.700.span": np.r_[0.7, 1.3]}
    class Z(dict):
        files = property(lambda self: list(self))
    n = fill_from_contacts(t, xy, clean, Z(w))
    assert n == lost.sum() and clean.all()
    assert np.allclose(xy[lost, 0, 0], 0.5 * t[lost], atol=1e-9)


def test_attack_angle_counts_only_the_hits_the_robot_drove_in():
    hit = lambda ini, off: dict(initiator=ini, off_front_deg=off, pinned=np.nan, speed_in=np.nan)
    s = hit_summary([hit(1.0, 20.0), hit(1.0, 30.0), hit(0.0, 90.0), hit(np.nan, 120.0)])
    assert s["n_bearing"] == 2 and s["off_front_p50"] == 25.0 and s["front_hit_share"] == 1.0


def test_contact_box_yaw_fills_the_heading_through_a_merge(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(0, 3, 1 / 60)
    true = 0.2 + 0.3 * t
    heading = np.full((len(t), 2), np.nan)
    heading[:, 0] = np.where((t > 1) & (t < 2), np.nan, true)              # merged from 1 to 2 s
    tc = np.arange(0.8, 2.2, 1 / 30)
    yaw = np.zeros((len(tc), 2))
    yaw[:, 0] = 0.2 + 0.3 * tc + np.pi / 2 + np.pi * rng.integers(0, 2, len(tc))   # the box's width axis
    yaw[:, 1] = rng.uniform(-np.pi, np.pi, len(tc))
    np.savez(tmp_path / "w.npz", **{"contact@0.800.t": tc, "contact@0.800.yaw": yaw,
                                     "contact@0.800.ok": np.ones((len(tc), 2), bool)})
    n = heading_from_contacts(t, heading, np.load(tmp_path / "w.npz"))
    gap = (t > 1) & (t < 2)
    assert n == gap.sum() and np.allclose(heading[gap, 0], true[gap], atol=0.02)
    assert np.isnan(heading[:, 1]).all()                                    # no heading to learn the offset from

    heading[:, 1] = true                                                     # yaw that never agrees fills nothing
    heading[gap, 1] = np.nan
    before = heading[:, 1].copy()
    heading_from_contacts(t, heading, np.load(tmp_path / "w.npz"))
    assert np.array_equal(np.isnan(heading[:, 1]), np.isnan(before))


def test_overlapping_contacts_fill_the_same_way_every_time():
    from roborcv.behaviour import fill_from_contacts
    t = np.arange(0, 1, 0.02)
    keys = [f"contact@0.{k}00" for k in range(8)]             # eight contacts that disagree on the same frames
    got = set()
    for order in (keys, keys[::-1]):
        w = {}
        for k in order:
            w.update({f"{k}.t": t, f"{k}.xy": np.full((len(t), 2, 2), float(k[-3])), f"{k}.ok": np.ones((len(t), 2), bool)})
        class Z(dict):
            files = property(lambda self: list(self))
        xy = np.full((len(t), 2, 2), np.nan)
        fill_from_contacts(t, xy, np.zeros((len(t), 2), bool), Z(w))
        got.add(float(xy[5, 0, 0]))
    assert got == {0.0}


def test_hit_rows_keep_the_last_hit_and_leave_out_numbers_that_are_not_valid(tmp_path, monkeypatch):
    """A knockout blow lands just after the loser's last drive: it belongs to the hits. A velocity change marked
    not valid is left empty, an unresolved one is marked, and the tables have empty cells, not "nan"."""
    import csv
    from roborcv import behaviour
    t = np.arange(0, 30, 1 / 30)
    F = len(t)
    pos = np.zeros((F, 2, 2))
    pos[:, 0, 0], pos[:, 1, 0] = np.sin(t), np.minimum(t, 20.0) * 0.1 - 1.0     # robot 1 stops at 20 s
    vel = np.gradient(pos, t, axis=0) * [[[1.0], [5.0]]]                            # it drives at 0.5 m/s until then
    q = lambda v, note="": dict(p50=v, notes=note)
    hits = [dict(hit_id=1, t=10.0, valid=True, identity_p=0.0, quantities={
                "slot0.dv": q(1.0), "slot1.dv": q(9.0, "not valid: launch of B at 10.0 s")}),
            dict(hit_id=2, t=21.0, valid=True, identity_p=0.0, quantities={
                "slot0.dv": q(0.2, "unresolved: consistent with no change"), "slot1.dv": q(3.0)}),
            dict(hit_id=3, t=25.0, valid=True, identity_p=0.0, quantities={})]
    fight = dict(fight_id="e/W-1", weight_class=12, slot0="A", slot1="B", winner_slot=0, win_method="KO", duration_s=30.0)
    none = np.zeros((F, 2), bool)
    track = type("T", (), dict(t=t, merged=none, held=none, camera="cam", meta={}))()
    robots = [dict(family="unknown", kind="unknown"), dict(family="vertical", kind="drum")]
    monkeypatch.setattr(behaviour, "load_fight", lambda *a: dict(
        summary=dict(hits=hits, robots=robots), fight=fight, track=track, cal=type("C", (), dict(floor_m=FLOOR))(), t=t,
        pos=pos, vel=vel, heading=np.full((F, 2), np.nan), clean=~none, contact_filled=0, heading_filled=0))
    monkeypatch.setattr(behaviour, "newest_exports", lambda outbox: {"e/W-1": "job"})
    (tmp_path / "robots.csv").write_text("robot,family,kind\nA,lifter,lifter\nB,flipper,flipper\n")
    rows, hit_rows = behaviour.pool("", tmp_path, tmp_path / "robots.csv")
    assert rows[0]["measured_to_s"] < 20.2 and rows[0]["n_hits"] == 2          # the 21 s hit in, the 25 s one out
    assert [r["family"] for r in rows] == ["lifter", "vertical"]
    a = {(h["hit_id"], h["slot"]): h for h in hit_rows}
    assert a[1, 0]["dv_p50"] == 1.0 and np.isnan(a[1, 0]["opp_dv_p50"]) and np.isnan(a[1, 1]["dv_p50"])
    assert a[2, 0]["dv_unresolved"] == 1 and a[2, 0]["opp_dv_unresolved"] == 0 and a[2, 1]["opp_dv_unresolved"] == 1
    for name in ("driving.csv", "driving_hits.csv"):
        cells = [v for r in csv.DictReader(open(tmp_path / name, encoding="utf-8")) for v in r.values()]
        assert "" in cells and "nan" not in cells
