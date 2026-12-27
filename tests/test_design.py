"""Design numbers: censored loads, failures given to the robot whose tone fell, the opponent filter."""
import json

import numpy as np

from roborcv import design, store


def test_unresolved_hits_are_limits_not_zeros_or_values():
    rows = np.array([[1.0, 0], [2.0, 0], [3.0, 0], [4.0, 0], [0.5, 1], [0.5, 1]])
    # the two limits (below 0.5) sit under every measured value: the median is the 4th smallest of 6
    assert design.censored_quantile(rows, 50) == 2.0
    assert design.censored_quantile(rows, 90) == 4.0
    assert np.isnan(design.censored_quantile(rows, 10))          # among the limits: not knowable


def _db(path):
    con = store.connect(path)
    con.execute("INSERT INTO fights (fight_id, weight_class, slot0, slot1, winner_slot, win_method, duration_s) "
                "VALUES ('t/W-1', 3, 'Cutter', 'Vert Bot', 0, 'KO', 90)")
    con.execute("INSERT INTO fights (fight_id, weight_class, slot0, slot1, winner_slot, win_method, duration_s) "
                "VALUES ('t/W-2', 3, 'Cutter', 'Wedgy', 1, 'JD', 180)")
    for hid, fid, slot, imp, notes in ((1, "t/W-1", 1, 8.0, ""), (2, "t/W-1", 1, 3.0, ""), (3, "t/W-1", 0, 1.0, "unresolved"),
                                       (4, "t/W-2", 0, 5.0, ""), (5, "t/W-2", 1, 9.0, "not valid: slipped")):
        con.execute("INSERT INTO hits (hit_id, fight_id, t, valid, identity_p) VALUES (?, ?, 10, 1, 0.01)", (hid, fid))
        con.execute("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, unit, p5, p50, p95, notes) "
                    "VALUES (?, ?, 'x', ?, 'impulse', 'N s', ?, ?, ?, ?)", (fid, hid, slot, imp / 2, imp, imp * 1.5, notes))
    con.execute("INSERT INTO weapons (fight_id, label, plateau_hz) VALUES ('t/W-1', 'A', 200.0)")
    con.execute("INSERT INTO weapon_owners VALUES ('t/W-1', 'A', 'vertbot', 0.95, 0.0, 'now')")
    ev = [{"source": "audio", "kind": "weapon_down", "text": "weapon tone ~402 Hz family last sustained at 50 s"}]
    con.execute("INSERT INTO events (fight_id, kind, slot, t_start, t_end, probability, evidence_json) "
                "VALUES ('t/W-1', 'weapon_down', NULL, 50, 50, 0.8, ?)", (json.dumps(ev),))
    con.commit()
    return con


def test_design_numbers_filter_censor_and_slot_weapon_failures(tmp_path):
    con = _db(tmp_path / "r.sqlite")
    fam = {"Cutter": ("horizontal", "undercutter"), "Vert Bot": ("vertical", "drum"), "Wedgy": ("wedge", "wedge/rammer")}
    d = design.design_numbers(con, 3, family=lambda n: fam[n])
    assert d["fights"] == 2 and d["robot_fights"] == 4
    assert d["hits"] == 4                                        # the "not valid" hit is left out
    assert d["failure_rate"]["weapon_down"][0] == 0.25           # the 402 Hz fall is Vert Bot's 200 Hz tone, an octave up
    assert d["worst_hit_per_fight"]["p90"][0] == 8.0
    v = design.design_numbers(con, 3, "undercutter", family=lambda n: fam[n])
    assert v["robot_fights"] == 2                                # Vert Bot and Wedgy, who faced Cutter
    assert v["failure_rate"]["weapon_down"][0] == 0.5
    assert "3 lb against undercutter" in design.format_numbers(v)


def test_database_is_in_wal_mode(tmp_path):
    con = store.connect(tmp_path / "r.sqlite")
    assert con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"


def test_an_interval_end_among_the_limits_is_not_a_measured_value(tmp_path):
    """In over 5% of the resamples most hits are limits, so the low end of the median is below them."""
    d = design.design_numbers(_db(tmp_path / "r.sqlite"), 3, family=lambda n: ("x", "x"))
    est, lo, hi = d["impulse_per_hit"]["p50"]
    assert est == 5.0 and np.isnan(lo) and np.isfinite(hi)
    assert "p50 5 [below the limits, " in design.format_numbers(d)


def test_usable_hits_filter_by_class_and_robot(tmp_path):
    con = _db(tmp_path / "r.sqlite")
    con.execute("UPDATE fights SET slot0_clean='cutter', slot1_clean=CASE fight_id WHEN 't/W-1' THEN 'vertbot' ELSE 'wedgy' END")
    assert len(design.usable_hits(con, "impulse", 3)) == 4 and len(design.usable_hits(con, "impulse", 12)) == 0
    assert design.usable_hits(con, "impulse", robot="cutter").tolist() == [[1.5, 1.0], [5.0, 0.0]]   # a limit is its p95
