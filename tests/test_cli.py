"""Tests of roborcv/cli.py."""
from types import SimpleNamespace

import numpy as np

from roborcv import cli, config, store


def test_fights_lists_an_event_whose_cages_are_not_known_yet(monkeypatch, tmp_path, capsys):
    from roborcv.api import BrettZone
    f = dict(id="W-1", cage=None, player1="A", player2="B", winAnnotation=None)
    monkeypatch.setattr(BrettZone, "tournament_fights", lambda self, t: dict(fights=[f]))
    cli.main(["--data", str(tmp_path), "fights", "t"])
    assert "W-1" in capsys.readouterr().out


def test_summary_counts_unresolved_hits_as_upper_limits(tmp_path, capsys):
    """Medians of the resolved hits alone read high: here 4, against 3 with the two limits counted."""
    con = store.connect(config.Settings(data_dir=tmp_path).db_path)
    con.execute("INSERT INTO fights (fight_id, weight_class, slot0_clean, slot1_clean) VALUES ('f', 3, 'a', 'b')")
    for i, (v, note) in enumerate(((2, ""), (3, ""), (4, ""), (5, ""), (6, ""), (0.5, "unresolved"), (0.5, "unresolved"))):
        con.execute("INSERT INTO hits (hit_id, fight_id, t, valid, identity_p) VALUES (?, 'f', ?, 1, 0.0)", (i, i))
        con.execute("INSERT INTO quantities (fight_id, hit_id, slot, name, p5, p50, p95, notes, samples) "
                    "VALUES ('f', ?, 0, 'dv', ?, ?, ?, ?, ?)", (i, v, v, v, note, np.float32([v]).tobytes()))
    con.commit(); con.close()
    cli.main(["--data", str(tmp_path), "summary", "--top", "0"])
    out = capsys.readouterr().out
    assert "dv: 7 robot-hits, 29% of them unresolved (counted as upper limits), median 3, " in out
    assert "[below the limits, 6]" in out


def test_design_looks_robots_up_in_the_data_folder_given(tmp_path, monkeypatch, capsys):
    from roborcv import archetype
    con = store.connect(config.Settings(data_dir=tmp_path).db_path)
    con.execute("INSERT INTO fights (fight_id, weight_class, slot0, slot1) VALUES ('f', 3, 'A', 'B')")
    con.commit(); con.close()
    dirs = []
    monkeypatch.setattr(archetype.Wiki, "find", lambda self, name, refresh=False: dirs.append(self.dir))
    cli.main(["--data", str(tmp_path), "design", "--weight", "3", "--vs", "vertical"])
    assert dirs and all(tmp_path in d.parents for d in dirs)


def test_overlay_uses_the_calibration_saved_with_the_track(tmp_path, monkeypatch):
    """The camera as refitted to this fight, not the event's, when `process` saved one."""
    from roborcv import autocal, camera, overlay, track
    s = config.Settings(data_dir=tmp_path)
    s.ensure_dirs()
    cam = SimpleNamespace(role="fixed", camera="Cage-1-Overhead-High", url_720="u", url_original="u")
    rec = SimpleNamespace(recordings=[cam], cage="1", weight_class=3, fight_start_offset=0.0, names=["A", "B"])
    (s.tracks_dir / f"t__W-1__{cam.camera}.npz").touch()
    own = s.tracks_dir / f"t__W-1__{cam.camera}.calib.yaml"
    used = []
    monkeypatch.setattr(cli, "_record", lambda *a: rec)
    monkeypatch.setattr(autocal, "find_calibration", lambda *a: tmp_path / "event.yaml")
    monkeypatch.setattr(track.TrackResult, "load", lambda p: SimpleNamespace(width=9, height=9, meta=dict(heading_front_rad=np.zeros(2))))
    monkeypatch.setattr(camera.Calibration, "load", lambda p: used.append(p) or SimpleNamespace(scaled=lambda w, h: None))
    monkeypatch.setattr(overlay, "render_overlay", lambda *a: dict(frames=0))
    cli.main(["--data", str(tmp_path), "overlay", "t", "W-1"])
    own.touch()
    cli.main(["--data", str(tmp_path), "overlay", "t", "W-1"])
    assert used == [tmp_path / "event.yaml", own]
