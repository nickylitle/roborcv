"""The data publisher: CSVs from a small results database, the guides copied, no sample arrays."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from roborcv import store

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("publish_data", ROOT / "scripts" / "publish_data.py")
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)


def _db(path):
    con = store.connect(path)
    con.execute("INSERT INTO fights (fight_id, tournament_id, game_id, weight_class, cage, slot0, slot1, "
                "win_method, winner_slot, start_unix, duration_s, cameras_used, roborcv_version) VALUES "
                "('t/W-1', 't', 'W-1', 12, '1', 'Alpha', 'Beta Bot', 'KO', 1, 1.7e9, 90.0, '[]', '0.1.0')")
    con.execute("INSERT INTO hits (hit_id, fight_id, t, valid, identity_p, flags) VALUES (1, 't/W-1', 12.5, 1, 0.01, '[]')")
    blob = np.arange(10, dtype=np.float32).tobytes()
    for robot, name, p50, notes in (("alpha", "dv", 2.0, ""), ("alpha", "impulse", 11.0, ""),
                                    ("betabot", "dv", 0.3, "unresolved"), (None, "momentum_ratio", 1.0, "")):
        con.execute("INSERT INTO quantities (fight_id, hit_id, robot, name, unit, p5, p50, p95, samples, notes) "
                    "VALUES ('t/W-1', 1, ?, ?, 'm/s', ?, ?, ?, ?, ?)", (robot, name, p50 / 2, p50, p50 * 2, blob, notes))
    con.execute("INSERT INTO events (fight_id, kind, robot, t_start, t_end, probability, evidence_json) VALUES "
                "('t/W-1', 'weapon_down', 'alpha', 40, 40, 0.8, ?)",
                (json.dumps([{"source": "audio", "text": "x"}, {"source": "transcript", "text": "commentary"}]),))
    con.execute("INSERT INTO weapons (fight_id, label, plateau_hz, seconds_on) VALUES ('t/W-1', 'A', 150.0, 60.0)")
    con.commit()
    con.close()


def test_export_writes_tables_and_guides(tmp_path):
    _db(tmp_path / "r.sqlite")
    out = tmp_path / "data"
    publish.main([str(out), "--db", str(tmp_path / "r.sqlite"), "--outbox", str(tmp_path / "none")])
    rows = lambda f: list(csv.DictReader(open(out / f, encoding="utf-8")))
    f = rows("fights.csv")[0]
    assert f["winner"] == "Beta Bot" and f["weight_lb"] == "12"
    wide = {r["robot"]: r for r in rows("robot_hits.csv")}
    assert set(wide) == {"alpha", "betabot"}                        # pair quantities are not a robot
    assert wide["alpha"]["impulse_p50"] == "11.0" and wide["betabot"]["notes"] == "unresolved"
    assert "samples" not in rows("quantities.csv")[0]
    assert rows("events.csv")[0]["sources"] == "audio,transcript"   # commentary text is not published
    assert rows("weapons.csv")[0]["rpm_equivalent"] == "9000"
    assert json.loads((out / "files.json").read_text())["hits.csv"] == 1
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "Fights:** 1 (12 lb: 1)" in readme
    for guide in ("HOW_TO_USE.md", "COLUMNS.md", "FINDINGS.md"):
        assert (out / guide).exists() and guide in readme
