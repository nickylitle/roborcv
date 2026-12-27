"""Tests of roborcv/export.py."""
import numpy as np


def test_hit_windows_are_saved_for_later_checks(tmp_path):
    """Each hit's gap and every camera's window of both robots go to one npz, keyed by hit time and camera."""
    from types import SimpleNamespace
    from roborcv.export import save_windows
    from roborcv.hits import HitResult, ViewTrack
    cal = SimpleNamespace(width=1920, height=1080)
    t = np.arange(5) / 60
    v = [[ViewTrack(c, cal, t, np.full((5, 2), s + 1.0), np.ones(5, bool), theta=np.full(5, 0.5 * s))
          for c in ("Overhead", "contact")] for s in range(2)]
    res = SimpleNamespace(hits=[dict(t=13.5341, result=HitResult(t_hit=13.5341, gap=(13.45, 13.62)), views=v),
                                dict(t=22.37, result=None)])            # a heard hit has no windows
    save_windows(tmp_path / "w.npz", res)
    z = np.load(tmp_path / "w.npz")
    assert np.allclose(z["13.534.gap"], [13.45, 13.62])
    assert z["13.534.contact.uv"].shape == (5, 2, 2) and np.allclose(z["13.534.contact.uv"][:, 1], 2.0)
    assert z["13.534.Overhead.good"].shape == (5, 2) and list(z["13.534.Overhead.wh"]) == [1920, 1080]
    assert np.allclose(z["13.534.contact.theta"][:, 1], 0.5)
    # every contact the resolver worked through goes too, measured or not, without looking like a hit
    res.contacts = [dict(gap=np.array([20.219, 20.253]), t=t, sizes=np.ones((2, 3)), xy=np.zeros((5, 2, 2)),
                         yaw=np.zeros((5, 2)), ok=np.ones((5, 2), bool))]
    save_windows(tmp_path / "w2.npz", res)
    z = np.load(tmp_path / "w2.npz")
    assert np.allclose(z["contact@20.219.span"], [20.219, 20.253]) and z["contact@20.219.xy"].shape == (5, 2, 2)
    assert sorted(k for k in z.files if k.endswith(".gap")) == ["13.534.gap"]


def test_export_takes_only_its_own_fights_figures(tmp_path):
    """W-1 must not collect W-11's figures."""
    from roborcv import config, store
    from roborcv.export import export_fight
    s = config.Settings(data_dir=tmp_path / "data")
    s.ensure_dirs()
    con = store.connect(s.db_path)
    con.execute("INSERT INTO fights (fight_id, cameras_used, notes) VALUES ('t/W-1', '[]', '[]')")
    con.commit(); con.close()
    figs = s.data_dir / "figures"
    figs.mkdir(exist_ok=True)
    for n in ("t__W-1_tones.png", "t__W-1__Overhead_sheet.jpg", "t__W-11_tones.png"):
        (figs / n).write_text("x")
    export_fight(s, "t", "W-1", tmp_path / "out")
    assert {f.name for f in (tmp_path / "out").glob("t__*")} == {"t__W-1_tones.png", "t__W-1__Overhead_sheet.jpg"}
