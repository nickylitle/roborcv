"""Weapon tone owners fitted over all fights at once (roborcv.owners, `roborcv owners`)."""
import numpy as np

from roborcv import owners, store

TONE = {"alpha": 100.0, "bravo": 140.0, "charlie": 190.0, "delta": 260.0, "echo": 350.0}   # Hz, well apart


def _graph(seed=0):
    """Five spinners in a round robin at two events, plus a lifter that fights three of them. Each fight
    has every spinner's tone at its plateau with 2% scatter; the owner of each tone is known."""
    rng = np.random.default_rng(seed)
    fights, tones, truth = {}, [], []
    names = sorted(TONE)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]] + [("liftr", "alpha"), ("liftr", "charlie"),
                                                                             ("echo", "liftr")]
    for ev in ("nhrl_a_12lb", "nhrl_b_12lb"):
        for g, (a, b) in enumerate(pairs):
            fid = f"{ev}/W-{g}"
            fights[fid] = dict(a=a, b=b, an=a, bn=b, wc=12)
            spin = [r for r in (a, b) if r in TONE]
            for lab, r in zip("AB", spin):
                tones.append(dict(fight=fid, label=lab, hz=TONE[r] * np.exp(0.02 * rng.standard_normal()), sec=40.0))
                truth.append(r)
    return fights, tones, truth


def test_joint_fit_finds_known_owners_and_is_repeatable():
    fights, tones, truth = _graph()
    D = owners.build(fights, tones, {"liftr": ("lifter", "lifter")}, {})
    res = owners.fit_chains(D, sweeps=200, chains=1, seed=3)
    ow = owners.owners(D, res)
    named = [(o[1], t) for o, t in zip(ow, truth) if o[1]]
    assert len(named) >= 0.8 * len(truth)                        # most tones owned (given a weapon)
    assert all(o == t for o, t in named)                          # and never by the wrong robot
    assert sum(1 for o, t in zip(ow, truth) if o[0] == t) >= 0.5 * len(truth)
    assert not any(o[0] and o[0] != t for o, t in zip(ow, truth))
    li = D["robots"].index("liftr")
    assert res["P"][:, li].max() < 0.05                          # the lifter owns nothing
    mu = np.exp(np.median(res["mu"][D["robots"].index("charlie")]))
    assert abs(mu / TONE["charlie"] - 1) < 0.03
    again = owners.fit_chains(D, sweeps=200, chains=1, seed=3)
    assert np.array_equal(res["P"], again["P"])                   # same seed, same answer


def _db_with_tones():
    fights, tones, truth = _graph(1)
    con = store.connect(":memory:")
    for fid, f in fights.items():
        con.execute("INSERT INTO fights (fight_id, weight_class, slot0, slot1, slot0_clean, slot1_clean) "
                    "VALUES (?, 12, ?, ?, ?, ?)", (fid, f["an"], f["bn"], f["a"], f["b"]))
    for t in tones:
        con.execute("INSERT INTO weapons (fight_id, label, plateau_hz, seconds_on) VALUES (?, ?, ?, ?)",
                    (t["fight"], t["label"], t["hz"], t["sec"]))
        con.execute("INSERT INTO quantities (fight_id, name, p50, notes) VALUES (?, ?, 0.2, 'weapon')",
                    (t["fight"], f"weapon_{t['label']}.ke_lost_fraction"))
    con.commit()
    return con, tones, truth


def test_owner_table_round_trip_and_pooled_numbers():
    con, tones, truth = _db_with_tones()
    arch = lambda name: ("lifter", "lifter") if name == "liftr" else ("vertical", "vertical spinner")
    out = owners.run(con, None, arch, sweeps=150, chains=1, log=lambda m: None)
    assert out["rows"] == 2 * len(tones)                          # each tone, both robots of its fight
    got = store.owner_probs(con)
    assert len(got) == len(tones)
    t0 = tones[0]
    p = got[(t0["fight"], t0["label"])]
    assert max(p, key=p.get) == truth[0]
    owners.run(con, None, arch, sweeps=150, chains=1, log=lambda m: None)
    assert con.execute("SELECT COUNT(*) FROM weapon_owners").fetchone()[0] == 2 * len(tones)   # replaced
    pw = store.pooled_weapon(con)                                 # the table by default
    assert "liftr" not in pw and sum(len(v["ke_lost_fraction"]) for v in pw.values()) > 0


def test_summary_reads_the_owner_table(tmp_path, capsys):
    from roborcv import cli, config
    s = config.Settings(data_dir=tmp_path)
    con = store.connect(s.db_path)
    con.execute("INSERT INTO fights (fight_id, weight_class, slot0_clean, slot1_clean) VALUES ('f', 12, 'larg', 'sn')")
    con.execute("INSERT INTO quantities (fight_id, name, p50, notes) VALUES ('f', 'weapon_A.ke_lost_fraction', 0.25, 'w')")
    con.execute("INSERT INTO weapon_owners VALUES ('f', 'A', 'larg', 0.95, 0.03, 'now'), ('f', 'A', 'sn', 0.02, 0.03, 'now')")
    con.commit(); con.close()
    cli.main(["--data", str(tmp_path), "summary", "--top", "0"])
    out = capsys.readouterr().out
    assert "weapon larg" in out and "median 25% over 1 hits" in out and "weapon sn" not in out


def test_worker_may_run_the_owner_fit():
    from roborcv.worker import check_job
    assert check_job({"id": "owners-1", "cmd": "owners", "args": ["--sweeps", "400", "--chains", "2"]}) is None
    assert check_job({"id": "owners-2", "cmd": "owners", "args": ["--rpm-dir", "C:/x"]}) is not None   # no paths
