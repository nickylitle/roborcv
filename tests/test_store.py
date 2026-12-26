"""Tests of roborcv/store.py."""


def test_weapon_numbers_pool_only_tones_whose_owner_is_known(tmp_path):
    """A weapon tone's energy losses and spin-ups count for a robot only when the tone is its own with
    enough probability; unresolved losses (upper limits) and other weight classes stay out."""
    from roborcv import store
    con = store.connect(":memory:")
    con.execute("INSERT INTO fights (fight_id, weight_class) VALUES ('f', 12), ('g', 12), ('h', 30)")
    for fid, lab, ke, note in (("f", "A", 0.1, "weapon A"), ("f", "A", 0.5, "weapon A; unresolved: silent"),
                               ("f", "B", 0.2, "weapon B"), ("g", "A", 0.3, "weapon A"), ("h", "A", 0.4, "weapon A")):
        con.execute("INSERT INTO quantities (fight_id, name, p50, notes) VALUES (?, ?, ?, ?)",
                    (fid, f"weapon_{lab}.ke_lost_fraction", ke, note))
    con.execute("INSERT INTO spinups (fight_id, label, t90_p50) VALUES ('f', 'A', 2.5), ('g', 'A', 3.5)")
    csv_path = tmp_path / "owners.csv"
    csv_path.write_text("fight_id,weapon,robot,p\nf,A,larg,0.97\nf,A,supernova,0.02\nf,B,supernova,0.6\n"
                        "g,A,larg,0.5\ng,A,blackrose,0.5\nh,A,larg,0.99\n", encoding="utf-8")
    owners = store.read_owner_probs(csv_path)
    assert owners[("f", "A")] == {"larg": 0.97, "supernova": 0.02}
    pw = store.pooled_weapon(con, owners, min_p=0.9, weight_class=12)
    assert set(pw) == {"larg"}                      # f/B and g/A are not owned at p >= 0.9; h is 30 lb
    assert pw["larg"]["ke_lost_fraction"] == [(0.1, 0.97)]
    assert pw["larg"]["spinup_t90_s"] == [(2.5, 0.97)]
    assert [v for v, _ in store.pooled_weapon(con, owners)["larg"]["ke_lost_fraction"]] == [0.1, 0.4]
