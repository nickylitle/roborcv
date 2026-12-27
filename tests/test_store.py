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


def test_one_weapon_drop_shared_by_two_hits_counts_once():
    from roborcv import store
    con = store.connect(":memory:")
    con.execute("INSERT INTO fights (fight_id, weight_class) VALUES ('f', 12)")
    for ke, note in ((0.4, "weapon A"), (0.4, "weapon A; same drop as the hit at 12.30 s")):
        con.execute("INSERT INTO quantities (fight_id, name, p50, notes) VALUES ('f', 'weapon_A.ke_lost_fraction', ?, ?)", (ke, note))
    assert store.pooled_weapon(con, {("f", "A"): {"larg": 0.97}})["larg"]["ke_lost_fraction"] == [(0.4, 0.97)]


def test_a_weapon_failure_heard_in_the_audio_counts_for_the_tones_owner():
    import json
    from roborcv import store
    con = store.connect(":memory:")
    con.execute("INSERT INTO fights (fight_id, weight_class, slot0_clean, slot1_clean) VALUES ('f', 3, 'cutter', 'vertbot')")
    con.execute("INSERT INTO weapons (fight_id, label, plateau_hz) VALUES ('f', 'A', 200.0)")
    con.execute("INSERT INTO weapon_owners VALUES ('f', 'A', 'vertbot', 0.95, 0.0, 'now')")
    ev = json.dumps([dict(source="audio", text="weapon tone ~402 Hz family last sustained at 50 s")])
    con.execute("INSERT INTO events (fight_id, kind, probability, evidence_json) VALUES ('f', 'weapon_down', 0.8, ?)", (ev,))
    con.execute("INSERT INTO events (fight_id, kind, slot, probability) VALUES ('f', 'immobile', 0, 0.8)")
    assert store.event_rates(con, "weapon_down") == {"cutter": [0, 1], "vertbot": [1, 1]}
    assert store.event_rates(con, "immobile") == {"cutter": [1, 1], "vertbot": [0, 1]}
