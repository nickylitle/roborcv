"""Impact times from audio, on synthetic clicks under loud weapon tones with a known audio offset."""
import numpy as np

from roborcv import impact

RATE = 48000
OFFSET = -0.085            # the audio runs 85 ms ahead of the video


def fight_audio(click_times, dur=40.0, seed=0, click_db=8.0):
    """Two loud weapons (30 harmonics each, speeds wandering and sagging), white noise, and a decaying
    broadband burst click_db above the noise at each click time."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * RATE)) / RATE
    x = rng.normal(0, 0.05, t.size)
    for f0, wob in ((140.0, 0.31), (233.0, 0.47)):
        f = f0 * (1 + 0.08 * np.sin(2 * np.pi * wob * t))
        for tc in click_times:                                  # each hit slows the weapons
            f *= 1 - 0.25 * np.exp(-np.clip(t - tc, 0, None) / 0.8) * (t >= tc)
        phase = 2 * np.pi * np.cumsum(f) / RATE
        x += sum(0.5 / h ** 0.5 * np.sin(h * phase) for h in range(1, 31))
    for tc in click_times:
        m = (t >= tc) & (t < tc + 0.4)
        x[m] += rng.normal(0, 0.05 * 10 ** (click_db / 20), m.sum()) * np.exp(-(t[m] - tc) / 0.04)
    return x.astype(np.float32)


def scenario(seed=0, n=12):
    """Hits every 3 s; each contact gap holds its impact at a random place. Hits 3 and 8 make no sound,
    and two clicks belong to no hit (one of them 0.2 s after silent hit 3's contact). Returns audio, gaps,
    true impact times, the silent hits."""
    rng = np.random.default_rng(seed)
    t_hit = 3.0 + 3.0 * np.arange(n) + rng.uniform(-0.5, 0.5, n)
    width = rng.uniform(0.05, 0.22, n)
    lo = t_hit - rng.uniform(0.1, 0.9, n) * width
    gaps = [(float(a), float(a + w)) for a, w in zip(lo, width)]
    silent = [3, 8]
    clicks = [t + OFFSET for i, t in enumerate(t_hit) if i not in silent] + [gaps[3][1] + 0.2 + OFFSET, 31.4]
    return fight_audio(clicks, dur=t_hit[-1] + 3.0, seed=seed), gaps, t_hit, silent


def test_clicks_and_offset_recovered_under_weapon_tones():
    x, gaps, t_hit, silent = scenario()
    imps, info = impact.impact_times(x, RATE, 0.0, gaps)
    assert abs(info["offset_s"] - OFFSET) < 0.015 and info["offset_sd_s"] < 0.02, info      # offset: 15 ms
    heard = [i for i in range(len(gaps)) if i not in silent]
    assert sum(imps[i].confident for i in heard) >= len(heard) - 1
    for i in heard:
        if imps[i].confident:
            assert abs(imps[i].t_audio - (t_hit[i] + OFFSET)) < 0.006, (i, imps[i])     # the click itself: 6 ms
            assert abs(imps[i].t - t_hit[i]) < 0.006 + 3 * info["offset_sd_s"]         # plus the shared offset
            assert gaps[i][0] - impact.EDGE_S <= imps[i].t <= gaps[i][1] + impact.EDGE_S
    for i in silent:                                   # no click there: none may be made up
        assert not imps[i].confident and not np.isfinite(imps[i].t), (i, imps[i])


def test_no_clicks_no_impacts():
    """Weapon tones (sagging at the hit times) and noise, no clicks: no offset and no impact time."""
    x, gaps, t_hit, _ = scenario(seed=1)
    quiet = fight_audio(list(t_hit + OFFSET), dur=len(x) / RATE, seed=1, click_db=-60.0)
    imps, info = impact.impact_times(quiet, RATE, 0.0, gaps)
    assert not np.isfinite(info["offset_s"])
    assert not any(k.confident or np.isfinite(k.t) for k in imps)


def test_a_lone_hit_cannot_set_the_offset():
    x, gaps, t_hit, _ = scenario(seed=2)
    imps, info = impact.impact_times(x, RATE, 0.0, gaps[:1])
    assert not np.isfinite(info["offset_s"]) and not imps[0].confident


def test_hits_left_out_of_the_offset_still_get_their_clicks():
    """Hits found by sound only do not set the audio offset (offset_from), but get their clicks from it:
    with the first half of the hits setting it, the offset and the other half's clicks come out the same."""
    x, gaps, t_hit, silent = scenario()
    use = [i < 6 for i in range(len(gaps))]
    imps, info = impact.impact_times(x, RATE, 0.0, gaps, offset_from=use)
    assert info["n_hits"] <= 6 and abs(info["offset_s"] - OFFSET) < 0.015, info
    late = [i for i in range(6, len(gaps)) if i not in silent and imps[i].confident]
    assert len(late) >= 4
    for i in late:
        assert abs(imps[i].t - t_hit[i]) < 0.006 + 3 * info["offset_sd_s"]


def test_silent_track_and_dropouts_make_no_clicks():
    x, gaps, _, _ = scenario(seed=3)
    assert impact.onsets(np.zeros(RATE * 4, np.float32), RATE, 0.0, 1.0, 3.0) == []
    x = x[: RATE * 6].copy()
    x[RATE * 2: RATE * 3] = 0.0                        # the recording drops out for a second
    assert not [c for c in impact.onsets(x, RATE, 0.0, 1.5, 3.5)]


def test_impact_time_prior_narrows_the_velocity_change(monkeypatch):
    """A robot braking hard into a hit: its speed at the impact depends on when the impact was. With the
    impact time known (audio), the velocity change is tighter than with the impact anywhere in the gap."""
    from roborcv import synth
    from roborcv.camera import calibrate
    from roborcv.hits import fit
    from roborcv.hits import ViewTrack, fit_hit
    monkeypatch.setattr(fit, "ACCEL_DRIFT", (0.0, 0.0))     # this motion's acceleration is exactly constant
    floor = (2.4384, 2.4384)
    rng = np.random.default_rng(5)
    cam = synth.standard_cameras(floor, 960, 540, rng)[0]
    corners, edges = synth.simulated_clicks(cam, floor, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, floor, corners, edges, height_prior_m=(1.3, 0.15))
    t = np.arange(-0.45, 0.45, 1 / 60)
    gap, t_imp, acc = (-0.10, 0.10), -0.06, np.array([-12.0, 0.0])
    v_at, v_after = np.array([2.0, 0.0]), np.array([-1.0, 0.5])        # velocity just before and after
    tau = (t - t_imp)[:, None]
    pA = np.where(tau < 0, tau * v_at + 0.5 * acc * tau ** 2, tau * v_after) + [-0.3, 0.0]
    pB = np.where(tau < 0, 0.0, tau * np.array([1.2, 0.0])) + [0.3, 0.2]
    good = (t < gap[0]) | (t > gap[1])
    views = [[ViewTrack(cam.name, cal, t, cal.to_image(np.c_[p, np.full(t.size, 0.04)]) + rng.normal(0, 0.2, (t.size, 2)),
                        good.copy(), sync_sd_s=0.002, px_sd=1.0)] for p in (pA, pB)]
    kw = dict(n_draws=800, heights=[0.08, 0.08])
    free = fit_hit(views, 0.0, gap, 3, floor, 0.0127, rng=np.random.default_rng(1), **kw)
    timed = fit_hit(views, 0.0, gap, 3, floor, 0.0127, rng=np.random.default_rng(1), t_impact=(t_imp, 0.005), **kw)
    assert timed.diagnostics["t_impact"] == (t_imp, 0.005) and "t_impact" not in free.diagnostics
    truth = (v_after - v_at)[0]
    qf, qt = free.quantities["slot0.dv_x"].summary(), timed.quantities["slot0.dv_x"].summary()
    assert qt["p5"] <= truth <= qt["p95"] and abs(qt["p50"] - truth) < 0.3, (qt, truth)
    assert abs(qf["p50"] - truth) > 2 * abs(qt["p50"] - truth)             # anywhere in the gap: read low
    assert qt["p95"] - qt["p5"] < 0.9 * (qf["p95"] - qf["p5"]), (qt, qf)


def test_a_contact_too_long_to_fit_does_not_hide_a_rival_offset():
    """Four hits agree on one offset and three on another: undecided, also with a long contact (no clicks)."""
    gaps = [(3.0 * i, 3.0 * i + 0.1) for i in range(7)]
    clicks = [[(lo + 0.05 + (-0.2 if i < 4 else 0.15), 20.0)] for i, (lo, _) in enumerate(gaps)]
    assert np.isnan(impact.audio_offset(clicks, gaps)[0])
    assert np.isnan(impact.audio_offset(clicks + [[]], gaps + [(40.0, 41.0)])[0])
