"""Tests of roborcv/audio.py."""
import numpy as np

from roborcv import audio


def test_weapon_tone_tracking_and_spin_down():
    sr = 48000
    t = np.arange(0, 12, 1 / sr)
    f = np.where(t < 8, 200.0, 200.0 * np.exp(-(t - 8) * 0.6))       # steady, then spinning down
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(2 * np.pi * 120 * t)   # 120 Hz mains hum
         + 0.05 * np.random.default_rng(0).normal(size=t.size)).astype(np.float32)
    x[t > 10.5] = 0.05 * np.random.default_rng(1).normal(size=(t > 10.5).sum())
    spec, tracks = audio.weapon_tones(x, sr)
    main = [tr for tr in tracks if abs(np.median(tr.f[tr.t < 7]) - 200) < 2 and tr.duration > 5] if tracks else []
    assert main, "200 Hz weapon tone not tracked"
    assert np.median(np.abs(main[0].f[main[0].t < 7] - 200)) < 0.5
    assert not any(abs(np.median(tr.f) - 120) < 1.5 and np.std(tr.f) < 1.0 for tr in tracks), "steady mains hum should be filtered"
