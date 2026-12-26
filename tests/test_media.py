"""Tests of roborcv/media.py."""
import numpy as np

from roborcv.media import filename_start_unix


def test_filename_start_time():
    ts = filename_start_unix("Cage-6-Overhead-High-2026-12-05_18-37-47.391.mp4")
    assert abs(ts - 1796495867.391) < 1e-3


def test_kept_container_gives_the_same_frames(tmp_path):
    """iter_frames(keep=True) seeks in the container it left open: the same frames as a fresh open, in
    any order of windows."""
    import av
    from fractions import Fraction
    from roborcv import media
    video = tmp_path / "v.mp4"
    rng = np.random.default_rng(5)
    with av.open(str(video), "w") as c:
        st = c.add_stream("libx264", rate=30, options={"g": "15"})
        st.width, st.height, st.pix_fmt, st.time_base = 160, 96, "yuv420p", Fraction(1, 30)
        for i in range(120):
            vf = av.VideoFrame.from_ndarray(rng.integers(0, 256, (96, 160, 3), dtype=np.uint8), format="bgr24")
            vf.pts = i
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    wins = [(2.1, 2.6), (0.4, 0.9), (3.0, 3.5), (1.2, 1.4)]
    fresh = [[(t, f.tobytes()) for t, f in media.iter_frames(video, a, b, scale=0.5)] for a, b in wins]
    kept = [[(t, f.tobytes()) for t, f in media.iter_frames(video, a, b, scale=0.5, keep=True)] for a, b in wins]
    assert len(media._KEPT) == 1
    media.close_kept()
    assert not media._KEPT
    assert all(len(f) >= 5 for f in fresh) and kept == fresh
