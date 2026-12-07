"""Score single-camera tracks of Larg v Supernova against the hand-checked overhead track (after relabelling)."""
import sys, numpy as np
sys.path.insert(0, '/home/claude/roborcv')
from roborcv.track import TrackResult
from roborcv.camera import Calibration, backproject
from roborcv.identity import reidentify
from roborcv import config
zp = config.league()['priors']['centroid_height_m'][12]
z = 0.5 * (zp['low'] + zp['high'])
gt = TrackResult.load('gold/larg_supernova/oh_gt.npz')
calo = Calibration.load('/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-Overhead-High.yaml').scaled(gt.width, gt.height)
G = np.stack([backproject(calo.theta, gt.uv[:, s], z, calo.cx, calo.cy)[:, :2] for s in range(2)], 1)
for arg in sys.argv[1:]:
    path, cam, lag = arg.split(':')
    tr = TrackResult.load(path)
    reidentify(tr)
    cal = Calibration.load(f'/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-{cam}.yaml').scaled(tr.width, tr.height)
    P = np.stack([backproject(cal.theta, tr.uv[:, s], z, cal.cx, cal.cy)[:, :2] for s in range(2)], 1)
    t = tr.t - float(lag)
    j = np.clip(np.searchsorted(gt.t, t), 0, len(gt.t) - 1)
    ok = (np.abs(gt.t[j] - t) < 1 / 50)[:, None] & ~gt.missing[j]
    kept = ~tr.missing & ~tr.merged & ok
    right = kept & (np.linalg.norm(P - G[j], axis=2) < 0.4)
    wrong = kept & (np.linalg.norm(P - G[j][:, ::-1], axis=2) < 0.4) & ~right
    print(f'{path.split("/")[-1]:16s} clean {kept.mean(0).round(3)} right {right.sum(0)} wrong {wrong.sum(0)} neither {(kept & ~right & ~wrong).sum(0)}')
