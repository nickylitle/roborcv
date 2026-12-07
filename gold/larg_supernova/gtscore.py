"""Score saved pipeline tracks (overhead + ceiling) of Larg v Supernova against the hand-checked overhead track."""
import sys, numpy as np
sys.path.insert(0, '/home/claude/roborcv')
from roborcv.track import TrackResult
from roborcv.camera import Calibration, backproject
from roborcv import config
zp = config.league()['priors']['centroid_height_m'][12]
z = 0.5 * (zp['low'] + zp['high'])
gt = TrackResult.load('gold/larg_supernova/oh_gt.npz')
calo = Calibration.load('/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-Overhead-High.yaml').scaled(gt.width, gt.height)
G = np.stack([backproject(calo.theta, gt.uv[:, s], z, calo.cx, calo.cy)[:, :2] for s in range(2)], 1)
for d in sys.argv[1:]:
    print('=====', d)
    for c in ('Overhead-High', 'Ceiling-High'):
        tr = TrackResult.load(f'{d}/nhrl_oct26_12lb__W-11__Cage-1-{c}.npz')
        cal = Calibration.load(f'/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-{c}.yaml').scaled(tr.width, tr.height)
        P = np.stack([backproject(cal.theta, tr.uv[:, s], z, cal.cx, cal.cy)[:, :2] for s in range(2)], 1)
        j = np.clip(np.searchsorted(gt.t, tr.t), 0, len(gt.t) - 1)
        okj = np.abs(gt.t[j] - tr.t) < 1 / 50
        g_ok = ~gt.missing[j] & np.isfinite(G[j]).all(2)
        kept = ~tr.missing & okj[:, None] & g_ok
        right = kept & (np.linalg.norm(P - G[j], axis=2) < 0.4)
        wrong = kept & (np.linalg.norm(P - G[j][:, ::-1], axis=2) < 0.4) & ~right
        print(f'   {c:14s} kept {kept.mean(0).round(2)}; right robot {right.sum(0)}, other robot {wrong.sum(0)}, neither {(kept & ~right & ~wrong).sum(0)}')
