"""Which travel frames give a robot's front: score single-offset variants against the gold labels."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/roborcv')
from roborcv.track import TrackResult
from roborcv.camera import Calibration
from roborcv.pipeline import floor_xy
B = '/mnt/user-data/uploads/roborcv_work/outbox/u1-larg-supernova'
tr = TrackResult.load(f'{B}/nhrl_oct26_12lb__W-11__Cage-1-Overhead-High.npz')
cal = Calibration.load('/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-Overhead-High.yaml').scaled(tr.width, tr.height)
idx = json.load(open('gold/larg_supernova/index.json'))
lab = {json.loads(l)['id'].lstrip('#').zfill(4): json.loads(l) for l in open('gold/larg_supernova/labels.jsonl') if l.strip()}
names = ['Larg', 'Supernova']
xy = floor_xy(tr, cal, 0.05); t = tr.t; F = len(t); dt = float(np.median(np.diff(t))); k = max(1, round(0.1 / dt))
clean = ~tr.missing & ~tr.merged & np.isfinite(xy).all(2)
i = np.arange(k, F - k); a, b = i - k, i + k
for s in range(2):
    v = np.full((F, 2), np.nan); v[i] = (xy[b, s] - xy[a, s]) / (t[b] - t[a])[:, None]; sp = np.linalg.norm(v, axis=1)
    jump = np.zeros(F, bool); dv = np.linalg.norm(v[2 * k:] - v[:-2 * k], axis=1); jump[k:F - k][np.nan_to_num(dv) > 2.5] = True
    slide = np.zeros(F, bool)
    for j in np.flatnonzero(jump): slide[j:j + int(0.6 / dt)] = True
    chord = sp[i] * (t[b] - t[a])
    straight = np.linalg.norm(xy[i, s] - 0.5 * (xy[a, s] + xy[b, s]), axis=1) < 0.25 * chord + 0.02
    use = clean[a, s] & clean[b, s] & clean[i, s] & np.isfinite(tr.theta[i, s]) & (sp[i] > 0.8) & straight & ~slide[i]
    idxs = i[use]; psi = np.arctan2(v[idxs, 1], v[idxs, 0]); d = psi - tr.theta[idxs, s]
    o = xy[idxs, 1 - s] - xy[idxs, s]; dist = np.linalg.norm(o, axis=1)
    attack = np.isfinite(dist) & (dist < 1.5) & ((v[idxs] * o).sum(1) > 0.7 * sp[idxs] * dist)
    # gold: the turn that would make the raw heading the labelled front
    g = [(m['t'], lab[c]['front_deg']) for c, m in idx.items() if m['slot'] == s and lab[c]['robot'] == names[s] and lab[c]['front_deg'] is not None]
    gt = np.array([np.angle(np.exp(1j * (np.radians(f) - tr.theta[int(np.argmin(np.abs(t - tt))), s]))) for tt, f in g])
    gt = gt[np.isfinite(gt)]
    true_turn = np.angle(np.exp(1j * gt).mean())
    print(f'{names[s]}: gold turn {np.degrees(true_turn) % 360:.0f} deg (spread of gold turns: R {abs(np.exp(1j * gt).mean()):.2f}, n {len(gt)}); driving frames {use.sum()}, attack {attack.sum()}')
    for name, sel in (('all driving', np.ones(len(d), bool)), ('first 20 s', t[idxs] < 20), ('first 30 s', t[idxs] < 30),
                      ('attacks only', attack), ('attacks, first 30 s', attack & (t[idxs] < 30))):
        if sel.sum() < 10:
            print(f'   {name:22s} too few ({sel.sum()})'); continue
        m = np.exp(2j * d[sel]).mean(); phi = np.angle(m) / 2
        basis = attack & sel if (attack & sel).sum() >= 10 else sel
        frac = float((np.cos(d[basis] - phi) > 0).mean()); turn = phi + (0 if frac >= 0.5 else np.pi)
        err = np.degrees(np.angle(np.exp(1j * (turn - true_turn))))
        print(f'   {name:22s} n {sel.sum():4d} axis R {abs(m):.2f} front {max(frac, 1 - frac):.2f} -> turn {np.degrees(turn) % 360:5.0f}, error vs gold {err:+5.0f} deg')
    # the mode of the doubled angle (a peak over the slides and skids) instead of its mean
    for kappa in (4, 8, 16):
        grid = np.radians(np.arange(0, 180, 1.0))
        dens = np.exp(kappa * np.cos(2 * (d[:, None] - grid[None]))).sum(0)
        phi = grid[int(np.argmax(dens))]
        peak = dens.max() / dens.mean()
        basis = attack if attack.sum() >= 10 else np.ones(len(d), bool)
        frac = float((np.cos(d[basis] - phi) > 0).mean()); turn = phi + (0 if frac >= 0.5 else np.pi)
        err = np.degrees(np.angle(np.exp(1j * (turn - true_turn))))
        print(f'   mode kappa {kappa:2d}           peak/mean {peak:4.2f} front {max(frac, 1 - frac):.2f} -> turn {np.degrees(turn) % 360:5.0f}, error vs gold {err:+5.0f} deg')
