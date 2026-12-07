"""score.py: the tracker (u1 overhead track, fronts learned with the current code) against the gold labels."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/roborcv')
from roborcv.track import TrackResult
from roborcv.camera import Calibration
from roborcv.pipeline import forward_heading
B = '/mnt/user-data/uploads/roborcv_work/outbox/u1-larg-supernova'
tr = TrackResult.load(f'{B}/nhrl_oct26_12lb__W-11__Cage-1-Overhead-High.npz')
cal = Calibration.load('/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-Overhead-High.yaml').scaled(tr.width, tr.height)
tr.meta['calib'] = cal
hf = forward_heading(tr, 0.05)
idx = json.load(open('gold/larg_supernova/index.json'))
lab = {}
for line in open('gold/larg_supernova/labels.jsonl'):
    line = line.strip()
    if line:
        d = json.loads(line); lab[str(d['id']).lstrip('#').zfill(4)] = d
names = ['Larg', 'Supernova']
rows = []
for cid, m in idx.items():
    if cid not in lab:
        continue
    L = lab[cid]; j = int(np.argmin(np.abs(tr.t - m['t']))); s = m['slot']
    rows.append(dict(cid=cid, t=m['t'], slot=s, robot=L.get('robot'), front=L.get('front_deg'), axis=L.get('axis_deg'),
                     conf=L.get('conf'), up=L.get('upside_down'), air=L.get('airborne'), touch=L.get('touching'),
                     th=float(tr.theta[j, s]) if np.isfinite(tr.theta[j, s]) else np.nan,
                     front_known=bool(np.isfinite(tr.meta['heading_front_rad'][j, s]))))
print(f'labelled {len(rows)} of {len(idx)} crops')
print('\n-- identity: who is at the centre of the crop the tracker drew for each slot')
for s in range(2):
    r = [x for x in rows if x['slot'] == s]
    c = {}
    for x in r:
        k = 'right robot' if x['robot'] == names[s] else ('OTHER robot' if x['robot'] == names[1 - s] else str(x['robot']))
        c[k] = c.get(k, 0) + 1
    print(f'  slot {s} ({names[s]}): ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items(), key=lambda kv: -kv[1])))
    bad = sorted(x['t'] for x in r if x['robot'] == names[1 - s])
    if bad:
        print('     on the other robot at', [round(t, 1) for t in bad][:20])
print('\n-- heading: tracker front against the label (robot right, front labelled)')
for s in range(2):
    r = [x for x in rows if x['slot'] == s and x['robot'] == names[s] and x['front'] is not None]
    for known in (True, False):
        rr = [x for x in r if x['front_known'] == known and np.isfinite(x['th'])]
        if not rr:
            continue
        e = np.array([np.degrees(np.angle(np.exp(1j * (x['th'] - np.radians(x['front']))))) for x in rr])
        hi = np.array([x['conf'] == 'high' for x in rr])
        print(f'  {names[s]:9s} front {"learned" if known else "unknown (relative)":18s} n {len(e):3d}: median |err| {np.median(np.abs(e)):5.1f} deg, '
              f'within 20 {100*np.mean(np.abs(e) < 20):3.0f}%, within 45 {100*np.mean(np.abs(e) < 45):3.0f}%, flipped (>135) {100*np.mean(np.abs(e) > 135):3.0f}%'
              + (f' | high-conf labels only: median {np.median(np.abs(e[hi])):.1f}, within 20 {100*np.mean(np.abs(e[hi]) < 20):.0f}% (n {hi.sum()})' if hi.any() else ''))
    nolab = [x for x in rows if x['slot'] == s and x['robot'] == names[s] and x['front'] is None]
    print(f'  {names[s]:9s} crops with no front label: {len(nolab)}; tracker heading present on {sum(np.isfinite(x["th"]) for x in nolab)}')
print('\n-- upside down by time (label), per robot')
for s in range(2):
    r = sorted((x for x in rows if x['slot'] == s and x['robot'] == names[s]), key=lambda x: x['t'])
    spans, cur = [], None
    for x in r:
        u = x['up']
        if cur is None or u != cur[0]:
            cur = [u, x['t'], x['t']]; spans.append(cur)
        else:
            cur[2] = x['t']
    print(f'  {names[s]}: ' + ', '.join(f'{u} {a:.0f}-{b:.0f}s' for u, a, b in spans if b - a >= 1.0 or u == 'yes')[:600])
print('\n-- airborne labels:', [(round(x['t'], 1), names[x['slot']]) for x in rows if x['air'] == 'yes'][:30])
print('\n-- tracker front stretches:', [[(round(st['t0']), round(st['t1']), round(st.get('turn_deg', -1))) for st in h['stretches']] for h in hf])
print('\n-- Larg signed heading error over time (tracker minus label), with the upside-down label')
r = sorted((x for x in rows if x['slot'] == 0 and x['robot'] == 'Larg' and x['front'] is not None and np.isfinite(x['th'])), key=lambda x: x['t'])
for x in r:
    e = np.degrees(np.angle(np.exp(1j * (x['th'] - np.radians(x['front'])))))
    x['err'] = e
line = []
for x in r:
    line.append(f"{x['t']:.0f}:{x['err']:+.0f}{'U' if x['up'] == 'yes' else ''}{'' if x['front_known'] else 'r'}")
print(' '.join(line))
print('\n-- the same for the u1 track state at Larg-on-Supernova times')
for t0 in (87.0, 87.5, 88.0, 88.5, 89.0, 107.0, 22.0, 28.0, 47.0, 67.0, 67.5, 105.0, 109.0):
    j = int(np.argmin(np.abs(tr.t - t0)))
    print(f'  {t0}: merged {tr.merged[j].tolist()} missing {tr.missing[j].tolist()} held {tr.held[j].tolist() if tr.held is not None else None}')
