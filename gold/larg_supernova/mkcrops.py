"""Gold-set crops for Larg v Supernova (overhead 720p): every 0.5 s, each tracked robot, as a top-down view
(floor plane at robot-top height, +y up) with a compass in floor angles (0 = right, 90 = up). Writes sheets of
12 crops and an index mapping crop id -> (t, slot, x, y)."""
import sys, glob, json, numpy as np, cv2
sys.path.insert(0, '/home/claude/roborcv')
from roborcv.track import TrackResult, _topdown
from roborcv.camera import Calibration
from roborcv.pipeline import floor_xy
B = '/mnt/user-data/uploads/roborcv_work/outbox/u1-larg-supernova'
tr = TrackResult.load(f'{B}/nhrl_oct26_12lb__W-11__Cage-1-Overhead-High.npz')
cal = Calibration.load('/home/claude/roborcv/calibrations/nhrl_oct26_cage1/Cage-1-Overhead-High.yaml')
xy = floor_xy(tr, cal.scaled(tr.width, tr.height), 0.05)
path = glob.glob('/mnt/user-data/uploads/roborcv_samples/nhrl_oct26_12lb__W-11__Cage-1-Overhead-High-*_720p.mp4')[0]
OFF = 60.373
cap = cv2.VideoCapture(path)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
calv = cal.scaled(W, H)
N, HALF, Z = 224, 0.45, 0.08
rng = np.random.default_rng(7)

def compass(img):
    c = N // 2
    for a in range(0, 360, 30):
        r0, r1 = (92, 108) if a % 90 == 0 else (98, 106)
        p0 = (int(c + r0 * np.cos(np.radians(a))), int(c - r0 * np.sin(np.radians(a))))
        p1 = (int(c + r1 * np.cos(np.radians(a))), int(c - r1 * np.sin(np.radians(a))))
        cv2.line(img, p0, p1, (0, 255, 255), 2 if a % 90 == 0 else 1, cv2.LINE_AA)
    for a, txt in ((0, '0'), (90, '90'), (180, '180'), (270, '270')):
        p = (int(c + 84 * np.cos(np.radians(a))) - 8 * len(txt) // 2, int(c - 84 * np.sin(np.radians(a))) + 5)
        cv2.putText(img, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, p, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    return img

times = np.arange(0.0, float(tr.t[-1]) - 0.5, 0.5)
items = []
for t0 in times:
    j = int(np.argmin(np.abs(tr.t - t0)))
    if abs(tr.t[j] - t0) > 0.05:
        continue
    cap.set(cv2.CAP_PROP_POS_MSEC, (tr.t[j] + OFF) * 1000)
    ok, fr = cap.read()
    if not ok:
        continue
    for s in range(2):
        if not np.isfinite(xy[j, s]).all():
            continue
        crop = np.flipud(_topdown(fr, calv, xy[j, s], Z, HALF, N)).copy()
        items.append(dict(t=float(tr.t[j]), slot=s, x=float(xy[j, s, 0]), y=float(xy[j, s, 1]), img=compass(crop)))
order = rng.permutation(len(items))                       # shuffled: a sheet does not tell the labeller who is where
index = {}
for k in range(0, len(order), 12):
    tiles = []
    for n_, i in enumerate(order[k:k + 12]):
        cid = f'{int(i):04d}'
        it = items[i]
        img = it['img'].copy()
        cv2.putText(img, '#' + cid, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, '#' + cid, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
        index[cid] = dict(t=it['t'], slot=it['slot'], x=it['x'], y=it['y'], sheet=k // 12)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
    cv2.imwrite(f'gold/larg_supernova/sheet_{k // 12:03d}.png', sheet)
json.dump(index, open('gold/larg_supernova/index.json', 'w'))
print('crops', len(items), 'sheets', (len(items) + 11) // 12, 'frames sampled', len(times))
