# roborcv status, 6 December 2026 (evening)

Where the work stands, for the next session. Read `CLAUDE.md` first. Each open problem below has its
evidence and a next step. The owner's standing priorities: **identity**, then hit **velocity change**
with honest intervals, spin change, **weapon speed lost per hit and spin-up times from the audio**
(per robot), and **launch speeds** from heights.

## The reference fights

Eight fights are rerun after each round of changes, as batches on the owner's laptop worker. Each job's
export is in `C:\Users\Nicky\roborcv_work\outbox\<job>\` (summary.json, report.txt, tracks, samples).

| job | fight | tournament, game |
|---|---|---|
| b1 | Larg v Supernova (12 lb) | nhrl_oct26_12lb W-11 |
| b2 | Buzzzz-Kill v Bigheera (12 lb) | nhrl_feb26_12lb W-4 |
| b3 | KRATOS v Tomahawk (30 lb) | nhrl_may26_30lb W-1 |
| b4 | Torrent v Blue Cheese (12 lb) | nhrl_may26pro_12lb EX-f998b670b6754016 |
| b5 | Synthesis 30 v Banguela Z.S. (30 lb) | nhrl_nov26pro_30lb EX-31b9058def254a0c |
| b6 | ARES v Synthesis 30 (30 lb) | nhrl_oct26_30lb W-13 |
| b7 | Pinevictus v Silent Spring (3 lb, cage 2) | nhrl_dec25_3lb W-11 |
| b8 | Anubis v Red Panda (3 lb, cage 6) | nhrl_dec25_3lb EX-508a6b42b6d44266 |

Batches in the outbox: `y*` (before 6 Dec), `z*` (code 6b123bf), `b*` (0e25a20 for b1 and b2, fc22257
from b3). Compare batches with `python scripts/batch_report.py <outbox> b1-larg-supernova ...`.

At the time of writing, the worker was running b3 to b8 and then 15 `rpm` jobs (`r3-<robot>`, one per
robot in these fights). Check `worker_status.json` in the worker folder before starting heavy work of
your own: two processes decoding video at once slow both down.

## Scorecard

| | y (8 fights) | z (8 fights) | z1+z2 | b1+b2 |
|---|---|---|---|---|
| robot-hits measured | 49 | 68 | 27 | 28 |
| interval width, median (p95-p5)/p50 | 0.98 | 0.78 | 0.89 | 0.83 |
| camera pairs | 9 | 27 | 17 | 16 |
| pairs within their 90% interval (target 0.90) | 0.67 | 0.41 | 0.41 | 0.56 |

Identity: 4 of 110 hits in the z batch have `identity_p` above 0.05.

## Open problems, most valuable first

### 1. Cameras disagree on velocity change

Only 56% of camera pairs agree within their 90% intervals (b1+b2). The worst are Larg v Supernova,
Overhead v Ceiling: 5.6 m/s apart at 40.86 s, 7.1 at 45.15 s, 6.3 at 31.39 s, 6.5 at 5.71 s. Gaps of
several m/s look like one camera following the wrong robot or the wrong stretch of track, not noise.
Two fixes are already in b (hit-window labels from the whole-fight track, `follow_coarse`; a camera
with under 3 frames on a side stays out).

Next: look at those hits in both cameras (`roborcv overlay ... --start --end`, `per_view` in
summary.json). Then decide how to fuse two cameras that disagree: today `hits.consistent_views` keeps
the more informative one and drops the other, which is overconfident when there is no third camera.

### 2. The stricter arc test lost real launches

z1 measured 5 launches of Larg in 3-D (13.5 s: 0.94 m up, dv 5.4 [4.8, 6.5] m/s); b1 measures 1
(31.4 s). Commit 0476bce made `hits.flight_fit` require readings on the way up and on the way down,
at least 4 airborne readings and a peak of 1.5 z_sd, to reject a false 3.25 m arc at 20.1 s built
from 3 rising readings.

The owner's guidance: no peak is needed. A height and the vertical speed at that height give the
launch speed by energy conservation, v0^2 = v^2 + 2 g h.

Next: accept rising-only arcs that fit free flight with g fixed, from enough readings over enough
time, with a plausible peak (below the cage's height). Test on b1's witness tracks
(`b1-larg-supernova/*_witness.npz`) at 13.5, 53.3 and 56.1 s, and keep 20.1 s rejected.

### 3. 3 lb cage 2 low cameras are not calibrated

Both `nhrl_dec25` 3 lb cages have low cameras, but only their overheads are calibrated, so the two 3 lb
reference fights have no heights and no launches: cage 2 (Pinevictus v Silent Spring) has
Cage-2-Blue-High and Cage-2-Red-High, cage 6 (Anubis v Red Panda) has Cage-6-Blue and Cage-6-Red. The
fight notes say "skipped (no calibration or not a fixed camera)" for each. Other 3 lb cages have low cameras too
(nhrl_sep26pro_3lb EX-f52ef6b2d90c4d37 has Cage-7-Blue-High and Cage-7-Red-High recordings). Robot-free frames are in
`outbox/a1-frames-dec25-cage2/`.

Both cameras sit at a floor corner and look across the diagonal: Red-High at c0 (the red corner)
looking at c2, Blue-High at c2 looking at c0. Rough marks at 1280x720 (`camera.calibrate_from_marks`
format: edge i runs from c_i to c_i+1):

- Blue-High: c0 (650, 402). Edge 0 visible from (640, 404) to (240, 455); Brett the Brick sits on it
  near c1, about (60, 482). Edge 3 visible from (1270, 383) to (665, 401); c3 is off the right edge.
- Red-High: c2 (632, 467). Edge 1 visible from (1200, 475) to (645, 469). Edge 2 visible from
  (620, 468) to (10, 516).

Blocker: `camera.calibrate` refuses a corner that is neither visible nor bounded by two marked edges,
and a camera's own corner never is. Fix: allow one unseen corner when the rest pin the floor square
(a known 2.44 m square), relying on the focal, lens and height priors. Check the fit on the overlay,
then commit `calibrations/nhrl_dec25_cage2/*.yaml` and the marks.

### 4. Whose weapon is each tone

Each fight's weapon tones are labelled A and B; the owner is not resolved, so speed lost per hit and
spin-up times cannot yet be given per robot. Loudness, Doppler and video activity did not settle it.

Plan: the `r3-<robot>` jobs give each robot's weapon tone across its other fights
(`rpm_<Robot>.json`: `weapon.hz`, `hz_lo`, `hz_hi`, per-fight values). Match each fight's tone plateau
(in the weapon quantities' notes, e.g. "plateau 203.2 Hz") to each robot's tone, folding octaves (x2,
/2) and preferring exact matches; unresolved when both or neither match. Then put the owner in the
weapon quantities and the report, and pool speed lost per hit and spin-ups per robot in `summary`.

Evidence so far: Buzzzz-Kill's tone across 4 other fights is 101 Hz [99, 103] (6072 RPM at one cycle
per turn), but its fight with Bigheera has tones at 131 and 170 Hz. Neither matches, so Bigheera's
result decides it.

### 5. Weapon tones split by an octave

Anubis v Red Panda: tone A at 399.8 Hz and B at 201.4 Hz are never heard together. Synthesis 30 v
Banguela Z.S.: A 304.3 Hz, B 151.2 Hz. Either one weapon heard alternately at its rotation rate and
at its blade pass, or two weapons at 2:1. "Never heard together" does not settle it:
`weapon.timelines` drops a second path at a harmonic ratio of the first in the same frame, by
construction. The cross-fight tones (problem 4) settle it. If it is one weapon, merge the two
timelines at the lower octave (the rotation rate). Speed ratios and spin-up times do not depend on the
octave; absolute RPM does (and on the number of teeth).

### 6. Spinning robots: centroid is not the centre of mass

The tracker follows the blob centre. On a robot spinning at 4 to 13 rad/s (median and p90 after real
hits), a 2 to 3 cm offset adds 0.1 to 0.4 m/s of wobble to the velocity change.

Branch `rigid-body` (59a6a75, pushed, not merged; based on 0e25a20) fits position = C(t) + R(theta(t)) d,
with the offset d shared by both segments of one robot in one camera, where the heading turns more
than 1 rad. Below that the samples are identical to the old fit (tested). Results so far:
- Synthetic, 12 lb, 960x540, 3 cameras, box 4 cm off centre, 12 rad/s: velocity change median error
  7.9% -> 2.1%, 90% coverage 46% -> 92%; fitted offsets 3.6 cm median (truth 4). Centred boxes at the
  same spin pay a little: rms 0.13 -> 0.23 m/s, coverage 100% -> 94%.
- Larg v Supernova (one camera at a time): engages on 3 of 38 robot views (headings too sparse or too
  fast elsewhere); offsets 2.7 to 4.5 cm; 70.79 s overhead 7.09 [5.11, 9.88] -> 5.42 [3.57, 7.43] m/s.

Left to do before merging (also in the commit message): the full test suite, synthetic runs at the
default spin mix with and without offset, a 1920x1080 run, and a check of the interval widening on
real no-impact moments (below about 2 rad of turn the offset is not identified, so the fit only
widens the interval).

### 7. Weapon falls heard inside contacts

Weapon falls with the robots together and no video hit are now hits with the weapon's numbers only
(b1 has 28 hits against 19 in z1). Next: measure their velocity change through the contact
(`contact.py`), since the video hit finder cannot see inside a contact.

## Gold set

`gold/larg_supernova/`: 520 blind labels and a hand-checked overhead track for Larg v Supernova, with
the scorers. Use it to check identity and heading after tracker changes.

## Checking a fight's weapon tones on a local video

```python
from roborcv.media import read_audio
from roborcv import weapon
sr, x, ta = read_audio(path, fight_start_in_file - 1.0, fight_start_in_file + duration + 2.0)
an = weapon.analyse(x, sr, ta - fight_start_in_file, t_to=duration + 5.0)
for tl in an.timelines:
    print(tl.label, tl.plateau_hz, tl.seconds_on, tl.profile[:8])   # profile: dB of harmonics 1 to 8
```
