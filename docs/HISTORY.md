# roborcv work log, December 2026

How each problem was studied: what was tried, measured, dropped and fixed. `docs/STATUS.md` lists what is
still open and points here by section number. File names are those of the time: `pipeline.py`, `hits.py`,
`track.py` and `camera.py` have since become folders (26 Dec), and `cli.mount_calibrations` moved to
`autocal.py`. New findings go in STATUS while they are open, and here once they are settled. The owner's standing priorities: **identity**, then hit **velocity change**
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
from b3), `c1` (Larg v Supernova at 2171856: rising-only launch arcs, and the first export with
`windows.npz`). Compare batches with `python scripts/batch_report.py <outbox> b1-larg-supernova ...`.

Queue order is the job file's name: `c0-`/`c1-` jobs run before the 15 `rpm` jobs (`r3-<robot>`).
Check `worker_status.json` in the worker folder before starting heavy work of your own: two processes
decoding video at once slow both down. Its `time` refreshes every 5 s while the worker lives; an old
time means the worker stopped (6 Dec 8:02 pm: Ctrl+C in its window; jobs in `inbox\running` rerun when
it starts again).

## Scorecard

| | y (8 fights) | z (8 fights) | z1+z2 | b1+b2 |
|---|---|---|---|---|
| robot-hits measured | 49 | 68 | 27 | 28 |
| interval width, median (p95-p5)/p50 | 0.98 | 0.78 | 0.89 | 0.83 |
| camera pairs | 9 | 27 | 17 | 16 |
| pairs within their 90% interval (target 0.90) | 0.67 | 0.41 | 0.41 | 0.56 |

Identity: 4 of 110 hits in the z batch have `identity_p` above 0.05.

Against the gold set (Larg v Supernova only, `python gold/larg_supernova/dvscore.py <export>`): z1 holds
the reference velocity change inside its 90% interval for 0.55 of 22 robot-hits (median vector error
1.89 m/s), b1 for 0.50 of 24 (1.39 m/s), c1 0.50 (1.68 m/s), c2 (window relabel) 0.58 (1.25 m/s), c4 (anchor kept on ties) 0.50 (1.25 m/s). c4 is more accurate
at 79.28 s (errors 2.9 and 4.5 to 2.5 and 2.3 m/s) but its intervals shrank more, so two robot-hits fell
just outside: the intervals are too narrow (problem 1). Target 0.90. The reference is straight lines through the
hand-checked overhead positions 0.3 s each side of the contact: good for catching misses of several m/s,
not for small ones.

## Open problems, most valuable first

**3 lb bite depth (2026-12-08):** rerun on 587 fights (FINDINGS, Loads; scripts
`roborcv_data/stats/closing_common.py`, `bite_rpm.py`, `bite_split.py`, local). Tones that would put a
tip above 400 mph now count as twice the revolution rate (nearly every 3 lb weapon has one tooth).
Open: gouge is about half the reach on the owner's memory, to be checked against measured gouges.
Normal to the rear plate (cosine of the heading difference, `bite_normal.py`): 1-tooth reach in 1
event in 100 is about 11 mm for both weapon kinds, so about 6 mm of gouge. Only 59 and 34 clean rear rows.
3 lb acceleration against top speed (`accel_speed.py`): in-fight acceleration (cut at the first lost drive side) picks the winner 62%,
habitual drivetrain numbers nothing. Robot types (9 Dec): "full body spinner" from the wiki now splits by
its weapon text (drum, lifter, beater bar are not horizontal; `bite_diameters.py`). Plot Twist and
Chaunacops looked unlike horizontals on video but the wiki says undercutter and horizontal spinner: kept.

### 1. Cameras disagree on velocity change

Only 56% of camera pairs agree within their 90% intervals (b1+b2). The worst are Larg v Supernova,
Overhead v Ceiling: 5.6 m/s apart at 40.86 s, 7.1 at 45.15 s, 6.3 at 31.39 s, 6.5 at 5.71 s. Gaps of
several m/s look like one camera following the wrong robot or the wrong stretch of track, not noise.
Two fixes are already in b (hit-window labels from the whole-fight track, `follow_coarse`; a camera
with under 3 frames on a side stays out).

Found 6 Dec (night), from b1 and the gold set:
- **The whole-fight 720p tracks agree; the 4K hit windows do not.** At 45.15 s Supernova's velocity
  change is (-0.27, +0.32) m/s from the overhead's 720p track and (-0.24, +0.61) from the ceiling's,
  but (+7.49, -2.48) from the overhead's 4K window. Against the gold reference (b1, vector error):
  ceiling 720p track, same straight-line fit, median 0.28 m/s (9 robot-hits, none over 3 m/s); ceiling
  4K window 2.54 (3 of 11 over 3 m/s); overhead 4K window 2.55, p90 10.7 (9 of 23 over 3 m/s); contact
  resolver 1.94 (3 of 18). Not the stabiliser: the overhead was not stabilised in b1.
- **The hit fit itself also blows up**, on near-perfect positions: run offline on the overhead's 720p
  track (which the gold track only corrects in a few places), it gives Supernova 11.6 m/s at 30.18 s
  against a reference of 2.5. Cause there: one wrong position (0.7 m off its path, 30.12 s) at the end
  of the before-contact segment, which the quadratic segment extrapolates to the impact. Dropping
  frames within 0.04 s of a merged or missing frame took the overhead 720p fit's p90 error from 4.1 to
  2.4 m/s (median 1.46 to 1.30) but measured 16 robot-hits instead of 22. Suggestive, not settled.
- **Repeated frames get through on the 720p proxy**: the tracker skips a frame only when its pixels
  repeat the last one, and the proxy's compression noise defeats that, so 30 fps stretches (29.7 to
  30.6 s, about 9% of the overhead's frames) give bit-identical positions with timestamps a frame
  apart. Dropping them changed the fit's errors little (median 1.46 to 1.43).

Found 7 Dec, from c1's `windows.npz` against the gold track frame by frame:
- **The main cause is label swaps inside the 4K windows** that `follow_coarse` missed. It cut a window
  only where the robots merged, and voted only with the same camera's whole-fight track, which is often
  lost exactly there. Examples: at 40.86 s the ceiling window is swapped throughout and the overhead from
  the contact on; at 31.39 s the ceiling throughout and the overhead partway; also 5.71 and 79.28 s. The
  contact resolver's view swaps too (40.86 s: 51 of 54 robot-frames).
- **Fix (7 Dec):** `label_flips` cuts each window at every lost frame and every close pass (robots
  nearer than two radii), votes each frame against the camera's own whole-fight track and the anchor's,
  gives each stretch its majority, and lets a frame with a clear vote of its own keep it. The contact
  view gets the same check against the anchor. c2 ran it: coverage 0.50 to 0.58, median error 1.68 to
  1.25 m/s.
- **Two more causes, found on c2 and fixed (7 Dec):** `harmonize_identities`, given two cameras that
  disagree, flipped the first one on the tie, which is the overhead anchor: it undid correct labels after
  the contact at 67.54 and 79.28 s. Ties now keep the anchor. And frames where a window sees only one
  robot never voted, so a lone robot under the wrong name stayed wrong (40.86 s ceiling: the robot in
  slot 1 sat 6 cm from the anchor's robot 0). They vote now, by which reference robot they sit on.
  Offline on c1's windows all of this together: swapped robot-frames 433 to 42 of 2,725. c4 has the
  anchor tie fix only; the one-robot vote goes into the next run.
- **Hit fit rerun offline on the relabelled windows** (real gaps): against the straight-line reference,
  median vector error 1.50 to 1.36 m/s, p90 6.2 to 3.5, coverage 0.58 to 0.54. 31.39 s Larg went from
  15.7 m/s (error 17) to 2.0 (error 3). The intervals are still too narrow: coverage about 0.5 with
  correct labels.

**Result (c5, 7 Dec, with the one-robot votes):** the median gap between two cameras' velocity changes
on Larg v Supernova fell from 3.87 m/s (b1, c1) to 2.96 (c2, c4) to **0.72 m/s**. The cameras now agree;
in their own sd units they are still 2.47 apart (0.50 of pairs within 2.15 sd, target 0.90), so what is
left of problem 1 is the intervals. Gold: c5 0.50 coverage, median error 1.34 m/s (5.71 s, Larg airborne,
got worse; 31.39 s Larg went from 3.8 to 0.4 m/s off).

Why the intervals are narrow: synthetic fights cover 0.88 to 0.96 (30 trials), so the fit is honest
for independent 1 px centroid noise. Real centroid errors are larger and correlated from frame to
frame (blob shape, shadows, a spinning weapon). A robust (Student-t) segment fit, tried offline on c2's
relabelled windows, moved gold coverage only 0.54 to 0.62: not the answer on its own. On synthetic fights it
keeps coverage (dv 0.92 and 0.96 over 30 trials, against 0.88 and 0.96 before), so it is safe but weak.

Measured on c5's windows against the gold track (outside contacts, swaps excluded): centroid error
3.6 px rms on the overhead 4K windows (15 mm), 3.0 px on the ceiling (25 mm), 6.9 px on the contact
view, against the 1 px the fit assumes; frame-to-frame correlation 0.46, 0.64 and 0.20. The fit's
chi2 scaling catches the size but not the correlation: errors that drift together look like motion
to a quadratic segment. For AR(1) errors with correlation 0.5 to 0.64 a fitted velocity spreads about
1.7 to 2.1 times what independent errors give, which is about what the coverage (0.5) says. Proposal
Tested offline the same day: a segment fit with errors correlated as measured (GLS, frames 1/60 s
apart correlating 0.55) widens c5's intervals only 10% and leaves gold coverage at 0.56. Not worth a
change. The misses sit somewhere else: at the contacts the resolver could not measure through
("never resolved touching" or "no sure positions after first touch"), 5 of 13 robot-hits are covered;
at every other hit 10 of 12 (0.83, near the 0.9 asked). Either the fit or the gold reference (straight
lines 0.3 s each side of the gap) is off at those contacts; shoves of a second or more bend the
reference too. The "never resolved touching" note now says how close the two boxes came, to tell a
box that under-describes the robot (a few cm) from a contact the resolver lost.
The other failure, "no sure positions more than 0.1 s after first touch" (4 of c5's 10), had a plain
cause: each camera's hit window kept 0.25 s of approach before the robots closed in but stopped
keeping frames the moment they parted, and a hit throws them apart within a few frames. It now
keeps 0.25 s of parting too (e1 rechecks Larg v Supernova with both changes).
Synthetic push hits through the contact with this: 16 of 16 robot-hits measured, 90% intervals hold
the truth in 0.94, median error 4.4%.
e1 (Larg v Supernova, before the parting fix) gives the closest approach of the six "never resolved
touching" contacts: the boxes come within 6, 7, 9, 9 and 14 cm (27 cm once) and never within the 2 cm
called a touch. Both are spinners: the weapon reaches past the body box fitted from the silhouette, so
weapon meets body with the boxes still apart. Possible change (core, for the owner): call the touch at
the closest approach when it is a clear minimum within a weapon's reach (about 15 cm), not only under 2 cm.
e2 (same fight, with the parting fix) against the gold reference: 90% intervals hold it in 0.46 of 24
robot-hits (e1: 0.42), median vector error 1.17 m/s (e1: 1.23). The 70.79 s hit is now measured through
the contact and reads too low (0.6 and 1.1 m/s against 3.6 and 4.5): worth a look before trusting
contact fits on long shoves. Cause: the boxes came within 2 cm at 70.67 s, but Supernova keeps driving in at
a steady speed until about 70.80 s, when both fly apart; the "after" fit is still the approach. Where an audio
click exists, first touch agrees with it (13.47 s and 56.05 s: 10 to 27 ms), and a plain velocity break over
the window does worse (56.05 s: 0.19 s late), so the rule itself holds; the 70.67 s box sizes are the suspect.
The next Larg run exports the resolver's per-frame boxes (contact@ in windows.npz) to check this and the
closest-approach rule above offline (scratch scripts: eval_touch.py, breakpt.py).
e4 (9af525f) exported them. Gold: 0.46 coverage, 1.13 m/s median error (e2: 0.46, 1.17), so that commit
changed no result. The closest-approach rule would add 30.15, 40.93 and 51.92 s and move 20.25 to 20.35 s and
36.74 to 37.10 s; where an audio click exists it agrees with first touch (13.50 s; 31.39 s both 79 ms after the
click). No evidence yet that it is better: needs clicks or labels on the contacts it changes.
The 70.79 s miss is not the boxes' size: the robots really touch at 70.70 s and stay touching until
70.87 s, with the weapon exchange inside. The hit's "after" segment starts at first touch, so it fits
frames still in contact. Across e4's contacts the robots stay touching 0.13 to 0.24 s after first touch in
7 of 11 (17 sure in-contact frames inside the "after" segment at 20.25 s, 14 at 36.74 s). Done (owner's go-ahead, 7 Dec):
the impact time stays at first touch (fit_hit's t_impact, unless an audio click gives one), but the "after" fit
starts when the boxes are apart again (`after_contact`), so the velocity change covers the whole exchange.
A contact longer than 0.35 s is a shove after the hit and keeps the after fit from first touch (the synthetic
push trials are all of that kind). e4's windows refitted offline, against the hand-checked track (before the
contact to after the robots part): 7 robot-hits, median error 2.60 to 0.95 m/s, 90% intervals holding the
reference 0.29 to 0.50; 70.79 s now reads 5.0 and 5.5 m/s against 3.4 and 4.0 (was 0.6 and 1.4). Small
sample: check on the next Larg run (scratch: gold_part.py).
e5 (1e7971c) looked worse on the gold set (coverage 0.46 to 0.39, median error 1.13 to 1.42 m/s), but not
from the after-hit fit: refitted from e5's own windows with one fixed reference, parting still beats first
touch (8 to 9 robot-hits, median error 1.06 against 1.58 m/s, coverage 0.50 against 0.44). The cause was the
audio: the click finder sets the audio offset from clicks inside each hit's gap, and the gap now ran to the
parting. The offset's sd went from 9 to 17 ms and clicks moved on other hits (30.18 s gained one, 56.09 s
went from 56.046 to 56.094 s, after first touch). Clicks are now looked for up to first touch again
(`impact_window`). e6 ran before the fix was pulled and repeats e5 to the digit (the runs are
deterministic, so e5's drop was real). e7 (1944ce0): audio offset back to -68 ms (sd 8, as e4), 30.18 and
31.39 s match e4 again; median error 1.10 m/s (e4 1.13, e5 1.42), coverage 0.39 (e4 0.46). The coverage left
is all 79.28 s, where the boxes stay within 1 cm for 0.24 s after touch: Larg goes unmeasured and Supernova's
interval is too tight. Watch for slow partings on other fights before changing the rule.

d batch so far: d2 (Buzzzz-Kill v Bigheera) gives the same hits and velocity changes as b2 to the
digit; that fight had no label swaps, so the relabelling leaves a clean fight alone.
d3 (KRATOS v Tomahawk) likewise matches b3 hit for hit (within Monte Carlo noise). b3's "launch" of
Tomahawk at 84.64 s (bottom 0.00 [0.00, 0.22] m up) is gone in d3; it was no launch to begin with.
d4 (Torrent v Blue Cheese): b4's camera pairs at 34.27 s disagreed by 99 and 27 m/s; d4's worst is
6.5 m/s. d5 (Synthesis 30 v Banguela) and d6 (ARES v Synthesis 30) match b5 and b6: their hits come
out as upper limits (no change told from noise), thrown, or heard but not seen. In d5 the report
gave "measured through the contact" as the reason a robot was not measured; it now gives the reason.
d7 (Pinevictus v Silent Spring, 3 lb, one camera) measures 23 robot-hits against b7's 21, d8 (Anubis v
Red Panda) 13 against 11. The d batch is done: nothing got worse, Larg v Supernova and Torrent v Blue
Cheese got much better.
At that hit the cameras disagree by 5.7 m/s: in the 4K windows Tomahawk leaves the contact towards -x
in the overhead view and towards +x in the ceiling view, so one of them follows the wrong blob after
the hit (consistent_views leaves one out, as meant). Needs a look at the video. The raw May 2026
Ceiling calibration puts robots 0.4 m from the overhead's (3.6% in scale) and the cage-edge bump
refuses it, but the cross-check refits its pose on the robot tracks (1.7 px) and the 4K windows use
that refit, so results are not hurt. Raw files elsewhere: 0.07 to 0.17 m apart, scale within 2%.

**4K windows against the 720p tracks and the gold track (7 Dec, evening).** Checked frame by frame on e7's
`windows.npz`. Note first: `oh_gt.npz` is the 720p overhead whole-fight track with hand-checked labels (it
matches e7's 720p overhead track to 0.0 cm, repeated proxy frames included), so it tests 4K against 720p.
- **Positions now agree.** After the label fixes above, the overhead 4K windows sit 0.1 to 2 cm (median per
  hit) from the 720p track at every hit; the ceiling's sit a constant 2 to 9 cm off (its calibration, which
  does not move a velocity change), except where it still swaps (20.11, 67.54, 79.28 s; those views are
  left out of the fit already). Fitting the gold positions instead of the window's at the same frames gives
  about the same error against the reference (median 1.22 against 1.43 m/s): what is left is the fit and the
  reference, not the 4K positions. No calibration or scale difference between 4K and 720p was found.
- **Cause 1, one stray frame at the contact edge** (the hit fit blowing up, as at 30.18 s on b1's 720p track).
  45.15 s: Supernova's first frame after the contact is 0.83 m off its path (blob split as the robots part,
  marked good), and the after-hit quadratic takes it to the impact: 9.2 m/s against 0.4, and Overhead v
  Ceiling 7.6 m/s apart. Fix: `hits._spikes` predicts each frame of a segment from the others (the segment
  fit without it) and drops the worst while it misses by more than 15 cm and 5 robust sd of the rest, at most
  a third of the frames (`diagnostics["spikes"]` lists them). Leave-one-out misses on e7 run 0.7 cm median,
  4.5 cm p90. A robust scale from all the misses failed: the stray frame inflates every other frame's miss.
  A segment's last frame is predicted by extrapolation, so its miss is divided by sqrt(1 + leverage),
  leverage capped at 4: without that a fair last frame of the 56.09 s contact view went (23 cm off at
  leverage 4.4) and Larg's velocity change read 9.7 m/s against main's 6.8.
- **Cause 2, the windows' clocks.** The whole-fight sync is measured on the 720p proxies, whose frame times
  wander 0 to 40 ms from the 4K originals' through a fight (e7 overhead, per hit). The ceiling's 4K windows
  therefore run about a frame off the overhead's: e7 median 18 ms; over 380 hits of 95 n-batch fights, p10 to
  p90 -32 to +27 ms, half over a frame. `crosscal.window_lag` measures it per hit from the robots changing
  speed (constant offset per robot removed; interpolation weights so noise ripples do not pick the lag; the
  best lag must beat every lag 25 ms away by chi2 25, else none: 1 false lag in 100 straight-driving trials).
  One hit's lag scatters (per-hit lags made agreement worse), so `pipeline.sync_windows` moves each camera's
  hit views by the median over the fight. Not the contact-resolver frames: moving those too changed 8 of
  e7's 24 robot-hits by 0.6 to 8 m/s, as many worse as better (53.34 s 8.8 to 0.5 m/s error, but 16.64 s
  Larg 0.6 to 4.1, 79.28 s Supernova 0.8 to 2.8, and 56.51 s measured the 56.09 s impact a second time).
  `contact.py` pairs the cameras' frames by time (`_groups`, within half a 60 fps frame), and a one-frame
  change in the pairing moved its first touch and parting by up to 0.25 s. Next for contacts: a resolver
  whose touch and parting do not hang on which frames pair up, and a check that two hits do not take the
  same first touch.
- **Cause 3, a window following something else for a stretch** (n038 116.90 s: the overhead window lost Black
  Rose by the wall, took debris, then Kazaa Lite; overhead 11 m/s against ceiling 0.2). `pipeline.off_track`
  drops window frames more than 0.3 m (plus 0.05 s times the robot's speed, for the proxies' wandering
  clocks) from where every whole-fight track that sees the robots apart puts that robot. 4% of frames go.
- **Effect,** offline refits of the n-batch's 4K windows (overhead and ceiling, about 95 fights; scratch
  `eval_pairs.py`), camera pairs:

  | | before | + stray frames | + window clocks | + off-track frames |
  |---|---|---|---|---|
  | pairs | 344 | 342 | 346 | 320 |
  | gap median / p90 (m/s) | 0.89 / 5.75 | 0.84 / 4.02 | 0.79 / 3.81 | 0.74 / 2.89 |
  | within 2.15 sd (target 0.90) | 0.64 | 0.65 | 0.68 | 0.69 |
  | robot-hits measured | 568 | 576 | 577 | 574 |

  With the stray-frame check's extrapolation allowance (above), the last column reads 320 pairs, gap 0.74 /
  3.32 m/s, within 2.15 sd 0.68, 573 robot-hits.

  Gold (e7's windows refitted, overhead and ceiling, 1000 draws): median vector error 1.40 to 1.28 m/s, p90
  2.55 either way, coverage 0.41 either way; the overhead's own fits p90 4.49 to 2.65 m/s.
- **Left:** pairs within 2.15 sd at 0.69 means each camera's sd is about 1.4 times too small (the correlated
  centroid errors above). 53.34 s stays wrong (8.6 m/s): Larg is in the air over Supernova and its blob is
  counted as Supernova's for 10 frames; neither check can see that. Synthetic validation (30 trials) is
  unchanged to the digit: dv cover90 0.88 and 0.96, median error 1.9 and 2.0% (no stray frame is dropped
  on clean tracks, and the synthetic fights have no 4K windows); the same after the changes below.
- **End to end, Larg v Supernova against main** (a38c8c9, same data and seed; main gives e7's numbers to the
  digit): gold 23 robot-hits, inside the 90% interval 0.39 both, median vector error 1.10 main and 1.14
  branch. No robot-hit moves by more than 0.3 m/s (16.64 s Larg 0.6 to 0.8; 31.39 s Larg 0.7 to 0.4; 30.18 s
  Supernova 2.6 to 2.3). On this fight the fixes mostly change which views are used, not the result: its
  big errors (53.34 s, 13.53 s Larg, 56.09 s Larg) sit in the contact resolver and the airborne overlap.
  The gain is in the camera pairs over many fights (table above).

**Interval widths: an acceleration-drift term in the hit fit's errors (8 Dec).** Measured offline on the n
batch's stored 4K windows (overhead and ceiling, about 95 fights, the merged fixes above in place; scratch
tools `extract.py`, `analyse.py`, `diffs.py`, `reml_q.py`, `pairs.py`, `goldx.py`, `nulltest.py`).
- **What the errors look like.** Residuals about each free-motion segment's quadratic are small: 1.1 px
  median on the overhead (5.2 mm), 0.7 px on the ceiling (4.6 mm), growing with speed (0.7 to 1.6 px from
  under 0.5 m/s to 3 to 5 m/s), not with the distance to the other robot. The overhead against the ceiling on
  the same robot at the same moment (the motion cancels; robust variogram of the difference) wanders 2.5 mm
  over 33 ms, 6.3 mm over 0.13 s and 9.8 mm over 0.27 s per camera and axis, and its mean square is five
  times the robust value: smooth bends with a heavy tail, not a stationary jitter. Pair agreement: the core is
  right (0.38 of pairs within 1 sd, 0.39 expected) and the tail is not (0.80 within 3 sd, 0.99 expected). Pairs
  disagree more after the hit (each side on its own: before 0.75, after 0.60 within 2.15 sd), on bigger
  velocity changes (0.90 under 0.7 m/s, 0.51 over 2.5 m/s), on faster robots, and where the residuals are
  larger even though the chi2 scaling already widens those. Looking at the worst pairs: smooth motion whose
  acceleration changes over the 0.25 s segment (strong braking and turning after hits), which each camera,
  sampling different frames, extrapolates to the impact differently; a few single stray frames under the 15 cm
  spike floor; a few messy segments.
- **Tried and dropped.** Correlated white noise (exponential, the AR(1) idea) in a sandwich covariance, with
  the scale from the residuals: pairs within 2.15 sd 0.75 at 35 ms, 0.69 at 150 ms, 0.65 with a per-view
  restricted-likelihood correlation, and about 170 fewer resolved robot-hits each. A per-segment drift estimate
  (restricted likelihood with an EM-fitted population prior): over-covers (pairs 0.95 and 0.98), because one
  segment says too little about its own drift.
- **Fix (`hits.ACCEL_DRIFT`, `_drift_cov`).** The acceleration drifts as a random walk away from the impact,
  intensity q per axis; positions then depart from the quadratic as a twice-integrated Wiener process, which
  weighs most on frames far from the impact and on extrapolations across a long contact. `_segment_fit` and
  `_velocity_draws` add its share to the velocity's variance (`var_v`) and take the scatter it explains out of
  the white noise's chi2 scaling. The point estimate does not change. q by restricted likelihood over 2,900
  segments (white sd profiled per segment): 12 m/s^2.5 before the hit, 23 after (overhead alone 12 and 16.5,
  ceiling 16.5 and 31, so part is the ceiling's own wander). Per side, pair agreement then reads 0.93 and 0.93.
- **Effect** (offline refits; synthetic 30 trials, `roborcv validate --trials 30 [--real-noise]`):

  | | white noise only (main) | with drift |
  |---|---|---|
  | n batch camera pairs within 2.15 sd (320 pairs; target 0.90) | 0.68 | 0.93 |
  | the same, real hits only (195) | 0.62 | 0.89 |
  | n batch robot-hits fitted / resolved (of 1,714) | 823 / 573 | 823 / 248 |
  | gold (e7 windows): reference inside the 90% interval | 0.41 | 0.82 |
  | gold: median vector error, robot-hits measured | 1.29 m/s, 22 | 1.26 m/s, 22 |
  | synthetic, smooth motion and independent noise: dv cover90 (slot 0, 1) | 0.88, 0.96 | 1.00, 0.96 |
  | the same: median error, median width | 1.9%, 12% | 1.5 to 1.9%, 28% |
  | synthetic, `--real-noise`: dv cover90 (slot 0, 1) | 0.66, 0.60 | 0.90, 0.77 |
  | the same: median error, median width | 5.6%, 17% | 6.3%, 33% |

  The pairs sit a little above 0.90 as they should: the drift of the robot's own motion is shared by both
  cameras, so it widens each camera's interval (it is an error against the truth) without making them disagree.
  Synthetic fights with smooth motion now over-cover (1.00): they lack the drift every real robot has. With
  `--real-noise` (`synth.drift_path` with q 12 and 16.5, the overhead's values, and `synth.centroid_wander`,
  2.4% of the robot's length through two 0.1 s filters, which reproduces the measured wander) the old fit covers
  0.66 and 0.60, the failure seen on real fights, and the new one 0.90 and 0.77 (the 0.77 is 7 misses of 30.
  Of the 9 misses over both slots (slot 0 of seed 119 is a tenth, with no fit), 5 lie within 0.1 m/s of the interval's edge. One is seed 119's 15 ms
  contact, where slot 1 reads 0.6 m/s against a true 3.4: a tracking failure through the contact, not noise).
- **The gold reference's own limits.** The same fit run on the hand-checked positions themselves differs from
  the straight-line reference by 1.39 m/s median (p90 4.15) on these 21 robot-hits: as much as the measured
  error (1.26). A straight line over 0.3 s reads the mean velocity of that stretch, not the velocity at the
  impact, and robots brake or turn hard right after hits. So 0.82 against 0.90 is within what this reference
  can tell; against the fit on the hand-checked positions with both errors counted, 0.95 of robot-hits agree
  within 2.15 combined sd. A better reference needs velocities labelled at the impact, not 0.3 s lines.
- **The cost: fewer robot-hits resolved** (573 to 248; none lost to the fit, 823 fitted either way). The ones
  that became "consistent with no change" had velocity changes of 0.85 m/s median (p90 2.2), around the
  0.7 m/s no-hit level. They still carry their p95 as an upper limit. Two no-hit checks with a fake contact (true
  change zero): on the 4K windows' approach runs cut in the middle (short segments, near extrapolation) the old
  fit was already honest (0.92 within 2.15 sd; with drift 0.93), and on the 640x360 whole-fight tracks old 0.88,
  new 0.96 (155 robot-moments; the coarse tracks' white noise is larger and already wide). So the widening
  bites where it should: long extrapolations across contacts and hard motion after hits.
- **Left, and a proposal for the owner.** (1) The intervals are now honest but wide (median relative width 0.88
  to 1.68 on the paired robot-hits). Narrowing them honestly needs a better point estimate, which is a change to
  the fit itself, not to its errors: fit each segment by generalised least squares with this same drift
  covariance (frames near the impact count for more, the quadratic extrapolation less), or one smoother of the
  acceleration through the whole window. Offline, that is the next experiment; it changes every velocity, so it
  waits for the owner's go-ahead. (2) Some overhead 4K windows still hold repeated 30 fps frames with 60 fps
  times (1,755 of 33,454 segment frames): step speeds alternate between 0 and twice the speed. The tracker's
  repeat check misses them; drop frames whose centroid repeats the last to 0.3 px. (3) Rerun Larg v Supernova
  end to end with the drift term (not done here: the worker was running three jobs).

Next: the contacts that are not measured through (where
the gold misses are). Then the fusion question:
`hits.consistent_views` keeps the more informative camera and drops the other, which is overconfident
when there is no third camera.

### 2. Launches: arcs seen only on their way up (done 6 Dec, 50718f6; check on c1)

0476bce rejected the false 3.25 m arc at 20.1 s by requiring readings on the way up and down, and so
also lost 13.5 s, where Larg is seen at 0.7 to 0.8 m and then leaves the low cameras' view. Now an arc
seen only rising counts when it reaches 0.25 m and 4 noise sd over at least 0.05 s, its top below
2.5 m (ceiling cameras hang 2.4 to 2.6 m up), and the audio click, when confident, pins the impact
time (the flight fit now runs after the clicks).

Replayed on b1's witness tracks (the exported witness files lack wall distances; rebuilt from the
high cameras' tracks): 13.5 s gives 4.7 [4.3, 5.9] m/s and a 1.0 m top; with z1's gap 20.1 s is
still rejected. 53.3 and 56.1 s are 0.10 to 0.15 m hops seen rising and falling, unchanged by the
rule; whether they count depends on the pipeline's gate (lift detector, or 0.15 m from 2 cameras)
and the gap. Synthetic, 300 throws: 197 measured against 142, coverage 0.95, false throws 3 of 300 as
before; throws lost before their top: 110 against 3, coverage 0.95 (0.93 with the click).

Gold set check: at 20.0 and 20.5 s Larg is labelled airborne ("edge-on mid-flip"), so 20.1 s was a
real flip, only not a 3.25 m one. At 14.0 s the gold set has no Larg crop (the overhead lost it), and
at 13.0 and 13.5 s Larg is "half outside camera view": it neither confirms nor rules out the 1 m throw.
At 22.49 s Larg is "not airborne, forks on Supernova's front frame": a 1 m arc the replay finds at
22.37 s (4 readings, kept out by the gate) is doubtful.

13.5 s checked by eye on the ceiling view (`outbox/c0-overlay-larg-13s`): Larg leaves the floor right
after the hit, is against the far glass by 13.65 s, tumbles near its top at 13.9 to 14.1 s and lands
at about 14.42 s. About 0.87 s in the air (frames read 0.067 s apart) gives about 4.3 m/s and a 0.9 m
top; the fit's 4.7 [4.3, 5.9] m/s and 1.0 m hold it. The low cameras missed the landing, which would
have narrowed the interval.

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

**No-mark route (8 Dec, branch of agent a0c2a84).** `calibrate-auto` now fits a low camera from the
floor print when a high camera of the same fight fitted first (`camera.calibrate_from_print`): the
print seen top-down through the Overhead is matched (SIFT) to the low view, the pose fitted to the
matches and refined by turning the low view top-down and matching again, then the floor edges added
(the innermost strong edge, so the skirt's top or outer face is not taken). The four quarter turns are
scored by how well the print agrees (`print_agreement`), because the corner logos repeat. A low
camera's ordinary edge fit must also agree with the print (0.5 or more), which rejects fits on the
skirt's outer face (jun26 and oct26 Cage 2 SW) and a quarter-turned one (sep26pro Cage 8 Blue).
Checked by eye and committed: Cage 2 NE and SW at jun26 and oct26, NE at nov26pro, Blue at feb26;
Cage 1 Blue, NE, Red at dec26pro; Blue, Red, SW at apr26; Blue, SW at oct25; Cage 8 Blue, Red, SW.
**The checked apr26 Cage 1 NE was wrong** and is replaced: its outline sits on the floor edges, but
seen top-down its print is about 0.5 m off and turned against the Overhead's (agreement 0.19; the new
fit 0.75, camera 0.19 m higher). An outline check cannot see this for a low camera: check the print
too (`print_agreement`, or the top-down picture through both calibrations). The marked low Cage 1
fits of other events score 0.0 to 0.6 against their Overhead on a different fight's frames, where the
cameras may have turned; worth checking on their own fights.
Still open:
- **Floor-level cameras (Blue/Red at about 0.14 m).** The print matches, but `plausible_camera` wants
  0.15 m or more, so most are rejected; where one passes (jun26 Cage 2 Blue) the near floor edges are
  20 to 40 px off. They need their own height floor and a better near-field model before they help.
- **dec25 Cage 2 and 6 low cameras** (the reference fights): the print gives too few matches.
- Near-field residual: the low corner cameras' near edges can sit 10 to 20 px inside the floor at the
  image corners (jun26 SW, oct25 SW). Far field is within a few pixels.
- Accepted edge fits with no high camera to check them can still be wrong: may26 Cage 2 SW and
  may26pro Cage 2 NE (both outside the floor on one side), nov26pro Cage 2 SW (left edge on the
  skirt's outer face; agreement passed). Not committed.

### 4. Whose weapon is each tone

Each fight's weapon tones are labelled A and B; the owner is not resolved, so speed lost per hit and
spin-up times cannot yet be given per robot. Loudness, Doppler and video activity did not settle it.

Plan: the `r3-<robot>` jobs give each robot's weapon tone across its other fights
(`rpm_<Robot>.json`: `weapon.hz`, `hz_lo`, `hz_hi`, per-fight values). Match each fight's tone plateau
(in the weapon quantities' notes, e.g. "plateau 203.2 Hz") to each robot's tone, folding octaves (x2,
/2) and preferring exact matches; unresolved when both or neither match. Then put the owner in the
weapon quantities and the report, and pool speed lost per hit and spin-ups per robot in `summary`.

Archetypes now help here (7 Dec, `roborcv archetype`, from the NHRL wiki): a robot whose weapon is not a
spinner (lifter, flipper, hammer, wedge) has no weapon tone, so in its fights every tone is the other
robot's. Of the reference fights' robots only Bigheera is unknown (its wiki page says TBA).

Evidence so far: Buzzzz-Kill's tone across 4 other fights is 101 Hz [99, 103] (6072 RPM at one cycle
per turn), but its fight with Bigheera has tones at 131 and 170 Hz. Neither matches, so Bigheera's
result decides it.

7 to 8 Dec (owner asked to match tones):
- **Loudness, retried with a joint fit** (each tone's level against both robots' -20 log10(distance to the
  microphone) at once, 1 s block bootstrap): decisive in some fights, wrong in others. Against the r3 rpm
  tones: right for Synthesis 30 v Banguela (304 Hz is Banguela's), wrong for Anubis v Red Panda 451 Hz
  and Pinevictus v Silent Spring 200 Hz; several fights give strongly negative weights, which is not
  physical (the phone's gain control, and noisy robots near the mic). Doppler is not visible in the tone
  tracks. It is now computed in every fight as **evidence only** (`weapon.loudness_evidence`, a note per
  weapon, `weapons[].loudness` in summary.json), never as the owner. `roborcv_data/stats/tone_owners.py`
  scores it on fights where only one robot has a spinner (its tone is known) once enough have run.
- **Matching to rpm tones** (the plan above) is in `roborcv_data/stats/weapon_owners.py`: a fight tone
  is owned when exactly one robot's rpm tone matches (x1, x2, /2, 5% beyond its interval). First pass: 4
  of 29 tones owned (Banguela 304 Hz, Anubis 400 and 202 Hz, Torrent 228 Hz). Many fight tones match
  neither robot (Larg's rpm tone is 77 Hz, its fight with Supernova has 146 and 203 Hz). rpm jobs for
  Grim Ripper (12lb), Maximizer, Robo-Cat, Infrared and Grandeur were queued 8 Dec (`m-rpm-*`).
  Grim Ripper (12lb) came out at 126 Hz (7568 rpm-equivalent, 90%: 6889 to 7734, tone in 7 of 10 fights)
  and Grandeur at 147 Hz (8849, 8631 to 9369, 8 of 10). With them 7 of 32 fight tones are owned, among
  them Grim Ripper's in three undercutter fights (121, 245, 257 Hz). Pooled: Grim Ripper loses a median
  8% of weapon energy per hit (8 hits) and takes a median 3.9 s to reach 90% speed (4 spin-ups).
  17 more rpm jobs were queued for the robots seen most often in the n-batch (Caldera 12, Xenomorph,
  KaZaA Lite, Phenomenon, Gored, Saiko!, FTP, That's a lot of TPU, skywalker, KaZaA Eins, Spartan 30,
  maccabot, quack., Luna, Minun and Plusle, Gargantuan, Carolina Reaper). Robot names in worker jobs
  must use underscores for spaces and drop punctuation; `find_robot_fights` matches names with
  everything but letters and digits removed.
  Second rule (8 Dec): when no rpm tone decides and exactly one robot is a lifter, flipper, grabber,
  wedge or flamethrower, every tone in the fight is the other robot's. First use: 10 of 32 tones owned.
  It gave Gored a 392 Hz tone against KaZaA Lite although Gored's own tone is 139 Hz: 392 is about its
  third harmonic, so the rule and the rpm tone agree once x3 is allowed (x3 is not folded in matching
  because extra folds make chance matches).
  Only rpm tones the rpm job calls "this robot's weapon" are used now: 7 robots' results say
  "attribution uncertain" (Anubis, Bigheera, KaZaA Lite, Larg, Supernova, Tomahawk, Torrent), and the
  first pass's Anubis and Torrent owners came from those. After all 17 new rpm jobs (23 robots with a
  confident tone, 14 uncertain): 12 of 32 tones owned, among them Maximizer's (energy lost per hit median
  6% over 12 hits, 4 hits over 30%; spin-up to 90% median 2.2 s). Speeds per robot:
  `roborcv_data/stats/weapon_speeds.py`. KaZaA Lite's uncertain tone is its
  opponents' (scattered between fights), which supports the flamethrower rule.
- Harmonic folds make chance matches common: with x1, x2, /2, x3/2 and x2/3 at +-6%, a random tone
  matches about 40% of the time. Keep the folds to octaves and the tolerance tight.
- **Joint fit across all fights (7 Dec, `roborcv_data/stats/discover_tone_owners.py`, report
  `discover_tone_owners.md`).** One Bayesian mixture over all 314 fights and 453 tones at once: each robot has
  one tone (or none: archetype prior), heard at x1, x2 or /2, drifting between events; each fight tone is
  robot A's, robot B's or background; rpm tones are soft priors. Collapsed Gibbs, 4 chains. Results:
  - **The rule above is mostly chance.** With robots re-paired at random it still owns 96 of 453 tones
    (90%: 84 to 108) against 115 on the real pairings; its rpm-tone matches drop only from 87 to 62.
  - Joint fit: **38 tones owned at p > 0.9** (8%), 161 at p > 0.9 given the tone is a weapon. Shuffled
    pairings: 0 and 1 to 9. Synthetic tones from the fitted model: p in [0.9, 0.99) is right 92% of the
    time (calibrated); "given a weapon" is right 77 to 89% (the rest are background tones).
  - Several rpm-job tones disagree with the robots' own processed fights: Caldera 12 is 107 Hz in 11 of
    17 fights (rpm job 152), Synthesis 30 107 Hz (rpm 82), Maximizer 123 Hz (rpm 104), Gored 390 Hz (rpm
    139, x3). Leaving the rpm priors out gives more owners (53), not fewer.
  - Limits: chains disagree on about 5% of tones (spread > 0.5); within-event scatter of a robot's
    plateau is about 4 to 5%, so one-fight robots are never decided. More fights per robot is what helps.
  - **In the package (8 Dec): `roborcv owners [--sweeps N] [--chains K]`** (`roborcv/owners.py`) runs
    the fit over every stored fight and replaces the `weapon_owners` table (fight_id, label, robot, p,
    p_background, fitted_at). `summary` and `store.pooled_weapon` read it by default (`--owners CSV`
    overrides); `export` puts it in summary.json as `weapon_owners`. Reprocessing a fight clears its
    rows. Deterministic for a seed; one process; the worker may run it (`{"cmd": "owners"}`). Defaults
    (2 chains of 800 sweeps) took 8.3 min on one core for 419 fights and 583 tones (time grows with the
    tone count): 60 tones owned at p > 0.9, 188 given a weapon. The
    validation stays in `roborcv_data/stats/discover_tone_owners.py`, which now imports the package.
  - Open: parallel tempering for the chains; per-tone shape (spin-up time, harmonics) as extra evidence.
  - The local stats now read the joint fit, not the old rule (8 Dec): `roborcv_data/stats/owner_tables.py`
    builds the per-robot weapon table and the per-fight owners from the `weapon_owners` table, and
    `refresh.py` runs it in place of `weapon_owners.py`. Five refits are queued through the batch
    (`r1l-owners`, `r4-owners`, `s-owners`, `sl-owners`, `zz-owners`). At 446 fights: 47 tones owned at
    p > 0.9, 271 given a weapon, 102 robots. Speeds per family are still too thin to design from (8
    robots at 3 lb). A tone is whatever spins: for a geared weapon or a hammer it is likely the motor
    (Termination Shock, a 3 lb hammer, reads 25,900 rpm-equivalent: a plausible motor speed).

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

Studied 8 Dec over the n/o/p/e batches (451 fights, 1,814 heard-only hits, 41% of all hits; scripts
`roborcv_data/stats/hns_*.py`, report `discover_heard_not_seen.md`):
- **Why no velocity change:** they were never hit candidates, so no 4K window, resolver or fit ever ran.
  The video's hit finder needs both robots seen apart within 0.12 s on each side of a frame. On the
  reference camera the robots are not seen apart for a median 1.6 s around these falls: 62% sit in
  contacts over 1 s, 18% in 0.35 to 1 s, 20% in shorter ones or with the robots near but apart.
  Measured hits: 90% in contacts up to 0.35 s. Camera count (1 or 2 high) and 4K against 1080p make no
  difference; 30 lb has fewer (22% of hits against 45% at 3 and 12 lb).
- **Are they impacts:** away from video hits, sudden falls come 0.42 per second of tone with the robots
  together against 0.30 apart, so 28% [19, 36] of falls in contacts are more than the background rate
  (big falls, under 0.9 of the speed: 52% [45, 58]; 12 lb 49%, 3 lb and 30 lb indistinguishable from 0).
  Launches follow them within 3 s about as often as after measured hits (11% against 12%; contacts with no
  hit 7%). Across a long contact the robots' velocity change is no larger than across contacts with no
  hit at all: over a long shove the drive swamps any bite.
- **Done (merged into main 7 Dec):** falls inside contacts short enough for one hit window (robots seen
  apart within 0.5 s of both edges) become hit candidates before the 4K windows (`heard_candidates`), and
  go through the windows, resolver, click and fit like the video's own; the hit model is unchanged. Only
  the video's own hits set the 4K window clocks and the audio offset (the extra hits had moved them, and
  with them the video's hits). The falls left heard-only say how long the robots were not seen apart.
  `ROBORCV_HEARD_CANDIDATES=0` turns it off.
- **Reruns (5 fights, on 0.2.0, before = the switch off):** heard-only 33 to 13; robot-hits measured 28
  to 36, upper limits 29 to 53. The 22 hits found by sound: 8 robot-hits measured, 24 upper limits, one
  push, one thrown. The video's own hits do not move (2 of 62 robot-hits by over 0.1 m/s). 4K windows
  and contacts take about twice as long; a whole fight about 20% longer. Larg v Supernova gold: the
  23 old robot-hits unchanged (0.61 inside); of the 8 new ones 6 are upper limits above the reference,
  and the one measured hit (51.13 s, a 0.40 s shove fitted from first touch) reads 2.9 and 4.7 m/s against
  0.5 and 1.1: its after-hit speeds (3.8, 4.5 m/s) are well above the gold track's 0.4 to 1.2 m/s a few
  tenths later. Worth a look at the resolver's positions there before trusting shove fits.
  So a sound-found hit fitted as a shove is now kept but marked not valid (never pooled):
  `distrust_heard_shove`. Check the resolver's positions there before lifting that.
- **Grinding (owner, 7 Dec):** many of these falls are likely grinding: a fast blade rubbing a wedge or
  plate, loud and slowing the weapon, with little momentum passed. The "excess over the background rate"
  above counts grinding as well as impacts, so 28% is an upper bound on impacts. The many upper limits
  among sound-found hits and the long contacts' velocity change matching no-hit contacts both fit it.
  Tried 7 Dec (`roborcv_data/stats/grind_*.py`, 6,129 falls, 860 weapon-fights):
  - **Fall shape does not split them.** Falls at measured video hits, heard-only falls and falls with the
    robots over 0.6 m apart look the same: about half within 0.14 s, half through a silence over 0.15 s,
    median 0.86 of the speed before, no ramp before the drop (already 3% down: 4% at measured hits, 6 to
    8% heard-only, 10% apart). The 20 ms frames of a 128 ms window cannot see a ramp shorter than that.
  - **Grinding as steady drag is small.** Away from sudden falls the weapon gains 0.8 %/s [0.6, 1.1] less
    speed together than apart (paired per weapon; 3 lb 0.7 [0.2, 1.4], 12 lb 1.1 [0.7, 1.4], 30 lb 0.3
    [-0.3, 0.8]): about 1% over a typical 1.6 s contact, against about 13% for one sudden fall. The tone
    is not masked more in contact (heard 2 points more often together).
  - **Clicks are too rare to decide.** A confident click marks only 9% of clean video hits and 15% through
    contacts.
  - **What can split them:** the video, which the heard candidates now give for short contacts. A grind
    reads as consistent with no change. Compare the share of sound-found hits left unresolved against video
    hits once the worker has a few hundred (9 so far).
  - **Side finding to check:** falls with the robots apart come 0.30 per second of tone and look exactly
    like falls at hits. hit_drop reads the deepest fall from 1.2 s before to 0.6 s after a hit, so a
    chance fall gets in often. Handled for the published distribution (FINDINGS, Weapons): hit_drop at
    random moments with the robots apart gives the chance readings (881; p95 0.33 of the energy), and
    P(own < x) = P(read < x) / P(chance < x) takes them out (`roborcv_data/stats/weapon_loss*.py`).
    **Fixed at the source (8 Dec):** real drops start within -0.3 to +0.2 s of video hit times
    (`roborcv_data/stats/drop_offsets.py`), so hit_drop now searches 0.3 s each side (was -1.2 to
    +0.6 s). `scripts/redo_weapon_drops.py` recomputed the stored per-hit weapon numbers from the stored
    timelines: 430 of 5,075 readings moved. Chance readings at p95 fell from 0.33 to 0.18 of the energy;
    the published own-loss distribution barely moved (p90 0.56 both, p99 0.73 to 0.66), so the chance
    correction was doing its job. No backup of the old rows was kept: rerun the script with the previous
    weapon.py to get them back. Other results built on the old readings (bites moving the target) were
    not redone.
- Open (core, for the owner): the falls inside long contacts (62%). The only measurement there is the
  velocity jump at the fall from the resolver's in-contact positions, with the fall's audio time as the
  impact; drive forces act on both sides, and at 3 and 30 lb those falls are no more frequent than with
  the robots apart. Not started.

### 7b. Headings of small, fast or invertible robots (Torrent v Blue Cheese, nhrl_may26pro_12lb EX-f998b670)

Torrent (12 lb, about 20 px wide at 720p) had a heading in 18% of Overhead frames. Two causes:
- **One template per fight.** Its red top and grey underside look nothing alike. `headings(looks=2)` now
  learns a second template from the frames the first fits worst and keeps it only if it is a different look
  (it fits the first worse than a typical frame does); each frame takes the better one, `TrackResult.look`
  says which, and `forward_heading` learns each look's own front turn. Torrent: heading in 47% of frames,
  moving frames on a consistent heading about 240 to 700. Larg v Supernova labels: Larg's second look is
  upside down in 96% of the crops labelled so (26% of upright ones); Larg heading on 164 of 220 labelled
  crops (was 139), 98% within 20 deg (was 95%), upside down 25 crops at 96% within 20 (was 12 at 83%), but
  its upright look's front turn is now 15 deg off (was 8): fewer frames to learn it from. Supernova, Blue
  Cheese and the synthetic robots keep one look and are unchanged.
- **Motion blur at speed.** Coverage falls from 71% below 0.3 m/s to 15% above 2 m/s: at 5 to 25 s Torrent
  is a smear in its patches and no template can read it. The overlay now draws a dashed arrow along the
  travel there (fast, straight, within 1 s of a heading read, front from the nearest one; `travel_headings`):
  Torrent has an arrow in 39% of 5 to 25 s (was 4%), Blue Cheese 75% (was 53%). Drawing only: no
  measurement uses it, since a robot knocked sideways does not point where it moves. Scratch tools: dump_patches.py (track one camera, keep the heading patches), eval_heading.py,
  gold_looks.py.

### 8. Processing time (about 16 min per 12 lb fight with `--fine --contact`)

Measured 7 Dec on Larg v Supernova (c1: tracking 273 s, low cameras 258 s, 4K windows and hits 431 s).
Done the same day, none of it changes a result:
- 4K windows dealt over every process (each camera had one process, so 4 of 6 sat idle).
- The tracker's per-frame work: the largest colour difference per pixel was a slow numpy reduction
  (`max(axis=2)`, about 70 s per camera); the lighting and motion checks picked their floor samples out
  of every full frame. Same output to the bit on a 20 s clip, 24% faster at 640x360, 34% at 1280x720.
  Low cameras have the same fix.
- Floor mask, floor-area grid and the remote file's info are built once per process, not per 4K window
  (about 2 s a window).
- Low cameras' first pass (backgrounds, stabiliser, floor motion for the clock) runs beside the high
  cameras' tracking instead of after it (about a third of their work).
- The log now times the 4K windows, the contacts and the hit fits apart.
- Headings (the robot's look matched at 72 turns in every frame, about 50 s per camera per fight): the
  inverse transform is worked out only at the 11 x 11 shifts used, 2.4 times faster; headings move by
  0.007 deg at most on real video, the same frames rejected.
- Motion mask: log brightness by table lookup, the previous frame's kept from the last call (3 ms to
  1 ms a frame at 640x360).
- Foreground threshold: when every floor pixel is read (640x360), OpenCV's masked histogram counts
  them instead of copying them out (0.8 ms to 0.1 ms, twice a frame).
  With these three the tracker output is bit-identical on a 20 s clip at both sizes (headings aside),
  and the clip tracked about 40% faster (7.3 s against 12.6 s at 640x360, both beside other work).
- Low cameras' foreground (41% of their time): the gained background through a table per channel and
  OpenCV's absdiff (both 8-bit, so the same numbers), and the background's floor level worked out once.
  15 ms to 3 ms a frame.
- Cage-edge snapping blurred the whole image and took its gradient once per edge point (about 200 a
  check); now once per image. With the foreground change, a 20 s clip's low-camera passes take 13.4 s
  against 26.8 s, output bit-identical. Decoding is now most of what is left there.

One 4K window, profiled: about 15 s, of which fetching (about 6.5 MB) and decoding is about 5 s and
the tracker on 1920x1080 frames most of the rest. Left: tracking the windows at a smaller size would
cut that most, but changes the measurement (the owner keeps 4K: bring evidence first). Timings are read
from real runs as they happen, not from dedicated timing runs.

d2 (Buzzzz-Kill v Bigheera, 3347eda, sharing the laptop with a test run): tracking 513 s, low cameras
208 s, 4K windows 92 s, contacts 56 s, hit fits 55 s, audio 14 s, events 22 s; 961 s in all.
d3 (KRATOS v Tomahawk, 5 hits): 234, 115, 140, 17, 77, 5, 0 s; 589 s in all.
e1 (Larg v Supernova, 660fe8a, beside another fight): 302, 147, 123, 15, 45, 10, 10 s; 652 s (c5: 965 s).
e2 (same fight, f32caf5, beside e3): 285, 76, 133, 23, 45, 13, 14 s; 587 s. e3 (KRATOS v Tomahawk): 199, 57, 50, 12, 38, 8, 0 s; 365 s (d3: 589 s).
Hit fits: the Monte Carlo now fits all draws of a camera in one batched SVD (frames a draw leaves out get
zero weight) instead of 2,000 small fits per robot and camera. On e2's windows the whole fight's hit fits went
from 32.8 s to 4.1 s, with the same intervals within Monte Carlo noise; synthetic validation (30 trials) gives
dv coverage 0.88 and 0.96, as before.
e4 (9af525f, sharing the laptop with two tracking runs and the test suite): 221, 58, 115, 26, 60, 13, 14 s;
508 s. Hit fits read 60 s there; audio clicks take 0.7 s, so the rest is contention or process start-up: recheck
on a quiet run.
d4: 272, 115, 98, 9, 66, 9, 7 s; 576 s. d5: 484, 160, 59, 10, 48, 11, 17 s; 789 s. d6: 169, 72, 30, 7, 28,
7, 0 s; 314 s. d7: 394, 0, 72, 23, 68, 20, 43 s; 620 s. d8: 223, 0, 67, 8, 17, 7, 7 s; 330 s. Tracking (high cameras) is now the bulk everywhere.

7 Dec, profiled on W-11 (Larg v Supernova, 4 processes, beside the worker). The "hit fits" stage was mostly
the main process reading the whole audio track from its URL (20 to 45 s, network), and "events" was the
weapon-tone family search taking a median of every tone track again for every candidate (530,000 medians).
Changed, every output the same to the bit (summary, report, all 967 exported arrays, against two runs of the
old code), tests and `validate --trials 10` unchanged:
- The audio track is read on a thread while the cameras track. The tone search takes each track's median once.
- Backgrounds: per-pixel medians by an 8-bit sort (nanmedian on a knocked camera's backgrounds took 25 s
  of a low camera's 105 s first pass).
- 4K windows: the blurred background is made once per window (it was blurred again every frame), and each
  process keeps its 4K file open and seeks for the next window (about 1 s a window).
- Tracker: the grey and HSV images are not worked out twice when the light needed no correction; low
  cameras convert a frame to Lab only when a robot is measured in it.
W-11 with the old code: 170, 51, 142, 24, 52, 11, 9 s; 469 s wall. New: 164, 47, 110, 22, 3, 10, 1 s; 366 s
(beside three worker fights against one). Left, bigger changes: low cameras are decoded in full twice (first
pass, then the witness pass), about 30 s of their stage; the audio analysis (10 s) could run beside the 4K
windows; the high-camera tracking (about 165 s, the critical path) is per-frame Python and OpenCV on
640x360 frames, with full-frame Lab and HSV conversions where only robot pixels are read.

Then, also identical to the bit (W-11 against main, summary, report and all 967 arrays):
- Low cameras are decoded once. The first pass keeps each frame's foreground (bit-packed, about 3 kB) and
  the frame's colours where it is set (about 10 kB); the witness pass reads those (about 100 MB a camera,
  dropped once the witnesses are in). Low-camera stage 58 s to 16 s. The first pass does the foreground work
  instead, so with 4 processes (two first passes queued in one) the tracking stage grows a few seconds;
  with the worker's 6 processes they run beside the high cameras.
- The weapon tones and speed timelines run on a thread beside the 4K windows (audio stage 11 s to 1 s).
- Lab only at the pixels read (robot blobs), not the whole frame: OpenCV's 8-bit Lab depends on each
  pixel's value alone (checked on all 16.7 million colours at every place in a row). HSV stays whole-frame:
  the smoke count reads every floor pixel.
W-11, two runs each, 4 processes at below-normal priority beside three worker fights: main 427 and 454 s
(180/200, 58/59, 141/135, 22/29, 3/4, 11/15, 1/1 s); new 396 and 417 s (186/231, 16/16, 141/119, 32/31, 5/4,
1/1, 2/2 s). About 34 s a fight on average; tracking and contacts move by 20 to 50 s between runs with the
worker's load, so read only the low-camera and audio stages as measured savings.

### 9. Configuration matching (owner's request, 7 Dec; future, not started)

Robots change setup between fights: which weapon, a wedge or forks on the front, and what the wedge is made
of. The owner wants matchup statistics per configuration, e.g. how well a **steel wedge** does against an
undercutter compared with a **printed plastic** one. Use every source: robot pictures across fights (the
identity crops and windows), the impact sound (metal rings, plastic thuds), the wiki and BrettZone, and how
hits play out (a steel wedge deflects an undercutter; plastic gets chewed). Needs a per-fight configuration
label per robot first.

### 10. Archetype matchup statistics (7 Dec; first pass done, results local)

Fight results for every BrettZone event (8,727 fights) joined with each robot's NHRL wiki archetype. A
Bradley-Terry fit (robot strength plus an archetype-pair effect, bootstrapped) gives the win chance for two
equally strong robots. First finding: an undercutter beats an equally strong vertical about 42% of the time
(90%: 36 to 48%, 317 fights), and loses to lifters mostly by judges' decision (24 of 31 losses). Scripts and
tables are in `roborcv_data/stats/` (not committed; `UNDERCUTTER_FINDINGS.md` there). Limits: archetype is
the wiki page today, 683 robots have none, and configurations are not known (section 9). None of the
processed fights has an undercutter yet; about 120 decided undercutter-vs-vertical fights at 12 and 30 lb
are candidates for video.
Fight history across all events (8 Dec; `discover_history.md`, local): 5,839 fights and 794 forfeits from
104 tournaments (2023 to 2026). Bradley-Terry with robot strength per year, 218 tests with Benjamini-Hochberg,
every finding the same sign in both random halves of the events and with any event or busy robot dropped.
- A KO or TO loss costs about 8 points in the next fight and raises forfeits to 8.7% (1.5% after a win). A
  judges' loss costs nothing. Rest, fights that day and layoffs are confident nulls.
- A robot's first fight runs about 9 points below its later strength; that is gone after about 5 fights.
- Horizontals beat equally strong verticals 35% of the time at 3 lb, 48% at 12 lb and 50% at 30 lb.
  Undercutters against verticals: 47% at 3 lb, 36% at 12 lb (77 fights, q 0.11, suggestive only).
- Fights with a lifter end in a KO or TO 35% of the time (62% otherwise). KOs and TOs fall through the day
  (65% before noon, 51% after 21:00), even for robots on their first fight of the day; cause unknown.
- Upsets come from judges' decisions (38% of them are upsets, 26% of tap-outs). Rematches follow strength.
- Limit: 39% of 2026 entries have no weapon family, so 2026 family results describe established robots.

u1 to u6 (7 Dec): the six calibrated 12 lb undercutter-v-vertical fights (Grim Ripper, Maximizer against
Robo-Cat, Torrent, Infrared, Blue Cheese, Grandeur). Thin: 58 hits found, 17 robot-hits measured (undercutter
taken dv median 2.3 m/s, vertical 2.2). Most hits are heard but not seen, and the audio cannot tell whose
weapon is whose ("owner not resolved"). Per fight: u3 (Torrent, 26 s, tap-out) has no hits; u5 (Blue
Cheese) has 7 of 11 hits ruled pushes (contacts of 0.37 to 0.58 s); u6 crashed the tracker (fixed, cd2846f)
and its rerun u6b still measures nothing: the robots meet before their colours are learned, the Ceiling
camera is dropped (19% agreement) and Overhead loses Grandeur near both contacts. Weapon owner from audio
and colour learning for robots that meet at once are what limit these fights. Pooled with
`roborcv_data/stats/ufights.py`.

u6b looked at again (7 Dec, whole-fight colour pass; on main since d1f04cb as a fallback). What stopped it was size
more than colour: Grandeur is an open frame whose blob reads 0.4 to 0.6 m2 on the Overhead (a typical 12 lb
is 0.10, the house-bot limit 0.24), so no track was ever allowed to take it, and its colours could not be
learned either. Now `RobotTracker.learn_looks` runs before tracking on the keyframes already read for the
backgrounds: views from anywhere in the fight with two robot-sized blobs apart are sorted into two robots.
If robots of the usual size are seen apart too rarely, blobs of any size count and the tracker's size
limits follow the bigger robot. When the robots touch before the first clean frames have taught both
looks, the whole-fight looks become the reference looks (named by the clean frames before contact, off the
coloured corner zones), and `reidentify` uses the same.
- u6b Overhead, one run with the looks always on: Grandeur's blob followed in 95% of the fight (before:
  never), both robots seen alone in 26% of the fight (3%), hits found 8 (5), no "no clean frame of robot 0"
  contacts (2). Still 0 velocity changes: one camera only, and the 4K windows have too few clean frames.
  In that run the names came out swapped for the whole fight: on its corner zone Grim Ripper's blob looked
  like Grandeur's look. The votes now wait until a robot is off its corner; this is checked on the fight's
  keyframes and a synthetic fight, **not yet on a full rerun of u6b**.
- The looks always on (not only when the robots meet at once) was tried on Larg v Supernova: Overhead
  identity swaps 2 of 67 segments (8 of 77 before), but Ceiling 30 of 72 (20 of 88) with 17% of detections
  disputed (4%), and 24 velocity changes (27). So it is a fallback only, and ordinary fights track as
  before. Not understood yet: probably Ceiling views of one robot plus debris once Larg is dead.
- Cage-1-Ceiling-High at nhrl_nov26pro is still dropped in u6b (8% agreement, median 7.8 px): its
  calibration does not fit ("recalibrate this camera"), which colours cannot fix.

### 11. Driving behaviour per robot (7 to 8 Dec; first version)

`roborcv/behaviour.py` and `scripts/driving_stats.py` turn every processed fight's best high-camera track
into per-robot driving numbers (speed, share of time driving at the opponent, time near it, wall use,
cage-centre control, facing, and per hit: who drove in, run-in speed, where the opponent sat off the
front, pinned at a wall). Output `roborcv_data/stats/driving.csv` and `driving_hits.csv`. A fight won by
KO, TKO or tap-out is measured only up to the loser's last drive (`last_driven`), so a dead robot does not
read as a slow driver. First 17 fights: winners spend more time driving at the opponent (34% against 23%
of the time, higher in 13 of 15 fights). Limits: about half of each fight is clean track (contacts are
merged blobs), heading fronts are missing for many robots (undercutters worst), and the horizontal
spinners' attack angles (opponent 77 deg off the front) may be a front-finding artefact: check against
overlays before use. Done since: the export carries each fight's refitted camera
(`<fight>__<camera>.calib.yaml`, used when present), and robots lost in a merged blob get the contact
resolver's positions from the windows export (`fill_from_contacts`; initiative now known for 133 of 263
hits). At 21 fights: winners drive at the opponent more in 16 of 19. The track export now records how
each front was decided (`heading_front_info`; columns `front_from`, `front_share`, `front_peak` in
driving.csv), so fronts can be filtered by quality once fights processed on 2d81176 or later arrive.
The 77 deg was mostly a mix-up, not a front error: it pooled every hit, including those where the
opponent drove in. Taking only hits the robot initiated (8 Dec, 21 fights): verticals meet the opponent
nearly head-on (median 6 to 27 deg off the front per robot, e.g. Supernova 6 deg over 14 hits,
Pinevictus 10 over 14), horizontals at 20 to 65 deg, and Grim Ripper's three all on the same side (-25,
-54, -78), as a blade sweeping one way would. Only 10 initiated horizontal hits have a known front, so
this is a direction, not a number yet. `hit_summary` (off_front_p50, front_hit_share in driving.csv) and
the printed summary now count only hits the robot drove in. Pooled that way, winners driving in have
the opponent a median 11 deg off the front (47 hits), losers 31 deg (25 hits): winners land squarer.
Attack angles exist for 76 of 133 initiated hits. Fronts are found for 33 of 42 robot-fights (rerunning
`forward_heading` on the exports changes nothing; `roborcv_data/stats/front_diag.py` says why per robot:
Maximizer and KaZaA Lite drive both ends alike). The rest is a blank heading in the half second before
touch, when the robots are already one blob. `heading_from_contacts` fills it from the contact
resolver's box yaw (the yaw-to-front offset, often 90 deg because a box's long side is a wide robot's
width, is learned per robot and fight) but gains only 4: 25 of the 37 still missing have no contact
window at all, because the resolver works only some contacts. Resolving every contact would fill them.
A per-robot scouting report (record by method and archetype, finish times, weapon speed and energy
lost per hit, driving numbers ranked within the weight class) is `roborcv_data/stats/scout.py`
(local, 8 Dec).
At 208 fights (end of the n-batch, 8 Dec, `roborcv_data/stats/driving_compare.py`, paired inside each
fight): winners drive at the opponent more in 120 of 176 fights, spend less time at a wall in 123 of
182, hold the centre more in 120 of 179 (all p < 0.001) and start more of the hits in 93 of 146
(p 0.001). Speed gives a small edge (winner faster in about 58%, p 0.03 to 0.08), stronger in fights won
by horizontals (21 of 27). Attack angle does not separate them. (Acceleration does once it is measured only
while driving free: 63% of 438 fights, 8 Dec, `roborcv_data/stats/design_drive.md`; the old measure counted being hit.) Weapon tones owned: 89
of 304.
Opening against the rest (8 Dec, `scripts/driving_stats.py --window A B`, 237 fights): in the first 30 s
winners and losers drive alike (only driving at the opponent leads, 99 of 164, p 0.01; centre 97 of 179
and starting hits 69 of 130 do not separate). From 30 to 60 s, an equally short window, centre (81 of
126), starting hits (69 of 104) and driving at the opponent (79 of 119) all separate, so the habits open
up after the first exchanges: either the winner takes control then, or the loser is already damaged.
Weapon speed against driving (`roborcv_data/stats/weapon_driving.py`, local): the audio almost never
hears a weapon running slow (a heard tone is under 65% of full speed about 1% of the time), so throttle
control cannot be read directly. Mid-fight spin-ups with no hit just before (83) come while the robot
turns and drives away from the opponent, not at it, and the next hit is a median 8 s later. Weapon speed
and spin-up time do not predict a robot's driving style (16 and 22 robots).
Discovery round (8 Dec, local scripts and reports `roborcv_data/stats/discover_*.md`): the weapon-tone energy drop is
not a clean measure of energy delivered (see below); holding a weapon at
speed is about 80% of its battery energy (p90 pack 16.5 Wh at 12 lb, 58 Wh at 30 lb); weapons fade 2.2%
per minute and drives 11% over a fight without deciding it; big hits are rare at walls; winning habits do
not change by matchup. Energy budget retracted (8 Dec, owner's
objection checked): 73% of weapon-tone energy drops (88% of drops over 30%) come with no measurable dv on
either robot, the drop does not grow with contact time (Spearman 0.08) and tracks robot dv only weakly
(0.22). The budget assumed each hit stops the tip's normal motion (loss = impulse x tip speed); weapons
mostly deflect, which loses little. The "95% residual" is unexplained, not absorbed by armour. Feature tables now keep an unresolved dv as missing: reading it as 0 had made
"dv taken" partly a tracking-quality measure.
Energy redone on sound footing (8 Dec; `discover_energy2.md`, local). The struck robot's bulk energy in
resolved hits: 12 lb median 13 J (p90 58 J), 30 lb 15 J (p90 104 J); only 46% and 28% of hits resolve, so
the median over all hits is a few joules at most. Tone drops are not a measure of energy delivered: of 1857
sudden falls, 9% match a measured hit, about 10% happen with the robots clearly apart, and energy lost does
not predict impulse (Spearman -0.03, n 103). Angular momentum on 109 measured hits: 82% deflection-like (the
weapon loses under 3% of its speed), 14% bite-like, but 14% is also what chance pairing gives, so bites are
not confirmed as a population. If a bite is real, its hundreds of joules can only go into cutting and heat.

Traits against strength (8 Dec; `discover_strength_traits.md`, local). Bradley-Terry strength refitted
without the processed fights, 124 robots with 3+ fights left, 916 tests: nothing survives Benjamini-Hochberg
(smallest q 0.57). Leads that replicate in both halves (suggestive): at 12 lb, robots that drive briskly in
the first 30 s are stronger (rho +0.30 adjusted), but opening speed does not separate winner from loser
within a fight, so it marks a well-built robot, not a tactic; horizontals and undercutters that drive in to
start hits are stronger (rho +0.6, 18 robots), verticals show nothing. Confident nulls: run-in speed at the
hit, time pinned, worst hit taken, robot width. Limits: 2026 strengths are noisy (held-out slope 0.41), and
confirming rho 0.2 needs about 400 to 550 rated robots with processed fights.

Design loads (8 Dec; `discover_design_loads.md`, local; 317 fights, 3,292 hits; unresolved hits censored,
not 0). Impulse per hit p50 / p90 / p99: 3 lb 1.9 / 5.9 / 12 N s, 12 lb 6.5 / 23 / 47, 30 lb 14 / 49 / 97.
Worst hit per robot-fight median / p90: 3 lb 4.7 / 10.5, 12 lb 15 / 38.5, 30 lb 26 / 86 N s. At 12 lb the
risk of a failure (weapon down, drive down, immobile, finished) within 5 s of a hit doubles at about 11 N s
[6.6, 18] (2 m/s), 10% per hit at 20 to 40 N s; it follows the size of that hit, not the hit count or damage
so far. 30 lb shows no threshold yet (7 failures), 3 lb is not resolved. Flips cost more than launches
(stuck within 15 s 24% against 14%). Most failures (301 of 447) have no measured hit just before them.

Exchanges, hit by hit within robot-fight (8 Dec; `discover_exchanges.md`, local; 315 fights, 1,611 usable
hits, 583 tests with Benjamini-Hochberg). Solid: hit near a wall, a robot is launched or flipped 0.38x [0.20,
0.57] as often as in the open (q 0.07, both halves), while stop calls are not rarer. Confident nulls: being
hit side-on rather than face-on (dv ratio 0.94 [0.79, 1.12], fronts trusted in 296 of 630 robot-fights),
driving into the hit (worse 1.05x [0.77, 1.38]), and time back to driving at the opponent after a hard hit
(-0.06 s [-0.67, +0.52]). Undercutters and horizontals take their hard hits face-on (0.39x side-on, q 0.014,
partly turning in just before contact). Suggestive: facing the opponent's weapon line 1.62x worse; a lost
exchange is followed by another 59% against 52% shuffled. Matchup cells need about 3x the fights.

Failures with no hit before them (8 Dec; `discover_failures.md`, local; 420 fights, 802 tests with
Benjamini-Hochberg). 39% of the old "first failures" are not failures (robots still at the start, pauses
under 10 s, winners switching off after a KO, commentary weapon-down calls contradicted by the robot's own
tone: 16 of 46). Event probability 0.5 or more filters them (5% not lasting, against 56% below). The 460
lasting failures come at ordinary moments: no candidate cause (grinding, unseen hits, pins, contact built
up, failures while apart) beats control moments in both halves, and the rate is steady (0.27 per minute
at 3 lb, 0.43 at 12 lb, 0.44 at 30 lb). Long contacts cost only their time (12 lb per-minute ratio 1.03
[0.81, 1.33]). The 11 N s doubling above is fragile: most redos put it at 15 to 20 N s, and it vanishes
without KO and tap-out finishes. Use about 20 N s for design.

- **Turn-rate noise (8 Dec, for RoborDriveSim's gyro check):** turn rates from 0.1 s heading steps carry
  heading noise. Pinevictus's template angle against its direction of travel scatters 9.5 to 23 degrees
  (robust sd; an upper bound, since it includes side-slip), a p90 floor of 4 to 9 rad/s per 0.1 s step.
  In W-6 the template reads 6.7 rad/s p90 on runs whose path stays within 10 degrees over 0.3 s. Over
  0.5 s windows (steps summed, so frame noise no longer adds per step): beater at speed, per-fight p90
  median 2.8, max 5.1 (W-6), pooled p90 4.5, p99 7.0 rad/s; floor about 1 to 2 rad/s. Scripts
  `roborcv_data/stats/pine_turn*.py`, `pine_heading_noise.py`. The class gyro drop (3.1 against 5.3) is
  a paired difference, but noise that changes with the weapon would bias it. **Redone (8 Dec,
  `drive_gyro_net.py`):** over 0.5 s windows horizontal-axis weapons turn 0.60 rad/s [0.18, 1.03] slower
  with the weapon up (39 robot-fights; 12 lb 0.50, 30 lb 1.31 [0.50, 2.12] from 7); 0.3 s windows 0.74. But
  the heading scatters 6.5 degrees [3.6, 9.6] less with the weapon up, which makes turning read slower:
  with each condition's noise floor removed in quadrature (an over-correction) the drop is 0.23 [-0.40,
  +0.85]. FINDINGS now says 10 to 25%, not 40%.

- **Undercutters, winners against losers (8 Dec, `roborcv_data/stats/uc_compare.py`):** in FINDINGS. 189
  queued undercutter fights were moved to the front (a2uc prefix); 168 robot-fights measured. Spin-up is
  blocked at the 0.9 owner threshold (4 undercutters). The owner fit already pools a robot's pitch over
  its fights; it is honestly unsure (ColdSnap about 0.84 per fight). Done instead: each spin-up weighted by
  its owner probability (p / (1 - p_background)), 94 robot-fights, 24 robots: strong undercutters spin up
  faster (3 lb rho -0.71 [-0.89, -0.31]). Weighting by owner probability suits other per-robot weapon
  numbers too (design.py uses the 0.9 cut).

### 11b. One drive side down, from motion (7 Dec; in the pipeline since 8 Dec, 15e3d69)

`roborcv/driveside.py` and `scripts/drive_side.py` read from the exported floor tracks when a tank robot
has one drive side down and when it comes back. With one side dead the robot pivots about that wheel, so
its centroid travels on arcs of radius about half its width and never straight. The path's radius every
0.3 s is independent of heading, front and inversion (headings are too sparse to use). A 4-state HMM
(both, one side down turning either way, immobile) smoothed over the whole fight gives intervals with a
probability, first lost, recovered and seconds down. Excluded: contacts, 1 s after a hit, track flicker,
the winner's victory spins after a KO or tap-out, meltybrains and multibots. Under 20 steps of clear
travel is not judged (154 of 630 robot-fights).
Validation: synthetic tank (dies, recovers, inverted for part): no false calls in 30 seeds, onset within
0.3 s median. Commentary mentions where the robot is not pinned or in contact: 25 of 42 found (chance
control 4 of 43); comfortable KO and tap-out winners: 5 of 125 flagged. Onset is a median 9.5 s before
the mention. Only 3 recoveries are labelled, so recovery timing rests on the synthetic test. Misses: a
weakened side that still drives wide arcs, and drive loss while pinned.
Pooled (315 fights, `roborcv_data/stats/discover_drive_side.md`, local): a side goes down in 19% of
judged robot-fights (3 lb 13%, 12 lb 19%, 30 lb 24%), comes back in a third of them, and stays down to the
end in half. Robots that lose a side win 27% against 59%. Horizontal opponents take a side twice as often
as verticals (33% against 16%).
Proposed integration (not done, owner's call): in pipeline step 5, run `driveside.fight_drive` on the
reference track and add `driveside.evidence(...)` to the event evidence as a vision vote for
`drive_down`. It would let events report recoveries, which the commentary rarely gives.

### 12. New events by automatic calibration (8 Dec)

`calibrate-auto` was run on four uncalibrated events (`l-cal-*` jobs) and every overlay checked by eye.
apr26 Cage 1: Overhead, Ceiling and NE good. dec26pro Cage 1: only Overhead good; Ceiling and Blue were
reported OK but are wrong (Ceiling's far corner on the spectators, Blue's outline across the floor).
oct25 Cage 1: only Overhead fitted, a corner about 30 px off. sep26pro Cage 8: only Blue (a low camera)
fitted; Overhead found too few floor edges, so its fights cannot be processed until Overhead is marked
by hand (`calibrations/marks`). Found on
the way: the worker's local may26 Overhead and SW fits are wrong too (harmless, because the repo's
checked May 2026 calibrations win). Queued: 46 apr26 (`o*`) and 51 dec26pro (`p*`) decided 12 and 30 lb
Cage 1 fights, after the n-batch. oct25 is not queued.
The four good fits (apr26 Overhead, Ceiling, NE; dec26pro Overhead) are now in `calibrations/`, checked
by eye against the overlays in `outbox/l-cal-apr26` and `l-cal-dec26pro`. The driving metrics also take
a fight whose camera has only its exported refitted calibration (before, such fights were skipped).

Gate added: the Cage 1 cameras sit on the same mounts at every checked event (within about 0.25 m), so
a fit more than 0.6 m from the camera's usual position (median of the repo's checked calibrations of
other events, `usual_camera_center`) is rejected and the next image is tried. A camera that fails also
has an earlier run's local fit set aside (`.yaml.rejected`), so a stale bad fit is not used. On the nine
fits checked by eye tonight it keeps the four good ones and rejects the other five. It cannot help a
cage with fewer than two checked events (Cage 4, Cage 8).

Overhead at oct25 Cage 1 and sep26pro Cage 8 now fits with no marks (8 Dec). Both failed in the floor
colour, not the fit: `floor_region` read the colour from one 60 px patch. At oct25 the light falls off
across the floor, so half the floor was lost and the far edge came from a ragged mask (the camera was on
its usual mount all along; the fit was wrong). At sep26pro the patch sat on the "TOUR" logo. A high
camera that fails now gets a second pass (`uneven_light`): floor colour from a wide box, fitted as a
smooth function of position, and a line that cuts through the middle of a better edge (the house bot)
dropped. The first pass is unchanged, so every fit that worked is the same fit. oct25: camera
[2.33, -0.13, 2.56], rms 0.84 px, overlap 0.95; its floor print (octagon, corner triangles) lands within
0.07 m of where the checked apr26 calibration puts the same print (0.48 m with the old fit). sep26pro:
[2.32, -0.02, 2.38], rms 0.37 px, overlap 0.99. Neither is in `calibrations/` yet: check the overlays
first. The second pass is not for low cameras: it accepted a wrong sep26pro SW fit (left edge on the
skirt's outer face). The low oct25 and Cage 8 cameras still fail.

**3 lb Cage 2 Overheads at the 2026 events (8 Dec).** Committed after an eye
check: jun26, oct26, feb26, mar26 (`nhrl_mar26_3lb__cage2`), nov26pro. That makes 199 decided Cage 2
fights processable (jun26 41, oct26 40, feb26 44, mar26 44, nov26pro 30; the xp side events have their
own keys and are not covered). Two changes did it:
- **Pooled mount gate.** A high camera with fewer than two checked fits of its own uses the same camera
  of the other cages of its size (`cli.mount_calibrations`): the 3 lb Cage 2, 5 and 6 Overheads sit on
  the same mount. This rejected the wrong jun26 t=1s fit ([-0.01, -0.77, 1.11]) that the old code
  accepted, and the uneven-light pass then gives the right one ([1.01, -0.01, 1.10], rms 0.97 px).
  Same at jun26 Cage 5: the old median fit ([1.14, 0.68, 0.94], corners misnamed) is rejected and the
  t=1s fit ([1.22, -0.06, 1.27]) is right; committed.
- **Usual-mount pass** (`camera.calibrate_from_mount`), last for a high camera: each checked fit of the
  mount is turned onto this view and re-fitted to its edges, with the focal prior centred on that
  fit's focal length. For views whose floor colour runs into the glass. oct26 [1.00, 0.02, 1.07]
  rms 1.17 px; nov26pro [0.99, 0.00, 1.07] rms 1.02 px. Fits above 1.5 px are refused: dec26pro gave
  2.29 px with its far edge 45 px inside the floor. With three edges the position along the side
  edges rests on the focal prior (dec25: up to 0.17 m on the floor against the marked fit).
Still not calibrated: apr26, may26, may26pro (the floor's far edge sits on the image's top border, so
two edges or fewer) and dec26pro. That is 122 decided fights. Also committed from the same runs:
Cage 1 Ceiling at dec26pro (usual mount, rms 1.42) and at oct25 (rms 1.99, fitted before the 1.5 px
limit; eye check good, so kept). Queued 8 Dec ahead of the 2024 batch: 188 of these Cage 2 fights (`q2*`,
`q2b*`; the mar26 main event's id is `nhrl_mar26_3lb_`) and 43 jun26 and oct26 Cage 5 fights (`q3*`). The other four events' 115 Cage 2 fights followed
(`q2c*`) once their Overheads fitted from the floor print (35452b7).

**The other four Cage 2 Overheads (9 Dec, branch `cal-cage2-rest`), with no marks and no code change.**
Their far floor edge is on the image's top border, so they were fitted with `camera.calibrate_from_print`
against another view that shows the same floor print, then snapped to the two side edges:
- apr26 and may26 (NHRL and octagon print) against the feb26 Overhead, `min_points=15` (the plain
  floor gives few matches): [1.08, 0.00, 1.13] rms 0.79 px, agreement 0.74; [1.04, 0.01, 1.09] rms
  1.11 px, agreement 0.75. Against mar26 instead the floor moves 4 to 5 cm (median), 17 cm at most:
  the print is laid a little differently each event, so take that as the uncertainty.
- may26pro (PRO TOUR print) against nov26pro: [0.93, -0.03, 1.01] rms 1.94 px (print and edge points
  together), agreement 0.76.
- dec26pro (WORLD CHAMPS, printed only there) against its own Blue-High edge fit, which the first pass
  accepts: [1.14, 0.03, 1.14] rms 1.43 px, agreement 0.76. The Blue fitted back from this Overhead puts
  the floor within 1 cm (median; 4 cm at most) of the Blue edge fit.
Each checked top-down against its reference and by eye (outline on the side edges and the far corners).
Low cameras through these Overheads, also checked: apr26 NE, may26 Blue and SW, may26pro NE, dec26pro
Blue, NE, Red, SW. may26pro SW is not committed (its near right edge curls 50 px off at the image
corner). Not automatic yet: calibrate-auto has no reference image from another event; a stored
top-down print per floor design would make it so (proposal). All 3 lb Cage 2 2026 events now have an
Overhead: 122 more decided fights (apr26 33, may26 43, may26pro 29, dec26pro 17).

### 13. Data from 2024 to mid 2025 (8 Dec)

The matchup and exchange analyses ran out of fights (3 to 31 hits per matchup cell). `calibrate-auto` ran
on 41 cages from January 2024 to June 2025 (`a-cal-*` jobs): 34 Overhead fits passed an eye check of the
overlay and are in `calibrations/` (95d1a3d). Failed: apr24 Cage 1, mar24 Cage 4, and 3 lb Cage 2 at
mar25, may25 and june25, oct24 Cage 5, june25 Cage 6. About 1,240 decided filmed fights in the 33 passing
cages are queued (`r1*`, `r4*` 12 and 30 lb; `s*` 3 lb). Jan to Apr 2024 cameras are 1080p only (no 4K
windows); three fights were moved to the front of the queue (`a0-canary-*`) to check that before the rest.
Analysis tables, scouting reports per robot (`roborcv_data/stats/scout.py`) and the undercutter design
brief (`UNDERCUTTER_DESIGN_BRIEF.md`) rebuild from `roborcv_data/stats/refresh.py`.

### 14. Public data (8 Dec)

`scripts/publish_data.py OUT_DIR [--push]` writes the results as CSV (no sample arrays, no commentary text)
plus the guides in `docs/data/` (HOW_TO_USE, COLUMNS, FINDINGS) into a clone of the public data repository
nickylitle/roborcv-data, and with `--push` commits and pushes when anything changed. Keep
`docs/data/COLUMNS.md` in step when a column changes, and FINDINGS.md when a finding does. A Windows
scheduled task ("roborcv publish data") runs it every 3 hours from the worker's clone into
`~/roborcv_work/roborcv-data`, logging to `~/roborcv_work/publish_data.log`.

### 15. Hit intervals and stored fights (8 Dec)

The drift fix (section 1) is merged as version 0.2.0 (dd70e34). Fights processed before it keep the old,
too narrow intervals in the database and the public data until reprocessed; `fights.roborcv_version`
tells them apart. Spin change on synthetic fights covers only 0.60 and 0.80 of truths (10 trials, the
same on main before the fix): an open gap, not caused by the drift term.

## Spin energy, launch heights and the bump check (26 December 2026)

Three bugs that the function sweep (`scripts/sweep.ps1`) found:

- **The total hit energy never held any spin.** `fit_hit` never got the robots' sizes, so `ke_rot_delivered`
  was never made and `ke_total_delivered` was translation only. The size now comes from the reference
  track. An unresolved spin stays out of the total (its noise only adds), and so does one that needs more
  angular momentum than the impulse at a corner could give.
- **A launch marked its own height not valid** (`launch_height`, `ke_launch`), though the low cameras
  measure it off the floor. More than half of the stored heights were lost to this.
- **The bump check compared the floor's edges with straight lines**, while the lens bends them. On perfect
  pictures 20 of 111 high cameras got a false turn, moving the floor by up to 51 mm. It now measures against
  the edge's own direction at each point: 0 of 111.

`scripts/redo_spin_energy.py` corrects the first two in a stored database without video. The third needs the
fight processed again: 715 stored fights hold a camera that this check turned, some of them rightly.

## Which frames and which contact a hit is measured from (26 December 2026)

Four more bugs from the sweep, all in what the hit fit is given:

- **Near a wall, a millimetre of position noise cut the segment.** The rule was "closer to the wall than one frame
  ago". It is now 3 cm nearer than the robot has been (`segments.WALL_CLOSE_M`).
- **Two stray frames in a row beside the contact hid each other**: each looked fair beside the other, and the
  fit read a huge velocity. `_spikes` now also tests those two together.
- **The contact ended too early**: at a robot "seen alone again" that had not gone out of sight yet. Checked on
  99 clear knocks of a robot in sight all through such a contact (the break in its path, 5 of 14 fights): the
  old contact held about 17% of them, the new one about 80%. Many contacts then prove longer than 0.35 s, and
  those hits are no longer measured: their numbers mixed motion from before and after the impact.
- **An earlier touch in the window was used** instead of the one at the hit's own contact (`pick_touch`).

`scripts/redo_hits.py` refits stored hits from `windows.npz`. A robot is replaced only where the frames its
fit uses changed (each camera's frame counts are stored). With the old rules put back, the script changes 2%
of robots, with the new ones 28%. Synthetic fights give the same numbers before and after: they have
no walls in reach, stray frames or double contacts, so they only show that nothing else moved.

Of 13,975 hits with stored positions 4,938 changed (7,862 robot-hits): 757 became usable, 582 no longer are.
Where both robots are measured before and after (183 hits), their impulses oppose as well as before (median
0.93). Total energy, resolved robot-hits, median, 1 in 10 and 1 in 100 (J):

| | before | after |
|---|---|---|
| 3 lb | 5.3, 24, 131 | 5.4, 23, 110 |
| 12 lb | 20, 114, 530 | 22, 110, 449 |
| 30 lb | 39, 303, 1570 | 40, 310, 1590 |

## Clocks, sizes and events (26 December 2026)

The rest of the sweep's bugs that touch the data. Only the events could be corrected without video.

- **Clocks.** The search for a camera's lag stopped at 2.5 s, and some cameras run 2.6 to 3.4 s apart: four fights
  were stored at the limit. It now goes to 4 s, and a best match at the end counts as not found. On 295 stored
  two-camera fights 273 keep their lag. A camera with no clock is now left out: 16 stored fights, and 141 low
  cameras, were used as if their clock were right. The wider search loses two good clocks (nhrl_apr26_3lb W-1,
  nhrl_may26pro_12lb EX-217845360a594244).
- **Refined cameras** had an impossible covariance in 283 of 288 cases, which gave a scale uncertainty of
  1.6% (median). It is 0.5% now, near the 0.7% estimated from the floor grid.
- **Reading floor edges between pixels** was tried and taken out: better on drawn floors (0.60 to 0.44 mm),
  but on real frames a Cage 6 camera moved 13 mm and fitted worse.
- **Sizes.** Learning a far bigger robot raised the size limit for both robots, so the smaller one's track could
  take the bigger one or the house bot. Each robot's own size before the first contact now bounds it, in the 4K
  windows too. Replayed on stored sizes, not on video: the real big robots lose no clean frames.
- **Events.** One weapon heard as two tones, and one fire flickering, had counted as several votes. Names in
  marked moments and commentary, "can't spin up" and a parked house bot were misread. `scripts/redo_events.py`
  rebuilds stored events, and only where the old code gives back what is stored. Events of 0.5 or more:

| | before | after |
|---|---|---|
| weapon down | 340 | 85 |
| fire | 4,314 | 3,591 |
| immobile | 695 | 695 (121 go, 121 new) |
| unstick | 2,117 | 2,087 |
| knockout | 626 | 624 |

Weapon down now needs a second source beside the sound, so 85 is a low count, not the true number.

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
