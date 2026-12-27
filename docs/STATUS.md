# roborcv status, 26 December 2026

What is open, most valuable first. Read `CLAUDE.md` first. The evidence behind each item, and everything
already tried, is in [`HISTORY.md`](HISTORY.md) under the same section number: read that section before
working on an item. The owner's standing priorities: **identity**, then hit **velocity change** with honest
intervals, spin change, **weapon speed lost per hit and spin-up times from the audio** (per robot), and
**launch speeds** from heights.

## The reference fights

Rerun these after a change that touches measurements, and compare exports with
`python scripts/batch_report.py <outbox> b1-larg-supernova ...`. Older exports are in the worker's outbox
(`b*`, then `c`, `d` and `e` batches).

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

The fits are seeded, so the same code and settings give the same numbers. Gold set: `gold/larg_supernova/`
(520 blind labels and a hand-checked overhead track, with scorers). Use it after tracker or hit changes.

## Where the numbers stand

| | value | target |
|---|---|---|
| camera pairs that agree within their 90% interval (n batch, 320 pairs) | 0.93 | 0.90 |
| gold velocity changes inside the 90% interval (Larg v Supernova) | 0.82 | 0.90 |
| gold median vector error | 1.26 m/s | the reference itself is good to about 1.4 |
| robot-hits resolved, of those fitted | 248 of 823 | more, without narrower dishonest intervals |
| synthetic spin change: truth inside the 90% interval | 0.60 and 0.80 | 0.90 |

## Open problems

### 1. Hit velocity change: honest, but wide

The cameras agree and the intervals hold. Two thirds of fitted robot-hits read "consistent with no change".
- **A better point estimate (owner's go-ahead needed, it changes every velocity):** fit each segment by
  generalised least squares with the drift covariance, or one acceleration smoother through the window.
- **Repeated 30 fps frames in some overhead 4K windows** (1,755 of 33,454): drop frames whose centroid
  repeats the last to 0.3 px.
- **Contacts not measured through** hold most gold misses. The resolver's touch and parting should not hang
  on which frames pair up, and two hits must not take the same touch.
- **Hits over 7 m/s mostly rest on one camera** (88% at 3 lb, 74% at 12 lb, 89% at 30 lb), so nothing checks
  them. With two or more cameras the 1 in 100 total energy is 41, 224 and 890 J, with all hits 110, 455 and 1,600 J.
- **Two cameras that disagree with no third:** `hits.consistent_views` keeps the more informative one. That
  is overconfident.
- **A robot in the air over the other** has its blob counted as the other's (Larg v Supernova, 53.34 s).

### 2. Launches

Working. Doubtful cases come from arcs of a few readings (section 2 of HISTORY).

### 3. Low cameras that are not calibrated

- **Floor-level cameras (Blue and Red, about 0.14 m up):** `plausible_camera` wants 0.15 m or more, and the
  near floor edges land 20 to 40 px off. They need their own height floor and a better near-field model.
- **dec25 Cage 2 and 6** (reference fights b7 and b8): the floor print gives too few matches, so those fights
  have no heights or launches. Rough marks are in HISTORY. `camera.calibrate` must first accept one unseen corner.
- Not committed because wrong: may26 Cage 2 SW, may26pro Cage 2 NE and nov26pro Cage 2 SW edge fits.

### 4. Whose weapon is each tone

`roborcv owners` fits all fights at once. At 446 fights, 47 tones are owned at p > 0.9 and 271 given that
the tone is a weapon. More fights per robot is what helps most.
- Parallel tempering for the chains (they disagree on about 5% of tones).
- Tone shape (spin-up time, harmonics) as extra evidence.
- Weight per-robot numbers by owner probability instead of cutting at 0.9 (`design.py` still cuts).

### 5. Weapon tones split by an octave

Anubis v Red Panda (400 and 201 Hz) and Synthesis 30 v Banguela (304 and 151 Hz): one weapon or two?
`weapon.timelines` never reports two tones at a harmonic ratio in one frame. If the owner fit says one weapon,
merge at the lower octave. Speed ratios do not depend on it, absolute RPM does.

### 6. Spinning robots: the blob centre is not the centre of mass

A 2 to 3 cm offset adds 0.1 to 0.4 m/s of wobble at 4 to 13 rad/s. Branch `rigid-body` (59a6a75, pushed, not
merged, written before the split into folders) fixes it on synthetic fights: coverage 46% to 92%. Before
merging: the full tests, synthetic runs with and without offset, a 1920x1080 run, and the no-impact check.

### 7. Weapon falls heard inside contacts

Falls in short contacts are now hit candidates.
- **Long contacts (62% of the falls) are not measured.** Core change, owner's call. At 3 and 30 lb these
  falls are no more frequent than with the robots apart.
- **Shoves found by sound are never pooled** (`distrust_heard_shove`) until the resolver's positions at
  51.13 s of Larg v Supernova are understood.
- **Grinding or impact?** Compare the unresolved share of sound-found hits with that of video hits.

### 7b. Headings of small, fast or invertible robots

Torrent has a heading in 47% of frames. Above 2 m/s it is a smear, and no template can read it.

### 8. Processing time

About 6 to 7 minutes for a 12 lb fight on a quiet laptop with `--fine --contact`, more beside other work.
High-camera tracking is the largest part (about 165 s of 366). Tracking 4K windows at a smaller size would
save the most after that, but it changes the measurement: bring evidence first.

### 9. Which configuration a robot ran (owner's request, not started)

Matchup statistics per weapon and front (steel wedge, printed wedge, forks). Needs a label per robot and
fight, from pictures, impact sound, the wiki and how hits play out.

### 10. Matchup statistics

First pass done (scripts and `UNDERCUTTER_FINDINGS.md` in `roborcv_data/stats/`, local). Limits: 39% of 2026
entries have no weapon family, and setups are unknown (item 9).

### 11. Driving behaviour

`behaviour.py` and `scripts/driving_stats.py`. 25 of 37 missing attack angles have no contact window, because
the resolver works only some contacts: resolving every contact would fill them.

### 11b. One drive side down

In the pipeline. It misses a weakened side that still drives wide arcs, and drive loss while pinned. Only 3
recoveries are labelled.

### 12. Calibrating new events

`calibrate-auto` works where the floor edges show.
- Overheads of the four 3 lb Cage 2 events whose far edge is on the image border were fitted by hand from
  another event's floor print. A stored top-down print per floor design would make it automatic (proposal).
- A cage with fewer than two checked events has no mount to check a fit against (Cage 4, Cage 8).

### 13. Data from 2024 to mid 2025

34 cages calibrated and their fights queued. Failed: apr24 Cage 1, mar24 Cage 4, oct24 Cage 5, june25 Cage 6,
and 3 lb Cage 2 at mar25, may25 and june25.

### 14. Public data

`scripts/publish_data.py OUT_DIR [--push]` writes CSVs and the guides in `docs/data/`. Keep `COLUMNS.md` and
`FINDINGS.md` there in step with changes. **The scheduled upload is off and the large data release is paused
(owner, December 2026): do not restart either without being asked.**

### 15. Stored fights and spin intervals

- Fights processed before 0.2.0 keep too narrow intervals until reprocessed (`fights.roborcv_version`).
- Spin change covers only 0.60 and 0.80 of synthetic truths (10 trials). Cause unknown.
- **715 fights hold a camera turned by the old bump check** (fixed 26 December 2026), some of them wrongly, by up
  to 51 mm on the floor. Only processing them again corrects their positions (7 to 15 minutes each).
- **Hits with a throw measured in 3-D (139) and those of 223 hits without a stored calibration** keep their old
  frames and contact (HISTORY, "Which frames and which contact"). Processing the fight again corrects them.
- **49 fights gave wrong numbers for reasons only their video can correct** (HISTORY, "Clocks, sizes and events"):
  camera clocks, a track on the bigger robot, names, crashes. The owner has the list. Do not process
  nhrl_apr26_3lb W-1 or nhrl_may26pro_12lb EX-217845360a594244 again: their good second camera would be dropped.
- **The exports in the outbox still hold the hits and events from before the December corrections.** Before the
  driving tables or the public data are made again, write each newest export again with `roborcv export` (no
  video). Three InT⌀lerance fights (nhrl_sep24_3lb) have no export at all.
- **`nhrl_nov26pro_30lb` EX-bb9fc35020b84e78 has a bad ceiling calibration**: its robots measure 5 to 15 m2 there.
- **Fire seen by one camera alone counts as probability 0.5**, so counting events of 0.5 or more overstates fires.
- **Where a robot vanished** is taken from its last clean frame, not the tracker's own hold position.
- The public data still has total energies without spin and the hits before that fix, until the next publish.

### 16. 3 lb bite depth

About 11 mm of reach and 6 mm of gouge in 1 event in 100. To be checked against measured gouges.

## For the bug sweep

`scripts/sweep.ps1` has a fresh AI check every few functions and write tests, in its own copy of the repo. It
reports and fixes nothing. Its reports still need checking before anything is changed.

Seen while reorganizing (26 Dec) and left alone, so the move changes no number:

1. `camera/moved.py`, `reregister`: `best_R` is assigned and never used. Leftover, or a rotation that should
   have been applied?
2. `camera.backproject` gives a point behind the camera, not NaN, for a pixel above the horizon. Do all
   callers guard against it?
3. `events.py:249`: `dt` is assigned and never used.
4. `BrettZone.moments` and `.transcript` return None on any error, so a network failure looks like "no
   transcript".
5. Unused imports: `identity.py`, `store.py`, `synth.py`, `camera/auto.py`.
