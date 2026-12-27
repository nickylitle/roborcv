# roborcv design

**Purpose:** pull NHRL fights from BrettZone, measure what happens in them with computer vision and audio, and store every measured quantity with an honest uncertainty distribution. Focus: robot failure modes (weapon down, drive down, immobilized, fires) and hit physics (impulse, delivered energy).

**Status:** v0.1 scaffold. Everything here is validated on synthetic ground truth first, then on real footage.

## 1. Scope

**In scope**
- BrettZone fights, all weight classes (3, 12, 30 lb), all public tournaments.
- Per-fight: robot tracks, hits, hit physics with distributions, failure-mode events, weapon RPM from audio.
- Evidence from BrettZone itself: win method, judges' scorecards, AI key moments, announcer transcripts.
- Aggregates: per robot, per weight class, per weapon type.

**Out of scope (deliberately)**
- Peak force. Contact lasts about 1 ms and frames are about 16.7 ms apart, so force is not observable. Impulse is reported instead.
- Anything not on BrettZone. No live-stream scraping, no social media.
- Deep-learning detectors in v0.1. The arena is a fixed, high-contrast scene, so classical background subtraction is used first. A learned detector can be plugged into the same interface later if needed.

## 2. Data source: BrettZone API v2.2

Base URL `https://brettzone.nhrl.io/brettZone/api.php`. Read-only, public, open CORS. The API page states that reusing these endpoints is a first-class use case. Fair-use rules followed here: identify with an `X-API-Key` header (`roborcv`), cache archive data locally, never poll real-time endpoints faster than every 5 s (roborcv does not poll them at all).

Endpoints used:

| Endpoint | Used for |
|---|---|
| `/tournaments`, `/tournaments/{t}/fights` | fight index, weight class, cage, win method |
| `/tournaments/{t}/fights/{g}` | full fight payload, players, slots, timing |
| `/video-feeds/fight/{t}/{g}` | every camera recording: original, 720p, 360p, 72p URLs, `fightStartOffset` |
| `/stats/fight/{t}/{g}` | pauses, countdowns, unsticks, judges' scorecard |
| `/moments/fight/{t}/{g}` | AI key moments (knockout, fire, launch, flip, stuck, ...) |
| `/transcripts/fight/{t}/{g}` | announcer transcript in fight-clock seconds |

**Video is streamed, never kept.** PyAV opens the video URL directly and decodes as it downloads, so nothing is written to disk. A temp-file fallback exists for flaky connections; it is deleted when the fight finishes, even on error. Only extracted data is stored (a few MB per fight).

## 3. Video facts (measured 2026-12-05 on World Championships footage)

| | Original (`s3path`) | Proxy (`proxy720`) |
|---|---|---|
| Video | H.264, 3840x2160, about 60 fps, **variable frame timing** | H.264, 1280x720, 59.94 fps constant |
| Audio | AAC-LC, 48 kHz stereo, about 192 kbps | AAC-LC, 48 kHz stereo, 128 kbps |
| Size (3:48 fight, one camera) | about 940 MB | about 90 MB |
| Keyframes | about every 2 s | about every 0.5 s |

Consequences:
- **Coarse pass on the 720p proxy** (full fight, every fixed camera): tracking, hit candidates, events, audio.
- **Fine pass on the 4K original, only in short windows around hits**, using the true per-frame timestamps. The proxy's constant-rate conversion can duplicate or drop frames, which would corrupt velocities, so physics never uses proxy timing.
- Audio at 48 kHz / 192 kbps keeps weapon tones intact. Tooth-pass frequencies (hundreds of Hz to a few kHz) sit far below where AAC starts cutting.

Cameras seen so far:
- **3 lb cages (2, 3, 5, 6):** `Cage-N-Overhead-High`, `Cage-N-Red`, `Cage-N-Blue`.
- **12/30 lb cages (1, 4):** `Overhead-High`, `Ceiling-High`, `Red-High`, `Blue-High`, `NE-High`, `SW-High` (fixed), plus `MobileCam-1..4`, `SkyCam-A/B` (assumed moving) and `Program-Feed` (switched program with commentary).
- Only **fixed** cameras are used for metric measurement. Moving cameras and the program feed are used for audio and commentary only.

## 4. Pipeline

```
fetch metadata (API, cached JSON)
  -> for each fixed camera: stream 720p proxy
       -> background model -> detect -> track 2 robots -> floor-plane tracks
       -> audio: weapon-tone tracks
  -> time-sync cameras (filename start times, refined by track alignment)
  -> hit candidates (velocity jumps while robots are in contact range)
  -> for each hit, each fixed camera: stream a +-0.4 s window of the 4K original
       -> full-resolution tracking with true timestamps
  -> joint multi-camera fit per hit -> Monte Carlo distributions
  -> failure-mode events (CV + audio + AI moments + transcript claims)
  -> SQLite + per-fight report
```

## 5. Measurement model

**Coordinates.** Floor frame, metres, origin at the floor centre, x toward the red-corner side, z up. Fight time `t` is wall-clock seconds since fight start (the same convention BrettZone uses for `offset + t`).

**Calibration (per cage camera).**
1. Once per camera per event: on a reference frame, click the floor corners plus 3 to 5 points along each floor edge.
2. Fit a pinhole camera with radial distortion (k1, k2) by least squares: the corners pin the homography, the edge points pin the distortion (straight edges must map to straight lines).
   Every cage camera is an iPhone 15 Pro ultra-wide with iOS lens correction on, so k1 and k2 carry a shared prior (`LENS_IPHONE_15_PRO_ULTRAWIDE`, from the overhead fits); focal length stays free per camera. A camera that sees the floor only obliquely cannot tell distortion from pose without it.
3. The fit's residuals and Jacobian give a covariance for all calibration parameters. That covariance is sampled in the Monte Carlo.
4. Every fight: the camera's background frame is re-registered to the reference frame by feature matching on static cage structure. Cameras get bumped ("hit knocks Red camera askew" is a real AI moment), so a failed or poor re-registration drops that camera from the fight instead of silently corrupting it.

**Height correction.** A tracked blob centroid is not on the floor. Each robot gets a centroid-height prior (from its weight class), and points are projected onto the plane at that height using the calibrated camera pose. The height is sampled in the Monte Carlo, so oblique cameras correctly carry more uncertainty from it than the overhead camera does.

**Tracking.** Median background, foreground mask, connected components, two-track Kalman filter with gating. When robots touch and their blobs merge, the merged blob is split by k-means seeded from the predicted positions, and those frames get inflated measurement noise. Heading (full circle) comes from each robot's top-down look: its patch is rectified to the floor plane and matched against a template of the robot, learned from the fight, turned to every angle (`track.headings`). It is left empty where the match is not clear-cut (blurred, flipped, half hidden) and where the camera sees the robot from less than 30 degrees above the floor. After a hit the yaw rate at separation comes from a fit with constant braking (wheel scrub), before it from a constant rate. Identities come from starting corners (robots must start in their assigned corner). Each robot's reference colours come from its first clean frames. When the robots touch before those are enough, the reference colours are the ones learned before tracking from keyframes across the whole fight that show the two robots apart (`RobotTracker.learn_looks`): the video is recorded, so the analysis need not run in time order, and robots that meet at once are still seen apart later. The few clean frames before first contact then only decide which look belongs to which corner. If robots of the class's usual size are seen apart too rarely in those keyframes, one robot is far bigger than usual, and the tracker's size limits follow its measured size.

## 6. Uncertainty model

**Rule:** every measured quantity ships with a distribution (stored samples plus p5, p50, p95, mean, sd). Clock times and counts do not.

Parameters are split into two groups, because only one group averages down across cameras:

| Group | Examples | Sampled |
|---|---|---|
| **Per-view (independent)** | pixel noise, calibration parameters, camera time offset, blob-centroid bias | independently per camera |
| **Shared (common-mode)** | robot mass, yaw-inertia factor, floor dimensions, centroid height | once per draw, same value for every camera |

**Per hit, per draw:** perturb each camera's calibration and time offset, re-project its points, fit the piecewise motion model jointly to all cameras' points (weighted least squares, residual bootstrap), then apply the shared draws (mass, inertia) to get impulse and energy.

**Errors that bend the path (measured December 2026).** Each segment is a quadratic (constant acceleration) extrapolated to the impact. Two error sources bend a robot's path smoothly instead of scattering it: the acceleration itself changes over the 0.25 to 0.3 s of a segment (driving, wheel scrub, spin after a hit), and each camera's blob centroid wanders slowly with the robot's look (shadows, the weapon, the side it shows). A quadratic absorbs most of such a bend, so the residuals stay small while the extrapolated velocity is off. The fit's statistical error therefore has two parts:
- white centroid noise, at least 1 px, scaled up by the residuals' chi-squared (as before), and
- an acceleration drifting as a random walk away from the impact, intensity q per axis (`hits.ACCEL_DRIFT`): positions depart from the quadratic as a twice-integrated Wiener process, covariance q^2 (s^3 t^2 / 12 - s^4 t / 24 + s^5 / 120) for |tau| = s <= t. It weighs most on frames far from the impact and on long extrapolations across a contact. The chi-squared scaling of the white part leaves out the scatter the drift already explains.

q was measured by restricted likelihood on 2,900 free-motion segments of about 95 fights' 4K hit windows: 12 m/s^2.5 before the hit and 23 after (overhead alone 12 and 16.5, ceiling 16.5 and 31). The centroid wander on its own, from the overhead against the ceiling on the same robot (robust variogram of the difference, the robot's motion cancels), grows from 2.5 mm over 33 ms to 9.8 mm over 0.27 s per camera and axis. Independent noise with an AR(1) or exponential correlation was tried first and fixes little: the errors are not a stationary jitter but heavy-tailed bends, largest after the hit and on fast robots. Checks: two cameras' velocity changes agree within 2.15 combined sd for 0.93 of pairs (0.68 with white noise only; target 0.90, and the shared part of the drift, which pairs cannot see, puts it a little above). Synthetic fights can include both sources (`roborcv validate --real-noise`, `synth.DRIFT_Q`, `synth.WANDER_SD`).

**Multi-camera fusion, accuracy first.** Each camera also gets its own fit. If the per-camera results disagree by more than their stated errors (chi-square across cameras), the fused statistical error is scaled up by the Birge ratio `sqrt(chi2 / (N - 1))`. Agreement can shrink the interval; disagreement always widens it. Shared-parameter uncertainty is added after fusion and never averages down. Cameras whose views don't contain the hit (occlusion, out of frame) are excluded, not down-weighted to zero silently.

**Two measurements of one impulse.** In the short contact, attacker recoil and victim kick should be equal and opposite. `m_A dv_A` and `m_B dv_B` are both reported, plus their ratio, as a built-in consistency check on masses and on floor or wall contact during the hit.

**Coverage is tested, not assumed.** On synthetic fights with known truth, the 90% interval must contain the truth in about 90% of trials. Under-coverage means a missing error source and gets fixed before real data is trusted.

## 7. Per-hit quantities

| Quantity | Unit | Notes |
|---|---|---|
| `t_hit` | s | fight clock; frame-interval resolution |
| `dv_victim`, `dv_attacker` | m/s | horizontal vector and magnitude |
| `impulse` | N s | `m dv`, both robots |
| `ke_trans_delivered` | J | `0.5 m |dv|^2`: energy the hit gave the robot's motion in its own pre-hit frame (frame-independent, never negative; the ground-frame KE change is neither) |
| `ke_rot_delivered` | J | `0.5 I (d_yaw_rate)^2`, `I = k m (L^2 + W^2) / 12` with the robot's measured length and width and a wide prior on `k`. Not valid when it needs more angular momentum than the impulse at a corner could give (the heading slipped) |
| `ke_launch` | J | vertical, from airtime `T`: `m g^2 T^2 / 8` (when the robot leaves the floor) |
| `ke_total_delivered` | J | `ke_trans_delivered`, plus `ke_rot_delivered` when the spin change is resolved and valid. `ke_launch` is in it only when the flight was fitted (then it is part of the translation) |
| `momentum_ratio` | - | `m_A dv_A / m_B dv_B`, expected near 1 |
| `weapon_rpm_before/after` | rpm | from audio, when a tone is tracked |
| `weapon_energy_drop` | J | only if the robot's weapon MOI is given in `robots.yaml` |

## 8. Failure-mode events

| Event | CV / audio signal | External evidence |
|---|---|---|
| Immobilized (countdown) | no translation or rotation for > 3 s | win method KO, AI moment `knockout`/`stuck`, transcript |
| Weapon down | weapon tone disappears (audio) and weapon-region activity drops (video) | transcript ("weapon is down"), judges' weapon condition |
| Drive down (one side) | persistent rotation with little translation, or no translation under drive input | transcript ("drive is out"), judges' drive condition |
| Fire / smoke | bright saturated region lasting > 0.5 s (sparks last < 0.1 s); grey low-contrast region growing; attached to a robot track | AI moment `fire`, transcript ("smoke", "fire") |
| Launch / flip | airborne interval from overhead scale change | AI moments `launch`, `flip`, `self_right` |

Each event stores every piece of evidence separately plus a combined probability (log-likelihood-ratio sum, ratios configurable). Commentators are sometimes wrong, so a transcript claim is one weighted vote, never ground truth. The ratios start as stated guesses and get calibrated against hand labels.

**House bots and unsticks (NHRL Open Rules 2026, House Bots wiki page).** Every cage has one: Brett, Bert, Bart, Chett or Brad (60 lb bricks) in the 3 lb cages, Fluffy or Flo (about 300 lb, 24.5 x 20.5 x 11.5 in) in the big cages. Each team gets one unstick per match, requested by button box or verbally. The house bot approaches, starts slowly, gets more forceful, and generally stops within 25 s. The match does not pause, the opponent may keep attacking, and the house bot may retaliate against aggression. roborcv therefore:
- tracks the house bot as a third object (parked position at fight start, any later motion marks a house-bot interval),
- builds unstick intervals from house-bot motion, `unstickTime` in the fight stats, transcript calls ("unstick") and LED or light flashes,
- excludes house-bot contacts from robot-versus-robot hit physics,
- never counts motion while touching the house bot (or the opponent) as self-propelled, so it cannot clear an immobility.

**Prove-it period.** Recording continues 20 s after the fight, and drivers may show a working weapon and drive without contact. A weapon tone or drive motion in that window is strong evidence against "weapon down" or "drive down" at the end of the fight. Judges' Condition scores (drive 0 to 8, weapon 0 to 8, rest of bot 0 to 4), when published, are used the same way.

**Cameras move a little.** Cameras shake and get bumped, and floor graphics get covered and cut up during events, so calibration is checked against the **cage boundary** (floor-to-skirt edges and wall posts), not floor logos: every fight, and periodically within a fight, the predicted floor edges are re-snapped to the image and the camera rotation is re-fitted. A camera whose shift can't be explained this way is dropped for that stretch.

## 9. Weapon RPM from audio

Short-time spectra (about 170 ms windows, 48 kHz) of the fixed-camera audio, tonal peak picking with harmonic grouping, sub-bin interpolation for frequency. Uncertainty comes from peak width and frame-to-frame scatter. RPM = `60 f / n_teeth`; with unknown tooth count, the frequency track is stored and RPM is reported for the plausible tooth counts. Tracks are assigned to robots by correlating spin-down times with each robot's visual weapon activity.

## 10. Priors (all overridable per robot in `robots.yaml`)

| Prior | Default | Basis |
|---|---|---|
| Mass | class limit x TruncNormal(0.985, 0.012) on [0.92, 1.00] | robots are weighed before each fight and must be at or under the limit; competitive bots run close to it. **Assumption, overridable.** |
| Bonus weight | none unless flagged (walker / non-traditional locomotion) | NHRL 2026 rules |
| Yaw inertia | `k m (L^2 + W^2) / 12`, k ~ U(0.5, 1.5), L and W from the overhead silhouette | uniform plate is k = 1; real bots vary both ways. **Wide on purpose.** |
| Centroid height | U(0.25, 0.75) x class height scale | unknown per bot |
| Floor size | 8 ft (3 lb cages) or 16 ft (12/30 lb cages), sd 0.5 in | NHRL cage design page |
| Camera sync | filename start times (ms), refined by track alignment, residual sd kept | |

## 11. Storage and outputs

- `roborcv.sqlite`: fights, robots, cameras, calibrations, hits, quantities (percentiles plus 2000 float32 samples per quantity), events, evidence.
- `tracks/{fight}.npz`: floor-plane tracks per camera (small).
- Per-fight report and per-robot / per-class summaries (dark theme figures).

## 12. Validation plan

1. **Synthetic fights** rendered through realistic camera models with known physics: bias and interval coverage for every quantity.
2. **Real footage** (BrettZone, plus NHRL's published raw multi-camera fights): cross-camera consistency, momentum-ratio sanity, comparison with AI moments and transcripts.
3. **Hand labels** for a small set of fights to calibrate event probabilities.

## 13. Open items to verify on real footage

- Slot to corner mapping (assumed slot 0 = red).
- Whether `fightStartOffset` applies to all files or to one, and how the filename start times line up with it.
- Which 12/30 lb cameras are truly fixed (SkyCam assumed moving).
- Floor usable dimensions (skirts reduce the nominal 8 ft / 16 ft slightly).
