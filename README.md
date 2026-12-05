# roborcv

Computer-vision and audio measurement of NHRL fights from BrettZone, with an uncertainty distribution on every measured number.

**What it measures**
- **Failure modes:** weapon down, drive down, immobilized, fire and smoke, plus knockouts, tap-outs and unsticks.
- **Hit physics:** velocity change, impulse and delivered kinetic energy for both robots, each as a Monte Carlo distribution (p5, p50, p95, and stored samples).
- **Weapon speed from audio:** tone tracking of the weapon's tooth-pass frequency and harmonics.

**Where the evidence comes from:** fixed cage cameras (tracking), cage microphones (weapon tones), and BrettZone itself (win method, judges' scorecards, AI key moments, announcer transcripts). Commentary and AI moments count as weighted votes, never as ground truth.

See [`docs/DESIGN.md`](docs/DESIGN.md) for the measurement and uncertainty model.

## Install

```
pip install -e .            # Python 3.10+; PyAV bundles FFmpeg, nothing else to install
pip install -e .[dev]       # adds pytest
```

## Use

```
roborcv fights nhrl_oct26_12lb                                  # list fights
roborcv calibrate nhrl_oct26_12lb W-11 Cage-1-Ceiling-High      # once per camera per event: click floor corners and edges
roborcv process nhrl_oct26_12lb W-11                            # stream, track, measure, store
roborcv summary --weight 12                                     # failure rates and energy distributions
roborcv validate --trials 30                                    # synthetic ground-truth coverage test
```

- **Video is streamed and never stored.** `--local-dir` uses files you already downloaded instead.
- Results go to `roborcv_data/roborcv.sqlite` (tables `fights`, `hits`, `quantities`, `events`, `tones`). Each quantity row carries p2.5, p5, p50, p95, p97.5, mean, sd and 2000 float32 Monte Carlo samples.
- Optional `robots.yaml` with known masses, weapon MOI and tooth counts tightens the distributions (see `roborcv/config.py: RobotSpec`).

## Data source

BrettZone's public read-only API v2.2 (`https://brettzone.nhrl.io/brettZone/api.php`), which states that reuse is a first-class use case. roborcv follows its fair-use notes: it identifies itself with an `X-API-Key` header, caches all archive responses, and never polls the real-time endpoints. NHRL's raw multi-camera footage is credited to Havoc Robotics Inc.

## Validation status (v0.1)

**Synthetic fights with known physics** (3 cameras, 960x540, random hits, 37 trials):

| Quantity | 90% interval coverage | Median error | Median interval width |
|---|---|---|---|
| dv (each robot) | 0.86 to 0.97 | 2.2 to 2.6% | 19% |
| impulse | 0.86 to 0.97 | 2.5 to 3.0% | 19.5% |
| delivered translational KE | 0.86 to 0.89 | 6.8 to 8.7% | 64 to 72% |
| momentum ratio (expect 1) | 0.92 | 3.1% | 24% |

With 37 trials, coverage between about 0.82 and 0.98 is consistent with an honest 90% interval.

**Real footage (BrettZone, Oct 2026, Larg v Supernova, 12 lb):**
- Cage 1 Ceiling-High camera calibrated from automatically detected floor edges (1.4 px fit).
- Weapon tone family (~201 Hz plus harmonics) tracked through the fight; last sustained at 86.6 s, matching the commentators' "it's given up the ghost" at 84 s.
- Single-camera tracking works for most of the fight. Hits where a robot is launched produce impossible floor speeds and are flagged invalid automatically.

## Known limitations

- Only calibrated fixed cameras are used for measurement. Cameras that see fewer than 3 floor corners need help (see roadmap).
- **Airborne robots:** floor-plane physics is meaningless while a robot is in the air. Those hits are flagged and excluded from aggregates.
- Hit physics on 720p proxies uses their constant-rate timestamps. The 4K fine pass with true timestamps is designed but not wired in yet.
- Event probabilities use starting-guess weights. They need calibrating against hand-labelled fights.
- Slot 0 = red (pink) corner, slot 1 = blue, verified from announcer transcripts in 6 of 6 fights checked.

## Roadmap

1. 4K fine pass around hits (true timestamps, 3x resolution).
2. Auto-calibrate secondary cameras from robot tracks seen by an already calibrated camera.
3. Multi-camera triangulation: launch heights and vertical launch energy.
4. Estimate each camera's rolling-shutter readout from multi-camera hits (shrinks a current error term).
5. Hand-label 20 to 30 fights to calibrate the event probabilities.
