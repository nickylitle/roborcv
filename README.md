# roborcv

Measures NHRL fights from BrettZone video and audio, with an uncertainty distribution on every number.

**What it measures**
- **Hit physics:** each robot's velocity change, impulse, delivered energy and spin change at every hit.
  A launched robot is measured in 3-D, with its launch speed from its heights.
- **Weapon speed from audio:** each weapon's speed through the fight, the speed it loses at each hit,
  and its spin-up times.
- **Failure modes and events:** weapon down, drive down, immobilized, fire and smoke, knockouts,
  tap-outs and unsticks.
- **Identity:** which robot is which all fight, with the chance the names are swapped at each hit.

The evidence comes from the fixed cage cameras (tracking, calibrated per event), the cage microphones
(weapon tones, impact clicks) and BrettZone itself (win method, AI key moments, announcer transcripts).
Commentary and AI moments count as weighted votes, never as ground truth.

A flow chart of one fight from video to results: [`docs/MAP.md`](docs/MAP.md). How the numbers and their
uncertainties are made: [`docs/DESIGN.md`](docs/DESIGN.md). What is open: [`docs/STATUS.md`](docs/STATUS.md).

## Set up

You need **Python 3.10 or newer** and **git**. An NVIDIA GPU is optional: it makes video decoding much
faster and is used automatically. PyAV bundles FFmpeg, so there is nothing else to install.

Windows (PowerShell):

```
git clone https://github.com/nickylitle/roborcv
cd roborcv
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

macOS or Linux:

```
git clone https://github.com/nickylitle/roborcv
cd roborcv
bash scripts/setup.sh
```

The script makes a virtual environment in `.venv`, installs roborcv there and runs the tests (a few
minutes; every test should pass). Then run `.\.venv\Scripts\roborcv` (Windows) or `.venv/bin/roborcv`,
or activate the environment first and just type `roborcv`.

## Use

```
roborcv fights nhrl_oct26_12lb                                   # list an event's fights
roborcv process nhrl_oct26_12lb W-11 --fine --contact --export out/W-11
roborcv overlay nhrl_oct26_12lb W-11 --start 10 --end 20         # tracks drawn on the video
roborcv rpm Buzzzz-Kill --weight-class 12                        # one robot's weapon speed across its fights
roborcv archetype Larg Blue_Cheese                               # weapon type from the NHRL wiki
roborcv owners                                                   # whose weapon is each tone, over all fights
roborcv summary --weight 12                                      # pooled numbers across stored fights
roborcv validate --trials 10                                     # synthetic fights with known truth
roborcv validate --trials 30 --real-noise                        # the same with drifting motion and centroids, as measured
```

- **A full fight takes about 15 minutes** on a strong laptop. `--fine` measures hits on full-resolution
  windows; `--contact` follows the robots through contacts.
- **Archetypes** (vertical spinner, drum, eggbeater, midcutter, lifter, ...) come from the "Weapon" row
  of each robot's page on the NHRL wiki (wiki.nhrl.io), else its weapon category; "unknown" when the
  page says nothing. Each answer is cached, and each processed fight's notes and `summary.json` carry them.
- **Whose weapon is each tone:** `roborcv owners` fits every stored fight at once (each robot's tone is
  about the same in all its fights) and writes owner probabilities to the `weapon_owners` table. Then
  `summary` gives energy lost per hit and spin-up times per robot, from tones it owns at p >= 0.9.
  Run it again after new fights are processed; a reprocessed fight's owners are cleared until then.
  It takes about 8 minutes on one core for 580 tones.
- **Video is streamed and never stored.** `--local-dir` uses video files you already have.
- **Results** go to `roborcv_data/` (set `ROBORCV_DATA` to move it): SQLite results, the API cache and
  saved tracks. `--export` writes one fight's results to a folder: `summary.json`, `report.txt`, the
  Monte Carlo samples and the tracks.
- **Reading a number:** each has p5, p50 and p95 plus its Monte Carlo samples. "unresolved" means it is
  consistent with no change, so read p95 as an upper limit. "not valid: ..." means it is shown but
  never pooled.

## Using it with Claude Code

Claude Code reads [`CLAUDE.md`](CLAUDE.md) by itself: ground rules, a map of the modules and how to
read results.

1. **Open the cloned folder in Claude Code, on your own computer.** In the Claude desktop app: the Code
   tab, a Local environment, Open folder. In a terminal: run `claude` in the folder.
2. **Add your own rules if you want them.** Copy `CLAUDE.local.md.example` to `CLAUDE.local.md` and edit
   it (where your changes go, your machine). Git ignores that file.
3. **Run it locally, not in the cloud.** A cloud session usually cannot reach BrettZone's video hosts.
   It can still run the tests and the synthetic validation, and analyse exported results.

A Claude chat can also run roborcv on your computer through a job runner: see
[`docs/WORKER.md`](docs/WORKER.md).

## Accuracy (December 2026)

- **Synthetic 12 lb hits:** velocity change median error about 3%, 90% intervals about ±25%
  (they held the truth in 24 of 24 robot-hits, so they may be wider than needed).
- **Real fights, no impact:** a moment with no hit reads 0.16 m/s median and 0.7 m/s at p90, so a real
  change smaller than about 0.7 m/s cannot be told from no hit.
- **Spin change:** about 0.2 rad/s error.
- **Weapon speed from audio:** works best when one weapon tone is clear. Big hits often silence the
  tone, which gives a limit rather than a value.
- **Open problems** (wide intervals on real hits, whose weapon each tone is, uncalibrated 3 lb low cameras): [`docs/STATUS.md`](docs/STATUS.md).

## Data source

BrettZone's public read-only API v2.2 (`https://brettzone.nhrl.io/brettZone/api.php`), which states that
reuse is a first-class use case. roborcv follows its fair-use notes: it identifies itself with an
`X-API-Key` header, caches all archive responses, and never polls the real-time endpoints. NHRL's raw
multi-camera footage is credited to Havoc Robotics Inc.

## Known limitations

- **Only calibrated fixed cameras are used.** Calibrations live in `calibrations/`, per event and
  cage; a camera without one is skipped and the fight's notes say so. Some 3 lb cages' low cameras are
  not calibrated yet.
- **Low cameras are witnesses:** they give heights and launches, not hit velocities.
- **A robot on top of the other** (a wedge or fork under its opponent) is not detected yet.
- **Event probabilities** use starting-guess weights until they are checked against hand-labelled
  fights.
- **The cage cameras are iPhones.** They drop from 60 to 30 fps in low light or heat and repeat frames,
  which the tracker skips.
- Slot 0 is the red (pink) corner, slot 1 the blue.
