# roborcv: notes for an AI agent working in this repo

roborcv measures NHRL fights from BrettZone video and audio: hit physics (velocity change, impulse,
energy, spin change), failure modes, robot identity, and weapon speed from sound. Every number comes
with an uncertainty distribution. Start with `README.md` (what it does, commands) and `docs/DESIGN.md`
(the measurement and uncertainty model). **Open work: `docs/STATUS.md`.** How each
problem was studied: `docs/HISTORY.md`.

## Ground rules

- **Work on your own branch and keep it local.** Do not push to `nickylitle/roborcv` unless its owner
  asks you to. To keep your changes somewhere, push them to your own fork.
- **Never commit** secrets, `roborcv_data/` (API cache, SQLite results), videos, or large outputs.
- **Video is streamed, never stored.** A temporary local copy is deleted after use.
- **BrettZone fair use:** keep the `X-API-Key: roborcv` header, let the cache in `roborcv_data/api_cache`
  answer repeat requests, never poll the live endpoints quickly, and respect robots.txt.
- **Do not start or stop `roborcv worker`.** It is a person's job runner on their own computer
  (`docs/WORKER.md`); queue jobs for it only when they tell you to.

## Setup

```
git clone https://github.com/nickylitle/roborcv && cd roborcv
bash scripts/setup.sh                  # Windows: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

The script makes a virtual environment in `.venv` (Python 3.10+; PyAV bundles FFmpeg), installs roborcv
there and runs the tests (about 3 minutes; every test should pass). Use the `.venv` Python for
everything. Personal instructions from whoever runs you go in `CLAUDE.local.md` (template:
`CLAUDE.local.md.example`), which is read after this file.

A cloud sandbox usually cannot reach BrettZone's video hosts. There you can still run the tests, the
synthetic validation and any analysis of exported results. Processing real fights needs your own
machine; an NVIDIA GPU helps a lot (video decoding).

## Common commands

```
roborcv fights nhrl_oct26_12lb                                   # list an event's fights
roborcv process nhrl_oct26_12lb W-11 --fine --contact --export out/W-11
roborcv summary --weight 12                                      # pooled numbers across stored fights
roborcv overlay nhrl_oct26_12lb W-11 --start 10 --end 20         # tracks drawn on the video
roborcv validate --trials 10                                     # synthetic fights with known truth
```

`--fine` measures hits on full-resolution windows, `--contact` resolves robots through contacts,
`--local-dir` uses videos you already have. A full fight takes about 15 minutes on a strong laptop.

## Where things are

`docs/MAP.md` has a flow chart of one fight from video to results, and the objects passed between steps.
Folders are packages: import from the package (`from roborcv.hits import fit_hit`), not from its files.

| Module | What it does |
|---|---|
| `cli.py` | The commands: arguments and printing only |
| `api.py`, `media.py` | BrettZone records; video frames and audio |
| `camera/` | `model` (Calibration, projection, lens), `fit` (from marks), `auto` (from detected edges), `floorprint` (from the floor's print), `moved` (knocked cameras) |
| `autocal.py`, `crosscal.py` | Which calibration a camera uses; cameras checked and timed against each other |
| `track/` | One camera's robot tracker: `tracker` (RobotTracker), `image` (blobs, foreground), `looks` (colours), `heading`, `result` (TrackResult) |
| `hits/` | One hit: `find` (candidates), `segments` (motion before and after), `flight` (launch arcs), `fit` (fit_hit), `model` (ViewTrack, HitResult, limits) |
| `pipeline/` | One fight end to end: `process` (the stages in order), `hitstage` (hits), `evidence` (events), and one file per check or step |
| `contact.py` | Robots resolved through a contact (oriented boxes from all views) |
| `identity.py` | Which robot is which, with the chance the names are swapped |
| `witness.py` | Low cameras: robot heights, launches |
| `weapon.py`, `audio.py` | Weapon speed timelines, speed lost per hit, spin-ups; tones |
| `impact.py` | Impact time of each hit from its click in the audio; audio-to-video offset |
| `events.py`, `driveside.py` | Failure modes and fight events from all evidence; one drive side down |
| `owners.py` | Whose weapon is each tone: one fit across all fights (`roborcv owners`) |
| `store.py`, `export.py`, `report.py` | SQLite results; export folder; text and figures |
| `ask.py`, `design.py`, `behaviour.py` | Questions, design loads and driving numbers across fights |
| `synth.py`, `validate.py` | Synthetic fights with ground truth; coverage checks |
| `worker.py` | The owner's job runner (`docs/WORKER.md`) |
| `calibrations/` | Camera calibrations per event and cage |

| To change | Open |
|---|---|
| Which moments count as hits | `hits/find.py`; those found by sound: `pipeline/heard.py` |
| Velocity change, impulse, energy or spin | `hits/fit.py`, `hits/segments.py` |
| When a number is ruled unresolved or not valid | `hits/model.py`, `_judge` in `hits/fit.py` |
| Robots swapped, lost or following the wrong thing | `_match` in `track/tracker.py`, then `identity.py`, `pipeline/checks.py` |
| Robots swapped only around a hit | `pipeline/windows.py` |
| A camera that is off or was knocked | `autocal.py`, `camera/auto.py`; knocked: `pipeline/knocks.py` |
| Launches | `hits/flight.py`, `witness.py`, `pipeline/lifts.py` |
| Weapon speed | `weapon.py`; whose weapon: `owners.py` |
| Failures, fire, knockouts | `events.py`, `pipeline/evidence.py` |
| A new stored or exported number | `store.py`, `export.py`, `docs/data/COLUMNS.md` |

## Reading results

- Each quantity has p5, p50 and p95 plus Monte Carlo samples. Quote intervals, not single numbers.
- `not valid: ...` in a note means the number is shown but never pooled.
- `unresolved` means the number is consistent with no change: read p95 as an upper limit.
- A hit's `identity_p` above 0.05 means the robot names may be swapped there.

## Accuracy as of December 2026

- **Synthetic 12 lb hits:** velocity change median error about 3%, 90% intervals about ±7%.
- **Real fights, no impact:** a moment with no hit reads 0.16 m/s median and 0.7 m/s at p90. A real
  change smaller than about 0.7 m/s cannot be told from no hit.
- **Spin change:** about 0.2 rad/s error.
- **Weapon speed from audio:** works best when one weapon tone is clear; big hits often silence the
  tone, which gives a limit rather than a value.

## Known data quirks

- **iPhone cameras:** the cage cameras are iPhone ultra-wides (about 100° field of view). They record
  60 fps but drop to 30 fps in low light or when hot, and the recording then repeats frames.
- **Low cameras are witnesses only:** they give heights and launches, not hit velocities.

## Changing things

- Keep changes small, and add a test in `tests/` for any new behaviour.
- Tests are one file per module: `tests/test_hits.py` for `hits/`.
- For anything that touches `hits/`, also run the synthetic validation and check that the 90%
  intervals still cover the truth about 90% of the time.
