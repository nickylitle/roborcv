# roborcv: notes for an AI agent working in this repo

roborcv measures NHRL fights from BrettZone video and audio: hit physics (velocity change, impulse,
energy, spin change), failure modes, robot identity, and weapon speed from sound. Every number comes
with an uncertainty distribution. Start with `README.md` (what it does, commands) and `docs/DESIGN.md`
(the measurement and uncertainty model). **Current state and open work: `docs/STATUS.md`.**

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

| Module | What it does |
|---|---|
| `pipeline.py` | One fight end to end: cameras, tracking, hits, events, audio |
| `track.py` | Per-camera robot tracker; skips repeated frames |
| `hits.py` | Hit fit: Monte Carlo velocity change, impulse, energy, spin, launches |
| `contact.py` | Robots resolved through a contact (oriented boxes from all views) |
| `identity.py` | Which robot is which, with the chance the names are swapped |
| `witness.py` | Low cameras: robot heights, launches |
| `camera.py` | Calibration, projection, lens model |
| `weapon.py`, `audio.py` | Weapon speed timelines, speed lost per hit, spin-ups; tones |
| `impact.py` | Impact time of each hit from its click in the audio; audio-to-video offset |
| `events.py` | Failure modes and fight events from all evidence |
| `driveside.py` | One drive side down and back up, from the robot's path |
| `owners.py` | Whose weapon is each tone: one fit across all fights (`roborcv owners`) |
| `store.py`, `ask.py` | SQLite results; questions across fights |
| `synth.py`, `validate.py` | Synthetic fights with ground truth; coverage checks |
| `calibrations/` | Camera calibrations per event and cage |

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
- For anything that touches `hits.py`, also run the synthetic validation and check that the 90%
  intervals still cover the truth about 90% of the time.
