# How roborcv works

## One fight, start to finish

`roborcv process` (`cli.cmd_process`) finds the videos and calibrations, then calls `pipeline.process_fight`.

```mermaid
flowchart TD
    BZ["BrettZone: videos, match record, commentary<br/>api.py, media.py"] --> SRC
    CAL["Calibrations: checked in the repo, else fitted<br/>autocal.py, camera/"] --> SRC
    SRC["Cameras of one fight<br/>pipeline.CameraSource"] --> TRACK

    subgraph PF["pipeline.process_fight (pipeline/process.py), sharing one FightRun"]
        TRACK["1. Track both robots in each high camera<br/>pipeline/tracking.py, track/"]
        TRACK --> CHECK["2. Cameras on one clock, one set of names<br/>pipeline/checks.py, crosscal.py, identity.py"]
        CHECK --> LOW["3. Low cameras: heights, lifts<br/>witness.py, pipeline/lifts.py"]
        LOW --> FRONT["4. Which end is each robot's front<br/>pipeline/heading.py"]
        FRONT --> FIND["5. Find hits, seen and heard<br/>hits/find.py, pipeline/heard.py"]
        FIND --> FINE["6. Track again in 4K around each hit<br/>pipeline/windows.py"]
        FINE --> CONTACT["7. Follow both robots through the contact<br/>contact.py, pipeline/through.py"]
        CONTACT --> CLICK["8. Time the impact from its click<br/>impact.py"]
        CLICK --> FIT["9. Fit velocity change, impulse, energy, spin<br/>hits/fit.py"]
        FIT --> WEAPON["10. Weapon speed, and speed lost per hit<br/>weapon.py, audio.py"]
        WEAPON --> EVENTS["11. Failures and events from all evidence<br/>pipeline/evidence.py, events.py, driveside.py"]
    end

    EVENTS --> OUT["FightResult"]
    OUT --> DB[("SQLite results<br/>store.py")]
    OUT --> FILES["Export folder: summary, report, samples, tracks<br/>export.py, report.py"]
    DB --> ACROSS["Across fights: owners.py, ask.py, design.py, behaviour.py"]
```

Steps 5 to 9 are `pipeline/hitstage.py`. Without `--fine` step 6 is skipped, and without `--contact` step 7 is.

## What passes between the steps

| Object | Defined in | What it holds |
|---|---|---|
| `FightRecord` | `api.py` | names, result, recordings, commentary |
| `Calibration` | `camera/model.py` | one camera: pixels to floor metres, with its uncertainty |
| `TrackResult` | `track/result.py` | one camera, per frame: both robots' pixels, heading, colours |
| `ViewTrack` | `hits/model.py` | one robot in one camera around one hit |
| `HitResult` | `hits/model.py` | one hit: a `Quantity` per number, and diagnostics |
| `Quantity` | `uncertainty.py` | one number as Monte Carlo samples |
| `Evidence`, `Event` | `events.py` | one vote, and the event the votes add up to |
| `FightRun` | `pipeline/model.py` | what the steps share while a fight runs |
| `FightResult` | `pipeline/model.py` | everything measured in one fight |

## Conventions

- **Slots:** arrays with an axis of 2 hold both robots. Slot 0 is the red (pink) corner, slot 1 the blue.
- **Units:** metres, seconds, radians, kg. Pixels are (x, y). Floor positions have their origin at the cage
  centre.
- **Time:** seconds after the fight starts, on the reference camera's clock.
- **NaN** means not seen or not measured, never zero.
