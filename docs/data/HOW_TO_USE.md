# How to use this data

Plain CSV files, one table per file, UTF-8, comma separated, first row is the header. Empty cells and `nan` are
missing values (not zero). Every file joins on `fight_id`; hit-level files also join on `hit_id`.
Column meanings and units are in [COLUMNS.md](COLUMNS.md). What the data has shown so far is in
[FINDINGS.md](FINDINGS.md).

## The six rules that keep you out of trouble

1. **Quote intervals, not medians.** Each measured number has `p5`, `p50` and `p95`: a 90% interval
   with its median. Two robots whose intervals overlap heavily are not shown to differ.
2. **Drop invalid numbers before pooling.** A `notes` cell containing `not valid` means the number is
   shown for reference only. A hit with `valid` = 0 should not be pooled.
3. **`unresolved` is an upper limit, not a zero.** The robot's change was too small to tell from no
   change. Read `p95` as "at most this much". Treating it as 0 biases averages down; dropping it biases
   them up. If you need one number, use a censored method or report both.
4. **Small velocity changes are noise.** A moment with no hit reads 0.16 m/s median and 0.7 m/s at p90.
   A `dv` under about 0.7 m/s cannot be told from no hit.
5. **Check `identity_p`.** Above 0.05, the two robot names may be swapped at that hit. Drop those rows
   for anything per robot.
6. **Compare within fights where you can.** Robots, events and cages differ a lot. A winner against a
   loser in the same fight is a much fairer comparison than one robot's average against another's.

## Loading it

Python with pandas:

```python
import pandas as pd

base = "https://raw.githubusercontent.com/nickylitle/roborcv-data/main/"
fights = pd.read_csv(base + "fights.csv")
hits = pd.read_csv(base + "robot_hits.csv")

# usable hits only: valid, names trusted, not marked invalid
ok = hits[(hits.valid == 1)
          & (hits.identity_p.fillna(0) <= 0.05)
          & ~hits.notes.fillna("").str.contains("not valid")]
```

Excel or Google Sheets: download the file and open it, or in Sheets use
`=IMPORTDATA("https://raw.githubusercontent.com/nickylitle/roborcv-data/main/fights.csv")`.
`quantities.csv` is about 8 MB, so use `robot_hits.csv` in a spreadsheet.

## Common questions and where to look

| Question | File | How |
|---|---|---|
| How hard do 12 lb robots get hit? | `robot_hits.csv` + `fights.csv` | join on `fight_id`, keep `weight_lb` 12, look at `impulse_p50` and `dv_p50` |
| How hard does robot X hit? | `robot_hits.csv` | rows where `robot` is the **opponent** of X in that fight (the struck robot carries the numbers) |
| Worst hit a part has to survive | `robot_hits.csv` | per robot per fight, the largest `impulse_p50`; then take the 90th percentile across fights |
| How often does a weapon or drive fail? | `events.csv` | `kind` = `weapon_down`, `drive_down`, `immobile`; keep `probability` >= 0.5 |
| Does a drive side come back? | `drive_side.csv` | `first_lost_s` and `recovered_s`; `down` lists every interval |
| How does robot X drive? | `driving.csv` | its rows; compare with the weight class |
| Who starts the hits, from which angle? | `driving_hits.csv` | `initiator` 1, `off_front_deg` |
| How fast is a weapon? | `weapons.csv` + `weapon_owners.csv` | join on `fight_id` and `label`; keep owner `p` >= 0.8 |
| How long does a weapon take to spin up? | `spinups.csv` | `t90_p50_s` (with `t90_p5_s` and `t90_p95_s`) |

## Things to know before you draw conclusions

- **Robot names** are as BrettZone lists them in `fights.csv`. In hit and event files, `robot` is a key
  made from the name (lower case, no spaces): `KaZaA Lite` becomes `kazaalite`.
- **Robot masses are assumed**, not weighed: 98.5% of the weight limit (92 to 100%) unless known. Impulse
  and energy scale with it; velocity change does not.
- **Which camera** a number came from is in `hits.csv` (`cameras`). Most numbers come from the overhead
  camera. Low cameras only give heights and launches.
- **Heard, not seen.** Many hits are found from the audio but have no measured velocity change (see the
  `flags` column). They count as hits, not as zero-size hits.
- **Weapon tones** are labelled `A`, `B` per fight in the order heard, not by robot. Use
  `weapon_owners.csv` to say whose weapon a tone is. A tone may be an octave off the true speed; the
  `rpm_equivalent` assumes one sound cycle per turn.
- **Events** combine vision, audio, BrettZone moments and commentary. `sources` says which. Commentary
  "weapon down" calls are wrong about a third of the time when the tone is checked, so weight them low.
- **Driving numbers stop** at the loser's last drive in a KO, TKO or tap-out, so a dead robot does not
  read as a slow driver.
- **Intervals widened in version 0.2.0** (December 2026). Fights with `roborcv_version` 0.1.0 in
  `fights.csv` have velocity intervals that are too narrow (camera pairs agreed 68% of the time against
  a 90% target; 0.2.0 reaches 93%). Their medians are the same. Prefer 0.2.0 fights for anything that
  uses the interval width, or widen the older ones by about 2x.
- **Fights are added continuously.** Counts and findings change as more fights land; the README states
  when the files were last updated. Cite the date you pulled the data.

## Citing

Credit "roborcv (github.com/nickylitle/roborcv), from NHRL BrettZone video", with the date you pulled
the files. Licence: CC BY 4.0.
