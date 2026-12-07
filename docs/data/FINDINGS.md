# What the data says so far

Findings from these files, written December 2026 when about 320 to 420 fights (2025 and 2026 events,
most of them 12 lb) were processed. The files grow as fights are added, so rerun a finding before relying on
it. Brackets are 90% intervals. Each result below was checked within fights where possible, corrected
for testing many things at once (Benjamini-Hochberg), and kept only if it held in both random halves of
the events. "Null" means the data rules out an effect of useful size, not just that it found none.

## Loads a robot has to survive

Impulse taken per hit, unresolved hits counted as limits (317 fights, 3,292 hits):

| Weight | Every hit p50 | p90 | p99 | Worst hit per robot per fight, median | p90 |
|---|---|---|---|---|---|
| 3 lb | 1.9 N s | 5.9 | 12 | 4.7 | 10.5 |
| 12 lb | 6.5 N s | 23 | 47 | 15 | 38.5 |
| 30 lb | 14 N s | 49 | 97 | 26 | 86 |

- **Design to the worst-hit p90:** a 12 lb robot should expect one hit of about 38 N s in a fight one
  time in ten.
- **Translational energy received** in resolved hits: 12 lb median 13 J (p90 58 J), 30 lb 15 J (104 J).
  Only about half of 12 lb hits and a quarter of 30 lb hits resolve, so a typical hit moves the struck
  robot's body by a few joules at most.
- **Weapons mostly glance off.** In 82% of measured hits the weapon loses under 3% of its speed. A
  weapon's tone dropping is not a measure of energy delivered.

## Failures

- **Robots fail in about half of fights:** a lasting failure in 45% of 3 lb, 60% of 12 lb and 61% of
  30 lb robot-fights. At 12 lb, 66% against verticals and 74% against horizontals.
- **Kinds of failure:** 46% are finishes (KO, tap-out), 26% weapon down, 19% immobile, 8% drive down.
- **Big hits raise the risk, but most failures have no hit before them.** At 12 lb a hit of 20 to
  40 N s is followed by a failure within 5 s in 7 to 8% of cases, against 2 to 3% for small hits. Use
  about **20 N s** as the level where the risk clearly rises (estimates range 11 to 19 N s and the result
  is fragile). 3 lb and 30 lb show no threshold yet.
- **Failures arrive at a steady rate:** 0.27 per minute at 3 lb, 0.43 at 12 lb, 0.44 at 30 lb. The rate
  does not rise during or after contacts, pins or hits. Whatever causes them is either more than 20 s
  earlier or not visible.
- **Long contacts cost only their time.** A 12 lb contact of 2 s or more carries the same failure risk
  per second as the rest of the fight (ratio 1.03 [0.81, 1.33]).
- **Flips cost more than launches:** stuck within 15 s after 24% of flips against 14% of launches.
- **Walls stop launches:** a robot hit near a wall is launched or flipped 0.38x [0.20, 0.57] as often as
  in the open.

## Drive sides

- **One drive side goes down in 19% of robot-fights** (3 lb 13%, 12 lb 19%, 30 lb 24%). It comes back
  in a third of those and stays down to the end in half.
- **Losing a side costs the fight:** those robots win 27%, against 59% with both sides working.
- **Horizontal opponents take a side twice as often as verticals** (33% against 16%).

## Driving: what winners do (paired within fights, 208 fights)

| Habit | Winner does more, fights | p |
|---|---|---|
| Drives at the opponent | 120 of 176 | < 0.001 |
| Spends less time at a wall | 123 of 182 | < 0.001 |
| Holds the centre | 120 of 179 | < 0.001 |
| Starts the hits | 93 of 146 | 0.001 |
| Is faster | about 58% | 0.03 to 0.08 |

- **The first 30 s does not separate winners.** Only driving at the opponent does. From 30 to 60 s,
  centre, starting hits and driving at the opponent all separate.
- **Winners land squarer:** when they drive in, the opponent sits a median 11° off their front, against
  31° for losers.
- **Confident nulls:** being hit side-on rather than face-on (dv ratio 0.94 [0.79, 1.12]), run-in speed
  into a hit, and time back on the attack after a hard hit. Winning habits do not change by matchup.

## Matchups (all BrettZone results, 2023 to 2026, 5,839 fights)

Win chance for two equally strong robots (robot strength fitted per year):

| Matchup | 3 lb | 12 lb | 30 lb |
|---|---|---|---|
| Horizontal against vertical | 35% | 48% | 50% |
| Undercutter against vertical | 47% | 36% (suggestive) | |

- **Lifters drag fights to the judges:** fights with a lifter end in KO or tap-out 35% of the time,
  against 62% otherwise.
- **A KO or tap-out loss carries over:** about 8 rating points down in the next fight, and forfeits rise
  to 8.7% (1.5% after a win). A judges' loss costs nothing.
- **New robots** fight about 9 points below their later strength for their first 5 fights.

## Weapons

- **Holding a weapon at speed is about 80% of its battery use.** p90 pack energy used: 16.5 Wh at 12 lb,
  58 Wh at 30 lb.
- **Weapons fade 2.2% per minute** and drives 11% over a fight, without deciding it.
- **Commentary "weapon down" calls are wrong about a third of the time:** in 16 of 46 checked, the
  robot's own tone came back.

## Known limits

- Masses are assumed (98.5% of the weight limit), not weighed.
- Matchup families come from the NHRL wiki today, not each robot's configuration at the time.
- Most numbers come from the overhead camera; heights and launches need a low camera.
- About half of each fight is clean single-robot tracking; the rest is contacts.
