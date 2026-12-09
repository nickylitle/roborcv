# What the data says so far

Findings from these files, written December 2026 when 320 to 530 fights (2025 and 2026 events) were
processed; each section says how many it used. The files grow as fights are added, so rerun a finding before relying on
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
- **Where 3 lb hits land, and bite depth.** On robots whose front is known, 60% of hits land on the
  front, 31% on a side and **8% [7, 10] on the rear**, about 0.44 rear hits per robot per fight. Rear
  hits close as fast as the rest (p90 2.4 m/s, no difference). Bite per tooth taken as uniform from 0
  to the gap closed between two tooth strikes, the strike rate from the attacker's own tone just before
  the hit (its tones at other hits, or all 3 lb tones, where it has none at that hit):

  | Weapons taken as | Bite per hit p90 | p99 | Rear bite in 1 fight in 100 | in 1 five-fight event in 100 |
  |---|---|---|---|---|
  | 1 tooth (nearly every 3 lb weapon) | 7.0 mm | 16 mm | 14 mm | 25 mm |
  | 2 teeth (a few: Colossus, Brat, Above Average in some fights) | 3.7 mm | 8.4 mm | 7 mm | 12 mm |

  **Horizontal weapons bite deeper than vertical ones** (587 fights, 3,873 hits; high-energy hits only,
  the attacker's weapon at 70% of its top speed or more, 3% fall below that): horizontals spin slower
  (median 11,500 rpm against 14,000; tones that would put a tip above 400 mph are read as twice the
  revolution rate). Per hit p99: horizontal 16.8 mm with 1 tooth, 8.4 with 2; vertical 13.3 and 6.7.
  (9 December: full-body drums, lifters and a full-body beater bar no longer count as horizontal; the
  wiki's "full body spinner" covered them. The median horizontal rpm rose from 9,600; the rear reach
  figures below did not move.)
  Against one kind of opponent a robot takes about 0.6 high-energy rear hits per fight (rear hits bite
  like the rest), so the rear reach in 1 fight in 100 is **vertical 12 mm (1 tooth, nearly every 3 lb
  weapon) or 6 mm (2 teeth), horizontal 15 or 7.5 mm**; over a five-fight event, vertical 16 or 8 mm,
  horizontal 22 or 11 mm. Hits that visibly threw the struck robot (1.5 m/s or more) reach about 10%
  deeper at the tail. Script: `bite_split.py` (local).
  These are how far the tooth reaches into the armour, not how deep it cuts: the owner has not seen 3 lb
  UHMW gouged anywhere near 15 mm, so most of a deep engagement goes into throwing the robot. The
  deepest gouges the owner sees in 3 lb UHMW are about 6 to 7 mm and rare; matching "rare" to the
  1-tooth vertical reach p99 of 13 mm, **a gouge is roughly half the reach** (one owner's experience,
  not a measurement): against verticals the rear gouge reached in 1 fight in 100 is then about 6 mm, in
  1 event about 8; against horizontals 7.5 and 11.
  **Bite normal to the rear plate** (the armour thickness that matters, 8 December). The tooth advances
  along the attacker's heading, so the depth into a plate facing straight back is the bite times the
  cosine of the angle between the two robots' headings (from the two bearings; rear hits where both
  fronts are trusted and the attacker faces the struck robot: 59 against verticals, 34 against
  horizontals). The median angle is 24 degrees for verticals and 42 for horizontals (mean cosine 0.77
  and 0.66), so a rear hit is rarely square. Reach in 1 fight in 100 / 1 five-fight event in 100, same
  rows both ways:

  | Attacker, teeth | Along the attack | Normal to the rear plate |
  |---|---|---|
  | Vertical, 1 tooth | 9.5 / 12.8 mm | **7.9 [6.5, 8.9] / 11.0 [9.2, 11.9] mm** |
  | Vertical, 2 teeth | 4.8 / 6.5 mm | 4.0 / 5.5 mm |
  | Horizontal, 1 tooth | 10.4 / 16.0 mm | **7.6 [4.8, 9.5] / 11.4 [8.5, 12.3] mm** |
  | Horizontal, 2 teeth | 5.2 / 7.9 mm | 3.8 / 5.6 mm |

  The along-attack column is lower than the 12 and 15 mm above because these rows need both fronts
  trusted and the attacker facing (fewer, cleaner rear hits). With a gouge about half the reach, the
  rear gouge normal to the plate is about 4 mm in 1 fight in 100 and 5.5 to 6 mm in 1 event in 100,
  against either kind of weapon: 10 mm rear UHMW keeps a wide margin. Few rows, so the horizontal tail
  is loose. Script: `roborcv_data/stats/bite_normal.py` (local).
  The deepest bites come from slow weapons: half of 1-tooth bites past 20 mm are big undercutters and
  horizontals at 6,500 to 8,000 rpm closing at 2.5 to 4 m/s. Tip speeds from the top tone and a rough
  diameter (video blob for horizontal blades, type ranges otherwise): median 202 mph; vertical spinners
  225, undercutters 235. Tones putting a tip above 400 mph are read as 2-tooth strikes (8 robots);
  tones putting it under 125 mph are not used (11 robots, mostly small weapons). The weapon diameter
  does not enter the bite. Scripts: `roborcv_data/stats/bite_depth.py`, `bite_rpm.py`,
  `closing_common.py` (local).
- **Weapons mostly glance off.** In 82% of measured hits the weapon loses under 3% of its speed. A
  weapon's tone dropping is not a measure of energy delivered, but it does say the weapon connected
  (see Weapons: bites).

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
- **A big hit loads the attacker as much as the victim:** the robot that drove in takes 1.02x [0.94,
  1.14] the impulse of the robot it hit (229 big hits). Yet it fails within 10 s only about half as
  often (0.53x [0.32, 0.88]; a lead, partly because stronger robots start more hits). Where the load
  enters matters more than its size.
- **No "third hit on the same side" effect:** repeated hits on one face are not riskier than the same
  number of hits spread around (0.89x [0.43, 1.75]).
- **Flips cost more than launches:** stuck within 15 s after 24% of flips against 14% of launches.
- **Walls stop launches:** a robot hit near a wall is launched or flipped 0.38x [0.20, 0.57] as often as
  in the open.
- **3 lb throws are low:** in 129 fights with two high cameras (297 fight-minutes), a robot's centroid
  rose 10 cm or more 284 times. Rise p50 0.21 m, p90 0.34 m, highest 0.54 m. Only 60 of these start
  within -0.1 to +0.3 s of a video hit: 2.7% [1.9, 3.5] of hits lift a robot, 0.5% lift one 30 cm or
  more. All lifts together come to 13% of video hits, or 0.48 per robot-minute (9 December).

## Drive sides

- **One drive side goes down in 19% of robot-fights** (3 lb 13%, 12 lb 19%, 30 lb 24%). It comes back
  in a third of those and stays down to the end in half.
- **Losing a side costs the fight:** those robots win 27%, against 59% with both sides working.
- **Horizontal opponents take a side more often than verticals** (28% against 18% at 528 fights; 33%
  against 16% at 315).
- **Drive sides do not die at the hit.** In the 5 s before 140 drive-side losses a hit is found as
  often as before random moments of the same robot-fight (42% against 42%, ratio 1.01 [0.86, 1.17]);
  the same over 15 s, for big hits, for grinding contacts, and for side, front, rear or launch hits.
  Losses are delayed, electrical or thermal more often than a direct blow: drive retention and motor
  and ESC heat margin matter more than side plates.

## Driving: what winners do (paired within fights, 526 fights, December 2026)

| Habit | Winner does more | 3 lb | 12 lb | 30 lb |
|---|---|---|---|---|
| Drives at the opponent | 67% of fights | 70% | 67% | 63% |
| Holds the centre | 67% | 67% | 67% | 66% |
| Spends less time at a wall | 67% | 64% | 65% | 73% |
| Faces the opponent (front known) | 68% | 81% | 68% | 46% (37 fights) |
| Accelerates harder while driving free | 63% [59, 66] | 62% [58, 66]* | 64% | 67% |
| Arrives faster into hits | 58% | 61% | 61% | 49% |
| Is faster (top speed) | 56% | 56% [53, 60]* | 57% | 60% |

\* 3 lb rerun on 587 fights, cut at the first lost drive side (9 December); the earlier 3 lb sample (162 fights) showed no acceleration effect.

- **Acceleration beats top speed.** Measured only while the robot drives free (apart, no hit near),
  the winner accelerates harder in 63% of fights, 58% even in the first 30 s, before damage. A robot's
  top-speed habit from its other fights predicts nothing once both robots' strength is known. At 30 lb,
  the speed reached 0.5 s from a standstill (from other fights) picks the winner 66% of the time. 3 lb
  shows no effect. Gear and choose motors for acceleration, not top speed.
- **3 lb, acceleration against top speed (587 fights, 9 December).** Free-driving acceleration (p90 of
  the speed gained over 0.3 s) and top speed (p95), per robot per fight; the two go together
  (correlation 0.81). **Each fight is cut at the first lost drive side on either robot** (159 of 587
  fights, median 57 s in; from the robot's path and from drive-down events in video or commentary): a
  robot on one side cannot accelerate, and losing a side lowers its chance anyway. Up to that point,
  **the winner accelerates harder in 62% of fights** [58, 66] and is faster in 56% [53, 60]. Fitted
  together, acceleration carries it and top speed adds nothing (log-odds per standard deviation:
  acceleration +0.71 [+0.39, +1.06], top speed -0.06 [-0.38, +0.23]). The bigger the edge, the more it
  wins: the robot accelerating 2x harder wins 69%, within 10% 57%. In the first 30 s, acceleration 59%,
  top speed 56%; before the first hit that moves a robot 1 m/s (median 18 s in, uncut), both 59%.
  **But a robot's typical driving from its other fights predicts little:** the habitually quicker robot
  wins 51% (acceleration) and 53% (top speed) of 342 fights. Fitted together there is a weak hint for
  habitual top speed (+0.34 [+0.04, +0.67]) and none for acceleration, but the plain comparison does
  not show it, so treat it as noise until more fights come in. So what wins is how hard the robot is
  driven in that fight (the driver attacking, or a robot that is already the stronger one), not the
  drivetrain's typical numbers. These are driven accelerations, not the drivetrain's limit: a robot
  that could accelerate harder but is driven cautiously reads low. Design reading: drivetrain punch is
  worth having only if the driver uses it to attack; it does not win by itself. Script:
  `roborcv_data/stats/accel_speed.py` (local).
- **Verticals turn only a little slower with the weapon up, less than first reported.** Over 0.5 s
  windows (0.1 s steps carried too much heading noise), the p90 turn rate with the weapon at speed is
  0.60 rad/s [0.18, 1.03] lower than with it off, same robot, same fight (2.0 against 2.7 rad/s, 39
  robot-fights of vertical spinners, drums, beaters and eggbeaters). Taking each condition's heading noise
  out shrinks this to 0.23 [-0.40, +0.85]. The true drop is 10 to 25%, not 40%, and a spinning weapon is
  not the main limit on turning. Horizontals show no clear drop (11 robot-fights). Turning does not cost
  the weapon speed (0.1% below 5 rad/s).
- **Heading is steadier with a vertical weapon up.** The robot's heading wanders 6.5 degrees [3.6, 9.6]
  less around its direction of travel with the weapon at speed (15 against 20 degrees, 36 robot-fights).
  This could be the gyro resisting yaw wobble, drivers driving more smoothly with the weapon up, or the
  camera seeing the robot differently with the weapon spinning.
- **The first 30 s separates winners less.** Only driving at the opponent and acceleration do. From 30
  to 60 s, centre, starting hits and driving at the opponent all separate.
- **Winners land more of their hits square:** a larger share of the hits they drive in have the
  opponent within 45° of their front (63% of 98 fights with fronts known). The median angle alone does
  not separate them (26° against 32°, not significant).
- **Confident nulls:** being hit side-on rather than face-on (dv ratio 0.94 [0.79, 1.12]); what a robot
  does right after losing an exchange (re-engage, back off or circle: no difference to the next
  exchange); herding opponents into corners (not a repeatable trait: odd against even fights rho -0.03,
  and it does not predict the next win). Losers end up on the walls; it is a symptom, not a style.
- **Walls stop launches, not finishes:** launches at a wall 0.48x [0.30, 0.72] as often; stops are not
  rarer there.

## Undercutters: what winning ones do differently (168 robot-fights, 29 robots, December 2026)

Same undercutter, its wins against its own losses (17 robots; 12 at 3 lb), Benjamini-Hochberg q:
- **Drives at the opponent more:** closing share +5.5 points [2.4, 8.5] (q 0.03; 3 lb +6.9).
- **Stays off the walls:** wall share -8.9 points [-14.8, -3.4] (3 lb -12.8 [-19.0, -6.5], q 0.008),
  centre share +8.8 (3 lb +11.7, q 0.008), pinned share -11.2 points [-17.1, -5.6] (q 0.03).
- **Fewer, chosen exchanges:** it starts more of them (+20 points [5, 34]) and has fewer hits a minute
  (-2.0 [-4.0, 0.0]); neither passes the multiple-test correction.
- **No difference:** top speed, sprint speed, acceleration, closing speed, hit speed, turn direction.
- Losses come against stronger opponents (strength -0.86 lower in wins), and being at a wall or pinned
  is partly the result of losing. Read these as what a winning fight looks like, not proven causes.

Strong against weak undercutters (Bradley-Terry strength, 20 robots with 2+ measured fights):
- **Stronger ones accelerate harder:** p90 acceleration rho +0.54 [+0.22, +0.79] (q 0.04, both event
  halves agree). Top speed does not separate them (rho +0.06).
- **At 3 lb, stronger ones are pinned less:** rho -0.62 [-0.81, -0.28] (q 0.004, 14 robots).

**Strong undercutters spin up faster; their weapons are not faster.** Each spin-up to 90% of plateau
is weighted by how likely its tone is the undercutter's (tone-owner fit), so uncertain owners count for
less instead of being dropped (94 robot-fights, 24 robots):
- Robot strength against its mean spin-up time: rho -0.54 [-0.82, -0.11] (both event halves -0.49 and
  -0.43); **at 3 lb rho -0.71 [-0.89, -0.31]** (q 0.002, 12 robots).
- 3 lb: the strongest third (ColdSnap, Zenith, John Undercutter, Murphys Law) reach 90% in a median
  0.88 s, the weakest third 1.20 s.
- Weapon pitch shows no link with strength (rho -0.18 [-0.57, +0.23]).
- The same robot spins up no faster in its wins than in its losses: spin-up is the hardware, not the day.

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

- **Bites move the target; glances barely do.** When the attacker's weapon loses 30% or more of its
  energy, the target moves 2 m/s or more in 59% of hits, against 22% when it loses under 10% (+39
  points [+13, +56] within the same attacker; 177 hits, 41 robots). The best are hits losing 10 to 30%
  (74% move the target). Biting costs the attacker nothing visible: no weapon failure within 10 s after
  any of 268 bites.
- **Energy a weapon loses per bite, as a distribution (design for the tail, not the average).** Of the
  weapon tones heard at a hit, 21% [17, 25] show a real bite (over 5% of their energy lost); the rest
  belong to the other robot or glanced. Among bites (1,892 readings at video hits; the drop is searched
  within 0.3 s of the hit, and chance falls, read at random moments with the robots apart, are taken out):

  | Energy lost per bite | p50 | p75 | p90 | p95 | p99 |
  |---|---|---|---|---|---|
  | All weights | 0.33 [0.30, 0.39] | 0.46 | 0.56 [0.51, 0.61] | 0.61 | 0.66 [0.59, 0.76] |
  | Speed kept | 0.82 | 0.74 | 0.66 | 0.62 | 0.58 |
  | 3 lb | 0.32 | 0.47 | 0.57 | 0.63 | 0.67 [0.57, 0.85] |
  | 12 lb | 0.32 | 0.44 | 0.55 | 0.61 | 0.65 [0.55, 0.76] |

  **One bite in five loses half the weapon's energy or more** (0.19 [0.12, 0.25]; 3 lb 0.21, 12 lb 0.15);
  losing three quarters (the speed halved) is rare. 30 lb is too uncertain to quote. Horizontal weapons
  may lose more (few readings). A weapon stopped outright counts as a failure, not here.
- **Closing speed before a hit, for sizing bite.** The rate the centre-to-centre gap shrinks 0.3 to
  0.1 s before each video hit (3,862 hits, 532 fights; sound-only hits and pushes left out; 90%
  intervals over fights). Where a robot's tracked position jumps in that window (102 hits, faster than
  the class can drive), the gap's robust slope over 0.5 to 0.1 s is used; 3 hits stay too fast and are
  dropped. Before this, the tails included jumps up to 19.5 m/s:

  | Weight | p50 | p75 | p90 | p95 | p99 | Not closing |
  |---|---|---|---|---|---|---|
  | 3 lb | 0.78 m/s [0.73, 0.84] | 1.6 | 2.35 [2.2, 2.5] | 2.9 [2.7, 3.1] | 3.85 [3.7, 4.0] | 19% |
  | 12 lb | 0.75 | 1.7 | 2.6 [2.5, 2.8] | 3.25 | 4.2 [4.0, 4.5] | 27% |
  | 30 lb | 0.25 | 1.3 | 2.45 [2.1, 2.8] | 3.4 | 4.8 [4.4, 5.3] | 41% |

  Bite per tooth is closing speed / (teeth × rev/s): a 2-tooth weapon at 12,000 rpm sees 6 mm at the
  3 lb p90 and 10 mm at the p99. The p90 hardly changes with weight; the p99 grows with it. This is the
  centres' speed, not the tooth's: a robot turning into the hit adds its turn rate times the weapon's
  reach, and a hit time a few tenths off mixes in the approach. A slower-reading 0.5 to 0.1 s window
  gives 3 lb p90 1.75 and p99 3.1.
- **Spin-up:** to be at 90% speed for the first contact in 90% of fights, reach 90% within 2.4 s
  [2.1, 2.8] of the start at 3 lb, 2.1 s [1.95, 2.27] at 12 lb and **1.2 s [0.98, 1.55] at 30 lb**,
  where a quarter of weapons are not at speed by first contact.
- **Recovery:** after a hit drops the weapon below 90%, the next hit comes within 0.93 s in 10% of
  cases. Today's weapons recover to 90% in a median 0.82 s.
- **Weapons almost never hit slow:** the median hit lands at 97% of full speed; 3.5% land under 80%.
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
