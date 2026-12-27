# Column ledger

Every column of every file, with its unit. `p5`, `p50`, `p95` are the 5th percentile, median and 95th
percentile of a quantity's Monte Carlo samples: a 90% interval. Empty cell = missing. Times are seconds
from the fight's start. Floor directions: x and y on the cage floor, z up.

Contents: [fights](#fightscsv) · [robot_hits](#robot_hitscsv) · [hits](#hitscsv) ·
[quantities](#quantitiescsv) · [events](#eventscsv) · [weapons](#weaponscsv) · [spinups](#spinupscsv) ·
[weapon_owners](#weapon_ownerscsv) · [driving](#drivingcsv) · [driving_hits](#driving_hitscsv) ·
[drive_side](#drive_sidecsv) · [files.json](#filesjson)

## fights.csv

One row per processed fight.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id` | | `<tournament_id>/<game_id>`; the key every other file joins on |
| `tournament_id` | | BrettZone event and weight class, e.g. `nhrl_apr26_12lb` |
| `game_id` | | BrettZone's fight id within the event |
| `weight_lb` | lb | weight class: 3, 12 or 30 |
| `cage` | | cage number at the event |
| `robot0`, `robot1` | | robot names as BrettZone lists them (slot 0 and slot 1) |
| `win_method` | | `KO`, `TKO`, `TO` (tap-out), `JD` (judges' decision) |
| `winner` | | winning robot's name |
| `start_utc` | | fight start time, ISO 8601, UTC |
| `duration_s` | s | fight length |
| `cameras_used` | | cameras whose video was measured (JSON list) |
| `roborcv_version` | | software version that processed the fight |

## robot_hits.csv

One row per robot per hit: the robot's own motion through the hit, so a robot's row says how hard it
**was hit** (or how much it changed while hitting). For "how hard does X hit", read its opponents' rows.

| Column | Unit | Meaning |
|---|---|---|
| `hit_id` | | key into `hits.csv` and `quantities.csv` |
| `fight_id` | | key into `fights.csv` |
| `t_s` | s | time of first touch |
| `robot` | | robot key: the name in lower case without spaces |
| `valid` | 0/1 | 1 if the hit passed the checks; pool only these |
| `identity_p` | 0 to 1 | chance the two robot names are swapped at this hit; drop above 0.05 |
| `dv_p5/p50/p95` | m/s | size of the robot's velocity change across the hit (floor plane, plus height when seen) |
| `dv_x_*`, `dv_y_*` | m/s | the floor x and y parts of the velocity change |
| `impulse_*` | N s | momentum change received: mass x velocity change |
| `speed_pre_*`, `speed_post_*` | m/s | floor speed just before and just after the hit |
| `ke_trans_delivered_*` | J | change of the robot's translational kinetic energy |
| `d_yaw_rate_*` | rad/s | change of spin rate about the vertical axis |
| `yaw_rate_post_*` | rad/s | spin rate just after the hit |
| `launch_height_*` | m | peak height when the robot was launched (only for launches seen by a low camera) |
| `notes` | | caveats joined with ` \| `: `unresolved` (read p95 as an upper limit), `not valid: ...` (do not pool), and the method notes |

## hits.csv

One row per hit, both robots together.

| Column | Unit | Meaning |
|---|---|---|
| `hit_id`, `fight_id`, `t_s` | | as above |
| `valid` | 0/1 | 1 if the hit passed the checks |
| `identity_p` | 0 to 1 | chance the names are swapped here |
| `contact_s` | s | how long the robots stayed in contact, where measured |
| `cameras` | | cameras that measured it (JSON list); empty if heard but not seen |
| `flags` | | JSON list of plain-language flags, e.g. `heard, not seen`, `contact lasted 0.57 s: a push or a pin`, `not seen after the contact: thrown` |

## quantities.csv

Every quantity in long form: one row per hit, robot and quantity name. Includes everything in
`robot_hits.csv` plus the rest below. `robot` is empty for quantities of the pair or of a weapon tone.

| Column | Unit | Meaning |
|---|---|---|
| `hit_id`, `fight_id`, `robot` | | as above |
| `name` | | quantity name (list below) |
| `unit` | | its unit; `-` is a pure ratio |
| `p5`, `p50`, `p95` | | 90% interval and median |
| `mean`, `sd` | | mean and standard deviation of the samples |
| `notes` | | caveats, as in `robot_hits.csv` |

Quantity names:

| Name | Unit | Meaning |
|---|---|---|
| `dv`, `dv_x`, `dv_y`, `dv_z` | m/s | velocity change, its floor parts and its vertical part (`dv_z` only with a low camera) |
| `impulse` | N s | momentum change |
| `speed_pre`, `speed_post` | m/s | floor speed before and after |
| `ke_trans_delivered` | J | translational kinetic energy change |
| `ke_rot_delivered` | J | spin energy change, 1/2 I (spin change)^2 (I from the robot's measured size and a wide prior) |
| `d_ang_mom` | N m s | spin momentum change, + counter-clockwise from above |
| `ke_total_delivered` | J | translation plus spin energy change. `notes` says when the spin is left out: not measured, not resolved, or more than that impulse could give |
| `ke_launch` | J | energy that lifted a launched robot (m g h at the top) |
| `launch_height` | m | peak height of a launch |
| `d_yaw_rate`, `yaw_rate_post` | rad/s | spin change and spin after |
| `momentum_ratio` | - | robot 0's momentum change over robot 1's; about 1 if only the two robots pushed on each other |
| `impulse_opposition` | - | 1 when the two momentum changes point exactly opposite (a check, not a result) |
| `weapon_A.speed_pre`, `.speed_post` | Hz | weapon tone frequency just before and after the hit |
| `weapon_A.speed_ratio` | - | after over before |
| `weapon_A.ke_lost_fraction` | - | 1 - ratio squared: share of weapon energy lost. **Not** energy delivered: weapons mostly deflect |

`weapon_B.*` is the same for the second tone.

## events.csv

Failures and fight events, one row per event.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id` | | as above |
| `kind` | | `fire`, `smoke`, `battery`, `weapon_down`, `drive_down`, `immobile`, `stuck`, `stuck_on_rail`, `unstick`, `flip`, `launch`, `pin`, `knockout`, `tap_out` |
| `robot` | | robot key, empty when the event is not tied to one robot |
| `t_start_s`, `t_end_s` | s | when it started and ended (equal for an instant) |
| `probability` | 0 to 1 | chance the event is real, all evidence combined. Use 0.5 or more: below that, over half are not lasting |
| `sources` | | evidence kinds: `vision`, `audio`, `moment` (BrettZone fight moments), `transcript` (commentary) |

## weapons.csv

One row per weapon tone heard in a fight.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id` | | as above |
| `label` | | `A`, `B`: tones in the order found. Which robot owns it: `weapon_owners.csv` |
| `plateau_hz` | Hz | full-speed tone frequency |
| `rpm_equivalent` | rpm | 60 x `plateau_hz`, assuming one sound cycle per turn. It is the speed of whatever is loudest: for a geared weapon or a hammer that is often the motor, not the weapon. A two-tooth weapon reads twice its rpm, and a tone can be an octave off |
| `seconds_on` | s | how long the tone was heard |

## spinups.csv

One row per spin-up from rest or a low speed.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id`, `label` | | as above |
| `t_start_s`, `t_end_s` | s | start and end of the spin-up |
| `f_start_hz` | Hz | tone frequency where it was first heard |
| `plateau_hz` | Hz | speed it settled at |
| `t90_p5_s`, `t90_p50_s`, `t90_p95_s` | s | time to 90% of plateau speed: 90% interval and median |

## weapon_owners.csv

Whose weapon each tone is, from one fit across all fights (a robot's weapon sounds alike in every fight).

| Column | Unit | Meaning |
|---|---|---|
| `fight_id`, `label` | | the tone, as in `weapons.csv` |
| `robot` | | robot key |
| `p` | 0 to 1 | chance the tone is that robot's weapon. 0.8 or more is a confident owner |
| `p_background` | 0 to 1 | chance the tone is neither robot's (cage noise, the other cage) |
| `fitted_at` | | when the fit was run |

## driving.csv

One row per robot per fight, from the best overhead track. In a KO, TKO or tap-out, measured only up to
the loser's last drive. Shares are fractions from 0 to 1.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id`, `job` | | fight, and the processing job it came from |
| `weight`, `win_method`, `duration_s` | | as in `fights.csv` |
| `camera` | | camera the track came from |
| `slot`, `robot`, `opponent` | | robot slot (0 or 1) and names |
| `family`, `kind` | | weapon family (`vertical`, `horizontal`, `lifter`, `control`, `unknown`...) and archetype from the NHRL wiki today |
| `won` | 0/1 | 1 if this robot won |
| `track_s` | s | seconds of usable position for this robot |
| `pair_s` | s | seconds with both robots' positions |
| `speed_p50`, `speed_p90` | m/s | median and 90th percentile floor speed |
| `fast_share` | share | time above 1 m/s |
| `accel_p90` | m/s² | 90th percentile of acceleration (hits included) |
| `closing_share` | share | time driving at the opponent (speed toward it above 0.3 m/s) |
| `retreat_share` | share | time driving away from it (below -0.3 m/s) |
| `closing_speed_p50` | m/s | median speed toward it while closing |
| `near_share`, `near_s` | share, s | time within 0.5 m of the opponent or touching it |
| `wall_share` | share | time within 0.3 m of a wall |
| `centre_share` | share | time closer to the cage centre than the opponent |
| `heading_s` | s | seconds with this robot's front known |
| `facing_share` | share | of that time, the opponent within 45° of the front |
| `measured_to_s` | s | where the measurement stopped |
| `contact_filled` | frames | positions filled in from the contact resolver while the robots touched |
| `heading_filled` | frames | headings filled in from the contact resolver |
| `front_from` | | how the robot's front was found (`driving`, `driving at the other robot`, `unknown`) |
| `front_share`, `front_peak` | | how clearly: share of driving one way, and the peak's height over the mean. Higher is surer |
| `clean_share` | share | fight time with this robot seen on its own (not merged with the opponent) |
| `held_share` | share | fight time its position was held because it vanished where nothing moved |
| `n_hits` | count | valid hits in the measured time |
| `n_initiative`, `initiated_share` | count, share | hits where one robot clearly drove in, and the share this robot drove in |
| `hit_speed_p50` | m/s | median speed in the 0.2 s before touch |
| `n_bearing`, `off_front_p50` | count, degrees | hits it drove in with the front known, and the median angle of the opponent off its front |
| `front_hit_share` | share | of those, the opponent within 45° of the front |
| `n_wall`, `pinned_share` | count, share | hits with wall distance known, and the share where this robot was the one against the wall |

## driving_hits.csv

One row per robot per valid hit: the run-in. In a fight won by knockout, TKO or tap-out, hits count up to 2 s
after the loser's last drive.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id`, `job`, `weight`, `camera`, `win_method`, `duration_s`, `family`, `kind`, `won` | | as in `driving.csv` |
| `hit_id`, `robot`, `opponent`, `slot`, `t` | | the hit and the robot |
| `toward` | m/s | mean speed toward the opponent over the 0.4 s run-in |
| `opp_toward` | m/s | the same for the opponent |
| `initiator` | 0/1 | 1 if this robot drove in harder by more than 0.3 m/s, 0 if the opponent did, empty if neither clearly |
| `speed_in` | m/s | floor speed over the last 0.2 s before touch |
| `bearing_deg` | degrees | where the opponent sat relative to this robot's front (0 ahead, ±180 behind); empty if the front is unknown |
| `off_front_deg` | degrees | the size of `bearing_deg`, 0 to 180 |
| `wall_m` | m | distance to the nearest wall at touch |
| `at_wall` | 0/1 | within 0.3 m of a wall |
| `pinned` | 0/1 | at the wall with the opponent on the open side |
| `dv_p50`, `opp_dv_p50` | m/s | median velocity change of this robot and of the opponent; empty when not measured or not valid |
| `dv_unresolved`, `opp_dv_unresolved` | 0/1 | 1 if that change is too small to tell from none; empty where there is no value |
| `identity_p` | 0 to 1 | as in `hits.csv` |

## drive_side.csv

One row per robot per fight: one drive side down, read from the robot's path. A tank robot with one
side dead pivots on arcs about half its width across. Contacts, the second after a hit, and a winner's
victory spins are skipped.

| Column | Unit | Meaning |
|---|---|---|
| `fight_id`, `job`, `weight`, `robot`, `opponent`, `won`, `win_method`, `duration_s` | | as above |
| `family`, `opp_family` | | weapon family of this robot and of the opponent |
| `judged_to_s` | s | where the reading stopped (the loser's last drive in a finish) |
| `judged` | 0/1 | 0 when the robot could not be judged |
| `why` | | the reason when not judged (too little clear travel, not a tank drive, ...) |
| `travel_steps` | count | 0.3 s steps of clear travel that were read (20 needed) |
| `n_down` | count | intervals with one side down |
| `first_lost_s` | s | start of the first one |
| `recovered_s` | s | first step after it driving on both sides again; empty if it never came back |
| `down_s`, `down_share` | s, share | expected time with one side down, and its share of the fight |
| `p_down` | 0 to 1 | highest probability of one side down at any moment |
| `down` | | every interval as `start-end:probability`, separated by spaces |
| `immobile` | | intervals not moving at all, same format |

## files.json

Row count of each file at the last update.
