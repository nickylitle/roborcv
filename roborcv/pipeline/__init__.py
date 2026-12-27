"""Fight processing: per-camera full-fight tracking (coarse pass), hit candidates, hit physics,
weapon tones, failure-mode events. Video is read from local files or streamed from URLs.

Time conventions: t_file = seconds in a recording's own timestamps; t_fight = wall-clock seconds
since the fight started (BrettZone's `offset + t` convention), t_file = t_fight + offset_cam.

Files:
  model.py       What the stages share: the camera source, the fight result, the reference track.
  parallel.py    Run jobs in separate processes.
  knocks.py      Cameras knocked or moved during a fight, and the rolling background.
  tracking.py    Whole-fight tracking: one job per camera, high and low.
  checks.py      Cameras checked against each other: labels, clocks, detections.
  windows.py     The 4K window around each hit.
  through.py     Positions through a contact, and the times around first touch.
  heading.py     Turn headings to each robot's front.
  lifts.py       Robots lifted off the floor, seen by two high cameras.
  heard.py       Hits and weapon speeds from the audio.
  process.py     process_fight: one fight from recordings to results, stage by stage.
  hitstage.py    Its hit stages: candidates, 4K windows, contacts, impact times, fits.
  evidence.py    Its event stage: every source's evidence of failures and fight events.
"""
# Every name other code uses, so `from roborcv.pipeline import X` works wherever X lives.
from .model import (log, ROBOT_AREA_M2, ROBOT_SIZE_M, HOUSE_AREA_M2, CameraSource, FightResult, FightRun, KNOCK_S, steady,
                    floor_track, floor_xy, robot_size, start_positions, P_NAMES, identity_risk, ANCHOR_PREFERENCE, reference_track)
from .parallel import pool_size, run_parallel
from .knocks import keyframe_samples, block_backgrounds, Stabilizer, _jumps, stabilize, check_bump
from .tracking import track_camera, NO_PICTURE, LEARN_N
from .checks import (label_flips, off_track, follow_coarse, settle_labels, pick_anchor, gate_cameras,
                     confirm_detections, witness_confirms)
from .windows import fine_views, sync_windows, KEEP_S, ContactGrab, window_jobs
from .through import through_contact, pick_touch, after_contact, impact_window, touch_time
from .heading import FRONT_SURE, forward_heading
from .lifts import FLIGHT_SURE_M, _rays, triangulate, high_lifts, flag_launches
from .heard import heard_falls, heard_candidates, HEARD_SHOVE_WHY, distrust_heard_shove, heard_hits, _weapon_analysis
from .hitstage import _fit_job
from .process import process_fight
