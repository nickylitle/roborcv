"""Hit detection and hit physics with Monte Carlo distributions and multi-camera fusion.

A hit is fitted per robot as two motion segments, before and after the contact:
    p(tau) = a + b tau + c tau^2,  tau = t - t_hit
and the velocity change is dv = b_post - b_pre. Frames where the robots' blobs are merged
(contact) are excluded. Every camera with a clean view contributes its own points, at its
own frame times, so unsynchronised cameras add temporal samples.

Monte Carlo per draw:
  shared (same value for every camera): robot masses, centroid heights, floor scale, hit time
  per camera (independent): calibration parameters, sync offset, rolling-shutter readout
  statistical: residual noise, scaled up by the cross-camera Birge ratio when views disagree

Files:
  model.py       Shared limits, the per-camera view of a hit, and its result.
  segments.py    Motion just before and after a hit: fits, Monte Carlo draws, stray frames.
  flight.py      Launch speed of a robot thrown off the floor.
  fit.py         fit_hit: the physics of one hit for both robots.
  find.py        Find hits in the tracks, bound each contact, fix swapped labels.
"""
# Every name other code uses, so `from roborcv.hits import X` works wherever X lives.
from .model import (V_PLAUSIBLE_MPS, MIN_SPAN_S, UNRESOLVED_NOTE, NOT_VALID_NOTE, ROBOT_RADIUS_M, ROBOT_SIZE_M,
                    WALL_INSET_M, G,
                    YAW_RATE_SYS, RISE_MIN_M, RISE_MIN_S, drop_robot, is_resolved, ViewTrack, HitResult,
                    _metres_per_px)
from .segments import ACCEL_SD, ACCEL_DRIFT, _segment_fit, _velocity_draws, consistent_views, SPIKE_M, _spikes
from .flight import flight_z, flight_fit
from .fit import fit_hit, spin_energy, total_energy_note
from .find import harmonize_identities, hit_candidates, contact_gap
