"""Camera model, floor calibration with covariance, back-projection, and per-fight re-registration.

World frame: metres, origin at the floor centre, z up. Floor corners are numbered
counter-clockwise as seen from above, starting at the RED corner:
    c0 = (-L/2, -W/2, 0), c1 = (+L/2, -W/2, 0), c2 = (+L/2, +W/2, 0), c3 = (-L/2, +W/2, 0)
Every camera of a cage is calibrated in this same frame, so their measurements are comparable.

Camera parameters: theta = [f, k1, k2, rx, ry, rz, tx, ty, tz]. The principal point is fixed
at the image centre. Distortion is radial (k1, k2), OpenCV convention.

Files:
  model.py       Projection, lens distortion and the Calibration of one camera.
  fit.py         Fit a camera to known floor corners and edges, with its covariance.
  auto.py        Calibrate without clicks: from the floor's colours, rough marks or the usual mount.
  floorprint.py  Calibrate from the floor print, through a camera of the same cage already calibrated.
  moved.py       Find and correct a camera that was turned or knocked since its calibration.
"""
# Every name other code uses, so `from roborcv.camera import X` works wherever X lives.
from .model import (N_THETA, rodrigues, rotation_to_rvec, project, backproject, undistort_normalized, camera_center,
                    floor_corners, floor_edges, Calibration, FOCAL_FAMILY, LENS_IPHONE_15_PRO_ULTRAWIDE, rotate_world,
                    is_high_camera, height_prior)
from .fit import snap_edge_points, calibrate, plausible_camera, resnap_fit
from .auto import (floor_region, auto_floor_edges, auto_calibrate, calibrate_from_marks, marks_from_corners,
                   calibrate_from_mount, click_calibration_points)
from .floorprint import floor_image, floor_grid, print_agreement, _inner_edge_points, calibrate_from_print
from .moved import view_map, residual_flow, apply_flow, search_rotation, refine_from_edges, Registration, reregister
