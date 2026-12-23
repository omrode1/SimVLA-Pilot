"""Planner node: turns a task plan plus detections into joint commands."""

from collections import deque
import json

import numpy as np
import pybullet as p
import pybullet_data
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String
from vla_brain.plan_executor import REASON_CODES
from vla_perception import camera_model

HOME_JOINTS = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
EE_LINK = 11  # panda_grasptarget in pybullet_data's panda.urdf
NUM_ARM_JOINTS = 7

# Panda finger joint limits are [0, 0.04] m per finger.
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0

HOVER_Z = 0.25
# Grasp target depth below the object's top surface (m). The fingertips reach ~7 mm below the
# grasp target, so for a 5 cm cube (grasp target z = 0.02) this keeps them off the floor (floor
# contact pins them open) and closes them around the object's middle.
GRASP_DEPTH = 0.03
# Gap between the held object's bottom and the target's top surface at release (m).
PLACE_CLEARANCE = 0.01
HOME_POS = [0.5, 0.0, 0.5]
OBJECT_PLANE_Z = 0.025   # height of object centres, used for the 2D (pixel-only) fallback
DEFAULT_OBJECT_HEIGHT = 0.05  # object height assumed when only 2D detections are available

CONTROL_DT = 0.02         # 50 Hz control loop
MAX_JOINT_SPEED = 0.8     # rad/s, rate limit on arm commands
REACHED_TOL = 0.03        # rad, max joint error to count a motion as done
LOCATE_TIMEOUT = 10.0     # s
VERIFY_TIMEOUT = 5.0      # s
VERIFY_PX_THRESHOLD = 100.0  # only for the 2D fallback when no 3D positions are available
VERIFY_XY_MARGIN = 0.005     # m, inset from the target's half extent
VERIFY_MIN_XY_TOL = 0.01     # m, floor of the per-axis xy tolerance
VERIFY_Z_TOL = 0.015         # m, allowed error of the object's top height
VERIFY_EXTENT_RATIO = 1.35   # max ratio change in sorted extents or aspect ratio
EMA_ALPHA = 0.2

# Panda gripper AABB half-extents in gripper frame (m):
# fingers stay inside (0.015, 0.070) below +0.033 m; hand housing spans (0.036, 0.108) above.
FINGER_HALF_X = 0.015
FINGER_HALF_Y = 0.070
GRIPPER_HALF_X = 0.036
GRIPPER_HALF_Y = 0.108
HAND_MIN_Z_REL = 0.033
GRIPPER_CLEARANCE_MARGIN = 0.003  # m, min xy clearance from neighbouring objects
NEIGHBOUR_DEFAULT_RADIUS = 0.035  # m, fallback radius when extent is unavailable
NEIGHBOUR_RADIUS_PAD = 0.005      # m, pads 5th-95th percentile extent crop
DEPTH_CROP_RADIUS_PX = 160        # px around object projection for depth obstacle check
TARGET_EXCLUSION_PAD = 0.012      # m added to object half-extent to ignore its own points

GRASP_EMPTY_WIDTH = 0.003  # per finger (m): closed further than this means nothing held
FINGER_STABLE_WINDOW = 0.3  # s of finger samples that must not move to call a grasp done
FINGER_STABLE_TOL = 5e-4    # m

# All times are ROS time, which follows the simulator's /clock when use_sim_time is set,
# so behaviour does not depend on how fast the simulation runs.
# state: (arm target key, gripper command, min seconds, max seconds, next state)
# A state advances once min seconds have passed and its goal is reached, or when max
# seconds pass (with a warning). Motion states wait for the arm to reach its target;
# GRASPING waits for the fingers to stop moving; RELEASING waits for them to open.
STATES = {
    'MOVING_TO_PICK': ('pick_hover', GRIPPER_OPEN, 1.0, 8.0, 'DESCENDING_PICK'),
    'DESCENDING_PICK': ('pick', GRIPPER_OPEN, 1.0, 6.0, 'GRASPING'),
    'GRASPING': ('pick', GRIPPER_CLOSED, 0.5, 4.0, 'LIFTING'),
    'LIFTING': ('pick_hover', GRIPPER_CLOSED, 1.0, 6.0, 'MOVING_TO_PLACE'),
    'MOVING_TO_PLACE': ('place_hover', GRIPPER_CLOSED, 1.0, 8.0, 'DESCENDING_PLACE'),
    'DESCENDING_PLACE': ('place', GRIPPER_CLOSED, 1.0, 6.0, 'RELEASING'),
    'RELEASING': ('place', GRIPPER_OPEN, 0.3, 3.0, 'RETREATING'),
    # Back straight up before going home, so the open fingers do not drag the object.
    'RETREATING': ('place_hover', GRIPPER_OPEN, 0.5, 6.0, 'HOME'),
    'HOME': ('home', GRIPPER_OPEN, 1.0, 8.0, 'VERIFYING'),
}

VALID_SKILLS = ('scripted', 'act')
ACT_SKILL_STATE = 'ACT_SKILL'
ACT_MAX_SECONDS = 20.0  # 66 ROS successes took <= 11 s, centring included (#28)
ACT_RESULT_GRACE_SECONDS = 10.0
ACT_GOAL_TOPIC = '/skill/act/goal'
ACT_CANCEL_TOPIC = '/skill/act/cancel'
ACT_RESULT_TOPIC = '/skill/act/result'


def parse_detections(raw):
    """
    Normalise a /perception/detections message to {label: detection}.

    A detection is {'pixel': [u, v] | None, 'position': [x, y, top_z] | None,
    'top_z': float | None, 'extent': [dx, dy] | None}. New-format entries
    ({"pixel", "position", ...}) whose position is null are dropped (pixel-only
    frames happen); old-format [u, v] entries are kept as pixel-only detections.
    """
    out = {}
    for label, entry in raw.items():
        if isinstance(entry, dict):
            pos = entry.get('position')
            if pos is None or len(pos) < 3:
                continue
            pos = [float(c) for c in pos[:3]]
            top_z = entry.get('top_z')
            extent = entry.get('extent')
            pixel = entry.get('pixel')
            out[label] = {
                'pixel': [float(c) for c in pixel[:2]] if pixel is not None else None,
                'position': pos,
                'top_z': float(top_z) if top_z is not None else pos[2],
                'extent': [float(c) for c in extent[:2]] if extent is not None else None,
            }
            if 'oriented_extent' in entry:
                oe = entry.get('oriented_extent')
                out[label]['oriented_extent'] = (
                    [float(c) for c in oe[:2]]
                    if oe is not None and len(oe) >= 2
                    else None
                )
            if 'yaw' in entry:
                yaw = entry.get('yaw')
                out[label]['yaw'] = float(yaw) if yaw is not None else None
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            out[label] = {'pixel': [float(entry[0]), float(entry[1])], 'position': None,
                          'top_z': None, 'extent': None}
    return out


def _ema(prev, new):
    if new is None:
        return prev
    if prev is None:
        return list(new)
    return [a + EMA_ALPHA * (b - a) for a, b in zip(prev, new)]


def smooth_detection(prev, det):
    """EMA-smooth a detection against the previous smoothed one (per field)."""
    if prev is None:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in det.items()}
    out = {
        'pixel': _ema(prev['pixel'], det['pixel']),
        'position': _ema(prev['position'], det['position']),
        'extent': _ema(prev['extent'], det['extent']),
    }
    top = _ema(None if prev['top_z'] is None else [prev['top_z']],
               None if det['top_z'] is None else [det['top_z']])
    out['top_z'] = top[0] if top is not None else None
    if 'oriented_extent' in prev or 'oriented_extent' in det:
        out['oriented_extent'] = _ema(prev.get('oriented_extent'), det.get('oriented_extent'))
    if 'yaw' in prev or 'yaw' in det:
        yaw = det.get('yaw')
        out['yaw'] = prev.get('yaw') if yaw is None else yaw
    return out


def grasp_z(object_top_z):
    """Grasp-target height for an object whose top surface is at object_top_z."""
    return object_top_z - GRASP_DEPTH


def place_z(target_top_z, object_height):
    """Grasp-target height that leaves the held object PLACE_CLEARANCE above the target."""
    return target_top_z + object_height - GRASP_DEPTH + PLACE_CLEARANCE


def _depth_obstacles(obj_xy, obj_extent, pick_z, depth_image):
    """Extract nearby 3D obstacle points (N, 3) around obj_xy from depth_image."""
    u0, v0 = camera_model.project([obj_xy[0], obj_xy[1], pick_z + GRASP_DEPTH])
    if not (np.isfinite(u0) and np.isfinite(v0)):
        return np.empty((0, 3), dtype=np.float64)
    h, w = depth_image.shape[:2]
    u1 = max(0, int(u0) - DEPTH_CROP_RADIUS_PX)
    u2 = min(w, int(u0) + DEPTH_CROP_RADIUS_PX)
    v1 = max(0, int(v0) - DEPTH_CROP_RADIUS_PX)
    v2 = min(h, int(v0) + DEPTH_CROP_RADIUS_PX)
    if u2 <= u1 or v2 <= v1:
        return np.empty((0, 3), dtype=np.float64)
    vs, us = np.mgrid[v1:v2:2, u1:u2:2]
    ds = depth_image[vs, us]
    valid = np.isfinite(ds) & (ds > camera_model.NEAR) & (ds < 2.0)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    pts = camera_model.backproject(us[valid], vs[valid], ds[valid])
    half_obj = 0.5 * max(float(obj_extent[0]), float(obj_extent[1])) if obj_extent else 0.025
    r_obj = half_obj + TARGET_EXCLUSION_PAD
    dists = np.hypot(pts[:, 0] - obj_xy[0], pts[:, 1] - obj_xy[1])
    keep = (
        (pts[:, 2] > max(0.012, pick_z - 0.01))
        & (pts[:, 2] < pick_z + 0.14)
        & (dists > r_obj)
        & (dists <= GRIPPER_HALF_Y + 0.04)
    )
    return pts[keep]


def _point_clearance(obj_xy, yaw, pick_z, obs_pts):
    """Return min signed xy distance from Z-tiered gripper boxes to obstacle points."""
    if obs_pts.shape[0] == 0:
        return float('inf')
    cos_y = float(np.cos(yaw))
    sin_y = float(np.sin(yaw))
    dx = obs_pts[:, 0] - obj_xy[0]
    dy = obs_pts[:, 1] - obj_xy[1]
    is_hand = obs_pts[:, 2] >= (pick_z + HAND_MIN_Z_REL)
    hx = np.where(is_hand, GRIPPER_HALF_X, FINGER_HALF_X)
    hy = np.where(is_hand, GRIPPER_HALF_Y, FINGER_HALF_Y)
    clear_x = np.abs(dx * cos_y + dy * sin_y) - hx
    clear_y = np.abs(-dx * sin_y + dy * cos_y) - hy
    clr = np.where(
        (clear_x > 0.0) | (clear_y > 0.0),
        np.hypot(np.maximum(clear_x, 0.0), np.maximum(clear_y, 0.0)),
        np.maximum(clear_x, clear_y),
    )
    return float(np.min(clr))


def _detection_clearance(obj_xy, yaw, obstacles):
    """Return min signed xy distance from rotated gripper box to obstacle circles."""
    cos_y = float(np.cos(yaw))
    sin_y = float(np.sin(yaw))
    min_clr = float('inf')
    for nx, ny, radius in obstacles:
        dx = nx - obj_xy[0]
        dy = ny - obj_xy[1]
        clear_x = abs(dx * cos_y + dy * sin_y) - (GRIPPER_HALF_X + radius)
        clear_y = abs(-dx * sin_y + dy * cos_y) - (GRIPPER_HALF_Y + radius)
        if clear_x > 0.0 or clear_y > 0.0:
            clr = float(np.hypot(max(clear_x, 0.0), max(clear_y, 0.0)))
        else:
            clr = float(max(clear_x, clear_y))
        if clr < min_clr:
            min_clr = clr
    return min_clr


def choose_pick_yaw(obj_xy, obj_name, detections, depth_image=None,
                    obj_extent=None, pick_z=0.02):
    """
    Pick a gripper yaw (rad) that avoids colliding with nearby obstacles.

    Uses 3D depth points around obj_xy when depth_image is available (catches
    unlabelled obstacles), falling back to detected neighbours otherwise.
    Defaults to 0.0 when already clear; otherwise tries pi/2 first and then
    a coarse angle sweep maximising signed xy clearance.
    """
    if depth_image is not None:
        obs_pts = _depth_obstacles(obj_xy, obj_extent, pick_z, depth_image)
        if obs_pts.shape[0] == 0:
            return 0.0

        def clearance(yaw):
            return _point_clearance(obj_xy, yaw, pick_z, obs_pts)
    else:
        obstacles = []
        for name, det in detections.items():
            if name == obj_name or det.get('position') is None:
                continue
            nx, ny = float(det['position'][0]), float(det['position'][1])
            ext = det.get('extent')
            if ext is not None and len(ext) >= 2:
                radius = 0.5 * max(float(ext[0]), float(ext[1])) + NEIGHBOUR_RADIUS_PAD
            else:
                radius = NEIGHBOUR_DEFAULT_RADIUS + NEIGHBOUR_RADIUS_PAD
            if np.hypot(nx - obj_xy[0], ny - obj_xy[1]) <= GRIPPER_HALF_Y + radius + 0.05:
                obstacles.append((nx, ny, radius))
        if not obstacles:
            return 0.0

        def clearance(yaw):
            return _detection_clearance(obj_xy, yaw, obstacles)

    if clearance(0.0) >= GRIPPER_CLEARANCE_MARGIN:
        return 0.0
    if clearance(np.pi / 2.0) >= GRIPPER_CLEARANCE_MARGIN:
        return float(np.pi / 2.0)

    candidates = [0.0, np.pi / 2.0] + [
        float(np.deg2rad(deg)) for deg in (45, -45, 30, -30, 60, -60, 15, -15, 75, -75)
    ]
    best_yaw = 0.0
    best_clr = clearance(0.0)
    for yaw in candidates[1:]:
        clr = clearance(yaw)
        if clr > best_clr + 1e-6:
            best_clr = clr
            best_yaw = yaw
    return best_yaw


def _extent_changed(cur_extent, ref_extent):
    """Return True if sorted extents differ beyond VERIFY_EXTENT_RATIO."""
    cur = sorted(float(v) for v in cur_extent[:2])
    ref = sorted(float(v) for v in ref_extent[:2])
    if cur[0] <= 0.0 or ref[0] <= 0.0:
        return False
    cur_ar = cur[1] / cur[0]
    ref_ar = ref[1] / ref[0]
    ar_ratio = max(cur_ar / ref_ar, ref_ar / cur_ar)
    scale_ratio = max(
        max(cur[0] / ref[0], ref[0] / cur[0]),
        max(cur[1] / ref[1], ref[1] / cur[1]),
    )
    return ar_ratio > VERIFY_EXTENT_RATIO or scale_ratio > VERIFY_EXTENT_RATIO


def check_placement_with_code(obj_pos, obj_top_z, target_pos, target_extent, object_height,
                              obj_extent=None, expected_extent=None,
                              obj_oriented_extent=None, expected_oriented_extent=None,
                              xy_tol=None):
    """
    3D placement check returning a failure reason_code alongside the human reason.

    Returns (result, reason, placement_error_m, reason_code), where reason_code
    is None on success or one of ('off_target', 'wrong_height', 'fell_over').
    """
    dx = obj_pos[0] - target_pos[0]
    dy = obj_pos[1] - target_pos[1]
    err = float(np.hypot(dx, dy))
    if xy_tol is not None:
        tol = [float(xy_tol), float(xy_tol)]
    elif target_extent is not None:
        tol = [max(e / 2.0 - VERIFY_XY_MARGIN, VERIFY_MIN_XY_TOL) for e in target_extent[:2]]
    else:
        tol = [VERIFY_MIN_XY_TOL, VERIFY_MIN_XY_TOL]
    if abs(dx) > tol[0] or abs(dy) > tol[1]:
        return 'failure', f'object not on target (xy off by {err * 100:.1f} cm)', err, 'off_target'
    dz = obj_top_z - (target_pos[2] + object_height)
    if abs(dz) > VERIFY_Z_TOL:
        return 'failure', f'object at wrong height (dz {dz * 100:.1f} cm)', err, 'wrong_height'
    if obj_oriented_extent is not None and expected_oriented_extent is not None:
        cur_ext, ref_ext = obj_oriented_extent, expected_oriented_extent
    elif obj_extent is not None and expected_extent is not None:
        cur_ext, ref_ext = obj_extent, expected_extent
    else:
        cur_ext, ref_ext = None, None
    if cur_ext is not None and ref_ext is not None and _extent_changed(cur_ext, ref_ext):
        return ('failure', 'object fell over (top surface changed shape)',
                err, 'fell_over')
    return 'success', 'object on target', err, None


PLACE_FREE_MIN_RATIO = 2.0   # target top must be this many object widths wide to pick a spot
PLACE_FINGER_CLEARANCE = 0.03  # m, extra gap to neighbours for the open fingers
PLACE_EDGE_MARGIN = 0.01     # m, keep the object this far inside the target's top face
PLACE_GRID = 9               # candidate spots per axis on the target's top face

TABLE_TARGET = 'table'
# Workspace bounds mirror vla_simulation.scene.random_layout / is_position_free.
TABLE_X_RANGE = (0.35, 0.65)
TABLE_Y_RANGE = (-0.30, -0.02)
TABLE_BASE_CLEARANCE = 0.25
TABLE_MAX_RADIUS = 0.78
TABLE_GRID_STEP = 0.02       # m, candidate spacing inside the table workspace
TABLE_LARGE_EXTENT = 0.15    # m, objects at least this wide use rectangular clearance
TABLE_VERIFY_XY_TOL = 0.025  # m, xy tolerance when verifying placement on a chosen table spot
TABLE_DEPTH_STRIDE = 4       # px, subsampling stride for depth obstacle check
TABLE_DEPTH_MIN_Z = 0.015    # m, ignore floor plane points below this height
TABLE_DEPTH_MAX_Z = 0.25     # m, ignore points above hover height


def _table_depth_obstacles(obj_pos, obj_r, depth_image):
    """Extract subsampled 3D obstacle points around the table workspace from depth_image."""
    h, w = depth_image.shape[:2]
    vs, us = np.mgrid[0:h:TABLE_DEPTH_STRIDE, 0:w:TABLE_DEPTH_STRIDE]
    ds = depth_image[vs, us]
    valid = np.isfinite(ds) & (ds > camera_model.NEAR) & (ds < 2.0)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    pts = camera_model.backproject(us[valid], vs[valid], ds[valid])
    pad = GRIPPER_HALF_Y + 0.03
    keep = (
        (pts[:, 2] > TABLE_DEPTH_MIN_Z)
        & (pts[:, 2] < TABLE_DEPTH_MAX_Z)
        & (pts[:, 0] >= TABLE_X_RANGE[0] - pad)
        & (pts[:, 0] <= TABLE_X_RANGE[1] + pad)
        & (pts[:, 1] >= TABLE_Y_RANGE[0] - pad)
        & (pts[:, 1] <= TABLE_Y_RANGE[1] + pad)
    )
    pts = pts[keep]
    if pts.shape[0] == 0:
        return pts
    r_excl = obj_r + TARGET_EXCLUSION_PAD
    d_obj = np.hypot(pts[:, 0] - float(obj_pos[0]), pts[:, 1] - float(obj_pos[1]))
    return pts[d_obj > r_excl]


def _table_obstacle_gap(x, y, obj_r, obs):
    """Return signed clearance (m) between an object circle at (x, y) and an obstacle."""
    ox, oy, hx, hy, is_box = obs
    if is_box:
        cx = abs(x - ox) - (hx + obj_r)
        cy = abs(y - oy) - (hy + obj_r)
        if cx > 0.0 or cy > 0.0:
            return float(np.hypot(max(cx, 0.0), max(cy, 0.0)))
        return float(max(cx, cy))
    orad = max(hx, hy)
    return float(np.hypot(x - ox, y - oy) - orad - obj_r)


def choose_table_xy(obj_pos, obj_extent, detections, exclude=(),
                    depth_image=None, place_target_z=0.03):
    """
    Pick a free floor (x, y) inside the reachable workspace for target 'table'.

    Avoids the platform, every non-excluded detection's footprint (requiring
    clearance >= PLACE_FINGER_CLEARANCE beyond object half-width when possible,
    falling back to the closest non-overlapping spot with largest clearance), and
    unlabelled 3D depth obstacles (e.g. a white cup missed by colour perception)
    against the Z-tiered yaw-0 gripper footprint. Prefers candidates close to
    obj_pos's current xy. Returns None if no non-overlapping reachable spot exists.
    """
    ref_x, ref_y = float(obj_pos[0]), float(obj_pos[1])
    obj_r = (max(float(e) for e in obj_extent[:2]) / 2.0
             if obj_extent is not None and len(obj_extent) >= 2 else 0.025)
    obstacles = []
    for label, det in detections.items():
        if label in exclude or not isinstance(det, dict) or det.get('position') is None:
            continue
        ox, oy = float(det['position'][0]), float(det['position'][1])
        ext = det.get('extent')
        if ext is not None and len(ext) >= 2:
            hx, hy = float(ext[0]) / 2.0, float(ext[1]) / 2.0
            is_box = max(float(ext[0]), float(ext[1])) >= TABLE_LARGE_EXTENT
        else:
            hx = hy = NEIGHBOUR_DEFAULT_RADIUS
            is_box = False
        obstacles.append((ox, oy, hx, hy, is_box))

    obs_pts = (_table_depth_obstacles(obj_pos, obj_r, depth_image)
               if depth_image is not None else np.empty((0, 3), dtype=np.float64))
    has_depth = obs_pts.shape[0] > 0

    nx = int(round((TABLE_X_RANGE[1] - TABLE_X_RANGE[0]) / TABLE_GRID_STEP)) + 1
    ny = int(round((TABLE_Y_RANGE[1] - TABLE_Y_RANGE[0]) / TABLE_GRID_STEP)) + 1
    xs = np.linspace(TABLE_X_RANGE[0], TABLE_X_RANGE[1], nx)
    ys = np.linspace(TABLE_Y_RANGE[0], TABLE_Y_RANGE[1], ny)
    best_clear = None
    best_clear_dist = float('inf')
    best_fallback = None
    best_fallback_key = (-float('inf'), float('inf'))

    for x in xs:
        for y in ys:
            r_base = float(np.hypot(x, y))
            if r_base < TABLE_BASE_CLEARANCE or r_base > TABLE_MAX_RADIUS:
                continue
            gap = (min(_table_obstacle_gap(x, y, obj_r, obs) for obs in obstacles)
                   if obstacles else float('inf'))
            if has_depth:
                grip_clr = _point_clearance((x, y), 0.0, place_target_z, obs_pts)
                if grip_clr < GRIPPER_CLEARANCE_MARGIN:
                    gap = min(gap, grip_clr)
            dist = float(np.hypot(x - ref_x, y - ref_y))
            if gap >= PLACE_FINGER_CLEARANCE:
                if dist < best_clear_dist:
                    best_clear = [float(x), float(y)]
                    best_clear_dist = dist
            elif gap > 0.0:
                key = (gap, -dist)
                if key > best_fallback_key:
                    best_fallback = [float(x), float(y)]
                    best_fallback_key = key

    return best_clear if best_clear is not None else best_fallback


def choose_place_xy(target_pos, target_extent, obj_extent, detections, exclude=()):
    """
    Pick where on a large target's top face to put the object.

    Objects already standing on the target (inside its top face and higher than its top)
    are kept clear of; the spot furthest from them wins, ties go to the centre. Small
    targets (stacking on a cube) and an empty target give the target's centre.
    """
    centre = [float(target_pos[0]), float(target_pos[1])]
    if target_extent is None or obj_extent is None:
        return centre
    obj_r = max(float(e) for e in obj_extent[:2]) / 2.0
    half = [float(e) / 2.0 for e in target_extent[:2]]
    if min(half) * 2.0 < PLACE_FREE_MIN_RATIO * 2.0 * obj_r:
        return centre
    occupants = []
    for label, det in detections.items():
        if label in exclude or det is None or det.get('position') is None:
            continue
        x, y = det['position'][:2]
        top = det.get('top_z', det['position'][2] if len(det['position']) > 2 else None)
        if top is None or top <= target_pos[2] + 0.01:
            continue
        if abs(x - centre[0]) > half[0] or abs(y - centre[1]) > half[1]:
            continue
        ext = det.get('extent') or [0.05, 0.05]
        occupants.append((float(x), float(y), max(float(e) for e in ext[:2]) / 2.0))
    if not occupants:
        return centre
    inset = [h - obj_r - PLACE_EDGE_MARGIN for h in half]
    if min(inset) <= 0:
        return centre
    best, best_score = centre, -np.inf
    for gx in np.linspace(-inset[0], inset[0], PLACE_GRID):
        for gy in np.linspace(-inset[1], inset[1], PLACE_GRID):
            x, y = centre[0] + gx, centre[1] + gy
            gap = min(np.hypot(x - ox, y - oy) - orad - obj_r for ox, oy, orad in occupants)
            # Enough gap is enough: beyond it prefer spots nearer the centre.
            score = min(gap, PLACE_FINGER_CLEARANCE + 0.02) - 0.1 * np.hypot(gx, gy)
            if score > best_score:
                best, best_score = [float(x), float(y)], score
    return best


def check_placement(obj_pos, obj_top_z, target_pos, target_extent, object_height,
                    obj_extent=None, expected_extent=None,
                    obj_oriented_extent=None, expected_oriented_extent=None):
    """
    3D placement check.

    Success iff the object's xy is within the target's extent (per axis, inset by
    VERIFY_XY_MARGIN, at least VERIFY_MIN_XY_TOL), its top is at
    target top + object height (within VERIFY_Z_TOL), and (when both oriented or
    axis-aligned extents are available) its top-surface footprint matches what was
    first seen. Returns (result, reason, placement_error_m), placement error being
    the xy distance.
    """
    result, reason, err, _ = check_placement_with_code(
        obj_pos, obj_top_z, target_pos, target_extent, object_height,
        obj_extent=obj_extent, expected_extent=expected_extent,
        obj_oriented_extent=obj_oriented_extent,
        expected_oriented_extent=expected_oriented_extent)
    return result, reason, err


def select_step_skill(skill, target, act_failed=False):
    """Return 'act' or 'scripted' for a step; scripted if ACT just failed it (#28)."""
    if skill == 'act' and target != TABLE_TARGET and not act_failed:
        return 'act'
    return 'scripted'


def build_act_goal(goal_id, obj_label, tgt_label, object_xy, target_xy,
                   target_top_z, object_bottom_z=0.0, max_seconds=ACT_MAX_SECONDS):
    """Build the /skill/act/goal payload dict for one ACT skill step (heights: #26)."""
    return {
        'id': int(goal_id),
        'object': str(obj_label),
        'target': str(tgt_label),
        'object_xy': [float(object_xy[0]), float(object_xy[1])],
        'target_xy': [float(target_xy[0]), float(target_xy[1])],
        'target_top_z': float(target_top_z),
        'object_bottom_z': float(object_bottom_z),
        'max_seconds': float(max_seconds),
    }


def map_act_result(result):
    """
    Map a /skill/act/result outcome string to (next_state, send_cancel).

    Always transitions to HOME so the verifier decides success or failure.
    """
    if result in ('released', 'cancelled'):
        return 'HOME', False
    return 'HOME', True


def act_goal_timed_out(elapsed, max_seconds=ACT_MAX_SECONDS,
                       grace_seconds=ACT_RESULT_GRACE_SECONDS):
    """Return True if an active ACT goal exceeded max_seconds + grace_seconds."""
    return elapsed > float(max_seconds) + float(grace_seconds)


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')
        self.get_logger().info('Initializing Planner Node...')

        self.declare_parameter('skill', 'scripted')
        skill = str(self.get_parameter('skill').value).strip().lower()
        if skill not in VALID_SKILLS:
            raise ValueError(
                f'Invalid skill parameter {skill!r}; expected one of {VALID_SKILLS}')
        self.skill = skill

        self.task_sub = self.create_subscription(
            String, '/task_plan', self.task_callback, 10)
        self.perception_sub = self.create_subscription(
            String, '/perception/detections', self.perception_callback, 10)
        self.depth_sub = self.create_subscription(
            Image, '/camera/depth/image_raw', self.depth_callback, 10)
        self.joint_state_sub = self.create_subscription(
            Float64MultiArray, '/joint_states', self.joint_state_callback, 10)
        self.joint_pub = self.create_publisher(Float64MultiArray, '/joint_commands', 10)
        self.status_pub = self.create_publisher(String, '/task_status', 10)
        self.act_goal_pub = self.create_publisher(String, ACT_GOAL_TOPIC, 10)
        self.act_cancel_pub = self.create_publisher(String, ACT_CANCEL_TOPIC, 10)
        self.act_result_sub = self.create_subscription(
            String, ACT_RESULT_TOPIC, self.act_result_callback, 10)

        self.state = 'IDLE'
        self.state_start = self.now()
        self.current_task = None
        self.step_skill = None
        self.act_failed_step = None  # (object, target) of the last failed ACT step (#28)
        self.next_act_goal_id = 1
        self.active_act_goal_id = None
        self.object_pos = None   # grasp target [x, y, z]
        self.target_pos = None   # target top-surface centre [x, y, top_z]
        self.place_xy = None     # where on the target to release (free spot on a large target)
        self.object_height = DEFAULT_OBJECT_HEIGHT
        self.object_extent = None  # [dx, dy] top-surface extent stored at LOCATING
        self.reference_extent = None  # first-seen extent of the object (fallen-object check)
        # first-seen oriented extent [long, short] of the object (fallen-object check)
        self.reference_oriented_extent = None
        # label -> first top-surface extent seen in this session. Objects start upright, so this
        # is the upright footprint; a retry must not take an already-fallen object as reference.
        self.first_extents = {}
        # label -> first oriented top-surface extent [long, short] seen in this session.
        self.first_oriented_extents = {}
        # label -> first top-surface height seen in this session. Objects start on the floor, so
        # this is the real object height even when later picked from a stack.
        self.first_heights = {}
        self.pick_yaw = 0.0
        self.target_info = None  # {'source': '3d'|'2d', 'extent', 'pixel'} stored at LOCATING
        self.current_joints = None
        self.detect_ema = {}
        self.depth_image = None
        self.prev_cmd = None
        self.state_arm_target = None
        self.finger_history = deque(maxlen=30)  # (time, (left, right))

        # IK solver in its own headless PyBullet instance.
        self.ik_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.ik_client)
        self.robot_id = p.loadURDF(
            'franka_panda/panda.urdf', useFixedBase=True, physicsClientId=self.ik_client)
        for i, q in enumerate(HOME_JOINTS):
            p.resetJointState(self.robot_id, i, q, physicsClientId=self.ik_client)

        # Camera geometry is shared with the simulator and perception via camera_model.
        self.cam_pos = camera_model.camera_position()

        self.timer = self.create_timer(CONTROL_DT, self.control_loop)
        self.get_logger().info(f'Planner Node Ready (skill={self.skill}).')

    # ------------------------------------------------------------------ state

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def set_state(self, state):
        self.state = state
        self.state_start = self.now()
        self.state_arm_target = None
        if state == 'VERIFYING':
            self.detect_ema = {}  # judge the final scene, not lagged averages
        self.publish_status()

    def publish_status(self, result=None, reason=None, placement_error_m=None,
                       reason_code=None):
        status = {'state': self.state}
        if self.current_task:
            status['task'] = self.current_task
            status['skill'] = self.step_skill or select_step_skill(
                self.skill, self.current_task.get('target'))
        if result is not None:
            status['result'] = result
        if reason is not None:
            status['reason'] = reason
        if placement_error_m is not None:
            status['placement_error_m'] = placement_error_m
        if reason_code is not None:
            status['reason_code'] = reason_code
        self.status_pub.publish(String(data=json.dumps(status)))

    def finish(self, result, message, reason=None, placement_error_m=None,
               reason_code=None):
        if result == 'failure':
            if reason_code is None:
                reason_code = 'unknown'
            elif reason_code not in REASON_CODES:
                raise ValueError(f'Invalid reason_code: {reason_code!r}')
        if reason is not None:
            message = f'{message} ({reason})'
        if placement_error_m is not None:
            message = f'{message} [placement error {placement_error_m * 100:.1f} cm]'
        if result == 'success':
            self.act_failed_step = None
            self.get_logger().info(message)
        else:
            # ACT is deterministic: in an unchanged scene it repeats the same failure (#28).
            # Only judged attempts count; failing to locate the object says nothing about ACT.
            if self.step_skill == 'act' and self.state == 'VERIFYING' and self.current_task:
                self.act_failed_step = (self.current_task['object'], self.current_task['target'])
            self.get_logger().warn(message)
        self.state = 'IDLE'
        self.publish_status(result, reason, placement_error_m, reason_code)
        self.current_task = None
        self.step_skill = None

    # -------------------------------------------------------------- callbacks

    def task_callback(self, msg):
        try:
            task = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'Failed to parse task: {e}')
            return
        self.get_logger().info(f'Received Task: {task}')
        if task.get('action') != 'pick_and_place':
            self.get_logger().warn(f"Unsupported action: {task.get('action')}")
            return
        if 'unknown' in (task.get('object'), task.get('target')):
            self.get_logger().warn('Task has an unknown object or target; ignoring.')
            return
        if self.state != 'IDLE':
            self.get_logger().warn(f'Busy ({self.state}); ignoring new task.')
            return
        self.current_task = task
        step = (task.get('object'), task.get('target'))
        if self.act_failed_step != step:
            self.act_failed_step = None  # a different step: ACT is the first choice again
        self.step_skill = select_step_skill(
            self.skill, task.get('target'), act_failed=self.act_failed_step is not None)
        if self.act_failed_step is not None:
            self.get_logger().warn(
                f'ACT failed {step[0]} -> {step[1]}; retrying with the scripted skill.')
        self.active_act_goal_id = None
        self.object_pos = None
        self.target_pos = None
        self.place_xy = None
        self.object_height = DEFAULT_OBJECT_HEIGHT
        self.object_extent = None
        self.reference_extent = None
        self.reference_oriented_extent = None
        self.pick_yaw = 0.0
        self.target_info = None
        self.detect_ema = {}
        self.prev_cmd = None  # re-seed the command ramp from the measured joints
        self.set_state('LOCATING')

    def joint_state_callback(self, msg):
        self.current_joints = list(msg.data)
        if len(self.current_joints) >= NUM_ARM_JOINTS + 2:
            fingers = tuple(self.current_joints[NUM_ARM_JOINTS:NUM_ARM_JOINTS + 2])
            self.finger_history.append((self.now(), fingers))

    def depth_callback(self, msg):
        try:
            self.depth_image = np.frombuffer(msg.data, dtype=np.float32).reshape(
                (msg.height, msg.width))
        except ValueError as e:
            self.get_logger().error(f'Depth parse error: {e}')

    def perception_callback(self, msg):
        try:
            raw = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'Perception parse error: {e}')
            return
        if not isinstance(raw, dict):
            self.get_logger().error('Perception message is not a JSON object.')
            return

        if self.state == 'LOCATING' and self.current_task and not self._at_home_for_locate():
            return

        detections = parse_detections(raw)
        for name, det in detections.items():
            self.detect_ema[name] = smooth_detection(self.detect_ema.get(name), det)
        detections = {k: self.detect_ema[k] for k in detections}

        if self.state == 'LOCATING' and self.current_task:
            self.locate(detections)
        elif self.state == 'VERIFYING' and self.current_task:
            self.verify(detections)

    def locate(self, detections):
        obj_name = self.current_task['object']
        tgt_name = self.current_task['target']

        obj = detections.get(obj_name)
        if obj is not None:
            if obj['position'] is not None:
                top_z = obj['top_z']
                xy = obj['position'][:2]
                extent = list(obj['extent'][:2]) if obj['extent'] is not None else None
                oe = obj.get('oriented_extent')
                oriented_extent = list(oe[:2]) if oe is not None and len(oe) >= 2 else None
            else:
                world = self.pixel_to_world(*obj['pixel'], plane_z=OBJECT_PLANE_Z)
                top_z = DEFAULT_OBJECT_HEIGHT
                xy = world[:2] if world else None
                extent = None
                oriented_extent = None
            if xy is not None:
                if obj['position'] is not None and top_z is not None:
                    self.first_heights.setdefault(obj_name, top_z)
                    height = self.first_heights[obj_name]
                    grasp_height = top_z
                else:
                    height = DEFAULT_OBJECT_HEIGHT
                    grasp_height = DEFAULT_OBJECT_HEIGHT
                self.object_height = height
                self.object_extent = extent
                if extent is not None:
                    self.first_extents.setdefault(obj_name, extent)
                self.reference_extent = self.first_extents.get(obj_name, extent)
                if oriented_extent is not None:
                    self.first_oriented_extents.setdefault(obj_name, oriented_extent)
                self.reference_oriented_extent = self.first_oriented_extents.get(
                    obj_name, oriented_extent)
                self.object_pos = [xy[0], xy[1], grasp_z(grasp_height)]

        if tgt_name == TABLE_TARGET:
            if self.object_pos is not None:
                all_dets = {**self.detect_ema, **detections}
                chosen = choose_table_xy(
                    self.object_pos[:2], self.object_extent, all_dets, exclude=(obj_name,),
                    depth_image=self.depth_image,
                    place_target_z=place_z(0.0, self.object_height))
                if chosen is not None:
                    self.target_pos = [chosen[0], chosen[1], 0.0]
                    self.place_xy = [chosen[0], chosen[1]]
                    self.target_info = {
                        'source': 'table',
                        'extent': [2.0 * TABLE_VERIFY_XY_TOL, 2.0 * TABLE_VERIFY_XY_TOL],
                        'pixel': None,
                    }
        else:
            tgt = detections.get(tgt_name)
            if tgt is not None:
                if tgt['position'] is not None:
                    self.target_pos = list(tgt['position'][:2]) + [tgt['top_z']]
                    self.target_info = {'source': '3d', 'extent': tgt['extent'],
                                        'pixel': tgt['pixel']}
                else:
                    u, v = tgt['pixel']
                    depth_m = self.get_depth_at(u, v, k=2)
                    world = self.pixel_to_world(u, v, plane_z=0.04, depth_m=depth_m)
                    if world:
                        self.target_pos = world
                        self.target_info = {'source': '2d', 'extent': None, 'pixel': [u, v]}

        if self.object_pos and self.target_pos:
            all_dets = {**self.detect_ema, **detections}
            if self.target_info.get('source') != 'table':
                self.place_xy = list(self.target_pos[:2])
                if self.target_info.get('source') == '3d':
                    self.place_xy = choose_place_xy(
                        self.target_pos, self.target_info.get('extent'), self.object_extent,
                        all_dets, exclude=(obj_name, tgt_name))
            step_skill = self.step_skill or select_step_skill(self.skill, tgt_name)
            self.step_skill = step_skill
            if step_skill == 'act':
                self.get_logger().info(
                    f'Located {obj_name} (height {self.object_height:.3f}) grasp at '
                    f'{np.round(self.object_pos, 3).tolist()}, {tgt_name} top at '
                    f'{np.round(self.target_pos, 3).tolist()} ({self.target_info["source"]}), '
                    f'place at {np.round(self.place_xy, 3).tolist()} -> {ACT_SKILL_STATE}')
                self._start_act_skill()
                return
            desired_yaw = choose_pick_yaw(
                self.object_pos[:2], obj_name, all_dets,
                depth_image=self.depth_image,
                obj_extent=self.object_extent,
                pick_z=self.object_pos[2])
            self.pick_yaw = self._best_pick_yaw(self.object_pos, desired_yaw)
            self.get_logger().info(
                f'Located {obj_name} (height {self.object_height:.3f}, '
                f'yaw {np.degrees(self.pick_yaw):.0f} deg) grasp at '
                f'{np.round(self.object_pos, 3).tolist()}, {tgt_name} top at '
                f'{np.round(self.target_pos, 3).tolist()} ({self.target_info["source"]}), '
                f'place at {np.round(self.place_xy, 3).tolist()}')
            self.set_state('MOVING_TO_PICK')

    def _start_act_skill(self):
        goal_id = self.next_act_goal_id
        self.next_act_goal_id += 1
        self.active_act_goal_id = goal_id
        goal = build_act_goal(
            goal_id,
            self.current_task['object'],
            self.current_task['target'],
            self.object_pos[:2],
            self.place_xy,
            self.target_pos[2],
            object_bottom_z=max(0.0, self.object_pos[2] + GRASP_DEPTH - self.object_height),
            max_seconds=ACT_MAX_SECONDS,
        )
        self.prev_cmd = None
        self.set_state(ACT_SKILL_STATE)
        self.act_goal_pub.publish(String(data=json.dumps(goal)))
        self.get_logger().info(f'Dispatched ACT skill goal: {goal}')

    def _leave_act_skill(self, next_state, send_cancel=False):
        goal_id = self.active_act_goal_id
        self.active_act_goal_id = None
        if send_cancel and goal_id is not None:
            self.act_cancel_pub.publish(String(data=json.dumps({'id': int(goal_id)})))
        self.prev_cmd = None
        self.set_state(next_state)

    def act_result_callback(self, msg):
        if self.state != ACT_SKILL_STATE or self.active_act_goal_id is None:
            return
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'ACT result parse error: {e}')
            return
        if not isinstance(payload, dict):
            self.get_logger().error('ACT result message is not a JSON object.')
            return
        msg_id = payload.get('id')
        if isinstance(msg_id, bool) or not isinstance(msg_id, int):
            return
        if msg_id != self.active_act_goal_id:
            return
        result = payload.get('result')
        message = payload.get('message', '')
        steps = payload.get('policy_steps')
        next_state, send_cancel = map_act_result(result)
        summary = (
            f'ACT skill goal {msg_id} finished: result={result!r} '
            f'steps={steps} msg={message!r} -> {next_state}'
            f'{" (cancel)" if send_cancel else ""}')
        if send_cancel:
            self.get_logger().warn(summary)
        else:
            self.get_logger().info(summary)
        self._leave_act_skill(next_state, send_cancel=send_cancel)

    def verify(self, detections):
        obj = detections.get(self.current_task['object'])
        if obj is None:
            return  # keep waiting; the control loop fails after VERIFY_TIMEOUT
        info = self.target_info or {}
        # The target pose comes from LOCATING: a stacked object hides its target's top.
        if obj['position'] is not None and info.get('source') in ('3d', 'table'):
            xy_tol = TABLE_VERIFY_XY_TOL if info.get('source') == 'table' else None
            result, reason, err, code = check_placement_with_code(
                obj['position'], obj['top_z'], self.target_pos,
                info.get('extent'), self.object_height,
                obj_extent=obj.get('extent'), expected_extent=self.reference_extent,
                obj_oriented_extent=obj.get('oriented_extent'),
                expected_oriented_extent=self.reference_oriented_extent,
                xy_tol=xy_tol)
            self.finish(result, f'{result.upper()}: placement check', reason, err,
                        reason_code=code)
            return
        # 2D fallback: no 3D position for the object or the target.
        if obj['pixel'] is None or info.get('pixel') is None:
            return
        dist = float(np.linalg.norm(np.array(obj['pixel']) - np.array(info['pixel'])))
        self.get_logger().info(f'2D verification distance: {dist:.1f} px')
        if dist < VERIFY_PX_THRESHOLD:
            self.finish('success', 'SUCCESS: placement check', 'verified in 2D only')
        else:
            self.finish('failure', 'FAILURE: placement check',
                        f'object not on target ({dist:.0f} px off, 2D only)',
                        reason_code='off_target')

    # --------------------------------------------------------------- geometry

    def get_depth_at(self, u, v, k=1):
        if self.depth_image is None:
            return None
        u, v = int(u), int(v)
        patch = self.depth_image[max(0, v - k):v + k + 1, max(0, u - k):u + k + 1]
        patch = patch[np.isfinite(patch) & (patch > 0)]
        if patch.size == 0:
            return None
        return float(np.median(patch))

    def pixel_to_world(self, u, v, plane_z, depth_m=None):
        """
        Back-project pixel (u, v) into the world frame.

        With depth_m (camera z-depth in metres) the point is placed along the
        pixel ray at that depth; otherwise the ray is intersected with z = plane_z.
        """
        if depth_m is not None and depth_m > 0:
            return [float(x) for x in camera_model.backproject([u], [v], [depth_m])[0]]
        ray_dir = camera_model.backproject([u], [v], [1.0])[0] - self.cam_pos
        ray_dir /= np.linalg.norm(ray_dir)
        if abs(ray_dir[2]) < 1e-6:
            return None
        t = (plane_z - self.cam_pos[2]) / ray_dir[2]
        if t <= 0:
            return None
        point = self.cam_pos + t * ray_dir
        return [float(point[0]), float(point[1]), float(plane_z)]

    def _best_pick_yaw(self, target_pos, desired_yaw):
        """Pick between desired_yaw and its 180-deg equivalent by lowest IK error."""
        if abs(desired_yaw) < 1e-6:
            return 0.0
        alt_yaw = desired_yaw - float(np.copysign(np.pi, desired_yaw))
        seed = (self.current_joints[:NUM_ARM_JOINTS]
                if self.current_joints is not None
                and len(self.current_joints) >= NUM_ARM_JOINTS
                else HOME_JOINTS)
        best_yaw = desired_yaw
        best_err = float('inf')
        hover_pos = [target_pos[0], target_pos[1], HOVER_Z]
        for yaw in (desired_yaw, alt_yaw):
            orn = p.getQuaternionFromEuler([np.pi, 0, yaw])
            for i, q in enumerate(seed):
                p.resetJointState(self.robot_id, i, q, physicsClientId=self.ik_client)
            q_hover = p.calculateInverseKinematics(
                self.robot_id, EE_LINK, hover_pos, orn,
                residualThreshold=0.001, maxNumIterations=100,
                physicsClientId=self.ik_client)
            for i in range(NUM_ARM_JOINTS):
                p.resetJointState(self.robot_id, i, q_hover[i], physicsClientId=self.ik_client)
            q_pick = p.calculateInverseKinematics(
                self.robot_id, EE_LINK, target_pos, orn,
                residualThreshold=0.001, maxNumIterations=100,
                physicsClientId=self.ik_client)
            for i in range(NUM_ARM_JOINTS):
                p.resetJointState(self.robot_id, i, q_pick[i], physicsClientId=self.ik_client)
            fk_pos = p.getLinkState(
                self.robot_id, EE_LINK, computeForwardKinematics=True,
                physicsClientId=self.ik_client)[4]
            err = float(np.linalg.norm(np.array(fk_pos) - np.array(target_pos)))
            if err < best_err:
                best_err = err
                best_yaw = yaw
        return best_yaw

    def calculate_ik(self, target_pos, yaw=0.0):
        target_orn = p.getQuaternionFromEuler([np.pi, 0, yaw])  # gripper pointing down
        # Seed IK with the measured joints to avoid jumps between solutions.
        if self.current_joints is not None:
            for i in range(min(NUM_ARM_JOINTS, len(self.current_joints))):
                p.resetJointState(self.robot_id, i, self.current_joints[i],
                                  physicsClientId=self.ik_client)
        joint_poses = p.calculateInverseKinematics(
            self.robot_id, EE_LINK, target_pos, target_orn,
            residualThreshold=0.001, maxNumIterations=100,
            physicsClientId=self.ik_client)
        return list(joint_poses)[:NUM_ARM_JOINTS]

    def arm_target_position(self, key):
        if key == 'pick_hover':
            return [self.object_pos[0], self.object_pos[1], HOVER_Z]
        if key == 'pick':
            return list(self.object_pos)
        place_xy = self.place_xy or self.target_pos[:2]
        if key == 'place_hover':
            return [place_xy[0], place_xy[1], HOVER_Z]
        if key == 'place':
            return [place_xy[0], place_xy[1],
                    place_z(self.target_pos[2], self.object_height)]
        return list(HOME_POS)

    # ---------------------------------------------------------------- control

    def control_loop(self):
        elapsed = self.now() - self.state_start

        if self.state == 'LOCATING':
            if elapsed > LOCATE_TIMEOUT:
                task = self.current_task or {}
                obj_name = task.get('object', 'object')
                tgt_name = task.get('target', 'target')
                if self.object_pos is None and self.target_pos is None:
                    code, reason = 'not_found', f'{obj_name} and {tgt_name} not visible'
                elif self.object_pos is None:
                    code, reason = 'not_found', f'{obj_name} not visible'
                elif tgt_name == TABLE_TARGET:
                    code, reason = 'target_not_found', 'no free spot on table'
                else:
                    code, reason = 'target_not_found', f'{tgt_name} not visible'
                self.finish('failure', 'Could not locate object/target; giving up.',
                            reason=reason, reason_code=code)
                return
            self.publish_joints(HOME_JOINTS, GRIPPER_OPEN)
            return
        if self.state == 'VERIFYING':
            if elapsed > VERIFY_TIMEOUT:
                self.finish('failure', 'FAILURE: placement check', 'object not visible',
                            reason_code='not_found')
            return
        if self.state == ACT_SKILL_STATE:
            if act_goal_timed_out(elapsed, ACT_MAX_SECONDS, ACT_RESULT_GRACE_SECONDS):
                self.get_logger().warn(
                    f'ACT skill goal {self.active_act_goal_id} timed out after '
                    f'{ACT_MAX_SECONDS + ACT_RESULT_GRACE_SECONDS:.0f}s '
                    '(reason: timeout) -> HOME (cancel)')
                self._leave_act_skill('HOME', send_cancel=True)
            return
        if self.state not in STATES:
            return
        if (self.state in ('LIFTING', 'MOVING_TO_PLACE', 'DESCENDING_PLACE')
                and self.grasp_is_empty()):
            self.finish('failure', 'Object dropped during transport.',
                        reason='object slipped from gripper', reason_code='dropped')
            return

        target_key, gripper, min_t, max_t, next_state = STATES[self.state]
        if self.state_arm_target is None:
            # Solve IK once per state, seeded from the measured configuration.
            yaw = self.pick_yaw if target_key in ('pick_hover', 'pick') else 0.0
            self.state_arm_target = self.calculate_ik(
                self.arm_target_position(target_key), yaw=yaw)

        self.publish_joints(self.state_arm_target, gripper)

        if elapsed < min_t:
            return
        if self.goal_reached():
            if self.state == 'GRASPING' and self.grasp_is_empty():
                self.finish('failure', 'Grasp failed: the gripper closed on nothing.',
                            reason='gripper closed on nothing', reason_code='grasp_empty')
                return
            self.get_logger().info(f'{self.state} done -> {next_state}')
            self.set_state(next_state)
        elif elapsed > max_t:
            if self.state == 'GRASPING' and self.grasp_is_empty():
                self.finish('failure', 'Grasp failed: the gripper closed on nothing.',
                            reason='gripper closed on nothing', reason_code='grasp_empty')
                return
            if self.state == 'RELEASING':
                self.finish('failure', 'Release timed out: the gripper did not open.',
                            reason='RELEASING timed out', reason_code='timeout')
                return
            self.get_logger().warn(
                f'{self.state} timed out after {max_t:.0f}s -> {next_state}')
            self.set_state(next_state)

    def goal_reached(self):
        if self.state == 'GRASPING':
            return self.fingers_stable()
        if self.state == 'RELEASING':
            fingers = self.latest_fingers()
            return fingers is not None and min(fingers) > GRIPPER_OPEN - 0.005
        return self.arm_reached(self.state_arm_target)

    def latest_fingers(self):
        return self.finger_history[-1][1] if self.finger_history else None

    def fingers_stable(self):
        recent = [f for t, f in self.finger_history
                  if t >= self.now() - FINGER_STABLE_WINDOW and t >= self.state_start]
        if len(recent) < 3:
            return False
        spread = np.ptp(np.array(recent), axis=0)
        return bool(spread.max() < FINGER_STABLE_TOL)

    def grasp_is_empty(self):
        fingers = self.latest_fingers()
        return fingers is not None and max(fingers) < GRASP_EMPTY_WIDTH

    def _at_home_for_locate(self):
        if self.current_joints is None or len(self.current_joints) < NUM_ARM_JOINTS:
            return True
        if self.now() - self.state_start > 3.0:
            return True
        err = np.abs(np.array(self.current_joints[:NUM_ARM_JOINTS]) - np.array(HOME_JOINTS))
        return bool(err.max() < REACHED_TOL)

    def arm_reached(self, target):
        if self.prev_cmd is None or self.current_joints is None:
            return False
        if len(self.current_joints) < NUM_ARM_JOINTS:
            return False
        cmd_done = np.allclose(self.prev_cmd[:NUM_ARM_JOINTS], target, atol=1e-6)
        err = np.abs(np.array(self.current_joints[:NUM_ARM_JOINTS]) - np.array(target))
        return bool(cmd_done and err.max() < REACHED_TOL)

    def publish_joints(self, arm_target, gripper):
        # Start the ramp from where the arm actually is.
        if self.prev_cmd is None:
            if self.current_joints is not None and len(self.current_joints) >= NUM_ARM_JOINTS:
                self.prev_cmd = list(self.current_joints[:NUM_ARM_JOINTS])
            else:
                self.prev_cmd = list(arm_target)

        # Rate-limit arm joints; the gripper command passes straight through.
        max_step = MAX_JOINT_SPEED * CONTROL_DT
        arm_cmd = []
        for q_prev, q_target in zip(self.prev_cmd, arm_target):
            arm_cmd.append(q_prev + float(np.clip(q_target - q_prev, -max_step, max_step)))
        self.prev_cmd = arm_cmd

        msg = Float64MultiArray()
        msg.data = [float(x) for x in arm_cmd] + [float(gripper), float(gripper)]
        self.joint_pub.publish(msg)

    def destroy_node(self):
        if p.isConnected(self.ik_client):
            p.disconnect(self.ik_client)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
