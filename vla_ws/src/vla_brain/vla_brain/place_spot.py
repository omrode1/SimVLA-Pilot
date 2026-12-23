"""Where to release on a large target (ROS-free: shared with scripts/policy_eval, #30)."""

import numpy as np

PLACE_FREE_MIN_RATIO = 2.0   # target top must be this many object widths wide to pick a spot
PLACE_FINGER_CLEARANCE = 0.03  # m, extra gap to neighbours for the open fingers
PLACE_EDGE_MARGIN = 0.01     # m, keep the object this far inside the target's top face
PLACE_GRID = 9               # candidate spots per axis on the target's top face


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
