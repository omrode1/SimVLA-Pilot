"""
Scripted centring before release for the learned pick-and-place skill (#26).

ACT carries the object but lets go ~2 cm (median) off the target centre, too far for a
cube-on-cube stack. PlacementCorrector passes the policy's actions through until the policy
opens the gripper on a held, lifted object. It then keeps the gripper closed, centres the
gripper over the target, lowers it, releases and retreats straight up.

Inputs are the measured joints, the target xy and the target's top height: no ground truth about
the held object. ROS-free, numpy only.
"""

import numpy as np

NUM_ARM_JOINTS = 7
GRIPPER_CLOSE_THRESHOLD = 0.5
EMPTY_GRIP_WIDTH = 0.01  # m; narrower than this while closed means nothing is held
MIN_CLOSED_STEPS = 5
MIN_LIFT = 0.03  # m above the grasp height before an opening counts as a placement
MAX_CORRECTION = 0.10  # m; further off than this the policy is lost, leave its release alone
RELEASE_CLEARANCE = 0.01  # m between the held object's bottom and the target top at release
TRANSIT_CLEARANCE = 0.03
CARTESIAN_STEP = 0.015  # m per 10 Hz step
REACHED_TOL = 0.003
MAX_PHASE_STEPS = 40
OPEN_STEPS = 6
RETREAT_HEIGHT = 0.12
TRIM_GAIN = 0.3
MAX_TRIM = 0.02

# Panda DH parameters (Craig): a, d, alpha per joint; then the fixed flange -> grasptarget offset.
_PANDA_DH = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -np.pi / 2),
    (0.0, 0.316, np.pi / 2),
    (0.0825, 0.0, np.pi / 2),
    (-0.0825, 0.384, -np.pi / 2),
    (0.0, 0.0, np.pi / 2),
    (0.088, 0.0, np.pi / 2),
)
_FLANGE_TO_GRASPTARGET_Z = 0.107 + 0.105


def ee_kinematics(joints) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return position (3,), rotation (3, 3) and Jacobian (6, 7) of panda_grasptarget."""
    rot, pos = np.eye(3), np.zeros(3)
    axes, origins = [], []
    for (a, d, alpha), q in zip(_PANDA_DH, np.asarray(joints, dtype=np.float64)):
        ca, sa, cq, sq = np.cos(alpha), np.sin(alpha), np.cos(q), np.sin(q)
        pos = pos + rot @ np.array([a, -sa * d, ca * d])
        rot = rot @ np.array([[cq, -sq, 0.0], [sq * ca, cq * ca, -sa], [sq * sa, cq * sa, ca]])
        axes.append(rot[:, 2])
        origins.append(pos)
    pos = pos + rot[:, 2] * _FLANGE_TO_GRASPTARGET_Z
    jac = np.array([np.r_[np.cross(z, pos - o), z] for z, o in zip(axes, origins)]).T
    return pos, rot, jac


def solve_ik(position, rotation, seed, iterations: int = 30) -> np.ndarray:
    """Damped least squares from seed (a nearby pose) to the given gripper pose."""
    q = np.array(seed, dtype=np.float64)
    for _ in range(iterations):
        pos, rot, jac = ee_kinematics(q)
        rot_err = 0.5 * sum(np.cross(rot[:, i], rotation[:, i]) for i in range(3))
        err = np.r_[np.asarray(position) - pos, rot_err]
        if np.linalg.norm(err) < 1e-5:
            break
        q += jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
    return q


class PlacementCorrector:
    """Filter 8-D policy actions (7 joints + gripper close) at 10 Hz; see the module docstring."""

    def __init__(self, target_xy, target_top_z: float, object_bottom_z: float = 0.0):
        """Create the filter for one pick-and-place step."""
        self.target_xy = np.asarray(target_xy, dtype=np.float64)
        self.target_top_z = float(target_top_z)
        self.object_bottom_z = float(object_bottom_z)  # where the object stood before the pick
        self.phase = 'follow'
        self.correction = None  # m, xy distance to the target when the policy let go
        self._closed_steps = 0
        self._grasp_z = np.inf
        self._phase_steps = 0

    @property
    def active(self) -> bool:
        """Return True once the scripted motion has taken over."""
        return self.phase != 'follow'

    @property
    def done(self) -> bool:
        """Return True once the object is released and the gripper has retreated."""
        return self.phase == 'done'

    def _enter(self, phase: str, goal) -> None:
        self.phase, self._goal, self._phase_steps = phase, np.array(goal), 0
        self._trim = np.zeros(3)

    def _follow(self, state, action, pos, rot):
        if action[NUM_ARM_JOINTS] >= GRIPPER_CLOSE_THRESHOLD:
            self._closed_steps += 1
            self._grasp_z = min(self._grasp_z, pos[2])
            return action
        off = float(np.linalg.norm(pos[:2] - self.target_xy))
        held = (self._closed_steps >= MIN_CLOSED_STEPS
                and state[NUM_ARM_JOINTS] > EMPTY_GRIP_WIDTH
                and pos[2] > self._grasp_z + MIN_LIFT)
        if not held or off > MAX_CORRECTION:
            self._closed_steps, self._grasp_z = 0, np.inf
            return action
        self.correction = off
        # The object's bottom hangs this far below the gripper.
        hang = self._grasp_z - self.object_bottom_z
        self._release_z = self.target_top_z + hang + RELEASE_CLEARANCE
        self._rot, self._q, self._waypoint = rot, np.array(state[:NUM_ARM_JOINTS]), pos
        transit_z = max(pos[2], self._release_z - RELEASE_CLEARANCE + TRANSIT_CLEARANCE)
        self._enter('raise', [pos[0], pos[1], transit_z])
        return None

    def _advance(self, pos) -> None:
        arrived = (np.allclose(self._waypoint, self._goal)
                   and np.linalg.norm(pos - self._goal) < REACHED_TOL)
        if self.phase == 'open':
            if self._phase_steps >= OPEN_STEPS:
                self._enter('retreat', self._goal + [0.0, 0.0, RETREAT_HEIGHT])
        elif arrived or self._phase_steps >= MAX_PHASE_STEPS:
            if self.phase == 'raise':
                self._enter('centre', [*self.target_xy, self._goal[2]])
            elif self.phase == 'centre':
                self._enter('lower', [*self.target_xy, self._release_z])
            elif self.phase == 'lower':
                trim = self._trim
                self._enter('open', self._goal)
                self._trim = trim
            elif self.phase == 'retreat':
                self.phase = 'done'

    def step(self, state, action) -> np.ndarray:
        """Return the action to execute for the measured 8-D state and the policy's action."""
        state = np.asarray(state, dtype=np.float64)
        pos, rot, _ = ee_kinematics(state[:NUM_ARM_JOINTS])
        if self.phase == 'follow':
            passed = self._follow(state, np.asarray(action), pos, rot)
            if passed is not None:
                return passed
        self._advance(pos)
        self._phase_steps += 1
        delta = self._goal - self._waypoint
        dist = np.linalg.norm(delta)
        if dist > CARTESIAN_STEP:
            self._waypoint = self._waypoint + delta * CARTESIAN_STEP / dist
        else:
            self._waypoint = self._goal.copy()
            if self.phase in ('raise', 'centre', 'lower'):  # soft arm gains: trim the rest error
                self._trim = np.clip(
                    self._trim + TRIM_GAIN * (self._goal - pos), -MAX_TRIM, MAX_TRIM)
        self._q = solve_ik(self._waypoint + self._trim, self._rot, self._q)
        closed = 1.0 if self.phase in ('raise', 'centre', 'lower') else 0.0
        return np.r_[self._q, closed].astype(np.float32)
