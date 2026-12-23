#!/usr/bin/env python3
"""
ROS-free closed-loop evaluator for LeRobot policies (SmolVLA, ACT, ...) in PyBullet.

Policies without language input (ACT, #22) get the task as object and target xy appended to
the state (scripts/datagen/task_code.py) when the checkpoint's state has the extra dimensions.

Runs directly against PyBullet (no rclpy) so it works both locally and on Google
Colab with ``pip install lerobot[smolvla] pybullet``.

Physics constants match ``vla_simulation/simulation_node.py``, camera geometry
matches ``scripts/datagen/generate_demos.py``, and the ground-truth placement
check is copied from ``scripts/sim_harness.py::evaluate_placement``.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _pkg in ('vla_simulation', 'vla_perception', 'vla_skills', 'vla_brain'):
    _pkg_dir = str(REPO_ROOT / 'vla_ws' / 'src' / _pkg)
    if _pkg_dir not in sys.path:
        sys.path.insert(0, _pkg_dir)
_DATAGEN_DIR = str(REPO_ROOT / 'scripts' / 'datagen')
if _DATAGEN_DIR not in sys.path:
    sys.path.insert(0, _DATAGEN_DIR)

from occupied_scenes import occupied_scene  # noqa: E402, I100
from task_code import TASK_CODE_DIM, task_code  # noqa: E402, I100
from vla_brain.place_spot import choose_place_xy  # noqa: E402, I100
from vla_simulation.policy_cameras import (  # noqa: E402, I100
    EE_LINK,
    render_policy_cameras,
)

# Copied from vla_simulation/simulation_node.py so this file imports no rclpy.
PHYSICS_HZ = 240
HOME_JOINTS = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
MOTOR_FORCE = 60.0
MOTOR_POSITION_GAIN = 0.06
MOTOR_VELOCITY_GAIN = 1.2
FINGER_FORCE = 40.0
FINGER_POSITION_GAIN = 0.3
FINGER_VELOCITY_GAIN = 1.0
NUM_ARM_JOINTS = 7

# Finger targets matching scripts/datagen/generate_demos.py convention:
# action[7] == 1.0 -> close (0.0 m per finger), 0.0 -> open (0.04 m per finger).
FINGER_OPEN_TARGET = 0.04
FINGER_CLOSE_TARGET = 0.0
GRIPPER_CLOSE_THRESHOLD = 0.5
REACH_XY_M = 0.03  # gripper within this xy distance of the commanded object counts as reached
GRIPPER_OPEN_WIDTH_THRESHOLD = 0.05  # sum of two finger joints

# Copied from scripts/datagen/generate_demos.py for identical cameras and timing.
POLICY_HZ = 10
STEPS_PER_ACTION = PHYSICS_HZ // POLICY_HZ
STATE_DIM = 8
ACTION_DIM = 8
# 'chunk': the arm part of every action in a predicted chunk is relative to the measured joints
# at the chunk's first step (train_smolvla.py --chunk-relative). Per-frame deltas against the live
# state were tried in run3 and fail even when replaying the expert (drift 0.2-0.44 rad, #12).
ACTION_MODES = ('absolute', 'chunk')

# Copied from scripts/sim_harness.py for identical ground-truth evaluation.
SETTLE_SIM_SECONDS = 1.0
UPRIGHT_MAX_TILT_DEG = 15.0
Z_CLEARANCE_TOL = 0.01  # 1 cm

# Episode stopping criteria.
DEFAULT_MAX_SIM_SECONDS = 40.0
EARLY_STOP_EE_CLEARANCE_M = 0.10
EARLY_STOP_HOLD_STEPS = 3

PLATFORM_TARGET = 'blue_platform'
PICKABLE_OBJECTS = ('red_cube', 'green_cube', 'yellow_cylinder')
STACK_PAIRS = (
    ('red_cube', 'green_cube'),
    ('green_cube', 'red_cube'),
)
OBJECT_NAMES = {
    'red_cube': 'red cube',
    'green_cube': 'green cube',
    'yellow_cylinder': 'yellow cylinder',
    'blue_platform': 'blue platform',
}
DEFAULT_RENAME_MAP = {
    'observation.images.front': 'observation.images.camera1',
    'observation.images.wrist': 'observation.images.camera2',
}
VIDEO_BANNER_HEIGHT = 36


def parse_seeds(spec: str) -> list[int]:
    """Parse a seed specification like '0', '0-19', or '0-2,5' into ints."""
    seeds: list[int] = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            start_s, end_s = part.split('-', 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f'Invalid seed range: {part!r}')
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f'No seeds parsed from {spec!r}')
    return seeds


def build_task_list(tasks_mode: str) -> list[dict[str, str]]:
    """Build the ordered list of (object, target, task_type, instruction) dicts."""
    if tasks_mode not in ('platform', 'stack', 'all'):
        raise ValueError(f'Unknown tasks mode: {tasks_mode!r}')
    tasks: list[dict[str, str]] = []
    if tasks_mode in ('platform', 'all'):
        for obj in PICKABLE_OBJECTS:
            tasks.append({
                'object': obj,
                'target': PLATFORM_TARGET,
                'task_type': 'platform',
                'instruction': (
                    f'put the {OBJECT_NAMES[obj]} on the {OBJECT_NAMES[PLATFORM_TARGET]}'
                ),
            })
    if tasks_mode in ('stack', 'all'):
        for obj, tgt in STACK_PAIRS:
            tasks.append({
                'object': obj,
                'target': tgt,
                'task_type': 'stack',
                'instruction': f'stack the {OBJECT_NAMES[obj]} on the {OBJECT_NAMES[tgt]}',
            })
    return tasks


def chunk_relative(actions: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Return actions (..., 8) with the arm joints relative to state[:7]; gripper unchanged."""
    out = np.array(actions, dtype=np.float32, copy=True)
    out[..., :NUM_ARM_JOINTS] -= np.asarray(state, dtype=np.float32).reshape(-1)[:NUM_ARM_JOINTS]
    return out


def action_to_joint_targets(
    action: np.ndarray,
    ref_state: np.ndarray | None = None,
    action_mode: str = 'absolute',
) -> tuple[list[float], list[float]]:
    """
    Convert a policy action float32[8] into (arm_targets[7], finger_targets[2]).

    action_mode 'chunk': the arm part is added to ref_state[:7], the measured joints at the
    first step of the chunk this action belongs to.
    """
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape != (ACTION_DIM,):
        raise ValueError(f'Expected action shape ({ACTION_DIM},), got {arr.shape}')
    arm = arr[:NUM_ARM_JOINTS].astype(np.float64)
    if action_mode == 'chunk':
        if ref_state is None:
            raise ValueError('chunk-relative actions need the chunk-start state')
        arm = arm + np.asarray(ref_state, dtype=np.float64).reshape(-1)[:NUM_ARM_JOINTS]
    elif action_mode != 'absolute':
        raise ValueError(f'Unknown action mode {action_mode!r}')
    arm_targets = [float(v) for v in arm]
    finger_target = (
        FINGER_CLOSE_TARGET
        if float(arr[NUM_ARM_JOINTS]) >= GRIPPER_CLOSE_THRESHOLD
        else FINGER_OPEN_TARGET
    )
    return arm_targets, [finger_target, finger_target]


def policy_queue_empty(policy) -> bool:
    """Return True when select_action will predict a new chunk (unused actions are queued)."""
    from lerobot.utils.constants import ACTION
    return len(policy._queues[ACTION]) == 0


def build_policy_observation(
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state: np.ndarray,
    task: str,
    task_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Build an unbatched LeRobot observation dict matching the policy processors.

    task_vec (task_code.task_code: object and target xy) is appended to the 8-D state for
    task-coded checkpoints.

    RGB uint8 (H, W, 3) images are converted to float32 (3, H, W) in [0.0, 1.0].
    The SmolVLA preprocessor handles renaming, batching, newline+tokenization,
    device transfer, and normalization.
    """
    import torch

    def _to_chw_float(img: np.ndarray, name: str) -> torch.Tensor:
        if img.dtype != np.uint8:
            raise ValueError(f'{name} dtype must be uint8, got {img.dtype}')
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f'{name} must be HWC RGB, got shape {img.shape}')
        return torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0

    state_arr = np.asarray(state, dtype=np.float32)
    if state_arr.shape != (STATE_DIM,):
        raise ValueError(f'state shape must be ({STATE_DIM},), got {state_arr.shape}')
    if task_vec is not None:
        state_arr = np.concatenate([state_arr, np.asarray(task_vec, dtype=np.float32)])

    return {
        'observation.images.front': _to_chw_float(front_rgb, 'front'),
        'observation.images.wrist': _to_chw_float(wrist_rgb, 'wrist'),
        'observation.state': torch.from_numpy(state_arr.copy()),
        'task': str(task),
    }


def evaluate_placement(
    obj_label: str,
    tgt_label: str,
    body_ids: dict[str, int],
    layout_by_label: dict[str, dict],
    client_id: int,
) -> dict[str, Any]:
    """
    Evaluate ground-truth placement criteria from PyBullet body poses.

    Copied from ``scripts/sim_harness.py::evaluate_placement``.
    """
    import pybullet as p
    from vla_simulation.scene import (
        object_bottom_z,
        object_half_extents_xy,
        object_top_z,
    )

    obj_pos, obj_orn = p.getBasePositionAndOrientation(
        body_ids[obj_label], physicsClientId=client_id)
    tgt_pos, _ = p.getBasePositionAndOrientation(
        body_ids[tgt_label], physicsClientId=client_id)

    rot = np.array(p.getMatrixFromQuaternion(obj_orn)).reshape(3, 3)
    spec = layout_by_label[obj_label]
    is_cube = spec['shape'] == 'box' and len(set(np.round(spec['size'], 6))) == 1
    up = np.max(np.abs(rot[2, :])) if is_cube else abs(rot[2, 2])
    tilt_deg = float(np.degrees(np.arccos(np.clip(up, -1.0, 1.0))))
    upright = tilt_deg < UPRIGHT_MAX_TILT_DEG

    dx = float(abs(obj_pos[0] - tgt_pos[0]))
    dy = float(abs(obj_pos[1] - tgt_pos[1]))
    xy_error = float(np.hypot(dx, dy))
    tgt_hx, tgt_hy = object_half_extents_xy(layout_by_label[tgt_label])
    within_xy = bool(dx < tgt_hx and dy < tgt_hy)

    obj_bottom = object_bottom_z(layout_by_label[obj_label], center_z=obj_pos[2])
    tgt_top = object_top_z(layout_by_label[tgt_label], center_z=tgt_pos[2])
    dz = float(abs(obj_bottom - tgt_top))
    within_z = bool(dz <= Z_CLEARANCE_TOL)

    return {
        'gt_success': bool(upright and within_xy and within_z),
        'upright': bool(upright),
        'tilt_deg': tilt_deg,
        'within_xy': within_xy,
        'within_z': within_z,
        'xy_error': xy_error,
        'dx': dx,
        'dy': dy,
        'dz': dz,
        'object_pos': [float(v) for v in obj_pos],
        'target_pos': [float(v) for v in tgt_pos],
    }


class PolicyEvalSim:
    """ROS-free PyBullet simulation matching data-generation physics and cameras."""

    def __init__(self, layout: list[dict]):
        import pybullet as p
        import pybullet_data
        from vla_simulation.gripper import couple_panda_fingers
        from vla_simulation.scene import spawn_scene

        self._p = p
        self.layout = layout
        self.layout_by_label = {obj['label']: obj for obj in layout}
        self.client_id = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        p.setRealTimeSimulation(0, physicsClientId=self.client_id)

        self.plane_id = p.loadURDF('plane.urdf', physicsClientId=self.client_id)
        self.robot_id = p.loadURDF(
            'franka_panda/panda.urdf', useFixedBase=True, physicsClientId=self.client_id)
        for i, q in enumerate(HOME_JOINTS):
            p.resetJointState(self.robot_id, i, q, physicsClientId=self.client_id)

        self.movable_joints: list[int] = []
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client_id)):
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self.client_id)
            if info[2] != p.JOINT_FIXED:
                self.movable_joints.append(i)
            if b'finger' in info[1]:
                p.resetJointState(
                    self.robot_id, i, FINGER_OPEN_TARGET, physicsClientId=self.client_id)
                p.changeDynamics(
                    self.robot_id,
                    i,
                    lateralFriction=2.0,
                    spinningFriction=0.1,
                    physicsClientId=self.client_id,
                )

        # Same coupling as the ROS sim and the demo harness (#19).
        couple_panda_fingers(
            self.robot_id,
            self.movable_joints[NUM_ARM_JOINTS:NUM_ARM_JOINTS + 2],
            client_id=self.client_id,
        )

        self.body_ids = spawn_scene(layout, client_id=self.client_id)
        self.step_count = 0

    def close(self) -> None:
        """Disconnect the PyBullet physics client."""
        if self._p.isConnected(self.client_id):
            self._p.disconnect(self.client_id)

    def apply_joint_targets(
        self,
        arm_targets: list[float],
        finger_targets: list[float],
    ) -> None:
        """Apply position-control targets matching simulation_node.py gains."""
        p = self._p
        n_arm = len(arm_targets)
        p.setJointMotorControlArray(
            self.robot_id,
            self.movable_joints[:n_arm],
            p.POSITION_CONTROL,
            targetPositions=arm_targets,
            forces=[MOTOR_FORCE] * n_arm,
            positionGains=[MOTOR_POSITION_GAIN] * n_arm,
            velocityGains=[MOTOR_VELOCITY_GAIN] * n_arm,
            physicsClientId=self.client_id,
        )
        n_fingers = len(finger_targets)
        if n_fingers > 0:
            p.setJointMotorControlArray(
                self.robot_id,
                self.movable_joints[NUM_ARM_JOINTS:NUM_ARM_JOINTS + n_fingers],
                p.POSITION_CONTROL,
                targetPositions=finger_targets,
                forces=[FINGER_FORCE] * n_fingers,
                positionGains=[FINGER_POSITION_GAIN] * n_fingers,
                velocityGains=[FINGER_VELOCITY_GAIN] * n_fingers,
                physicsClientId=self.client_id,
            )

    def step_physics(self, num_steps: int) -> None:
        """Advance PyBullet by num_steps ticks at PHYSICS_HZ."""
        p = self._p
        for _ in range(num_steps):
            p.stepSimulation(physicsClientId=self.client_id)
            self.step_count += 1

    def settle(self, seconds: float = SETTLE_SIM_SECONDS) -> None:
        """Hold the home pose with open fingers while the scene settles."""
        self.apply_joint_targets(
            list(HOME_JOINTS), [FINGER_OPEN_TARGET, FINGER_OPEN_TARGET])
        self.step_physics(int(round(seconds * PHYSICS_HZ)))

    def render_cameras(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (front_rgb, wrist_rgb) uint8 (224, 224, 3) arrays."""
        return render_policy_cameras(self._p, self.robot_id, client_id=self.client_id)

    def measure_state(self) -> np.ndarray:
        """Return float32[8]: 7 arm joint angles + gripper width (sum of fingers)."""
        states = self._p.getJointStates(
            self.robot_id,
            self.movable_joints[:NUM_ARM_JOINTS + 2],
            physicsClientId=self.client_id,
        )
        arm = [float(s[0]) for s in states[:NUM_ARM_JOINTS]]
        gripper_width = float(states[NUM_ARM_JOINTS][0] + states[NUM_ARM_JOINTS + 1][0])
        return np.asarray(arm + [gripper_width], dtype=np.float32)

    def ee_position(self) -> np.ndarray:
        """Return world-frame (3,) position of panda_grasptarget."""
        link_state = self._p.getLinkState(
            self.robot_id,
            EE_LINK,
            computeForwardKinematics=True,
            physicsClientId=self.client_id,
        )
        return np.asarray(link_state[4], dtype=np.float64)

    def other_positions(self, obj_label: str) -> np.ndarray:
        """Return the (N, 3) positions of every scene object except obj_label."""
        return np.asarray([
            self._p.getBasePositionAndOrientation(body, physicsClientId=self.client_id)[0]
            for label, body in self.body_ids.items() if label != obj_label])

    def evaluate(self, obj_label: str, tgt_label: str) -> dict[str, Any]:
        """Run ground-truth placement check for (obj_label, tgt_label)."""
        return evaluate_placement(
            obj_label, tgt_label, self.body_ids, self.layout_by_label, self.client_id)


def _render_video_frame(
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    instruction: str,
    sim_time: float,
    gt_ok: bool,
) -> np.ndarray:
    """Compose a side-by-side RGB uint8 frame with an instruction banner."""
    import cv2

    pair = np.concatenate([front_rgb, wrist_rgb], axis=1)
    h, w, _ = pair.shape
    canvas = np.zeros((h + VIDEO_BANNER_HEIGHT, w, 3), dtype=np.uint8)
    canvas[VIDEO_BANNER_HEIGHT:] = pair
    status = 'OK' if gt_ok else '--'
    text = f't={sim_time:4.1f}s [{status}] {instruction}'
    cv2.putText(
        canvas, text, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _write_mp4(path: Path, frames_rgb: list[np.ndarray], fps: int = POLICY_HZ) -> str:
    """Write RGB frames to an MP4 file using PyAV (libx264) or OpenCV fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        return ''
    try:
        import av

        with av.open(str(path), mode='w') as container:
            stream = container.add_stream('libx264', rate=fps)
            stream.height = frames_rgb[0].shape[0]
            stream.width = frames_rgb[0].shape[1]
            stream.pix_fmt = 'yuv420p'
            for rgb in frames_rgb:
                frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return str(path)
    except Exception:  # noqa: BLE001
        import cv2

        h, w, _ = frames_rgb[0].shape
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
        try:
            for rgb in frames_rgb:
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        return str(path)


def _checkpoint_has_rename_map(checkpoint: str) -> bool:
    """Return True if policy_preprocessor.json defines a non-empty rename_map."""
    cfg_path = Path(checkpoint) / 'policy_preprocessor.json'
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    for step in data.get('steps', []):
        if step.get('registry_name') == 'rename_observations_processor':
            rm = step.get('config', {}).get('rename_map', {})
            return bool(rm)
    return False


def load_smolvla(
    checkpoint: str,
    device: str,
    rename_map: dict[str, str] | None = None,
):
    """Load SmolVLAPolicy and its pre/post processors from a pretrained_model dir."""
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')

    policy = SmolVLAPolicy.from_pretrained(checkpoint)
    policy.to(device)
    policy.eval()

    preprocessor_overrides: dict[str, Any] = {
        'device_processor': {'device': device},
    }
    if rename_map is not None:
        preprocessor_overrides['rename_observations_processor'] = {'rename_map': rename_map}
    elif not _checkpoint_has_rename_map(checkpoint):
        expected = set(policy.config.image_features)
        if 'observation.images.camera1' in expected:
            preprocessor_overrides['rename_observations_processor'] = {
                'rename_map': dict(DEFAULT_RENAME_MAP),
            }

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides=preprocessor_overrides,
    )
    return policy, preprocessor, postprocessor


def checkpoint_policy_type(checkpoint: str) -> str:
    """Return the LeRobot policy type ('smolvla', 'act', ...) stored in config.json."""
    with open(os.path.join(checkpoint, 'config.json'), 'r', encoding='utf-8') as f:
        return str(json.load(f)['type'])


def load_policy(
    checkpoint: str,
    device: str,
    rename_map: dict[str, str] | None = None,
):
    """Load any LeRobot policy and its pre/post processors from a pretrained_model dir."""
    policy_type = checkpoint_policy_type(checkpoint)
    if policy_type == 'smolvla':
        return load_smolvla(checkpoint, device=device, rename_map=rename_map)
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    import torch

    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
    policy = get_policy_class(policy_type).from_pretrained(checkpoint)
    policy.to(device)
    policy.eval()
    overrides: dict[str, Any] = {'device_processor': {'device': device}}
    if rename_map is not None:
        overrides['rename_observations_processor'] = {'rename_map': rename_map}
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides=overrides,
    )
    return policy, preprocessor, postprocessor


def occupied_task(seed: int) -> dict[str, str]:
    """Return the one task of occupied scene seed (#30); task_type is 'platform' or 'stack'."""
    _, obj, tgt, kind = occupied_scene(seed)
    on_platform = tgt == PLATFORM_TARGET
    verb = 'put' if on_platform else 'stack'
    return {
        'object': obj,
        'target': tgt,
        'task_type': 'platform' if on_platform else 'stack',
        'scene': kind,
        'instruction': f'{verb} the {OBJECT_NAMES[obj]} on the {OBJECT_NAMES[tgt]}',
    }


def planned_place_xy(layout: list[dict], obj_label: str, tgt_label: str) -> list[float]:
    """Return where the ROS planner would release: a free spot when the platform is occupied."""
    from vla_simulation.scene import object_half_extents_xy, object_top_z

    def extent(o):
        return [2.0 * h for h in object_half_extents_xy(o)]

    by_label = {o['label']: o for o in layout}
    detections = {
        label: {'position': [*o['position'][:2], object_top_z(o)],
                'top_z': object_top_z(o), 'extent': extent(o)}
        for label, o in by_label.items()}
    target = by_label[tgt_label]
    return choose_place_xy(
        [*target['position'][:2], object_top_z(target)], extent(target),
        extent(by_label[obj_label]), detections, exclude=(obj_label, tgt_label))


def policy_uses_task_code(policy) -> bool:
    """
    Return True if the policy's state input is the 8-D state plus the task code.

    SmolVLA reads the task from the instruction and pads the state itself; its config keeps
    the base model's state shape (6), so it is never task-coded.
    """
    if getattr(policy.config, 'type', None) == 'smolvla':
        return False
    dim = int(policy.config.input_features['observation.state'].shape[0])
    if dim == STATE_DIM + TASK_CODE_DIM:
        return True
    if dim != STATE_DIM:
        raise ValueError(f'Unexpected observation.state size {dim} in the checkpoint')
    return False


def run_episode(
    policy,
    preprocessor,
    postprocessor,
    seed: int,
    task: dict[str, str],
    max_sim_seconds: float,
    video_path: Path | None = None,
    layout_mode: str = 'random',
    action_mode: str = 'absolute',
    place_correction: bool = False,
) -> dict[str, Any]:
    """Run one closed-loop episode and return metrics + action/state diagnostics."""
    import torch
    from vla_simulation.scene import DEFAULT_LAYOUT, random_layout

    if layout_mode == 'default':
        layout = [dict(obj) for obj in DEFAULT_LAYOUT]
    elif layout_mode == 'occupied':
        layout = occupied_scene(seed)[0]
    else:
        layout = random_layout(seed)
    place_xy = planned_place_xy(layout, task['object'], task['target'])
    sim = PolicyEvalSim(layout)
    corrector = None
    if place_correction:
        from vla_simulation.scene import object_top_z
        from vla_skills.placement import PlacementCorrector
        target = next(o for o in layout if o['label'] == task['target'])
        corrector = PlacementCorrector(place_xy, object_top_z(target))
    done_steps = 0
    task_vec = (
        task_code(layout, task['object'], task['target'])
        if policy_uses_task_code(policy) else None)
    if task_vec is not None:
        task_vec[2:] = place_xy
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    max_policy_steps = int(round(max_sim_seconds * POLICY_HZ))
    frames_rgb: list[np.ndarray] = []
    actions_log: list[np.ndarray] = []
    states_log: list[np.ndarray] = []
    early_stop = False
    hold_count = 0
    # Diagnostics: how close the gripper got, how high the object went, whether it ever closed.
    min_ee_obj = float('inf')
    min_ee_obj_xy = float('inf')
    obj_z0 = None
    max_obj_lift = 0.0
    gripper_closed_steps = 0
    wall_t0 = time.monotonic()

    try:
        sim.settle(SETTLE_SIM_SECONDS)
        start_step_count = sim.step_count
        gt: dict[str, Any] = sim.evaluate(task['object'], task['target'])
        others_before = sim.other_positions(task['object'])
        chunk_start_state = None
        for step_idx in range(max_policy_steps):
            front_rgb, wrist_rgb = sim.render_cameras()
            state = sim.measure_state()
            states_log.append(state)

            # The action queue is SmolVLA-specific; only chunk mode needs it.
            if action_mode == 'chunk' and (
                    chunk_start_state is None or policy_queue_empty(policy)):
                chunk_start_state = state
            obs = build_policy_observation(
                front_rgb, wrist_rgb, state, task['instruction'], task_vec)
            obs = preprocessor(obs)
            with torch.inference_mode():
                raw_action = policy.select_action(obs)
            action_t = postprocessor(raw_action)
            action = action_t.detach().to('cpu').numpy().reshape(-1).astype(np.float32)
            if corrector is not None:
                action = corrector.step(state, action)
            actions_log.append(action)

            arm_targets, finger_targets = action_to_joint_targets(
                action, chunk_start_state, action_mode)
            sim.apply_joint_targets(arm_targets, finger_targets)
            sim.step_physics(STEPS_PER_ACTION)

            sim_time = (sim.step_count - start_step_count) / PHYSICS_HZ
            gt = sim.evaluate(task['object'], task['target'])

            if video_path is not None:
                frames_rgb.append(_render_video_frame(
                    front_rgb, wrist_rgb, task['instruction'], sim_time, gt['gt_success']))

            ee_pos = sim.ee_position()
            obj_pos = np.asarray(gt['object_pos'])
            ee_dist = float(np.linalg.norm(ee_pos - obj_pos))
            min_ee_obj = min(min_ee_obj, ee_dist)
            min_ee_obj_xy = min(min_ee_obj_xy, float(np.linalg.norm(ee_pos[:2] - obj_pos[:2])))
            obj_z0 = float(obj_pos[2]) if obj_z0 is None else obj_z0
            max_obj_lift = max(max_obj_lift, float(obj_pos[2]) - obj_z0)
            gripper_closed_steps += int(float(action[NUM_ARM_JOINTS]) >= GRIPPER_CLOSE_THRESHOLD)
            released = (
                float(action[NUM_ARM_JOINTS]) < GRIPPER_CLOSE_THRESHOLD
                and float(state[NUM_ARM_JOINTS]) > GRIPPER_OPEN_WIDTH_THRESHOLD
            )
            if gt['gt_success'] and released and ee_dist >= EARLY_STOP_EE_CLEARANCE_M:
                hold_count += 1
                if hold_count >= EARLY_STOP_HOLD_STEPS:
                    early_stop = True
                    break
            else:
                hold_count = 0
            if corrector is not None and corrector.done:
                done_steps += 1
                if done_steps >= POLICY_HZ:  # released and retreated: the skill is over
                    break

        sim_time = (sim.step_count - start_step_count) / PHYSICS_HZ
        gt = sim.evaluate(task['object'], task['target'])
        neighbour_drift = float(np.linalg.norm(
            sim.other_positions(task['object']) - others_before, axis=1).max())
    finally:
        sim.close()

    wall_s = time.monotonic() - wall_t0
    saved_video = _write_mp4(video_path, frames_rgb, fps=POLICY_HZ) if video_path else ''
    actions_arr = np.stack(actions_log, axis=0) if actions_log else np.empty((0, ACTION_DIM))
    states_arr = np.stack(states_log, axis=0) if states_log else np.empty((0, STATE_DIM))

    return {
        'seed': int(seed),
        'layout': layout_mode,
        'object': task['object'],
        'target': task['target'],
        'task_type': task['task_type'],
        'scene': task.get('scene', 'floor'),
        'neighbour_drift_m': neighbour_drift,
        'instruction': task['instruction'],
        'gt_success': bool(gt['gt_success']),
        'gt_details': gt,
        'sim_time': float(sim_time),
        'wall_time': float(wall_s),
        'policy_steps': int(len(actions_log)),
        'early_stop': bool(early_stop),
        'place_correction_m': corrector.correction if corrector else None,
        'place_phase': corrector.phase if corrector else None,
        'min_ee_object_dist': min_ee_obj,
        'min_ee_object_xy': min_ee_obj_xy,
        'max_object_lift': max_obj_lift,
        'object_lifted': bool(max_obj_lift > 0.03),
        'gripper_closed_steps': int(gripper_closed_steps),
        'video_path': saved_video,
        'action_min': [float(v) for v in actions_arr.min(axis=0)] if len(actions_arr) else [],
        'action_max': [float(v) for v in actions_arr.max(axis=0)] if len(actions_arr) else [],
        'state_min': [float(v) for v in states_arr.min(axis=0)] if len(states_arr) else [],
        'state_max': [float(v) for v in states_arr.max(axis=0)] if len(states_arr) else [],
    }


def summarize_results(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate overall and per-task-type success rate and mean episode time."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        groups[ep['task_type']].append(ep)

    def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(items)
        ok = sum(1 for ep in items if ep['gt_success'])
        mean_sim = float(np.mean([ep['sim_time'] for ep in items])) if n else 0.0
        mean_wall = float(np.mean([ep['wall_time'] for ep in items])) if n else 0.0
        return {
            'n': n,
            'success': ok,
            'success_pct': (100.0 * ok / n) if n else 0.0,
            'mean_sim_time_s': round(mean_sim, 2),
            'mean_wall_time_s': round(mean_wall, 2),
            # Partial progress: gripper within 3 cm (xy) of the right object, object lifted.
            'reached': sum(1 for ep in items if ep.get('min_ee_object_xy', 1.0) < REACH_XY_M),
            'lifted': sum(1 for ep in items if ep.get('object_lifted')),
            'median_min_ee_object_m': round(float(np.median(
                [ep.get('min_ee_object_dist', np.nan) for ep in items])), 3) if n else 0.0,
        }

    return {
        'overall': _stats(episodes),
        'by_task_type': {k: _stats(v) for k, v in sorted(groups.items())},
    }


def format_summary_table(summary: dict[str, Any]) -> str:
    """Format a plain-text summary table for console output."""
    lines = [
        f"{'group':<12} {'n':>4} {'ok':>4} {'success%':>9} {'sim_s':>7} {'wall_s':>7}"
        f" {'reached':>7} {'lifted':>6} {'minEE_m':>7}",
        '-' * 71,
    ]
    for name, row in summary['by_task_type'].items():
        lines.append(
            f"{name:<12} {row['n']:>4d} {row['success']:>4d} "
            f"{row['success_pct']:>8.1f}% {row['mean_sim_time_s']:>7.1f} "
            f"{row['mean_wall_time_s']:>7.1f} {row['reached']:>7d} {row['lifted']:>6d} "
            f"{row['median_min_ee_object_m']:>7.3f}"
        )
    ov = summary['overall']
    lines.append('-' * 71)
    lines.append(
        f"{'overall':<12} {ov['n']:>4d} {ov['success']:>4d} "
        f"{ov['success_pct']:>8.1f}% {ov['mean_sim_time_s']:>7.1f} "
        f"{ov['mean_wall_time_s']:>7.1f} {ov['reached']:>7d} {ov['lifted']:>6d} "
        f"{ov['median_min_ee_object_m']:>7.3f}"
    )
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run closed-loop policy evaluation."""
    parser = argparse.ArgumentParser(
        description='Closed-loop ROS-free LeRobot policy evaluator in PyBullet.')
    parser.add_argument(
        '--checkpoint',
        required=True,
        help='Path to lerobot-train .../checkpoints/<step>/pretrained_model dir.',
    )
    parser.add_argument(
        '--seeds',
        default='0-19',
        help="Seed spec, e.g. '0-19' or '0-1,5' (default: 0-19).",
    )
    parser.add_argument(
        '--tasks',
        choices=('platform', 'stack', 'all'),
        default='all',
        help='Task set to evaluate per seed (default: all).',
    )
    parser.add_argument(
        '--layout',
        choices=('random', 'default', 'occupied'),
        default='random',
        help='Scene layout mode (default: random). occupied: objects already on the platform or '
             'stacked (#30), one task per seed, --tasks ignored.',
    )
    parser.add_argument(
        '--device',
        choices=('cuda', 'cpu'),
        default='cuda',
        help='Inference device (default: cuda).',
    )
    parser.add_argument(
        '--max-sim-seconds',
        type=float,
        default=DEFAULT_MAX_SIM_SECONDS,
        help=f'Max simulated seconds per episode (default: {DEFAULT_MAX_SIM_SECONDS}).',
    )
    parser.add_argument(
        '--n-action-steps',
        type=int,
        default=None,
        help='Actions executed per predicted chunk before re-planning (default: checkpoint).',
    )
    parser.add_argument(
        '--action-mode',
        choices=ACTION_MODES,
        default='absolute',
        help='How the checkpoint was trained (chunk = train_smolvla.py --chunk-relative).',
    )
    parser.add_argument(
        '--place-correction',
        action='store_true',
        help='Centre the held object over the target before release (vla_skills.placement, #26).',
    )
    parser.add_argument(
        '--rename-map',
        default=None,
        help='Optional JSON dict overriding preprocessor rename_map.',
    )
    parser.add_argument(
        '--video-dir',
        default=None,
        help='Directory to save side-by-side front|wrist MP4s per episode.',
    )
    parser.add_argument(
        '--out',
        default=None,
        help='Optional output path for JSON results.',
    )
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    tasks = build_task_list(args.tasks)
    rename_map = json.loads(args.rename_map) if args.rename_map else None

    policy, preprocessor, postprocessor = load_policy(
        args.checkpoint, device=args.device, rename_map=rename_map)
    if args.n_action_steps is not None:
        policy.config.n_action_steps = args.n_action_steps
        policy.reset()
    print(f'policy={policy.config.type} n_action_steps={policy.config.n_action_steps} '
          f'chunk_size={policy.config.chunk_size} task_code={policy_uses_task_code(policy)}')

    video_dir = Path(args.video_dir) if args.video_dir else None
    episodes: list[dict[str, Any]] = []
    occupied = args.layout == 'occupied'
    total = len(seeds) * (1 if occupied else len(tasks))
    idx = 0
    for seed in seeds:
        for task in [occupied_task(seed)] if occupied else tasks:
            idx += 1
            video_path = None
            if video_dir is not None:
                fname = f"seed{seed:03d}_{task['object']}_to_{task['target']}.mp4"
                video_path = video_dir / fname
            ep = run_episode(
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                seed=seed,
                task=task,
                max_sim_seconds=args.max_sim_seconds,
                video_path=video_path,
                layout_mode=args.layout,
                action_mode=args.action_mode,
                place_correction=args.place_correction,
            )
            episodes.append(ep)
            print(
                f"[{idx}/{total}] seed={seed} {task['object']}->{task['target']} "
                f"gt={ep['gt_success']} xy={ep['gt_details']['xy_error']:.4f}m "
                f"dz={ep['gt_details']['dz']:.4f}m sim={ep['sim_time']:.1f}s "
                f"wall={ep['wall_time']:.1f}s early={ep['early_stop']} scene={ep['scene']} "
                f"lifted={ep['object_lifted']} drift={ep['neighbour_drift_m']:.3f}m",
                flush=True,
            )

    summary = summarize_results(episodes)
    print()
    print(format_summary_table(summary))

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            'checkpoint': args.checkpoint,
            'device': args.device,
            'seeds': seeds,
            'tasks_mode': args.tasks,
            'layout': args.layout,
            'max_sim_seconds': args.max_sim_seconds,
            'summary': summary,
            'episodes': episodes,
        }
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        print(f'Wrote results to {args.out}', flush=True)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
