"""
ROS-free and torch-free helpers for running the ACT pick-and-place skill (#24).

Torch and LeRobot are imported lazily inside the observation and policy functions so unit tests
in the ROS venv can import this module without PyTorch installed.
"""

import json
import math
import os
from typing import Any

import numpy as np

NUM_ARM_JOINTS = 7
NUM_FINGER_JOINTS = 2
JOINT_STATE_DIM = NUM_ARM_JOINTS + NUM_FINGER_JOINTS
JOINT_COMMAND_DIM = NUM_ARM_JOINTS + NUM_FINGER_JOINTS
PROPRIO_DIM = NUM_ARM_JOINTS + 1
TASK_CODE_DIM = 4
STATE_DIM = PROPRIO_DIM + TASK_CODE_DIM
ACTION_DIM = 8
IMAGE_SIZE = 224
RGB_CHANNELS = 3

FINGER_OPEN_TARGET = 0.04
FINGER_CLOSE_TARGET = 0.0
GRIPPER_CLOSE_THRESHOLD = 0.5
GRIPPER_OPEN_WIDTH_THRESHOLD = 0.05

MIN_CLOSED_STEPS = 5
RETREAT_STEPS = 15

RESULT_RELEASED = 'released'
RESULT_TIMEOUT = 'timeout'
RESULT_ERROR = 'error'
RESULT_CANCELLED = 'cancelled'

IMAGE_ENCODING_RGB8 = 'rgb8'
CONFIG_FILENAME = 'config.json'


def build_state(
    joint_positions: Any,
    object_xy: Any,
    target_xy: Any,
) -> np.ndarray:
    """Build the 12-D ACT observation state from joint positions and object/target xy."""
    joints = np.asarray(joint_positions, dtype=np.float32).reshape(-1)
    if joints.shape[0] < JOINT_STATE_DIM:
        raise ValueError(
            f'Expected at least {JOINT_STATE_DIM} joint positions, got {joints.shape[0]}'
        )
    obj = np.asarray(object_xy, dtype=np.float32).reshape(-1)
    tgt = np.asarray(target_xy, dtype=np.float32).reshape(-1)
    if obj.shape != (2,):
        raise ValueError(f'Expected object_xy with 2 values, got shape {obj.shape}')
    if tgt.shape != (2,):
        raise ValueError(f'Expected target_xy with 2 values, got shape {tgt.shape}')

    arm = joints[:NUM_ARM_JOINTS]
    gripper_width = np.float32(joints[NUM_ARM_JOINTS] + joints[NUM_ARM_JOINTS + 1])
    state = np.empty((STATE_DIM,), dtype=np.float32)
    state[:NUM_ARM_JOINTS] = arm
    state[NUM_ARM_JOINTS] = gripper_width
    state[PROPRIO_DIM:PROPRIO_DIM + 2] = obj
    state[PROPRIO_DIM + 2:STATE_DIM] = tgt
    return state


def action_to_joint_command(action: Any) -> list[float]:
    """Convert an 8-D policy action into a 9-value /joint_commands list (absolute mode)."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape != (ACTION_DIM,):
        raise ValueError(f'Expected action shape ({ACTION_DIM},), got {arr.shape}')
    arm_targets = [float(v) for v in arr[:NUM_ARM_JOINTS].astype(np.float64)]
    finger_target = (
        FINGER_CLOSE_TARGET
        if float(arr[NUM_ARM_JOINTS]) >= GRIPPER_CLOSE_THRESHOLD
        else FINGER_OPEN_TARGET
    )
    return arm_targets + [finger_target, finger_target]


def image_bytes_to_rgb(
    data: Any,
    height: int,
    width: int,
    step: int,
    encoding: str = IMAGE_ENCODING_RGB8,
) -> np.ndarray:
    """Decode raw sensor_msgs/Image rgb8 bytes into a contiguous uint8 (H, W, 3) array."""
    if encoding != IMAGE_ENCODING_RGB8:
        raise ValueError(f'Expected {IMAGE_ENCODING_RGB8!r} image encoding, got {encoding!r}')
    if height <= 0 or width <= 0:
        raise ValueError(f'Invalid image dimensions: {height}x{width}')
    row_bytes = width * RGB_CHANNELS
    if step < row_bytes:
        raise ValueError(f'Image row step {step} is smaller than {row_bytes}')
    expected = height * step
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size < expected:
        raise ValueError(f'Image buffer too small: got {buf.size} bytes, expected {expected}')
    rows = buf[:expected].reshape((height, step))
    rgb = rows[:, :row_bytes].reshape((height, width, RGB_CHANNELS))
    return np.ascontiguousarray(rgb)


def _validate_xy(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must be a 2-element list of numbers')
    coords: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f'{name} entries must be numeric')
        coord = float(item)
        if not math.isfinite(coord):
            raise ValueError(f'{name} entries must be finite')
        coords.append(coord)
    return coords


def _validate_height(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be numeric')
    height = float(value)
    if not math.isfinite(height):
        raise ValueError(f'{name} must be finite')
    return height


def _parse_goal_id(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError('goal id must be an integer')
    return value


def parse_goal(raw_json: str) -> dict[str, Any]:
    """Parse and validate a /skill/act/goal JSON message."""
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError('goal payload must be a JSON object')
    goal_id = _parse_goal_id(data['id'])
    obj_label = data['object']
    tgt_label = data['target']
    if not isinstance(obj_label, str) or not obj_label:
        raise ValueError('object must be a non-empty string')
    if not isinstance(tgt_label, str) or not tgt_label:
        raise ValueError('target must be a non-empty string')
    object_xy = _validate_xy(data['object_xy'], 'object_xy')
    target_xy = _validate_xy(data['target_xy'], 'target_xy')
    target_top_z = _validate_height(data['target_top_z'], 'target_top_z')
    object_bottom_z = _validate_height(data.get('object_bottom_z', 0.0), 'object_bottom_z')
    raw_max_seconds = data['max_seconds']
    if isinstance(raw_max_seconds, bool) or not isinstance(raw_max_seconds, (int, float)):
        raise ValueError('max_seconds must be numeric')
    max_seconds = float(raw_max_seconds)
    if not math.isfinite(max_seconds) or max_seconds <= 0.0:
        raise ValueError('max_seconds must be a positive finite number')
    return {
        'id': goal_id,
        'object': obj_label,
        'target': tgt_label,
        'object_xy': object_xy,
        'target_xy': target_xy,
        'target_top_z': target_top_z,
        'object_bottom_z': object_bottom_z,
        'max_seconds': max_seconds,
    }


def parse_cancel(raw_json: str) -> int:
    """Parse and validate a /skill/act/cancel JSON message, returning the goal id."""
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError('cancel payload must be a JSON object')
    return _parse_goal_id(data['id'])


def format_result(goal_id: int, result: str, message: str, policy_steps: int) -> str:
    """Serialize a /skill/act/result payload as JSON."""
    payload = {
        'id': int(goal_id),
        'result': str(result),
        'message': str(message),
        'policy_steps': int(policy_steps),
    }
    return json.dumps(payload)


class ReleaseDetector:
    """
    Detect when an ACT pick-and-place rollout has released the object and retreated.

    The skill finishes with 'released' once the commanded gripper stays closed for at least
    MIN_CLOSED_STEPS consecutive policy steps, is then commanded open while the measured
    gripper width exceeds GRIPPER_OPEN_WIDTH_THRESHOLD, and RETREAT_STEPS more policy steps
    complete. It finishes with 'timeout' once elapsed simulated time reaches max_seconds.
    """

    def __init__(
        self,
        max_seconds: float | None = None,
        min_closed_steps: int = MIN_CLOSED_STEPS,
        retreat_steps: int = RETREAT_STEPS,
        close_threshold: float = GRIPPER_CLOSE_THRESHOLD,
        open_width_threshold: float = GRIPPER_OPEN_WIDTH_THRESHOLD,
    ) -> None:
        """Initialize the release detector with step and timing thresholds."""
        self.max_seconds = max_seconds
        self.min_closed_steps = min_closed_steps
        self.retreat_steps = retreat_steps
        self.close_threshold = close_threshold
        self.open_width_threshold = open_width_threshold
        self.reset()

    def reset(self) -> None:
        """Reset all internal counters and flags for a new goal."""
        self.closed_streak = 0
        self.had_grasp = False
        self.released = False
        self.retreat_count = 0
        self.cancelled = False

    def cancel(self) -> str:
        """Mark the current goal as cancelled."""
        self.cancelled = True
        return RESULT_CANCELLED

    def update(
        self,
        gripper_command: float,
        measured_width: float,
        elapsed_seconds: float = 0.0,
    ) -> str | None:
        """Update state for one policy step and return a terminal result or None."""
        if self.cancelled:
            return RESULT_CANCELLED

        is_closed_cmd = float(gripper_command) >= self.close_threshold
        if not self.released:
            if not self.had_grasp:
                if is_closed_cmd:
                    self.closed_streak += 1
                    if self.closed_streak >= self.min_closed_steps:
                        self.had_grasp = True
                else:
                    self.closed_streak = 0
            elif not is_closed_cmd and float(measured_width) > self.open_width_threshold:
                self.released = True
                self.retreat_count = 0
        else:
            self.retreat_count += 1
            if self.retreat_count >= self.retreat_steps:
                return RESULT_RELEASED

        if self.max_seconds is not None and float(elapsed_seconds) >= self.max_seconds:
            return RESULT_TIMEOUT

        return None


def build_policy_observation(
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state: np.ndarray,
    task: str = '',
) -> dict[str, Any]:
    """
    Build an unbatched LeRobot observation dict matching eval_smolvla.build_policy_observation.

    RGB uint8 (H, W, 3) images become float32 (3, H, W) tensors in [0.0, 1.0].
    """
    import torch

    def _to_chw_float(img: np.ndarray, name: str) -> Any:
        if img.dtype != np.uint8:
            raise ValueError(f'{name} dtype must be uint8, got {img.dtype}')
        if img.ndim != 3 or img.shape[2] != RGB_CHANNELS:
            raise ValueError(f'{name} must be HWC RGB, got shape {img.shape}')
        return torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0

    state_arr = np.asarray(state, dtype=np.float32)
    if state_arr.shape != (STATE_DIM,):
        raise ValueError(f'state shape must be ({STATE_DIM},), got {state_arr.shape}')

    return {
        'observation.images.front': _to_chw_float(front_rgb, 'front'),
        'observation.images.wrist': _to_chw_float(wrist_rgb, 'wrist'),
        'observation.state': torch.from_numpy(state_arr.copy()),
        'task': str(task),
    }


def load_policy(checkpoint: str, device: str = 'cuda') -> tuple[Any, Any, Any]:
    """
    Load a LeRobot policy and its pre/post processors from a pretrained_model directory.

    Refuses checkpoints whose observation.state dimension is not STATE_DIM (12).
    """
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    import torch

    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')

    config_path = os.path.join(checkpoint, CONFIG_FILENAME)
    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = json.load(f)
    policy_type = str(config_data['type'])

    policy = get_policy_class(policy_type).from_pretrained(checkpoint)
    input_features = getattr(policy.config, 'input_features', None) or {}
    state_feature = input_features.get('observation.state')
    if state_feature is None:
        raise ValueError('Checkpoint config has no observation.state input feature')
    state_dim = int(state_feature.shape[0])
    if state_dim != STATE_DIM:
        raise ValueError(
            f'ACT skill requires observation.state dim {STATE_DIM}, checkpoint has {state_dim}'
        )

    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=checkpoint,
        preprocessor_overrides={'device_processor': {'device': device}},
    )
    return policy, preprocessor, postprocessor


def select_policy_action(
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    front_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    state: np.ndarray,
    task: str = '',
) -> np.ndarray:
    """Run one policy step and return the postprocessed 8-D float32 action on CPU."""
    import torch

    obs = build_policy_observation(front_rgb, wrist_rgb, state, task=task)
    obs = preprocessor(obs)
    with torch.inference_mode():
        raw_action = policy.select_action(obs)
    action_t = postprocessor(raw_action)
    return action_t.detach().to('cpu').numpy().reshape(-1).astype(np.float32)


def warmup_policy(policy: Any, preprocessor: Any, postprocessor: Any) -> None:
    """Run one dummy inference and reset policy and processor state."""
    dummy_img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, RGB_CHANNELS), dtype=np.uint8)
    dummy_state = np.zeros((STATE_DIM,), dtype=np.float32)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
    select_policy_action(policy, preprocessor, postprocessor, dummy_img, dummy_img, dummy_state)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()
