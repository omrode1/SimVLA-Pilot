#!/usr/bin/env python3
"""Record scripted-expert pick-and-place demonstrations from SimSession."""

import argparse
import json
import os
import sys
import time

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

RECORD_HZ = 10
IMAGE_SIZE = 224
EE_LINK = 11  # panda_grasptarget in pybullet_data's panda.urdf
NUM_ARM_JOINTS = 7
STATE_DIM = 8  # 7 arm joints + gripper width
ACTION_DIM = 8  # 7 commanded arm joints + gripper command (1.0=close, 0.0=open)

# Wrist camera mounted just forward/behind panda_grasptarget looking along approach axis (+z).
WRIST_FOV_DEG = 80.0
WRIST_NEAR = 0.01
WRIST_FAR = 2.0
WRIST_OFFSET_X = 0.06
WRIST_OFFSET_BACK = 0.045
WRIST_LOOK_AHEAD = 0.06

GRIPPER_OPEN_THRESHOLD = 0.02  # per-finger threshold separating open (0.04) vs close (0.0)

PICKABLE_OBJECTS = ('red_cube', 'green_cube', 'yellow_cylinder')
STACKABLE_TARGETS = ('red_cube', 'green_cube')
PLATFORM_TARGET = 'blue_platform'
PLATFORM_PROB = 0.6

OBJECT_NAMES = {
    'red_cube': 'red cube',
    'green_cube': 'green cube',
    'yellow_cylinder': 'yellow cylinder',
    'blue_platform': 'blue platform',
}

PLATFORM_TEMPLATES = (
    'put the {obj} on the blue platform',
    'place the {obj} onto the platform',
    'move the {obj} to the blue platform',
    'set the {obj} down on the blue platform',
)

STACK_TEMPLATES = (
    'stack the {obj} on the {tgt}',
    'put the {obj} on top of the {tgt}',
    'place the {obj} onto the {tgt}',
    'move the {obj} onto the top of the {tgt}',
)


def parse_seeds(spec: str) -> list[int]:
    """Parse a seed specification like '1000', '1000-1009', or '1000-1002,1005'."""
    seeds = []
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


def format_instruction(obj_label: str, tgt_label: str, rng: np.random.Generator) -> str:
    """Format a natural-language instruction for a pick-and-place or stacking step."""
    if obj_label not in OBJECT_NAMES:
        raise ValueError(f'Unknown object label: {obj_label!r}')
    if tgt_label not in OBJECT_NAMES:
        raise ValueError(f'Unknown target label: {tgt_label!r}')
    if obj_label == tgt_label:
        raise ValueError(f'Object and target must differ: {obj_label!r}')
    templates = PLATFORM_TEMPLATES if tgt_label == PLATFORM_TARGET else STACK_TEMPLATES
    template = templates[int(rng.integers(0, len(templates)))]
    return template.format(obj=OBJECT_NAMES[obj_label], tgt=OBJECT_NAMES[tgt_label])


def sample_task(seed: int) -> tuple[str, str, str]:
    """Sample (object, target, instruction) deterministically for a given episode seed."""
    rng = np.random.default_rng(seed + 1_000_000)
    obj = PICKABLE_OBJECTS[int(rng.integers(0, len(PICKABLE_OBJECTS)))]
    if float(rng.random()) < PLATFORM_PROB:
        tgt = PLATFORM_TARGET
    else:
        candidates = [c for c in STACKABLE_TARGETS if c != obj]
        tgt = candidates[int(rng.integers(0, len(candidates)))]
    instruction = format_instruction(obj, tgt, rng)
    return obj, tgt, instruction


def validate_episode_arrays(
    front: np.ndarray,
    wrist: np.ndarray,
    state: np.ndarray,
    action: np.ndarray,
) -> None:
    """Validate shapes and dtypes of recorded raw episode arrays."""
    t = front.shape[0]
    if t == 0:
        raise ValueError('Episode has zero frames')
    for name, arr in (('front', front), ('wrist', wrist)):
        if arr.dtype != np.uint8:
            raise ValueError(f'{name} dtype must be uint8, got {arr.dtype}')
        if arr.shape != (t, IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(
                f'{name} shape must be {(t, IMAGE_SIZE, IMAGE_SIZE, 3)}, got {arr.shape}'
            )
    for name, arr, dim in (('state', state, STATE_DIM), ('action', action, ACTION_DIM)):
        if arr.dtype != np.float32:
            raise ValueError(f'{name} dtype must be float32, got {arr.dtype}')
        if arr.shape != (t, dim):
            raise ValueError(f'{name} shape must be {(t, dim)}, got {arr.shape}')


def _add_repo_paths() -> None:
    """Ensure scripts/ and vla_ws packages are importable."""
    scripts_dir = os.path.join(REPO_ROOT, 'scripts')
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    for pkg in ('vla_simulation', 'vla_brain', 'vla_perception'):
        pkg_dir = os.path.join(REPO_ROOT, 'vla_ws', 'src', pkg)
        if pkg_dir not in sys.path:
            sys.path.insert(0, pkg_dir)


def _create_recording_session(layout: list[dict]):
    """Build a RecordingSimSession subclass wrapping scripts.sim_harness.SimSession."""
    _add_repo_paths()
    import pybullet as p
    from sim_harness import SimSession
    from vla_perception import camera_model
    from vla_simulation.simulation_node import (
        HOME_JOINTS,
        PHYSICS_HZ,
    )

    record_every_n = PHYSICS_HZ // RECORD_HZ

    class RecordingSimSession(SimSession):
        """SimSession subclass recording front/wrist RGB, state, and action at 10 Hz."""

        def __init__(self, ep_layout: list[dict]):
            super().__init__(ep_layout, inject_mode='none', inject_seed=0)
            self._front_view = camera_model.view_matrix()
            # Reuse camera_model FOV/near/far with square aspect so 224x224 is unstretched.
            self._front_proj = list(p.computeProjectionMatrixFOV(
                fov=camera_model.FOV_DEG,
                aspect=1.0,
                nearVal=camera_model.NEAR,
                farVal=camera_model.FAR,
            ))
            self._wrist_proj = list(p.computeProjectionMatrixFOV(
                fov=WRIST_FOV_DEG,
                aspect=1.0,
                nearVal=WRIST_NEAR,
                farVal=WRIST_FAR,
            ))
            self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
            self._last_action[:NUM_ARM_JOINTS] = np.asarray(HOME_JOINTS, dtype=np.float32)
            self._last_action[NUM_ARM_JOINTS] = 0.0
            self._recording = False
            self._frames_front: list[np.ndarray] = []
            self._frames_wrist: list[np.ndarray] = []
            self._frames_state: list[np.ndarray] = []
            self._frames_action: list[np.ndarray] = []

        def _on_joint_command(self, msg) -> None:
            data = msg.data
            if len(data) >= NUM_ARM_JOINTS:
                self._last_action[:NUM_ARM_JOINTS] = np.asarray(
                    data[:NUM_ARM_JOINTS], dtype=np.float32)
            if len(data) > NUM_ARM_JOINTS:
                gripper_pos = float(data[NUM_ARM_JOINTS])
                self._last_action[NUM_ARM_JOINTS] = (
                    1.0 if gripper_pos < GRIPPER_OPEN_THRESHOLD else 0.0
                )
            super()._on_joint_command(msg)

        def _render_rgb(self, view_matrix: list[float], proj_matrix: list[float]) -> np.ndarray:
            images = p.getCameraImage(
                IMAGE_SIZE,
                IMAGE_SIZE,
                view_matrix,
                proj_matrix,
                renderer=p.ER_TINY_RENDERER,
                physicsClientId=self.sim_client,
            )
            return np.reshape(images[2], (IMAGE_SIZE, IMAGE_SIZE, 4))[:, :, :3].astype(np.uint8)

        def _wrist_view_matrix(self) -> list[float]:
            link_state = p.getLinkState(
                self.robot_id,
                EE_LINK,
                computeForwardKinematics=True,
                physicsClientId=self.sim_client,
            )
            pos = np.asarray(link_state[4], dtype=np.float64)
            rot = np.asarray(p.getMatrixFromQuaternion(link_state[5]), dtype=np.float64).reshape(
                3, 3)
            x_axis = rot[:, 0]
            approach = rot[:, 2]
            eye = pos + WRIST_OFFSET_X * x_axis - WRIST_OFFSET_BACK * approach
            target = pos + WRIST_LOOK_AHEAD * approach
            up = -x_axis
            return list(p.computeViewMatrix(
                cameraEyePosition=eye.tolist(),
                cameraTargetPosition=target.tolist(),
                cameraUpVector=up.tolist(),
            ))

        def _measure_state(self) -> np.ndarray:
            states = p.getJointStates(
                self.robot_id,
                self.movable_joints[:NUM_ARM_JOINTS + 2],
                physicsClientId=self.sim_client,
            )
            arm = [float(s[0]) for s in states[:NUM_ARM_JOINTS]]
            gripper_width = float(states[NUM_ARM_JOINTS][0] + states[NUM_ARM_JOINTS + 1][0])
            return np.asarray(arm + [gripper_width], dtype=np.float32)

        def _record_frame(self) -> None:
            front = self._render_rgb(self._front_view, self._front_proj)
            wrist = self._render_rgb(self._wrist_view_matrix(), self._wrist_proj)
            state = self._measure_state()
            action = self._last_action.copy()
            self._frames_front.append(front)
            self._frames_wrist.append(wrist)
            self._frames_state.append(state)
            self._frames_action.append(action)

        def _tick_one_physics_step(self) -> None:
            super()._tick_one_physics_step()
            if self._recording and self.step_count % record_every_n == 0:
                self._record_frame()

        def run_recorded_step(self, obj_label: str, tgt_label: str) -> tuple[dict, dict]:
            """Run one pick-and-place step while recording at 10 Hz."""
            self._frames_front.clear()
            self._frames_wrist.clear()
            self._frames_state.clear()
            self._frames_action.clear()
            self._recording = True
            try:
                step_info = self.run_step(obj_label, tgt_label)
            finally:
                self._recording = False
            arrays = {
                'front': np.stack(self._frames_front, axis=0)
                if self._frames_front else np.empty((0, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
                'wrist': np.stack(self._frames_wrist, axis=0)
                if self._frames_wrist else np.empty((0, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8),
                'state': np.stack(self._frames_state, axis=0)
                if self._frames_state else np.empty((0, STATE_DIM), np.float32),
                'action': np.stack(self._frames_action, axis=0)
                if self._frames_action else np.empty((0, ACTION_DIM), np.float32),
            }
            return step_info, arrays

    return RecordingSimSession(layout)


def _failure_reason(step_info: dict) -> str:
    """Summarize why an episode was dropped."""
    planner_ok = step_info['planner_result'] == 'success'
    gt_ok = step_info['gt_success']
    if not planner_ok and not gt_ok:
        return f"planner_{step_info['planner_result']}_and_gt_fail"
    if not planner_ok:
        return f"planner_{step_info['planner_result']}_gt_ok"
    if not gt_ok:
        gt = step_info.get('gt_details', {})
        parts = []
        if not gt.get('upright', True):
            parts.append('not_upright')
        if not gt.get('within_xy', True):
            parts.append('off_xy')
        if not gt.get('within_z', True):
            parts.append('off_z')
        detail = '_'.join(parts) if parts else 'unknown'
        return f'false_success_{detail}'
    return 'unknown'


def _write_summary(out_dir: str, summary: dict) -> None:
    """Atomically write summary.json to the output directory."""
    summary_path = os.path.join(out_dir, 'summary.json')
    tmp_path = f'{summary_path}.tmp'
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp_path, summary_path)


def generate_episodes(
    seeds: list[int],
    out_dir: str,
    max_episodes: int | None = None,
) -> dict:
    """Generate scripted-expert demonstrations for the given seeds into out_dir."""
    _add_repo_paths()
    import rclpy
    from vla_simulation.scene import random_layout

    os.makedirs(out_dir, exist_ok=True)
    if max_episodes is not None:
        seeds = seeds[:max_episodes]

    rclpy.init()
    t_start = time.monotonic()
    kept = 0
    failed = 0
    total_frames = 0
    failure_reasons: dict[str, int] = {}
    task_counts: dict[str, int] = {}
    summary: dict = {}

    try:
        for idx, seed in enumerate(seeds, start=1):
            obj, tgt, instruction = sample_task(seed)
            layout = random_layout(seed)
            ep_t0 = time.monotonic()
            session = _create_recording_session(layout)
            try:
                session.settle()
                step_info, arrays = session.run_recorded_step(obj, tgt)
            finally:
                session.close()
            ep_wall = time.monotonic() - ep_t0

            planner_ok = step_info['planner_result'] == 'success'
            gt_ok = step_info['gt_success']
            n_frames = int(arrays['front'].shape[0])
            pair_key = f'{obj}->{tgt}'

            if planner_ok and gt_ok and n_frames > 0:
                validate_episode_arrays(
                    arrays['front'], arrays['wrist'], arrays['state'], arrays['action'])
                ep_stem = os.path.join(out_dir, f'ep_{kept:05d}')
                np.savez_compressed(
                    f'{ep_stem}.npz',
                    front=arrays['front'],
                    wrist=arrays['wrist'],
                    state=arrays['state'],
                    action=arrays['action'],
                )
                meta = {
                    'task': instruction,
                    'seed': int(seed),
                    'object': obj,
                    'target': tgt,
                    'sim_duration': float(step_info['sim_time']),
                    'num_frames': n_frames,
                    'gt_details': step_info['gt_details'],
                }
                with open(f'{ep_stem}.json', 'w', encoding='utf-8') as f:
                    json.dump(meta, f, indent=2)
                kept += 1
                total_frames += n_frames
                task_counts[pair_key] = task_counts.get(pair_key, 0) + 1
                status = f'KEPT ep_{kept - 1:05d} frames={n_frames}'
            else:
                failed += 1
                reason = 'zero_frames' if n_frames == 0 else _failure_reason(step_info)
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
                status = f'DROP ({reason})'

            elapsed = time.monotonic() - t_start
            summary = {
                'seeds_requested': len(seeds),
                'attempted': idx,
                'kept': kept,
                'failed': failed,
                'total_frames': total_frames,
                'elapsed_wall_s': round(elapsed, 2),
                'seconds_per_episode': round(elapsed / idx, 2),
                'task_counts': task_counts,
                'failure_reasons': failure_reasons,
                'ros_domain_id': os.environ.get('ROS_DOMAIN_ID'),
            }
            _write_summary(out_dir, summary)
            print(
                f'[{idx}/{len(seeds)}] seed={seed} {pair_key} '
                f'sim={step_info["sim_time"]:.1f}s wall={ep_wall:.1f}s '
                f'xy={step_info["xy_error"]:.4f}m {status}',
                flush=True,
            )
    finally:
        rclpy.shutdown()

    return summary


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run demonstration generation."""
    parser = argparse.ArgumentParser(
        description='Record scripted-expert pick-and-place demonstrations.')
    parser.add_argument(
        '--seeds',
        required=True,
        help="Seed spec, e.g. '1000-1199' or '1000,1005-1010' (keep 0-19 for eval).",
    )
    parser.add_argument(
        '--out',
        required=True,
        help='Output directory for raw episodes (e.g. data/raw/w0).',
    )
    parser.add_argument(
        '--max-episodes',
        type=int,
        default=None,
        help='Optional maximum number of episodes to attempt.',
    )
    args = parser.parse_args(argv)
    seeds = parse_seeds(args.seeds)
    generate_episodes(seeds, args.out, max_episodes=args.max_episodes)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
