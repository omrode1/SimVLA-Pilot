#!/usr/bin/env python3
"""Convert raw npz+json episodes into a LeRobotDataset for SmolVLA fine-tuning."""

import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np
from task_code import TASK_CODE_NAMES, task_code

_SIM_PKG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'vla_ws', 'src', 'vla_simulation')

DEFAULT_REPO_ID = 'local/simvla_pick_place'
DEFAULT_ROOT = 'data/lerobot/simvla_pick_place'
DEFAULT_FPS = 10
DEFAULT_ROBOT_TYPE = 'panda'
IMAGE_SHAPE = (224, 224, 3)

JOINT_NAMES = [
    'panda_joint1',
    'panda_joint2',
    'panda_joint3',
    'panda_joint4',
    'panda_joint5',
    'panda_joint6',
    'panda_joint7',
    'gripper',
]


def build_features(with_task_code: bool = False) -> dict:
    """Return the LeRobot feature specification dict (state + task code if with_task_code)."""
    state_names = list(JOINT_NAMES) + (list(TASK_CODE_NAMES) if with_task_code else [])
    return {
        'observation.images.front': {
            'dtype': 'video',
            'shape': IMAGE_SHAPE,
            'names': ['height', 'width', 'channels'],
        },
        'observation.images.wrist': {
            'dtype': 'video',
            'shape': IMAGE_SHAPE,
            'names': ['height', 'width', 'channels'],
        },
        'observation.state': {
            'dtype': 'float32',
            'shape': (len(state_names),),
            'names': state_names,
        },
        'action': {
            'dtype': 'float32',
            'shape': (len(JOINT_NAMES),),
            'names': list(JOINT_NAMES),
        },
    }


def find_raw_episodes(raw_dir: str) -> list[tuple[str, str]]:
    """Return sorted (npz_path, json_path) pairs found under raw_dir recursively."""
    pattern = os.path.join(raw_dir, '**', 'ep_*.npz')
    npz_paths = sorted(glob.glob(pattern, recursive=True))
    pairs = []
    for npz_path in npz_paths:
        json_path = os.path.splitext(npz_path)[0] + '.json'
        if not os.path.exists(json_path):
            raise FileNotFoundError(f'Missing metadata JSON for {npz_path}: {json_path}')
        pairs.append((npz_path, json_path))
    return pairs


def convert_to_lerobot(
    raw_dir: str,
    root: str = DEFAULT_ROOT,
    repo_id: str = DEFAULT_REPO_ID,
    fps: int = DEFAULT_FPS,
    robot_type: str = DEFAULT_ROBOT_TYPE,
    overwrite: bool = False,
    with_task_code: bool = False,
) -> int:
    """
    Convert all raw episodes under raw_dir into a LeRobotDataset at root.

    with_task_code appends the episode's task code (task_code.py: object and target xy from
    the seed's layout) to every observation.state, for policies without language input (ACT).
    """
    if with_task_code:
        if _SIM_PKG not in sys.path:
            sys.path.insert(0, _SIM_PKG)
        from vla_simulation.scene import random_layout
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    pairs = find_raw_episodes(raw_dir)
    if not pairs:
        raise ValueError(f'No raw episodes found under {raw_dir}')

    if os.path.exists(root):
        if not overwrite:
            raise FileExistsError(
                f'Output directory already exists: {root} (pass --overwrite to replace)'
            )
        shutil.rmtree(root)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=root,
        robot_type=robot_type,
        use_videos=True,
        features=build_features(with_task_code),
    )

    total_frames = 0
    for ep_idx, (npz_path, json_path) in enumerate(pairs):
        with open(json_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        task = str(meta['task'])
        with np.load(npz_path) as data:
            front = data['front']
            wrist = data['wrist']
            state = data['state']
            action = data['action']
        if with_task_code:
            if 'place_xy' in meta:  # occupied scenes: recorded, not derivable from the seed
                code = np.asarray(meta['object_xy'] + meta['place_xy'], dtype=np.float32)
            else:
                code = task_code(
                    random_layout(int(meta['seed'])), meta['object'], meta['target'])
            state = np.concatenate([state, np.tile(code, (state.shape[0], 1))], axis=1)

        n_frames = int(front.shape[0])
        for i in range(n_frames):
            dataset.add_frame({
                'observation.images.front': front[i],
                'observation.images.wrist': wrist[i],
                'observation.state': state[i].astype(np.float32, copy=False),
                'action': action[i].astype(np.float32, copy=False),
                'task': task,
            })
        dataset.save_episode()
        total_frames += n_frames
        print(
            f'[{ep_idx + 1}/{len(pairs)}] saved {npz_path} '
            f'({n_frames} frames, task={task!r})',
            flush=True,
        )

    dataset.finalize()
    print(f'Finalized {len(pairs)} episodes ({total_frames} frames) at {root}', flush=True)
    return len(pairs)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run LeRobot conversion."""
    parser = argparse.ArgumentParser(
        description='Convert raw npz+json episodes to a LeRobotDataset.')
    parser.add_argument(
        '--raw',
        default='data/raw',
        help='Input directory containing worker subdirectories with ep_*.npz/json.',
    )
    parser.add_argument(
        '--root',
        default=DEFAULT_ROOT,
        help=f'Output LeRobotDataset directory (default: {DEFAULT_ROOT}).',
    )
    parser.add_argument(
        '--repo-id',
        default=DEFAULT_REPO_ID,
        help=f'Dataset repo_id (default: {DEFAULT_REPO_ID}).',
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=DEFAULT_FPS,
        help=f'Dataset frames per second (default: {DEFAULT_FPS}).',
    )
    parser.add_argument(
        '--task-code',
        action='store_true',
        help='Append the task code (object and target xy) to observation.state (ACT).',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Remove existing output directory before creating the dataset.',
    )
    args = parser.parse_args(argv)
    convert_to_lerobot(
        raw_dir=args.raw,
        root=args.root,
        repo_id=args.repo_id,
        fps=args.fps,
        overwrite=args.overwrite,
        with_task_code=args.task_code,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
