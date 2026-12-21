#!/usr/bin/env python3
"""Check act_skill against the real ACT checkpoint and eval_smolvla (run with venv-lerobot)."""

import os
from pathlib import Path
import sys

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
REPO_ROOT = PKG_ROOT.parents[2]

for _path in (
    str(PKG_ROOT),
    str(REPO_ROOT / 'scripts' / 'policy_eval'),
    str(REPO_ROOT / 'scripts' / 'datagen'),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import eval_smolvla as ev  # noqa: E402, I100
from task_code import task_code  # noqa: E402
import torch  # noqa: E402

from vla_skills import act_skill  # noqa: E402

DEFAULT_CHECKPOINT = (
    '/home/omrode/Om/simvla-data/train_act_xy/checkpoints/030000/pretrained_model'
)


def main() -> None:
    """Compare observation building and verify one ACT forward step on CUDA."""
    checkpoint = os.environ.get('ACT_CHECKPOINT', DEFAULT_CHECKPOINT)
    device = os.environ.get('ACT_DEVICE', 'cuda')

    rng = np.random.default_rng(42)
    front_rgb = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    wrist_rgb = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    joints = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04], np.float32)
    layout = [
        {'label': 'red_cube', 'position': [0.45, -0.10, 0.025]},
        {'label': 'blue_platform', 'position': [0.55, 0.15, 0.015]},
    ]
    code = task_code(layout, 'red_cube', 'blue_platform')
    state8 = np.concatenate([joints[:7], np.array([joints[7] + joints[8]], dtype=np.float32)])
    state12 = act_skill.build_state(joints, code[:2], code[2:])

    obs_skill = act_skill.build_policy_observation(front_rgb, wrist_rgb, state12, task='')
    obs_eval = ev.build_policy_observation(front_rgb, wrist_rgb, state8, task='', task_vec=code)

    assert set(obs_skill.keys()) == set(obs_eval.keys()), (
        f'Key mismatch: {obs_skill.keys()} vs {obs_eval.keys()}'
    )
    for key in ('observation.images.front', 'observation.images.wrist', 'observation.state'):
        assert torch.equal(obs_skill[key], obs_eval[key]), f'Tensor mismatch for {key}'
    assert obs_skill['task'] == obs_eval['task'] == ''
    print('Observation parity check passed (front, wrist, state, task).')

    policy, preprocessor, postprocessor = act_skill.load_policy(checkpoint, device=device)
    act_skill.warmup_policy(policy, preprocessor, postprocessor)
    action = act_skill.select_policy_action(
        policy, preprocessor, postprocessor, front_rgb, wrist_rgb, state12, task=''
    )
    assert action.shape == (act_skill.ACTION_DIM,), f'Unexpected action shape: {action.shape}'
    assert action.dtype == np.float32, f'Unexpected action dtype: {action.dtype}'
    assert np.all(np.isfinite(action)), f'Non-finite action values: {action}'
    command = act_skill.action_to_joint_command(action)
    assert len(command) == act_skill.JOINT_COMMAND_DIM
    print(f'Policy inference check passed: action={action.round(4).tolist()}')
    print(f'Joint command={command}')


if __name__ == '__main__':
    main()
