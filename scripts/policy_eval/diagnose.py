"""
Policy diagnostics on recorded raw episodes (scripts/datagen output).

replay:   execute the expert's recorded actions in the evaluator's sim (PolicyEvalSim) and report
          joint tracking vs the recorded states and ground-truth success. If this fails, the eval
          environment does not match the data and no policy can pass.
openloop: feed recorded frames/state/instruction through the evaluator's observation path and
          compare the policy's first action with the expert's action (needs --checkpoint).
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_smolvla as ev  # noqa: E402, I100


def _episodes(raw_dir: str, limit: int) -> list[str]:
    return sorted(glob.glob(str(Path(raw_dir) / '**' / 'ep_*.json'), recursive=True))[:limit]


def replay(raw_dir: str, limit: int) -> int:
    """Replay recorded actions; return the number of episodes that succeed."""
    from vla_simulation.scene import random_layout
    ok = 0
    for js in _episodes(raw_dir, limit):
        meta = json.load(open(js))
        data = np.load(js.replace('.json', '.npz'))
        acts, states = data['action'], data['state']
        sim = ev.PolicyEvalSim(random_layout(meta['seed']))
        try:
            sim.settle(ev.SETTLE_SIM_SECONDS)
            start_err = float(np.abs(sim.measure_state()[:7] - states[0][:7]).max())
            errs = []
            for t, act in enumerate(acts):
                arm, fingers = ev.action_to_joint_targets(act)
                sim.apply_joint_targets(arm, fingers)
                sim.step_physics(ev.STEPS_PER_ACTION)
                if t + 1 < len(states):
                    errs.append(float(np.abs(sim.measure_state()[:7] - states[t + 1][:7]).max()))
            sim.step_physics(ev.PHYSICS_HZ)
            gt = sim.evaluate(meta['object'], meta['target'])
        finally:
            sim.close()
        ok += int(gt['gt_success'])
        print(f"seed={meta['seed']} {meta['object']}->{meta['target']} T={len(acts)} "
              f'start_err={start_err:.3f} joint_err mean={np.mean(errs):.3f} '
              f"max={max(errs):.3f} gt={gt['gt_success']}")
    return ok


def openloop(raw_dir: str, limit: int, checkpoint: str, stride: int) -> None:
    """Print per-episode open-loop action errors of the policy on recorded frames."""
    import torch
    policy, pre, post = ev.load_smolvla(checkpoint, device='cuda')
    for js in _episodes(raw_dir, limit):
        meta = json.load(open(js))
        data = np.load(js.replace('.json', '.npz'))
        joint_err, grip_err = [], []
        for t in range(0, len(data['action']), stride):
            policy.reset()
            pre.reset()
            post.reset()
            obs = pre(ev.build_policy_observation(
                data['front'][t], data['wrist'][t], data['state'][t], meta['task']))
            with torch.inference_mode():
                act = post(policy.select_action(obs)).cpu().numpy().reshape(-1)
            joint_err.append(float(np.abs(act[:7] - data['action'][t][:7]).max()))
            grip_err.append(float(abs(act[7] - data['action'][t][7])))
        print(f"{meta['task']!r}: joint err median={np.median(joint_err):.3f} "
              f'max={max(joint_err):.3f}; gripper err median={np.median(grip_err):.2f}')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('mode', choices=('replay', 'openloop'))
    parser.add_argument('--raw', required=True, help='Raw episode dir (ep_*.json + .npz).')
    parser.add_argument('--episodes', type=int, default=6)
    parser.add_argument('--checkpoint', help='pretrained_model dir (openloop).')
    parser.add_argument('--stride', type=int, default=8)
    args = parser.parse_args(argv)
    if args.mode == 'replay':
        replay(args.raw, args.episodes)
    else:
        if not args.checkpoint:
            parser.error('openloop needs --checkpoint')
        openloop(args.raw, args.episodes, args.checkpoint, args.stride)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
