"""
Run lerobot-train with SmolVLA's vision encoder (and connector) trainable, the LM still frozen.

LeRobot 0.7.1 offers two settings: train_expert_only=True freezes the whole VLM including the
vision encoder (freeze_vision_encoder=False then changes nothing), and train_expert_only=False
also trains the language model, which runs out of memory on a 6 GB GPU at batch 8 (#12).
This wrapper unfreezes only vision_model + connector after LeRobot set requires_grad.

--chunk-relative (consumed here, not passed on): train on chunk-relative arm actions. Every action
in a sampled chunk gets the arm joints of the frame's observation.state subtracted (gripper stays
absolute), and the action normalisation stats are recomputed for those targets. Absolute targets
one frame ahead were nearly the current state (the policy copied it, 2%), and per-frame deltas
against the live state cannot even replay the expert (run3, #12). Evaluate such a checkpoint with
eval_smolvla.py --action-mode chunk.

Usage: venv-lerobot/bin/python scripts/policy_eval/train_smolvla.py [--chunk-relative] \
    <lerobot-train args>
(pass --policy.train_expert_only=true as usual; all other arguments go to lerobot-train).
"""

from pathlib import Path
import sys

from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_smolvla import NUM_ARM_JOINTS, chunk_relative  # noqa: E402, I100

ACTION_KEY = 'action'
STATE_KEY = 'observation.state'


def chunk_relative_stats(actions: np.ndarray, states: np.ndarray, episodes: np.ndarray,
                         chunk: int) -> dict[str, np.ndarray]:
    """
    Stats of chunk-relative arm targets: action[t + k] - state[t] for k < chunk within an episode.

    Padded steps past the episode end are left out (LeRobot masks them in the loss).
    Returns mean/std/min/max and the quantiles LeRobot stores, for all 8 dims; the gripper dim
    keeps absolute values.
    """
    rows = []
    for ep in np.unique(episodes):
        idx = np.flatnonzero(episodes == ep)
        a, s = actions[idx], states[idx]
        for t in range(len(idx)):
            rows.append(chunk_relative(a[t:t + chunk], s[t]))
    x = np.concatenate(rows).astype(np.float64)
    out = {'mean': x.mean(0), 'std': x.std(0), 'min': x.min(0), 'max': x.max(0),
           'count': np.array([len(x)])}
    for q in (1, 10, 50, 90, 99):
        out[f'q{q:02d}'] = np.quantile(x, q / 100, axis=0)
    return {k: v.astype(np.float32) if k != 'count' else v for k, v in out.items()}


class ChunkRelativeLeRobotDataset(LeRobotDataset):
    """
    LeRobotDataset whose action chunks are relative to the frame's arm joints.

    Defined at module level so dataloader workers can unpickle it.
    """

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        act, st = item[ACTION_KEY], item[STATE_KEY]
        item[ACTION_KEY] = torch.cat(
            [act[..., :NUM_ARM_JOINTS] - st[..., :NUM_ARM_JOINTS], act[..., NUM_ARM_JOINTS:]], -1)
        return item


def _make_chunk_relative(dataset, chunk: int):
    """Make dataset items chunk-relative in place and replace its action stats."""
    if type(dataset) is not LeRobotDataset:
        raise TypeError(f'--chunk-relative supports LeRobotDataset only, got {type(dataset)}')
    hf = dataset.hf_dataset.with_format(None)
    actions = np.asarray(hf[ACTION_KEY], dtype=np.float32)
    states = np.asarray(hf[STATE_KEY], dtype=np.float32)
    episodes = np.asarray(hf['episode_index'])
    stats = chunk_relative_stats(actions, states, episodes, chunk)
    old = dataset.meta.stats[ACTION_KEY]
    dataset.meta.stats[ACTION_KEY] = {
        k: (torch.as_tensor(v) if torch.is_tensor(old.get(k)) else v) for k, v in stats.items()}
    print(f'[train_smolvla] chunk-relative actions (chunk {chunk}); arm std '
          f'{np.round(stats["std"][:NUM_ARM_JOINTS], 3).tolist()}', flush=True)
    dataset.__class__ = ChunkRelativeLeRobotDataset
    return dataset


def _patch_chunk_relative() -> None:
    from lerobot.scripts import lerobot_train as lt

    orig = lt.make_train_eval_datasets

    def make_train_eval_datasets(cfg):
        dataset, eval_dataset = orig(cfg)
        chunk = cfg.policy.chunk_size
        dataset = _make_chunk_relative(dataset, chunk)
        if eval_dataset is not None:
            eval_dataset = _make_chunk_relative(eval_dataset, chunk)
        return dataset, eval_dataset

    lt.make_train_eval_datasets = make_train_eval_datasets


def _patch_smolvla() -> None:
    from lerobot.policies.smolvla import smolvlm_with_expert as swe

    cls = swe.SmolVLMWithExpertModel
    orig_set_requires_grad = cls.set_requires_grad
    orig_train = cls.train

    def set_requires_grad(self):
        orig_set_requires_grad(self)
        vlm = self.get_vlm_model()
        for module in (vlm.vision_model, vlm.connector):
            for param in module.parameters():
                param.requires_grad = True
        n = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f'[train_smolvla] vision encoder + connector trainable; '
              f'{n / 1e6:.1f}M trainable params in SmolVLM+expert', flush=True)

    def train(self, mode: bool = True):
        orig_train(self, mode)
        vlm = self.get_vlm_model()
        vlm.vision_model.train(mode)
        vlm.connector.train(mode)
        return self

    cls.set_requires_grad = set_requires_grad
    cls.train = train


def main() -> int:
    """Patch SmolVLA, then hand the command line to lerobot-train."""
    _patch_smolvla()
    if '--chunk-relative' in sys.argv:
        sys.argv.remove('--chunk-relative')
        _patch_chunk_relative()
    from lerobot.scripts.lerobot_train import main as lerobot_train_main
    sys.argv[0] = 'lerobot-train'
    return lerobot_train_main() or 0


if __name__ == '__main__':
    raise SystemExit(main())
