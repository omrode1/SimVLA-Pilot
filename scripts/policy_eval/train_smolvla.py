"""
Run lerobot-train with SmolVLA's vision encoder (and connector) trainable, the LM still frozen.

LeRobot 0.7.1 offers two settings: train_expert_only=True freezes the whole VLM including the
vision encoder (freeze_vision_encoder=False then changes nothing), and train_expert_only=False
also trains the language model, which runs out of memory on a 6 GB GPU at batch 8 (#12).
This wrapper unfreezes only vision_model + connector after LeRobot set requires_grad.

Usage: venv-lerobot/bin/python scripts/policy_eval/train_smolvla.py <lerobot-train args>
(pass --policy.train_expert_only=true as usual; all other arguments go to lerobot-train).
"""

import sys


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
    from lerobot.scripts.lerobot_train import main as lerobot_train_main
    sys.argv[0] = 'lerobot-train'
    return lerobot_train_main() or 0


if __name__ == '__main__':
    raise SystemExit(main())
