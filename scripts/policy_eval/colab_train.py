#!/usr/bin/env python3
"""
Colab-side SmolVLA fine-tuning script (run via ``colab exec -f colab_train.py``).

Configurable via CLI flags or environment variables (CLI flags win):
  DATASET_TAR   (default: /content/dataset.tar.gz)
  DATASET_ROOT  (default: /content/dataset)
  REPO_ID       (default: local/simvla_pick_place)
  OUTPUT_DIR    (default: /content/smolvla_out)
  STEPS         (default: 20000)
  BATCH_SIZE    (default: 8)
  SAVE_FREQ     (default: 5000)
  LOG_FREQ      (default: 100)
  NUM_WORKERS   (default: 2)
  CKPT_TAR      (default: /content/smolvla_pretrained_model.tar.gz)
  SKIP_INSTALL  (default: 0; set to 1 if lerobot 0.7.1 is already installed)
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

LEROBOT_SPEC = 'lerobot[smolvla,dataset,training]==0.7.1'
RENAME_MAP = json.dumps({
    'observation.images.front': 'observation.images.camera1',
    'observation.images.wrist': 'observation.images.camera2',
})


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _ensure_installed(skip_install: bool) -> None:
    if skip_install:
        print('Skipping pip install (SKIP_INSTALL=1).', flush=True)
        return
    t0 = time.time()
    print(f'Installing {LEROBOT_SPEC} ...', flush=True)
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', LEROBOT_SPEC],
        check=True,
    )
    print(f'Install finished in {time.time() - t0:.1f}s.', flush=True)
    subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'import lerobot, torch; '
                'print("lerobot:", lerobot.__version__, '
                '"torch:", torch.__version__, '
                '"cuda:", torch.cuda.is_available())'
            ),
        ],
        check=True,
    )


def _extract_dataset(tar_path: Path, dataset_root: Path) -> Path:
    if (dataset_root / 'meta' / 'info.json').is_file():
        print(f'Dataset already extracted at {dataset_root}.', flush=True)
        return dataset_root
    if not tar_path.is_file():
        raise FileNotFoundError(f'Dataset tarball not found: {tar_path}')
    dataset_root.mkdir(parents=True, exist_ok=True)
    print(f'Extracting {tar_path} -> {dataset_root} ...', flush=True)
    with tarfile.open(tar_path, 'r:*') as tf:
        tf.extractall(path=dataset_root)
    # Handle archives that wrap the dataset in one top-level directory.
    if (dataset_root / 'meta' / 'info.json').is_file():
        return dataset_root
    for child in sorted(dataset_root.iterdir()):
        if child.is_dir() and (child / 'meta' / 'info.json').is_file():
            print(f'Found dataset root at {child}.', flush=True)
            return child
    raise RuntimeError(f'Could not find meta/info.json under {dataset_root}')


def _find_last_pretrained_model(output_dir: Path) -> Path:
    ckpt_dir = output_dir / 'checkpoints'
    last = ckpt_dir / 'last' / 'pretrained_model'
    if last.is_dir():
        return last
    candidates = sorted(
        (p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: int(p.name),
    )
    if not candidates:
        raise FileNotFoundError(f'No checkpoints found in {ckpt_dir}')
    model_dir = candidates[-1] / 'pretrained_model'
    if not model_dir.is_dir():
        raise FileNotFoundError(f'Missing pretrained_model directory: {model_dir}')
    return model_dir


def _tar_checkpoint(model_dir: Path, out_tar: Path) -> None:
    print(f'Archiving {model_dir} -> {out_tar} ...', flush=True)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, 'w:gz') as tf:
        tf.add(model_dir, arcname='pretrained_model')
    size_mb = out_tar.stat().st_size / (1024 * 1024)
    print(f'Checkpoint archive ready: {out_tar} ({size_mb:.1f} MiB)', flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args with environment-variable defaults."""
    parser = argparse.ArgumentParser(description='Train SmolVLA on Google Colab.')
    parser.add_argument(
        '--dataset-tar', default=os.environ.get('DATASET_TAR', '/content/dataset.tar.gz'))
    parser.add_argument(
        '--dataset-root', default=os.environ.get('DATASET_ROOT', '/content/dataset'))
    parser.add_argument('--repo-id', default=os.environ.get('REPO_ID', 'local/simvla_pick_place'))
    parser.add_argument(
        '--output-dir', default=os.environ.get('OUTPUT_DIR', '/content/smolvla_out'))
    parser.add_argument('--steps', type=int, default=_env_int('STEPS', 20000))
    parser.add_argument('--batch-size', type=int, default=_env_int('BATCH_SIZE', 8))
    parser.add_argument('--save-freq', type=int, default=_env_int('SAVE_FREQ', 5000))
    parser.add_argument('--log-freq', type=int, default=_env_int('LOG_FREQ', 100))
    parser.add_argument('--num-workers', type=int, default=_env_int('NUM_WORKERS', 2))
    parser.add_argument(
        '--ckpt-tar',
        default=os.environ.get('CKPT_TAR', '/content/smolvla_pretrained_model.tar.gz'),
    )
    parser.add_argument(
        '--skip-install',
        action='store_true',
        default=os.environ.get('SKIP_INSTALL', '0') == '1',
    )
    # Ignore stray kernel args when invoked inside IPython/Colab.
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv: list[str] | None = None) -> int:
    """Install deps, untar dataset, run lerobot-train, and tar last checkpoint."""
    args = parse_args(argv)
    _ensure_installed(args.skip_install)
    resolved_root = _extract_dataset(Path(args.dataset_tar), Path(args.dataset_root))
    output_dir = Path(args.output_dir)

    cmd = [
        'lerobot-train',
        '--policy.path=lerobot/smolvla_base',
        f'--dataset.repo_id={args.repo_id}',
        f'--dataset.root={resolved_root}',
        f'--batch_size={args.batch_size}',
        f'--steps={args.steps}',
        f'--log_freq={args.log_freq}',
        f'--save_freq={args.save_freq}',
        '--save_checkpoint=true',
        f'--output_dir={output_dir}',
        '--num_workers=' + str(args.num_workers),
        '--policy.push_to_hub=false',
        '--trackio.enable=false',
        f'--rename_map={RENAME_MAP}',
    ]
    print('Running:', ' '.join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f'Training finished in {time.time() - t0:.1f}s.', flush=True)

    model_dir = _find_last_pretrained_model(output_dir)
    _tar_checkpoint(model_dir, Path(args.ckpt_tar))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
