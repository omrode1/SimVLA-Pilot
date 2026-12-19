# Fine-tuning SmolVLA on Google Colab (via `colab` CLI)

Runs `lerobot-train` on a Colab GPU using the LeRobot 0.7.1 dataset produced by
`scripts/datagen/to_lerobot.py`, with local-only logging (`--trackio.enable=false`,
`--policy.push_to_hub=false`).

> Status (2026-12-19): the free T4 trained ~3x slower than the local RTX 3050 and its runtime
> was reclaimed ~20 min into an unattended run. Local training (see CLAUDE.md) is the default;
> on Colab, upload files over ~50 MB in ~20 MB parts (single uploads timed out).

## 1. Package the local LeRobot dataset

```bash
tar czf /tmp/simvla_dataset.tar.gz -C data/lerobot/simvla_pick_place .
ls -lh /tmp/simvla_dataset.tar.gz
```

## 2. Start a Colab GPU session

```bash
colab new --gpu T4 -s train
colab status -s train
```

## 3. Upload the dataset tarball

```bash
colab upload -s train /tmp/simvla_dataset.tar.gz /content/dataset.tar.gz
```

## 4. Run training on Colab

`scripts/policy_eval/colab_train.py` reads configuration from environment variables
(`--env KEY=VALUE` on `colab exec`):

- `STEPS` (default `20000`)
- `BATCH_SIZE` (default `8`)
- `SAVE_FREQ` (default `5000`)
- `LOG_FREQ` (default `100`)
- `OUTPUT_DIR` (default `/content/smolvla_out`)
- `CKPT_TAR` (default `/content/smolvla_pretrained_model.tar.gz`)
- `SKIP_INSTALL` (default `0`; set `1` on reruns in the same session)

```bash
colab exec -s train -f scripts/policy_eval/colab_train.py --timeout 0 \
  --env STEPS=20000 \
  --env BATCH_SIZE=8 \
  --env SAVE_FREQ=5000 \
  --env LOG_FREQ=100 \
  --env OUTPUT_DIR=/content/smolvla_out \
  --env CKPT_TAR=/content/smolvla_pretrained_model.tar.gz
```

The script installs `lerobot[smolvla,dataset,training]==0.7.1`, extracts the dataset
to `/content/dataset`, runs `lerobot-train` with the front/wrist → camera1/camera2
`--rename_map`, and archives the final `pretrained_model/` directory to
`/content/smolvla_pretrained_model.tar.gz`.

## 5. Download the checkpoint archive

```bash
colab download -s train /content/smolvla_pretrained_model.tar.gz /tmp/smolvla_pretrained_model.tar.gz
mkdir -p checkpoints/smolvla_run1
tar xzf /tmp/smolvla_pretrained_model.tar.gz -C checkpoints/smolvla_run1
```

## 6. Stop the Colab session

Always stop the session once the download completes to avoid burning compute units:

```bash
colab stop -s train
colab sessions
```

## 7. Evaluate locally (closed-loop PyBullet)

```bash
/home/omrode/Om/SimVLA-Pilot/venv-lerobot/bin/python scripts/policy_eval/eval_smolvla.py \
  --checkpoint checkpoints/smolvla_run1/pretrained_model \
  --seeds 0-19 \
  --tasks all \
  --device cuda \
  --video-dir outputs/smolvla_eval/videos \
  --out outputs/smolvla_eval/results.json
```
