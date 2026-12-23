# Scripted-Expert Demonstration Generator (SmolVLA)

Records pick-and-place and stacking episodes from `scripts/sim_harness.py`'s
`SimSession` (PyBullet physics + real `PlannerNode` on simulated time) and
converts them into a LeRobot dataset (`LeRobotDataset` v0.7.1) for fine-tuning
SmolVLA.

## Schema (10 Hz)

- `observation.images.front`: `uint8` RGB `[224, 224, 3]`, rendered directly
  with `ER_TINY_RENDERER` using `vla_perception.camera_model` view/FOV/near/far
  (square aspect `1.0` so pixels are unstretched).
- `observation.images.wrist`: `uint8` RGB `[224, 224, 3]`, attached relative to
  Panda link 11 (`panda_grasptarget`) looking down the gripper approach axis.
- `observation.state`: `float32[8]` = 7 measured arm joints + gripper width
  (`finger1 + finger2`).
- `action`: `float32[8]` = latest commanded 7 arm joints from
  `/joint_commands` + binary gripper command (`1.0` close, `0.0` open).
- `task`: natural-language instruction string (4 templates each for platform
  placement and cube stacking).

Only episodes where both `PlannerNode` and the harness ground-truth check
succeed are saved. Failures are counted by reason in `summary.json`.

## Seeds & Tasks

- Keep seeds `0-39` reserved for evaluation; generate demos starting at `1000`.
- `--scene occupied` starts with objects already on the platform or stacked (`occupied_scenes.py`) and
  drops episodes that move another object by more than 1 cm.
- Objects: `red_cube`, `green_cube`, `yellow_cylinder` (`cup` skipped because
  the harness runs without YOLO).
- Targets: `blue_platform` (~60%) or another pickable cube (~40%, stacking;
  never `yellow_cylinder` as target).

## Generate raw episodes (ROS venv)

```bash
source /opt/ros/jazzy/setup.bash
/home/omrode/Om/SimVLA-Pilot/venv/bin/python scripts/datagen/generate_demos.py \
  --seeds 1000-1199 --out data/raw/w0 --max-episodes 120
```

Run parallel workers with disjoint seed ranges and distinct `ROS_DOMAIN_ID`s:

```bash
source /opt/ros/jazzy/setup.bash
for i in 0 1 2 3 4; do
  start=$(( (i + 1) * 1000 ))
  end=$(( start + 199 ))
  ROS_DOMAIN_ID=$(( 40 + i )) nohup \
    /home/omrode/Om/SimVLA-Pilot/venv/bin/python scripts/datagen/generate_demos.py \
    --seeds "${start}-${end}" --out "data/raw/w${i}" --max-episodes 120 \
    > "data/raw/w${i}.log" 2>&1 &
done
```

## Convert to LeRobot (venv-lerobot)

```bash
/home/omrode/Om/SimVLA-Pilot/venv-lerobot/bin/python scripts/datagen/to_lerobot.py \
  --raw data/raw --root data/lerobot/simvla_pick_place \
  --repo-id local/simvla_pick_place --fps 10
```

## Tests

```bash
# Pure unit tests in ROS venv (LeRobot test skips cleanly):
source /opt/ros/jazzy/setup.bash
/home/omrode/Om/SimVLA-Pilot/venv/bin/python -m pytest scripts/datagen/test_datagen.py -q

# Full tests including LeRobot create + reload:
/home/omrode/Om/SimVLA-Pilot/venv-lerobot/bin/python -m pytest scripts/datagen/test_datagen.py -q
```
