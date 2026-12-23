"""Unit tests for the scripted-expert demonstration generator and LeRobot converter."""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

DATAGEN_DIR = os.path.dirname(os.path.abspath(__file__))
if DATAGEN_DIR not in sys.path:
    sys.path.insert(0, DATAGEN_DIR)

import generate_demos as gd  # noqa: E402, I100
import occupied_scenes as oc  # noqa: E402, I100
import task_code as tc  # noqa: E402, I100
import to_lerobot as tl  # noqa: E402, I100

HAS_LEROBOT = importlib.util.find_spec('lerobot') is not None


def test_parse_seeds_single_and_ranges():
    """Verify seed parsing handles single ints, ranges, and comma lists."""
    assert gd.parse_seeds('1000') == [1000]
    assert gd.parse_seeds('1000-1003') == [1000, 1001, 1002, 1003]
    assert gd.parse_seeds('1000-1002, 1005, 1010-1011') == [
        1000, 1001, 1002, 1005, 1010, 1011]
    with pytest.raises(ValueError):
        gd.parse_seeds('1005-1000')
    with pytest.raises(ValueError):
        gd.parse_seeds('  ,  ')


def test_instruction_templates_and_task_sampling():
    """Verify task sampling avoids cylinder targets, self-stacking, and cup."""
    rng = np.random.default_rng(42)
    plat_msg = gd.format_instruction('red_cube', 'blue_platform', rng)
    assert 'red cube' in plat_msg
    assert 'platform' in plat_msg

    stack_msg = gd.format_instruction('green_cube', 'red_cube', rng)
    assert 'green cube' in stack_msg
    assert 'red cube' in stack_msg

    with pytest.raises(ValueError):
        gd.format_instruction('red_cube', 'red_cube', rng)
    with pytest.raises(ValueError):
        gd.format_instruction('cup', 'blue_platform', rng)

    platform_hits = 0
    seen_instructions = set()
    n_samples = 500
    for seed in range(1000, 1000 + n_samples):
        obj, tgt, instr = gd.sample_task(seed)
        assert obj in gd.PICKABLE_OBJECTS
        assert obj != 'cup'
        assert tgt != obj
        assert tgt != 'yellow_cylinder'
        assert tgt in (gd.PLATFORM_TARGET, 'red_cube', 'green_cube')
        assert gd.OBJECT_NAMES[obj] in instr
        if tgt == gd.PLATFORM_TARGET:
            platform_hits += 1
        else:
            assert gd.OBJECT_NAMES[tgt] in instr
        seen_instructions.add(instr)

    # Expect roughly 60% platform tasks and multiple instruction wordings.
    ratio = platform_hits / n_samples
    assert 0.50 <= ratio <= 0.70
    assert len(seen_instructions) >= 12

    stacks = sum(
        gd.sample_task(seed, platform_prob=0.3)[1] != gd.PLATFORM_TARGET
        for seed in range(1000, 1000 + n_samples))
    assert 0.60 <= stacks / n_samples <= 0.80


def test_raw_episode_schema_validation():
    """Verify schema validation accepts valid arrays and rejects bad shapes/dtypes."""
    t = 5
    front = np.zeros((t, 224, 224, 3), dtype=np.uint8)
    wrist = np.zeros((t, 224, 224, 3), dtype=np.uint8)
    state = np.zeros((t, 8), dtype=np.float32)
    action = np.zeros((t, 8), dtype=np.float32)
    gd.validate_episode_arrays(front, wrist, state, action)

    with pytest.raises(ValueError):
        gd.validate_episode_arrays(front[:0], wrist[:0], state[:0], action[:0])
    with pytest.raises(ValueError):
        gd.validate_episode_arrays(front.astype(np.float32), wrist, state, action)
    with pytest.raises(ValueError):
        gd.validate_episode_arrays(front[:, :100, :100, :], wrist, state, action)
    with pytest.raises(ValueError):
        gd.validate_episode_arrays(front, wrist, state.astype(np.float64), action)
    with pytest.raises(ValueError):
        gd.validate_episode_arrays(front, wrist, state, action[:, :7])


def test_find_raw_episodes_requires_json(tmp_path):
    """Verify find_raw_episodes discovers nested episodes and flags missing JSON."""
    w0 = tmp_path / 'w0'
    w0.mkdir()
    np.savez_compressed(w0 / 'ep_00000.npz', front=np.zeros((1,), dtype=np.uint8))
    with pytest.raises(FileNotFoundError):
        tl.find_raw_episodes(str(tmp_path))

    (w0 / 'ep_00000.json').write_text(json.dumps({'task': 'test'}), encoding='utf-8')
    pairs = tl.find_raw_episodes(str(tmp_path))
    assert len(pairs) == 1
    assert pairs[0][0].endswith('ep_00000.npz')
    assert pairs[0][1].endswith('ep_00000.json')


def test_task_code_xy_and_features():
    """Task code is object xy then target xy from the layout; features grow by its size."""
    layout = [
        {'label': 'blue_platform', 'position': [0.5, 0.3, 0.02]},
        {'label': 'red_cube', 'position': [0.45, -0.1, 0.025]},
        {'label': 'green_cube', 'position': (0.6, -0.2, 0.025)},
    ]
    code = tc.task_code(layout, 'red_cube', 'green_cube')
    assert code.dtype == np.float32 and code.shape == (tc.TASK_CODE_DIM,) == (4,)
    assert np.allclose(code, [0.45, -0.1, 0.6, -0.2])
    assert np.allclose(tc.task_code(layout, 'green_cube', 'blue_platform'), [0.6, -0.2, 0.5, 0.3])
    for obj, tgt in (('cup', 'blue_platform'), ('red_cube', 'cup'), ('red_cube', 'red_cube')):
        with pytest.raises(ValueError):
            tc.task_code(layout, obj, tgt)
    plain = tl.build_features()['observation.state']
    coded = tl.build_features(with_task_code=True)['observation.state']
    assert plain['shape'] == (8,)
    assert coded['shape'] == (8 + tc.TASK_CODE_DIM,)
    assert coded['names'][:8] == plain['names']
    assert coded['names'][8:] == list(tc.TASK_CODE_NAMES)
    assert tl.build_features(with_task_code=True)['action']['shape'] == (8,)


def test_occupied_scenes_are_valid():
    """The pick object stays on the floor; supports, spacing and clear targets hold (#30)."""
    kinds = set()
    for seed in range(400):
        layout, obj, tgt, kind = oc.occupied_scene(seed)
        kinds.add(kind)
        pos = {o['label']: np.asarray(o['position']) for o in layout}
        assert obj in oc.PICKABLE and tgt in (oc.PLATFORM, *oc.CUBES) and tgt != obj
        assert pos[obj][2] == pytest.approx(0.025)
        raised = [x for x in oc.PICKABLE if pos[x][2] > 0.03]
        assert len(raised) == {'one': 1, 'two': 2, 'tower': 2, 'floor_stack': 1}[kind]
        for a in oc.PICKABLE:
            for b in oc.PICKABLE:
                if a != b and pos[a][2] - pos[b][2] > 0.045:
                    if np.hypot(*(pos[a] - pos[b])[:2]) < 0.02:
                        assert tgt != b  # never place onto a covered cube
                elif a != b and abs(pos[a][2] - pos[b][2]) < 0.001:
                    assert np.hypot(*(pos[a] - pos[b])[:2]) >= 0.09 - 1e-9
    assert kinds == set(oc.SCENE_KINDS)
    again = oc.occupied_scene(7)
    assert again == oc.occupied_scene(7)


def test_max_neighbour_drift_ignores_the_moved_object():
    """Only objects other than the one being placed count as disturbed."""
    before = {'red_cube': np.zeros(3), 'cup': np.zeros(3)}
    after = {'red_cube': np.array([0.5, 0.0, 0.0]), 'cup': np.array([0.0, 0.02, 0.0])}
    assert gd.max_neighbour_drift(before, after, 'red_cube') == pytest.approx(0.02)


@pytest.mark.skipif(not HAS_LEROBOT, reason='lerobot not installed in this environment')
@pytest.mark.parametrize('with_task_code', [False, True])
def test_convert_and_reload_lerobot_dataset(tmp_path, with_task_code):
    """Convert two tiny fake raw episodes and reload them via LeRobotDataset."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    raw_dir = tmp_path / 'raw'
    w0 = raw_dir / 'w0'
    w0.mkdir(parents=True)
    rng = np.random.default_rng(7)
    tasks = [
        'put the red cube on the blue platform',
        'stack the green cube on the red cube',
    ]
    pairs = [('red_cube', 'blue_platform'), ('green_cube', 'red_cube')]
    n_frames = 4
    recorded = {'object_xy': [0.41, -0.12], 'place_xy': [0.55, 0.36]}  # occupied scene
    for idx, task in enumerate(tasks):
        stem = w0 / f'ep_{idx:05d}'
        front = rng.integers(0, 255, size=(n_frames, 224, 224, 3), dtype=np.uint8)
        wrist = rng.integers(0, 255, size=(n_frames, 224, 224, 3), dtype=np.uint8)
        state = rng.normal(size=(n_frames, 8)).astype(np.float32)
        action = rng.normal(size=(n_frames, 8)).astype(np.float32)
        np.savez_compressed(
            f'{stem}.npz',
            front=front,
            wrist=wrist,
            state=state,
            action=action,
        )
        (w0 / f'ep_{idx:05d}.json').write_text(
            json.dumps({'task': task, 'seed': 1000 + idx,
                        'object': pairs[idx][0], 'target': pairs[idx][1],
                        **(recorded if idx == 1 else {})}),
            encoding='utf-8',
        )

    root = tmp_path / 'lerobot_out'
    count = tl.convert_to_lerobot(
        raw_dir=str(raw_dir),
        root=str(root),
        repo_id='local/test_simvla',
        fps=10,
        with_task_code=with_task_code,
    )
    assert count == 2

    ds = LeRobotDataset('local/test_simvla', root=str(root))
    assert ds.num_episodes == 2
    assert len(ds) == 2 * n_frames
    sample = ds[0]
    assert sample['observation.images.front'].shape == (3, 224, 224)
    assert sample['observation.images.wrist'].shape == (3, 224, 224)
    state_dim = 8 + (tc.TASK_CODE_DIM if with_task_code else 0)
    assert tuple(sample['observation.state'].shape) == (state_dim,)
    assert tuple(sample['action'].shape) == (8,)
    assert sample['task'] == tasks[0]
    if with_task_code:
        from vla_simulation.scene import random_layout

        last = ds[len(ds) - 1]['observation.state'][8:].numpy()
        expected = [tc.task_code(random_layout(1000), *pairs[0]),
                    recorded['object_xy'] + recorded['place_xy']]
        assert np.allclose(sample['observation.state'][8:].numpy(), expected[0])
        assert np.allclose(last, expected[1])
