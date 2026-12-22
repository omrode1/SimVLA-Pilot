#!/usr/bin/env python3
"""Unit tests for scripts/policy_eval/eval_smolvla.py (pytest or plain python)."""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import eval_smolvla as ev  # noqa: E402
import numpy as np  # noqa: E402


def test_parse_seeds() -> None:
    """Seed parser handles single values, ranges, and comma-separated specs."""
    assert ev.parse_seeds('0') == [0]
    assert ev.parse_seeds('0-3') == [0, 1, 2, 3]
    assert ev.parse_seeds('0-1, 5, 7-8') == [0, 1, 5, 7, 8]
    try:
        ev.parse_seeds('5-2')
        raise AssertionError('Expected ValueError for reversed range')
    except ValueError:
        pass


def test_build_task_list() -> None:
    """Task lists match platform (3), stack (2), and all (5) definitions."""
    plat = ev.build_task_list('platform')
    stack = ev.build_task_list('stack')
    all_t = ev.build_task_list('all')
    assert len(plat) == 3
    assert all(t['target'] == 'blue_platform' for t in plat)
    assert len(stack) == 2
    assert {(t['object'], t['target']) for t in stack} == {
        ('red_cube', 'green_cube'),
        ('green_cube', 'red_cube'),
    }
    assert len(all_t) == 5


def test_action_to_joint_targets() -> None:
    """Gripper command >= 0.5 closes to 0.0; < 0.5 opens to 0.04."""
    arm, fingers = ev.action_to_joint_targets(np.array([0, 1, 2, 3, 4, 5, 6, 1.0], np.float32))
    assert arm == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert fingers == [0.0, 0.0]
    _, fingers_open = ev.action_to_joint_targets(np.array([0] * 7 + [0.0], np.float32))
    assert fingers_open == [0.04, 0.04]
    _, fingers_mid = ev.action_to_joint_targets(np.array([0] * 7 + [0.49], np.float32))
    assert fingers_mid == [0.04, 0.04]
    _, fingers_hi = ev.action_to_joint_targets(np.array([0] * 7 + [0.5], np.float32))
    assert fingers_hi == [0.0, 0.0]
    delta = np.array([0.1] * 7 + [1.0], np.float32)
    state = np.array([1, 2, 3, 4, 5, 6, 7, 0.08], np.float32)
    arm_d, fingers_d = ev.action_to_joint_targets(delta, state, 'chunk')
    assert np.allclose(arm_d, [1.1, 2.1, 3.1, 4.1, 5.1, 6.1, 7.1], atol=1e-6)
    assert fingers_d == [0.0, 0.0]
    try:
        ev.action_to_joint_targets(delta, None, 'chunk')
    except ValueError:
        pass
    else:
        raise AssertionError('chunk mode without a chunk-start state must raise')


def test_chunk_relative_round_trip_and_stats() -> None:
    """Chunk-relative targets add back to the absolute ones; stats skip padding past the end."""
    import train_smolvla as ts

    actions = np.array([[t, 2 * t, 0, 0, 0, 0, 0, t % 2] for t in range(4)], np.float32)
    states = actions - 0.5
    rel = ev.chunk_relative(actions[1:3], states[1])
    assert np.allclose(rel[:, 0], [0.5, 1.5]) and np.allclose(rel[:, 7], [1.0, 0.0])
    for k in range(2):
        arm, _ = ev.action_to_joint_targets(rel[k], states[1], 'chunk')
        assert np.allclose(arm, actions[1 + k, :7])
    # Two episodes of 2 frames, chunk 3: rows (t, t..end) only, never across episodes.
    stats = ts.chunk_relative_stats(actions, states, np.array([0, 0, 1, 1]), chunk=3)
    assert int(stats['count'][0]) == 6
    expected_j0 = [0.5, 1.5, 0.5, 0.5, 1.5, 0.5]
    assert np.isclose(stats['mean'][0], np.mean(expected_j0))
    assert np.isclose(stats['max'][0], 1.5)
    # The collated batch transform (what training actually sees) matches chunk_relative.
    import torch
    batch = {'action': torch.as_tensor(np.stack([actions[0:2], actions[2:4]])),
             'observation.state': torch.as_tensor(states[[0, 2]])}
    out = ts.chunk_relative_batch(batch)['action'].numpy()
    assert np.allclose(out[0], ev.chunk_relative(actions[0:2], states[0]))
    assert np.allclose(out[1], ev.chunk_relative(actions[2:4], states[2]))


def test_build_policy_observation() -> None:
    """Observation dict converts uint8 HWC RGB to float32 CHW in [0, 1]."""
    front = np.full((224, 224, 3), 255, dtype=np.uint8)
    wrist = np.zeros((224, 224, 3), dtype=np.uint8)
    state = np.arange(8, dtype=np.float32) * 0.1
    obs = ev.build_policy_observation(front, wrist, state, 'put the red cube on the blue platform')
    assert tuple(obs['observation.images.front'].shape) == (3, 224, 224)
    assert tuple(obs['observation.images.wrist'].shape) == (3, 224, 224)
    assert str(obs['observation.images.front'].dtype) == 'torch.float32'
    assert abs(float(obs['observation.images.front'].max()) - 1.0) < 1e-6
    assert abs(float(obs['observation.images.wrist'].min()) - 0.0) < 1e-6
    assert tuple(obs['observation.state'].shape) == (8,)
    assert obs['task'] == 'put the red cube on the blue platform'
    code = np.array([0.5, -0.1, 0.4, -0.2], dtype=np.float32)
    coded = ev.build_policy_observation(front, wrist, state, 'x', code)
    assert tuple(coded['observation.state'].shape) == (8 + ev.TASK_CODE_DIM,)
    assert np.allclose(coded['observation.state'][:8].numpy(), state)
    assert np.allclose(coded['observation.state'][8:].numpy(), code)


def test_policy_uses_task_code() -> None:
    """The task code is used exactly when the checkpoint state is 8 + TASK_CODE_DIM wide."""
    from types import SimpleNamespace

    def fake(dim, policy_type='act'):
        feat = {'observation.state': SimpleNamespace(shape=(dim,))}
        return SimpleNamespace(config=SimpleNamespace(input_features=feat, type=policy_type))

    assert ev.policy_uses_task_code(fake(6, 'smolvla')) is False  # base model's state shape
    assert ev.policy_uses_task_code(fake(8)) is False
    assert ev.policy_uses_task_code(fake(8 + ev.TASK_CODE_DIM)) is True
    try:
        ev.policy_uses_task_code(fake(10))
        raise AssertionError('Expected ValueError for an unknown state size')
    except ValueError:
        pass


def test_sim_cameras_and_evaluate_placement() -> None:
    """Headless PolicyEvalSim spawns, settles, renders 224x224 RGB, and evaluates."""
    from vla_simulation.scene import DEFAULT_LAYOUT

    layout = [dict(obj) for obj in DEFAULT_LAYOUT]
    sim = ev.PolicyEvalSim(layout)
    try:
        sim.settle(0.1)
        front, wrist = sim.render_cameras()
        state = sim.measure_state()
        assert front.shape == (224, 224, 3) and front.dtype == np.uint8
        assert wrist.shape == (224, 224, 3) and wrist.dtype == np.uint8
        assert state.shape == (8,) and state.dtype == np.float32
        assert state[7] > 0.07  # fingers start open (~0.08 m)
        gt = sim.evaluate('red_cube', 'blue_platform')
        assert gt['gt_success'] is False
        assert gt['upright'] is True
    finally:
        sim.close()


def test_policy_eval_sim_matches_shared_policy_cameras() -> None:
    """PolicyEvalSim renders bit-identically to policy_cameras across poses."""
    from vla_simulation import policy_cameras
    from vla_simulation.scene import random_layout

    sim = ev.PolicyEvalSim(random_layout(7))
    try:
        for pose in (
            ev.HOME_JOINTS,
            [0.25, -0.4, -0.2, -1.9, 0.3, 1.4, 0.5],
        ):
            for i, q in enumerate(pose):
                sim._p.resetJointState(sim.robot_id, i, q, physicsClientId=sim.client_id)
            front, wrist = sim.render_cameras()
            ref_front, ref_wrist = policy_cameras.render_policy_cameras(
                sim._p, sim.robot_id, client_id=sim.client_id)
            assert np.array_equal(front, ref_front)
            assert np.array_equal(wrist, ref_wrist)
    finally:
        sim.close()


def test_policy_eval_sim_couples_fingers() -> None:
    """Pushing one finger moves the other: the eval sim has the #19 finger coupling."""
    from vla_simulation.scene import random_layout

    sim = ev.PolicyEvalSim(random_layout(7))
    try:
        sim.settle(0.5)
        left, right = sim.movable_joints[ev.NUM_ARM_JOINTS:ev.NUM_ARM_JOINTS + 2]
        p = sim._p
        # Drive only the left finger shut; the right one has no motor force of its own.
        p.setJointMotorControl2(
            sim.robot_id, right, p.VELOCITY_CONTROL, force=0, physicsClientId=sim.client_id)
        p.setJointMotorControl2(
            sim.robot_id, left, p.POSITION_CONTROL, targetPosition=0.0, force=ev.FINGER_FORCE,
            physicsClientId=sim.client_id)
        sim.step_physics(240)
        q_left, q_right = (
            p.getJointState(sim.robot_id, j, physicsClientId=sim.client_id)[0]
            for j in (left, right))
        assert q_left < 0.01
        assert abs(q_left - q_right) < 0.002
    finally:
        sim.close()


def test_summarize_results() -> None:
    """Summary aggregates overall and per-task-type metrics accurately."""
    eps = [
        {'task_type': 'platform', 'gt_success': True, 'sim_time': 10.0, 'wall_time': 2.0},
        {'task_type': 'platform', 'gt_success': False, 'sim_time': 40.0, 'wall_time': 8.0},
        {'task_type': 'stack', 'gt_success': True, 'sim_time': 20.0, 'wall_time': 4.0},
    ]
    s = ev.summarize_results(eps)
    assert s['overall']['n'] == 3
    assert s['overall']['success'] == 2
    assert s['by_task_type']['platform']['success_pct'] == 50.0
    assert s['by_task_type']['stack']['success_pct'] == 100.0
    table = ev.format_summary_table(s)
    assert 'platform' in table and 'overall' in table


def main() -> int:
    """Run all test functions without requiring pytest."""
    tests = [
        test_parse_seeds,
        test_build_task_list,
        test_action_to_joint_targets,
        test_chunk_relative_round_trip_and_stats,
        test_build_policy_observation,
        test_policy_uses_task_code,
        test_sim_cameras_and_evaluate_placement,
        test_policy_eval_sim_matches_shared_policy_cameras,
        test_policy_eval_sim_couples_fingers,
        test_summarize_results,
    ]
    for fn in tests:
        fn()
        print(f'PASS {fn.__name__}')
    print(f'All {len(tests)} tests passed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
