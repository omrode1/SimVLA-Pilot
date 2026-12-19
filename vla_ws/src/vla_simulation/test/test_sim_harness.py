"""Tests for scripts/sim_harness.py CLI, replanners, summaries and --inject none."""

import json
import os
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
for pkg in ('vla_simulation', 'vla_brain', 'vla_perception'):
    pkg_dir = os.path.join(REPO_ROOT, 'vla_ws', 'src', pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from scripts import sim_harness  # noqa: E402
from vla_brain.plan_executor import PlanExecutor  # noqa: E402
from vla_brain.vlm_planner import OllamaPlanner, Plan  # noqa: E402


def test_parse_seeds():
    assert sim_harness.parse_seeds('0') == [0]
    assert sim_harness.parse_seeds('0-3') == [0, 1, 2, 3]
    assert sim_harness.parse_seeds('0-1, 4, 6-7') == [0, 1, 4, 6, 7]


STACK = [
    {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'},
    {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'red_cube'},
]
ALL_VISIBLE = {'red_cube': {}, 'green_cube': {}, 'blue_platform': {}}


def test_keyword_replanner_reissues_remaining_steps():
    _, fn = sim_harness.build_replanner('keyword')
    ex = PlanExecutor('stack cubes', STACK)
    ex.start()
    ex.on_result('success')
    assert ex.on_result('failure', 'not_found').kind == 'replan'  # scene changed: no retry
    assert fn(ex, ALL_VISIBLE, None) == [STACK[1]]
    # red_cube (the target) gone -> the remaining step cannot run -> give up.
    assert fn(ex, {'green_cube': {}, 'blue_platform': {}}, None) == []


def test_keyword_replanner_is_all_or_nothing():
    # Step 1 feasible, step 2's object gone: a partial re-issue would end in a
    # false 'done', so the harness replanner must return no plan.
    _, fn = sim_harness.build_replanner('keyword')
    ex = PlanExecutor('stack cubes', STACK)
    ex.start()
    ex.on_result('failure', 'not_found')
    assert fn(ex, {'red_cube': {}, 'blue_platform': {}}, None) == []
    assert fn(ex, ALL_VISIBLE, None) == STACK


def test_vlm_replanner_passes_failure_to_replan(monkeypatch):
    expected = [STACK[1]]
    calls = []

    def fake_replan(self, command, history, failed_step, reason_code, reason,
                    detections, image_jpeg=None):
        calls.append((command, failed_step, reason_code, reason, image_jpeg))
        return Plan(feasible=True, steps=expected, reply='ok')

    monkeypatch.setattr(OllamaPlanner, 'replan', fake_replan)
    name, fn = sim_harness.build_replanner('vlm')
    assert name == 'vlm'
    ex = PlanExecutor('stack cubes', STACK)
    ex.start()
    ex.on_result('success')
    ex.on_result('failure', 'fell_over', 'tipped')
    assert fn(ex, ALL_VISIBLE, b'jpeg') == expected
    assert calls == [('stack cubes', STACK[1], 'fell_over', 'tipped', b'jpeg')]


def test_vlm_replanner_infeasible_returns_empty(monkeypatch):
    monkeypatch.setattr(OllamaPlanner, 'replan',
                        lambda self, *a, **k: Plan(feasible=False, steps=[], reply='no'))
    _, fn = sim_harness.build_replanner('vlm')
    ex = PlanExecutor('stack cubes', STACK)
    ex.start()
    ex.on_result('failure', 'not_found')
    assert fn(ex, ALL_VISIBLE, None) == []


def test_summarize_episodes_single_and_recovery(capsys):
    single_ep = {
        'scenario': 'single',
        'gt_success': True,
        'planner_success': True,
        'false_success': False,
        'false_failure': False,
        'xy_error': 0.01,
        'steps': [{'xy_error': 0.01}],
    }
    rec_eps = [
        {
            'scenario': 'recovery',
            'inject': 'drop',
            'gt_success': True,
            'done': True,
            'false_done': False,
            'attempts': 2,
        },
        {
            'scenario': 'recovery',
            'seed': 0,
            'inject': 'drop',
            'gt_success': False,
            'done': False,
            'false_done': False,
            'attempts': 3,
            'task': 'red_cube -> blue_platform',
            'final_decision': 'failed',
            'history': [{'object': 'red_cube', 'target': 'blue_platform',
                         'result': 'failure', 'reason_code': 'dropped'}],
        },
    ]
    std_rows = sim_harness.summarize_episodes([single_ep])
    assert [r['scenario'] for r in std_rows] == ['single']
    assert set(std_rows[0]) == {
        'scenario', 'episodes', 'gt_success_count', 'gt_success_rate',
        'planner_success_count', 'planner_success_rate', 'false_successes',
        'false_failures', 'mean_xy_error', 'max_xy_error',
    }

    rows = sim_harness.summarize_episodes([single_ep] + rec_eps)
    rec = [r for r in rows if r['scenario'] == 'recovery']
    assert len(rec) == 1
    assert rec[0]['episodes'] == 2
    assert rec[0]['gt_success_rate'] == pytest.approx(0.5)
    assert rec[0]['done_rate'] == pytest.approx(0.5)
    assert rec[0]['false_done'] == 0
    assert rec[0]['mean_attempts'] == pytest.approx(2.5)
    assert rec[0]['max_attempts'] == 3

    sim_harness.print_summary(rows, [single_ep] + rec_eps)
    printed = capsys.readouterr().out
    assert 'FalseSucc' in printed
    assert 'FalseDone' in printed
    assert 'MeanAtt' in printed


def test_cli_rejects_invalid_inject():
    with pytest.raises(SystemExit):
        sim_harness.main(['--inject', 'bogus'])


def test_inject_none_matches_default_single_episode(tmp_path):
    out_default = tmp_path / 'default.json'
    out_none = tmp_path / 'none.json'

    rc1 = sim_harness.main([
        '--scenario', 'single', '--layout', 'default', '--seeds', '0',
        '--out', str(out_default),
    ])
    rc2 = sim_harness.main([
        '--scenario', 'single', '--layout', 'default', '--seeds', '0',
        '--inject', 'none', '--out', str(out_none),
    ])
    assert rc1 == 0 and rc2 == 0
    d1 = json.loads(out_default.read_text(encoding='utf-8'))
    d2 = json.loads(out_none.read_text(encoding='utf-8'))
    assert d1 == d2
    assert d1['summary'][0]['scenario'] == 'single'
    assert d1['summary'][0]['gt_success_count'] == 3
    assert d1['summary'][0]['false_successes'] == 0


def test_tip_in_inject_modes():
    assert 'tip' in sim_harness.INJECT_MODES
    assert set(sim_harness.TIP_YAW_CHOICES_DEG) == {0, 30, 45, 60, 90}


def test_summarize_tip_by_yaw_single_and_recovery(capsys):
    eps = [
        {
            'scenario': 'single',
            'injected_yaw_deg': 0,
            'false_success': False,
            'steps': [{'planner_result': 'failure', 'reason_code': 'fell_over'}],
        },
        {
            'scenario': 'single',
            'layout': 'random',
            'seed': 1,
            'injected_yaw_deg': 45,
            'false_success': True,
            'steps': [{'object': 'yellow_cylinder', 'target': 'blue_platform',
                       'planner_result': 'success', 'reason_code': None,
                       'gt_success': False, 'xy_error': 0.01,
                       'gt_details': {'tilt_deg': 90.0, 'dz': 0.0}}],
        },
        {
            'scenario': 'recovery',
            'inject': 'tip',
            'seed': 2,
            'task': 'yellow_cylinder -> blue_platform',
            'final_decision': 'failed',
            'gt_success': False,
            'injected_yaw_deg': 45,
            'false_done': False,
            'history': [{'object': 'yellow_cylinder', 'target': 'blue_platform',
                         'result': 'failure', 'reason_code': 'fell_over'}],
        },
    ]
    rows = sim_harness.summarize_tip_by_yaw(eps)
    assert len(rows) == 3
    by_key = {(r['scenario'], r['yaw_deg']): r for r in rows}
    assert by_key[('single', 0)]['detection_rate'] == pytest.approx(1.0)
    assert by_key[('single', 0)]['false_count'] == 0
    assert by_key[('single', 45)]['detection_rate'] == pytest.approx(0.0)
    assert by_key[('single', 45)]['false_count'] == 1
    assert by_key[('recovery', 45)]['detection_rate'] == pytest.approx(1.0)

    sim_harness.print_summary([], eps)
    out = capsys.readouterr().out
    assert 'Tip detection by yaw:' in out
    assert 'fell_over:1' in out


def test_summarize_restack_counts_step1_failures_separately(capsys):
    eps = [
        {
            'scenario': 'restack',
            'seed': 0,
            'step1_ok': True,
            'step1_failed': False,
            'step1_false_success': False,
            'planner_success': True,
            'gt_success': True,
            'false_success': False,
            'false_failure': False,
            'xy_error': 0.01,
            'planner_object_height': 0.05,
            'true_object_height': 0.05,
            'planner_place_z': 0.07,
            'true_place_z': 0.07,
            'steps': [{'planner_result': 'success', 'gt_success': True,
                       'xy_error': 0.01, 'gt_details': {'dz': 0.0}}],
        },
        {
            'scenario': 'restack',
            'seed': 1,
            'step1_ok': False,
            'step1_failed': True,
            'step1_false_success': False,
            'planner_success': False,
            'gt_success': False,
            'false_success': False,
            'false_failure': False,
            'xy_error': 0.1,
            'planner_object_height': None,
            'true_object_height': 0.05,
            'planner_place_z': None,
            'true_place_z': None,
            'steps': [{'planner_result': 'failure', 'gt_success': False,
                       'xy_error': 0.1, 'gt_details': {'dz': 0.0}}],
        },
    ]
    rows = sim_harness.summarize_episodes(eps)
    assert len(rows) == 1
    r = rows[0]
    assert r['scenario'] == 'restack'
    assert r['episodes'] == 2
    assert r['step1_failed_count'] == 1
    assert r['step2_episodes'] == 1
    assert r['gt_success_rate'] == pytest.approx(1.0)
    assert r['mean_planner_object_height'] == pytest.approx(0.05)

    sim_harness.print_summary(rows, eps)
    out = capsys.readouterr().out
    assert 's1_fail' in out
    assert 'step1_failed' in out


def test_scenario_all_excludes_restack(monkeypatch):
    called = []
    monkeypatch.setattr(sim_harness, 'run_single_episode',
                        lambda *a, **k: called.append('single') or {
                            'scenario': 'single', 'gt_success': True, 'planner_success': True,
                            'false_success': False, 'false_failure': False, 'xy_error': 0.0,
                            'steps': [{'xy_error': 0.0}]})
    monkeypatch.setattr(sim_harness, 'run_stack_episode',
                        lambda *a, **k: called.append('stack') or {
                            'scenario': 'stack', 'gt_success': True, 'planner_success': True,
                            'false_success': False, 'false_failure': False, 'xy_error': 0.0,
                            'steps': [{'xy_error': 0.0}]})
    monkeypatch.setattr(sim_harness, 'run_restack_episode',
                        lambda *a, **k: called.append('restack'))
    monkeypatch.setattr(sim_harness.rclpy, 'init', lambda: None)
    monkeypatch.setattr(sim_harness.rclpy, 'ok', lambda: False)
    rc = sim_harness.main(['--scenario', 'all', '--seeds', '0'])
    assert rc == 0
    assert 'single' in called
    assert 'stack' in called
    assert 'restack' not in called


def test_couple_panda_fingers_centers_off_centre_grasp():
    import numpy as np
    import pybullet as p
    import pybullet_data
    from vla_brain.planner_node import EE_LINK, GRASP_EMPTY_WIDTH
    from vla_simulation.simulation_node import (
        couple_panda_fingers,
        FINGER_FORCE,
        FINGER_POSITION_GAIN,
        FINGER_VELOCITY_GAIN,
        HOME_JOINTS,
        MOTOR_FORCE,
        MOTOR_POSITION_GAIN,
        MOTOR_VELOCITY_GAIN,
        NUM_ARM_JOINTS,
    )

    client = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.setGravity(0, 0, -9.81, physicsClientId=client)
        p.loadURDF('plane.urdf', physicsClientId=client)
        robot = p.loadURDF('franka_panda/panda.urdf', useFixedBase=True, physicsClientId=client)
        for i, q in enumerate(HOME_JOINTS):
            p.resetJointState(robot, i, q, physicsClientId=client)
        finger_joints = [9, 10]
        for i in finger_joints:
            p.resetJointState(robot, i, 0.04, physicsClientId=client)
            p.changeDynamics(robot, i, lateralFriction=2.0, spinningFriction=0.1,
                             physicsClientId=client)
        couple_panda_fingers(robot, finger_joints, client_id=client)

        vs = p.createVisualShape(p.GEOM_CYLINDER, radius=0.025, length=0.05,
                                 physicsClientId=client)
        cs = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.025, height=0.05,
                                    physicsClientId=client)
        obj = p.createMultiBody(0.1, cs, vs, [0.5, 0.008, 0.025], physicsClientId=client)
        p.changeDynamics(obj, -1, lateralFriction=1.0, spinningFriction=0.001,
                         rollingFriction=0.001, physicsClientId=client)

        q_pick = p.calculateInverseKinematics(
            robot, EE_LINK, [0.5, 0.0, 0.022], p.getQuaternionFromEuler([np.pi, 0, 0]),
            residualThreshold=0.001, maxNumIterations=100,
            physicsClientId=client)[:NUM_ARM_JOINTS]
        for i, q in enumerate(q_pick):
            p.resetJointState(robot, i, q, physicsClientId=client)
        p.setJointMotorControlArray(
            robot, list(range(NUM_ARM_JOINTS)), p.POSITION_CONTROL, q_pick,
            forces=[MOTOR_FORCE] * NUM_ARM_JOINTS,
            positionGains=[MOTOR_POSITION_GAIN] * NUM_ARM_JOINTS,
            velocityGains=[MOTOR_VELOCITY_GAIN] * NUM_ARM_JOINTS,
            physicsClientId=client)
        p.setJointMotorControlArray(
            robot, finger_joints, p.POSITION_CONTROL, [0.0, 0.0],
            forces=[FINGER_FORCE] * 2,
            positionGains=[FINGER_POSITION_GAIN] * 2,
            velocityGains=[FINGER_VELOCITY_GAIN] * 2,
            physicsClientId=client)
        for _ in range(180):
            p.stepSimulation(physicsClientId=client)
        f1, f2 = [p.getJointState(robot, i, physicsClientId=client)[0] for i in finger_joints]
        assert abs(f1 - f2) < 0.002
        obj_pos = p.getBasePositionAndOrientation(obj, physicsClientId=client)[0]
        ee_pos = p.getLinkState(robot, EE_LINK, computeForwardKinematics=True,
                                physicsClientId=client)[4]
        assert abs(obj_pos[1] - ee_pos[1]) < 0.002

        # Transport sideways: object must stay centred rather than sliding to a stop.
        q_move = p.calculateInverseKinematics(
            robot, EE_LINK, [0.5, 0.30, 0.25], p.getQuaternionFromEuler([np.pi, 0, 0]),
            residualThreshold=0.001, maxNumIterations=100,
            physicsClientId=client)[:NUM_ARM_JOINTS]
        p.setJointMotorControlArray(
            robot, list(range(NUM_ARM_JOINTS)), p.POSITION_CONTROL, q_move,
            forces=[MOTOR_FORCE] * NUM_ARM_JOINTS,
            positionGains=[MOTOR_POSITION_GAIN] * NUM_ARM_JOINTS,
            velocityGains=[MOTOR_VELOCITY_GAIN] * NUM_ARM_JOINTS,
            physicsClientId=client)
        for _ in range(360):
            p.stepSimulation(physicsClientId=client)
        f1, f2 = [p.getJointState(robot, i, physicsClientId=client)[0] for i in finger_joints]
        assert abs(f1 - f2) < 0.002
        obj_pos = p.getBasePositionAndOrientation(obj, physicsClientId=client)[0]
        ee_pos = p.getLinkState(robot, EE_LINK, computeForwardKinematics=True,
                                physicsClientId=client)[4]
        assert abs(obj_pos[1] - ee_pos[1]) < 0.003

        # Empty grasp must still close below GRASP_EMPTY_WIDTH.
        p.removeBody(obj, physicsClientId=client)
        for _ in range(120):
            p.stepSimulation(physicsClientId=client)
        f1, f2 = [p.getJointState(robot, i, physicsClientId=client)[0] for i in finger_joints]
        assert max(f1, f2) < GRASP_EMPTY_WIDTH
    finally:
        p.disconnect(client)


def test_inject_tip_cylinder_only_and_seeded_yaw():
    was_ok = sim_harness.rclpy.ok()
    if not was_ok:
        sim_harness.rclpy.init()
    layout = sim_harness.DEFAULT_LAYOUT
    session = None
    try:
        session = sim_harness.SimSession(layout, inject_mode='tip', inject_seed=3)
        # Cube task: must not inject.
        session.node.current_task = {
            'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}
        assert session._inject_tip() is False
        assert session.injected_yaw_deg is None

        # Cylinder task: resets lying on its side at a yaw in TIP_YAW_CHOICES_DEG.
        session.node.current_task = {
            'action': 'pick_and_place', 'object': 'yellow_cylinder', 'target': 'blue_platform'}
        assert session._inject_tip() is True
        assert session.injected_yaw_deg in sim_harness.TIP_YAW_CHOICES_DEG
        gt = sim_harness.evaluate_placement(
            'yellow_cylinder', 'blue_platform',
            session.body_ids, session.layout_by_label, session.sim_client)
        assert gt['upright'] is False
        assert gt['gt_success'] is False
        assert gt['tilt_deg'] == pytest.approx(90.0, abs=1.0)
        assert gt['dz'] == pytest.approx(0.0, abs=1e-3)
    finally:
        if session is not None:
            session.close()
        if not was_ok and sim_harness.rclpy.ok():
            sim_harness.rclpy.shutdown()
