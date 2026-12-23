"""Unit tests for ACT skill delegation in PlannerNode."""

import json
import time

import numpy as np
import pytest
from std_msgs.msg import String

from vla_brain.planner_node import (
    act_goal_timed_out,
    ACT_MAX_SECONDS,
    ACT_RESULT_GRACE_SECONDS,
    ACT_SKILL_STATE,
    build_act_goal,
    choose_place_xy,
    DEFAULT_OBJECT_HEIGHT,
    HOME_JOINTS,
    map_act_result,
    select_step_skill,
    STATES,
)

PLATFORM_TASK = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}
STACK_TASK = {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'red_cube'}
TABLE_TASK = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'table'}


class FakePub:

    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


def _det3d(x, y, top_z, extent=(0.05, 0.05), pixel=(320.0, 240.0)):
    return {
        'pixel': list(pixel),
        'position': [x, y, top_z],
        'top_z': top_z,
        'extent': list(extent),
        'n_points': 200,
    }


def _json_msgs(pub):
    return [json.loads(m.data) for m in pub.msgs]


@pytest.fixture
def node(planner, monkeypatch):
    monkeypatch.setattr(planner, 'joint_pub', FakePub())
    monkeypatch.setattr(planner, 'status_pub', FakePub())
    monkeypatch.setattr(planner, 'act_goal_pub', FakePub())
    monkeypatch.setattr(planner, 'act_cancel_pub', FakePub())
    planner.skill = 'act'
    planner.step_skill = None
    planner.act_failed_step = None
    planner.next_act_goal_id = 1
    planner.active_act_goal_id = None
    planner.state = 'IDLE'
    planner.state_start = time.time()
    planner.current_task = None
    planner.object_pos = None
    planner.target_pos = None
    planner.place_xy = None
    planner.object_height = DEFAULT_OBJECT_HEIGHT
    planner.object_extent = None
    planner.reference_extent = None
    planner.reference_oriented_extent = None
    planner.first_extents = {}
    planner.first_oriented_extents = {}
    planner.first_heights = {}
    planner.pick_yaw = 0.0
    planner.target_info = None
    planner.current_joints = list(HOME_JOINTS) + [0.04, 0.04]
    planner.detect_ema = {}
    planner.depth_image = None
    planner.prev_cmd = None
    planner.state_arm_target = None
    planner.finger_history.clear()
    yield planner
    planner.skill = 'scripted'
    planner.step_skill = None
    planner.active_act_goal_id = None
    planner.act_failed_step = None


def _send_task(node, task):
    node.task_callback(String(data=json.dumps(task)))


def _send_dets(node, dets):
    node.perception_callback(String(data=json.dumps(dets)))


def _send_result(node, payload):
    node.act_result_callback(String(data=json.dumps(payload)))


# -------------------------------------------------------- ROS-free decisions

@pytest.mark.parametrize('skill,target,expected', [
    ('scripted', 'blue_platform', 'scripted'),
    ('scripted', 'green_cube', 'scripted'),
    ('scripted', 'table', 'scripted'),
    ('act', 'blue_platform', 'act'),
    ('act', 'green_cube', 'act'),
    ('act', 'table', 'scripted'),
])
def test_select_step_skill(skill, target, expected):
    assert select_step_skill(skill, target) == expected


def test_build_act_goal_schema():
    goal = build_act_goal(7, 'red_cube', 'blue_platform', [0.41, -0.12], [0.52, 0.21], 0.04)
    assert goal == {
        'id': 7,
        'object': 'red_cube',
        'target': 'blue_platform',
        'object_xy': [0.41, -0.12],
        'target_xy': [0.52, 0.21],
        'target_top_z': 0.04,
        'object_bottom_z': 0.0,
        'max_seconds': ACT_MAX_SECONDS,
    }
    assert isinstance(goal['id'], int)
    assert isinstance(goal['max_seconds'], float)
    custom = build_act_goal(2, 'a', 'b', (0, 1), (2, 3), 0.05, 0.05, max_seconds=25)
    assert custom['max_seconds'] == 25.0
    assert custom['target_top_z'] == custom['object_bottom_z'] == 0.05
    assert custom['object_xy'] == [0.0, 1.0]
    assert custom['target_xy'] == [2.0, 3.0]


@pytest.mark.parametrize('result,expected', [
    ('released', ('HOME', False)),
    ('cancelled', ('HOME', False)),
    ('timeout', ('HOME', True)),
    ('error', ('HOME', True)),
    ('unexpected', ('HOME', True)),
])
def test_map_act_result(result, expected):
    assert map_act_result(result) == expected


@pytest.mark.parametrize('elapsed,expected', [
    (0.0, False),
    (ACT_MAX_SECONDS, False),
    (ACT_MAX_SECONDS + ACT_RESULT_GRACE_SECONDS - 0.1, False),
    (ACT_MAX_SECONDS + ACT_RESULT_GRACE_SECONDS, False),
    (ACT_MAX_SECONDS + ACT_RESULT_GRACE_SECONDS + 0.1, True),
])
def test_act_goal_timed_out(elapsed, expected):
    assert act_goal_timed_out(elapsed) is expected


# --------------------------------------------------- PlannerNode integration

def test_default_skill_parameter_is_scripted(planner):
    assert planner.get_parameter('skill').value == 'scripted'


def test_act_waits_for_home_before_locating(node):
    node.current_joints = [q + 0.5 for q in HOME_JOINTS] + [0.04, 0.04]
    _send_task(node, PLATFORM_TASK)
    dets = {
        'red_cube': _det3d(0.45, -0.15, 0.05),
        'blue_platform': _det3d(0.50, 0.25, 0.04, extent=(0.18, 0.18)),
    }
    _send_dets(node, dets)
    assert node.state == 'LOCATING'
    assert node.act_goal_pub.msgs == []

    node.current_joints = list(HOME_JOINTS) + [0.04, 0.04]
    _send_dets(node, dets)
    assert node.state == ACT_SKILL_STATE
    assert len(node.act_goal_pub.msgs) == 1


def test_act_dispatches_goal_with_choose_place_xy_and_silent_joints(node):
    _send_task(node, PLATFORM_TASK)
    dets = {
        'red_cube': _det3d(0.45, -0.15, 0.05),
        'green_cube': _det3d(0.50, 0.25, 0.09),  # occupies platform centre
        'blue_platform': _det3d(0.50, 0.25, 0.04, extent=(0.20, 0.20)),
    }
    _send_dets(node, dets)

    assert node.state == ACT_SKILL_STATE
    goals = _json_msgs(node.act_goal_pub)
    assert len(goals) == 1
    expected_place = choose_place_xy(
        [0.50, 0.25, 0.04], [0.20, 0.20], [0.05, 0.05], dets,
        exclude=('red_cube', 'blue_platform'))
    assert expected_place != [0.50, 0.25]
    assert goals[0] == {
        'id': 1,
        'object': 'red_cube',
        'target': 'blue_platform',
        'object_xy': [0.45, -0.15],
        'target_xy': expected_place,
        'target_top_z': 0.04,
        'object_bottom_z': pytest.approx(0.0, abs=1e-9),
        'max_seconds': ACT_MAX_SECONDS,
    }
    assert node.prev_cmd is None

    statuses = _json_msgs(node.status_pub)
    assert statuses[0]['state'] == 'LOCATING'
    assert statuses[0]['skill'] == 'act'
    assert statuses[-1]['state'] == ACT_SKILL_STATE
    assert statuses[-1]['skill'] == 'act'

    # No /joint_commands while waiting in ACT_SKILL.
    node.control_loop()
    assert node.joint_pub.msgs == []
    assert node.act_cancel_pub.msgs == []


def test_act_table_target_falls_back_to_scripted(node):
    _send_task(node, TABLE_TASK)
    dets = {
        'red_cube': _det3d(0.50, 0.25, 0.09),
        'blue_platform': _det3d(0.50, 0.25, 0.04, extent=(0.20, 0.20)),
    }
    _send_dets(node, dets)
    assert node.state == 'MOVING_TO_PICK'
    assert node.act_goal_pub.msgs == []
    statuses = _json_msgs(node.status_pub)
    assert all(s['skill'] == 'scripted' for s in statuses)


def test_scripted_skill_runs_normal_state_machine(node):
    node.skill = 'scripted'
    _send_task(node, STACK_TASK)
    dets = {
        'green_cube': _det3d(0.45, -0.15, 0.05),
        'red_cube': _det3d(0.50, 0.10, 0.05),
    }
    _send_dets(node, dets)
    assert node.state == 'MOVING_TO_PICK'
    assert node.act_goal_pub.msgs == []
    statuses = _json_msgs(node.status_pub)
    assert all(s['skill'] == 'scripted' for s in statuses)


def test_act_result_ignores_invalid_or_mismatched_ids(node):
    _send_task(node, STACK_TASK)
    _send_dets(node, {
        'green_cube': _det3d(0.45, -0.15, 0.05),
        'red_cube': _det3d(0.50, 0.10, 0.05),
    })
    assert node.state == ACT_SKILL_STATE
    node.act_result_callback(String(data='not json'))
    _send_result(node, ['not', 'a', 'dict'])
    _send_result(node, {'id': 999, 'result': 'released'})
    _send_result(node, {'id': True, 'result': 'released'})
    assert node.state == ACT_SKILL_STATE
    assert node.act_cancel_pub.msgs == []


def test_act_result_released_goes_home_then_verifies(node):
    _send_task(node, STACK_TASK)
    _send_dets(node, {
        'green_cube': _det3d(0.45, -0.15, 0.05),
        'red_cube': _det3d(0.50, 0.10, 0.05),
    })
    # Simulate stale prev_cmd from LOCATING and arm left elsewhere by ACT.
    node.prev_cmd = list(HOME_JOINTS)
    post_act_joints = [0.2, -0.5, 0.1, -1.8, 0.0, 1.3, 0.5]
    node.current_joints = list(post_act_joints) + [0.04, 0.04]

    _send_result(node, {
        'id': 1, 'result': 'released', 'message': 'ok', 'policy_steps': 120})
    assert node.state == 'HOME'
    assert node.active_act_goal_id is None
    assert node.act_cancel_pub.msgs == []
    assert node.prev_cmd is None

    # First HOME tick must ramp from post_act_joints, not stale HOME_JOINTS.
    node.control_loop()
    assert len(node.joint_pub.msgs) == 1
    first_cmd = np.array(node.joint_pub.msgs[0].data[:7])
    assert np.max(np.abs(first_cmd - np.array(post_act_joints))) < 0.05

    # Advance past HOME into VERIFYING and confirm late ACT results are ignored.
    node.state_start = time.time() - STATES['HOME'][3] - 0.5
    node.control_loop()
    assert node.state == 'VERIFYING'
    _send_result(node, {'id': 1, 'result': 'error', 'message': 'late'})
    assert node.state == 'VERIFYING'
    assert node.act_cancel_pub.msgs == []

    # Verifier uses the target pose saved at LOCATING and includes skill='act'.
    _send_dets(node, {'green_cube': _det3d(0.50, 0.10, 0.10)})
    assert node.state == 'IDLE'
    final = _json_msgs(node.status_pub)[-1]
    assert final['result'] == 'success'
    assert final['skill'] == 'act'
    assert node.step_skill is None


@pytest.mark.parametrize('outcome,expect_cancel', [
    ('timeout', True),
    ('error', True),
    ('cancelled', False),
])
def test_act_result_non_released_transitions_home(node, outcome, expect_cancel):
    _send_task(node, STACK_TASK)
    _send_dets(node, {
        'green_cube': _det3d(0.45, -0.15, 0.05),
        'red_cube': _det3d(0.50, 0.10, 0.05),
    })
    _send_result(node, {'id': 1, 'result': outcome, 'message': outcome, 'policy_steps': 5})
    assert node.state == 'HOME'
    assert node.active_act_goal_id is None
    if expect_cancel:
        assert _json_msgs(node.act_cancel_pub) == [{'id': 1}]
    else:
        assert node.act_cancel_pub.msgs == []


def test_act_planner_timeout_cancels_and_goes_home(node):
    _send_task(node, STACK_TASK)
    _send_dets(node, {
        'green_cube': _det3d(0.45, -0.15, 0.05),
        'red_cube': _det3d(0.50, 0.10, 0.05),
    })
    deadline = ACT_MAX_SECONDS + ACT_RESULT_GRACE_SECONDS
    node.state_start = time.time() - (deadline - 0.5)
    node.control_loop()
    assert node.state == ACT_SKILL_STATE
    assert node.act_cancel_pub.msgs == []
    assert node.joint_pub.msgs == []

    node.state_start = time.time() - (deadline + 0.5)
    node.control_loop()
    assert node.state == 'HOME'
    assert node.active_act_goal_id is None
    assert _json_msgs(node.act_cancel_pub) == [{'id': 1}]


def test_act_goal_ids_increment_across_steps(node):
    for expected_id in (1, 2):
        _send_task(node, STACK_TASK)
        _send_dets(node, {
            'green_cube': _det3d(0.45, -0.15, 0.05),
            'red_cube': _det3d(0.50, 0.10, 0.05),
        })
        assert _json_msgs(node.act_goal_pub)[-1]['id'] == expected_id
        _send_result(node, {'id': expected_id, 'result': 'released'})
        node.finish('success', 'done')


# --------------------------------------------------- scripted fallback (#28)

STACK_DETS = {
    'green_cube': _det3d(0.45, -0.15, 0.05),
    'red_cube': _det3d(0.50, 0.10, 0.05),
}


def _run_act_step(node, outcome):
    """Run STACK_TASK with ACT ending in outcome, green cube left where it was."""
    _send_task(node, STACK_TASK)
    _send_dets(node, STACK_DETS)
    assert node.state == ACT_SKILL_STATE
    goal_id = _json_msgs(node.act_goal_pub)[-1]['id']
    if outcome == 'deadline':
        node.state_start = time.time() - (ACT_MAX_SECONDS + ACT_RESULT_GRACE_SECONDS + 0.5)
        node.control_loop()
    else:
        _send_result(node, {'id': goal_id, 'result': outcome, 'policy_steps': 400})
    assert node.state == 'HOME'
    node.set_state('VERIFYING')


@pytest.mark.parametrize('outcome', ['released', 'timeout', 'error', 'deadline'])
def test_retry_is_scripted_after_act_fails(node, outcome):
    _run_act_step(node, outcome)
    _send_dets(node, STACK_DETS)
    final = _json_msgs(node.status_pub)[-1]
    assert (final['result'], final['skill']) == ('failure', 'act')

    n_goals = len(node.act_goal_pub.msgs)
    for _ in range(2):  # stays scripted until the step succeeds
        _send_task(node, STACK_TASK)
        _send_dets(node, STACK_DETS)
        assert node.state == 'MOVING_TO_PICK'
        assert _json_msgs(node.status_pub)[-1]['skill'] == 'scripted'
        node.finish('failure', 'scripted miss', reason_code='grasp_empty')
    assert len(node.act_goal_pub.msgs) == n_goals


def test_failing_to_locate_does_not_count_against_act(node):
    _send_task(node, STACK_TASK)
    node.finish('failure', 'not visible', reason_code='not_found')
    _send_task(node, STACK_TASK)
    assert node.step_skill == 'act'


def test_act_is_first_choice_again_after_success_or_another_step(node):
    # Timed out, but the verifier finds the cube in place: the step succeeded.
    _run_act_step(node, 'timeout')
    _send_dets(node, {'green_cube': _det3d(0.50, 0.10, 0.10)})
    assert _json_msgs(node.status_pub)[-1]['result'] == 'success'
    _send_task(node, STACK_TASK)
    assert node.step_skill == 'act'
    node.finish('failure', 'reset', reason_code='unknown')

    _run_act_step(node, 'timeout')
    _send_dets(node, STACK_DETS)
    _send_task(node, PLATFORM_TASK)
    assert node.step_skill == 'act'
    node.finish('failure', 'reset', reason_code='unknown')
    _send_task(node, STACK_TASK)
    assert node.step_skill == 'act'
