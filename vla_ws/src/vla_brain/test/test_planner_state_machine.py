"""State-machine tests for PlannerNode, driven directly without spinning."""

import json
import time

import numpy as np
import pytest
from std_msgs.msg import String

from vla_brain.planner_node import (
    CONTROL_DT, GRIPPER_OPEN, HOME_JOINTS, LOCATE_TIMEOUT, MAX_JOINT_SPEED, STATES)

VALID_TASK = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}


class FakePub:

    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


@pytest.fixture
def node(planner, monkeypatch):
    monkeypatch.setattr(planner, 'joint_pub', FakePub())
    monkeypatch.setattr(planner, 'status_pub', FakePub())
    planner.state = 'IDLE'
    planner.state_start = time.time()
    planner.current_task = None
    planner.object_pos = None
    planner.target_pos = None
    planner.current_joints = None
    planner.detect_ema = {}
    planner.depth_image = None
    planner.prev_cmd = None
    planner.state_arm_target = None
    return planner


def send_task(node, task):
    node.task_callback(String(data=json.dumps(task)))


def statuses(node):
    return [json.loads(m.data) for m in node.status_pub.msgs]


@pytest.mark.parametrize('task', [
    dict(VALID_TASK, object='unknown'),
    dict(VALID_TASK, target='unknown'),
    {'action': 'unknown'},
])
def test_task_rejected_when_unknown(node, task):
    send_task(node, task)
    assert node.state == 'IDLE'
    assert node.current_task is None


def test_task_rejected_when_busy(node):
    busy_task = dict(VALID_TASK, object='green_cube')
    node.state = 'MOVING_TO_PICK'
    node.current_task = busy_task
    send_task(node, VALID_TASK)
    assert node.state == 'MOVING_TO_PICK'
    assert node.current_task == busy_task


def test_task_rejected_bad_json(node):
    node.task_callback(String(data='not json'))
    assert node.state == 'IDLE'


def test_task_accepted_resets_state(node):
    node.object_pos = [1.0, 1.0, 1.0]
    node.target_pos = [2.0, 2.0, 2.0]
    node.prev_cmd = [9.0] * 7
    send_task(node, VALID_TASK)
    assert node.state == 'LOCATING'
    assert node.current_task == VALID_TASK
    assert node.object_pos is None
    assert node.target_pos is None
    assert node.prev_cmd is None
    assert statuses(node)[-1]['state'] == 'LOCATING'


def test_publish_joints_rate_limited(node):
    node.current_joints = list(HOME_JOINTS) + [0.04, 0.04]
    target = [q + 1.0 for q in HOME_JOINTS]
    max_step = MAX_JOINT_SPEED * CONTROL_DT
    prev = np.array(HOME_JOINTS)
    for _ in range(10):
        node.publish_joints(target, GRIPPER_OPEN)
        data = list(node.joint_pub.msgs[-1].data)
        assert len(data) == 9
        assert data[7:] == [GRIPPER_OPEN, GRIPPER_OPEN]
        arm = np.array(data[:7])
        assert np.all(np.abs(arm - prev) <= max_step + 1e-9)
        prev = arm
    first = np.array(node.joint_pub.msgs[0].data[:7])
    np.testing.assert_allclose(first, np.array(HOME_JOINTS) + max_step, atol=1e-9)
    np.testing.assert_allclose(prev, np.array(HOME_JOINTS) + 10 * max_step, atol=1e-9)


def test_publish_joints_converges_to_target(node):
    node.current_joints = list(HOME_JOINTS)
    target = [q + 0.05 for q in HOME_JOINTS]
    for _ in range(10):
        node.publish_joints(target, 0.0)
    np.testing.assert_allclose(node.joint_pub.msgs[-1].data[:7], target, atol=1e-12)
    assert list(node.joint_pub.msgs[-1].data[7:]) == [0.0, 0.0]


def test_locating_timeout(node):
    node.current_task = dict(VALID_TASK)
    node.state = 'LOCATING'
    node.state_start = time.time() - LOCATE_TIMEOUT - 1.0
    node.control_loop()
    assert node.state == 'IDLE'
    assert node.current_task is None
    last = statuses(node)[-1]
    assert last['result'] == 'failure'
    assert last['state'] == 'IDLE'


def test_locating_waits_before_timeout(node):
    node.current_task = dict(VALID_TASK)
    node.state = 'LOCATING'
    node.state_start = time.time()
    node.control_loop()
    assert node.state == 'LOCATING'


def _motion_setup(node, elapsed):
    target = [q + 0.5 for q in HOME_JOINTS]
    node.current_task = dict(VALID_TASK)
    node.object_pos = [0.5, -0.2, 0.005]
    node.target_pos = [0.5, 0.2, 0.04]
    node.state = 'MOVING_TO_PICK'
    node.state_start = time.time() - elapsed
    node.state_arm_target = list(target)
    return target


def test_motion_state_waits_until_reached(node):
    min_t, max_t, next_state = STATES['MOVING_TO_PICK'][2:]
    _motion_setup(node, (min_t + max_t) / 2)
    node.current_joints = list(HOME_JOINTS)
    node.control_loop()
    assert node.state == 'MOVING_TO_PICK'
    assert len(node.joint_pub.msgs) == 1


def test_motion_state_advances_when_reached(node):
    min_t, max_t, next_state = STATES['MOVING_TO_PICK'][2:]
    target = _motion_setup(node, (min_t + max_t) / 2)
    node.current_joints = list(target)
    node.prev_cmd = list(target)
    node.control_loop()
    assert node.state == next_state
    assert node.state_arm_target is None
    assert statuses(node)[-1]['state'] == next_state


def test_motion_state_respects_min_time(node):
    min_t = STATES['MOVING_TO_PICK'][2]
    target = _motion_setup(node, min_t / 4)
    node.current_joints = list(target)
    node.prev_cmd = list(target)
    node.control_loop()
    assert node.state == 'MOVING_TO_PICK'


def test_motion_state_times_out(node):
    max_t, next_state = STATES['MOVING_TO_PICK'][3:]
    _motion_setup(node, max_t + 0.5)
    node.current_joints = list(HOME_JOINTS)
    node.control_loop()
    assert node.state == next_state
