"""Unit tests for PlannerNode failure reason_code publishing and retry acceptance."""

import json
import time

import pytest
from std_msgs.msg import Float64MultiArray, String

from vla_brain.plan_executor import REASON_CODES
from vla_brain.planner_node import (
    check_placement_with_code,
    DEFAULT_OBJECT_HEIGHT,
    FINGER_STABLE_WINDOW,
    GRASP_EMPTY_WIDTH,
    GRIPPER_CLOSED,
    HOME_JOINTS,
    LOCATE_TIMEOUT,
    STATES,
    VERIFY_TIMEOUT,
)

VALID_TASK = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}
CUBE = 0.05
PLATFORM_TOP = 0.04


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
        'extent': list(extent) if extent is not None else None,
        'n_points': 200,
    }


@pytest.fixture
def node(planner, monkeypatch):
    monkeypatch.setattr(planner, 'joint_pub', FakePub())
    monkeypatch.setattr(planner, 'status_pub', FakePub())
    planner.state = 'IDLE'
    planner.state_start = time.time()
    planner.current_task = None
    planner.object_pos = None
    planner.target_pos = None
    planner.object_height = DEFAULT_OBJECT_HEIGHT
    planner.object_extent = None
    planner.reference_extent = None
    planner.reference_oriented_extent = None
    planner.first_extents = {}
    planner.first_oriented_extents = {}
    planner.first_heights = {}
    planner.pick_yaw = 0.0
    planner.target_info = None
    planner.current_joints = None
    planner.detect_ema = {}
    planner.depth_image = None
    planner.prev_cmd = None
    planner.state_arm_target = None
    planner.finger_history.clear()
    return planner


def _send_task(node, task=VALID_TASK):
    node.task_callback(String(data=json.dumps(task)))


def _send_dets(node, dets):
    node.perception_callback(String(data=json.dumps(dets)))


def _last_status(node):
    return json.loads(node.status_pub.msgs[-1].data)


def _push_fingers(node, left, right, n=5):
    base = time.time() - FINGER_STABLE_WINDOW * 0.5
    for i in range(n):
        node.finger_history.append((base + i * 0.02, (left, right)))


# --------------------------------------------------- check_placement_with_code

def test_check_placement_with_code_success():
    res, reason, err, code = check_placement_with_code(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE)
    assert res == 'success'
    assert reason == 'object on target'
    assert err == pytest.approx(0.0)
    assert code is None


def test_check_placement_with_code_off_target():
    res, reason, err, code = check_placement_with_code(
        [0.55, 0.2], PLATFORM_TOP + CUBE, [0.5, 0.2, PLATFORM_TOP + CUBE], [0.05, 0.05], CUBE)
    assert res == 'failure'
    assert reason.startswith('object not on target')
    assert err == pytest.approx(0.05)
    assert code == 'off_target'


def test_check_placement_with_code_wrong_height():
    res, reason, _, code = check_placement_with_code(
        [0.5, 0.2], CUBE, [0.5, 0.2, PLATFORM_TOP + CUBE], [0.05, 0.05], CUBE)
    assert res == 'failure'
    assert reason.startswith('object at wrong height')
    assert code == 'wrong_height'


def test_check_placement_with_code_fell_over():
    res, reason, _, code = check_placement_with_code(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.048, 0.026], expected_extent=[0.042, 0.042])
    assert res == 'failure'
    assert reason == 'object fell over (top surface changed shape)'
    assert code == 'fell_over'


# ----------------------------------------------------------- locating / verify

def test_locating_timeout_both_missing_sets_not_found(node):
    _send_task(node)
    node.state_start = time.time() - LOCATE_TIMEOUT - 1.0
    node.control_loop()
    status = _last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'not_found'
    assert 'reason' in status


def test_locating_timeout_object_missing_sets_not_found(node):
    _send_task(node)
    _send_dets(node, {'blue_platform': _det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    assert node.state == 'LOCATING'
    node.state_start = time.time() - LOCATE_TIMEOUT - 1.0
    node.control_loop()
    status = _last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'not_found'


def test_locating_timeout_target_missing_sets_target_not_found(node):
    _send_task(node)
    _send_dets(node, {'red_cube': _det3d(0.5, -0.2, CUBE)})
    assert node.state == 'LOCATING'
    node.state_start = time.time() - LOCATE_TIMEOUT - 1.0
    node.control_loop()
    status = _last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'target_not_found'


def test_verifying_timeout_sets_not_found(node):
    _send_task(node)
    _send_dets(node, {
        'red_cube': _det3d(0.5, -0.2, CUBE),
        'blue_platform': _det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    node.set_state('VERIFYING')
    node.state_start = time.time() - VERIFY_TIMEOUT - 1.0
    node.control_loop()
    status = _last_status(node)
    assert status['result'] == 'failure'
    assert status['reason'] == 'object not visible'
    assert status['reason_code'] == 'not_found'


def test_verifying_2d_off_target_sets_code(node):
    _send_task(node)
    _send_dets(node, {'red_cube': [300, 300], 'blue_platform': [330, 250]})
    node.set_state('VERIFYING')
    _send_dets(node, {'red_cube': [100, 100]})
    status = _last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'off_target'
    assert '2D only' in status['reason']


def test_verifying_success_omits_reason_code(node):
    _send_task(node)
    _send_dets(node, {
        'red_cube': _det3d(0.5, -0.2, CUBE),
        'blue_platform': _det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    node.set_state('VERIFYING')
    _send_dets(node, {'red_cube': _det3d(0.5, 0.3, PLATFORM_TOP + CUBE)})
    status = _last_status(node)
    assert status['result'] == 'success'
    assert 'reason_code' not in status


@pytest.mark.parametrize('obj_det,expected_code', [
    (_det3d(0.65, 0.3, PLATFORM_TOP + CUBE), 'off_target'),
    (_det3d(0.5, 0.3, CUBE), 'wrong_height'),
    (_det3d(0.5, 0.3, PLATFORM_TOP + CUBE, extent=(0.08, 0.025)), 'fell_over'),
])
def test_verifying_3d_failure_codes(node, obj_det, expected_code):
    _send_task(node)
    _send_dets(node, {
        'red_cube': _det3d(0.5, -0.2, CUBE, extent=(0.05, 0.05)),
        'blue_platform': _det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    node.set_state('VERIFYING')
    _send_dets(node, {'red_cube': obj_det})
    status = _last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == expected_code
    assert status['reason_code'] in REASON_CODES


# ------------------------------------------------ grasp_empty / dropped / timeout

def test_grasping_empty_sets_grasp_empty(node):
    node.current_task = dict(VALID_TASK)
    node.object_pos = [0.5, -0.2, 0.02]
    node.target_pos = [0.5, 0.3, PLATFORM_TOP]
    node.state = 'GRASPING'
    min_t = STATES['GRASPING'][2]
    node.state_start = time.time() - min_t - 0.5
    node.state_arm_target = list(HOME_JOINTS)
    _push_fingers(node, GRASP_EMPTY_WIDTH * 0.2, GRASP_EMPTY_WIDTH * 0.2)
    node.control_loop()
    status = _last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'grasp_empty'


def test_grasping_timeout_empty_sets_grasp_empty(node):
    node.current_task = dict(VALID_TASK)
    node.object_pos = [0.5, -0.2, 0.02]
    node.target_pos = [0.5, 0.3, PLATFORM_TOP]
    node.state = 'GRASPING'
    max_t = STATES['GRASPING'][3]
    node.state_start = time.time() - max_t - 0.5
    node.state_arm_target = list(HOME_JOINTS)
    node.finger_history.append((time.time(), (GRASP_EMPTY_WIDTH * 0.1, GRASP_EMPTY_WIDTH * 0.1)))
    node.control_loop()
    status = _last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'grasp_empty'


@pytest.mark.parametrize('state', ['LIFTING', 'MOVING_TO_PLACE', 'DESCENDING_PLACE'])
def test_dropped_during_transport_finishes_early(node, state):
    node.current_task = dict(VALID_TASK)
    node.object_pos = [0.5, -0.2, 0.02]
    node.target_pos = [0.5, 0.3, PLATFORM_TOP]
    node.state = state
    node.state_start = time.time()  # before min_t: should still fail immediately
    node.state_arm_target = list(HOME_JOINTS)
    node.joint_state_callback(
        Float64MultiArray(data=list(HOME_JOINTS) + [GRASP_EMPTY_WIDTH * 0.3, 0.0]))
    node.control_loop()
    status = _last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'dropped'


def test_holding_object_does_not_trigger_dropped(node):
    node.current_task = dict(VALID_TASK)
    node.object_pos = [0.5, -0.2, 0.02]
    node.target_pos = [0.5, 0.3, PLATFORM_TOP]
    node.state = 'MOVING_TO_PLACE'
    node.state_start = time.time()
    node.state_arm_target = list(HOME_JOINTS)
    node.joint_state_callback(Float64MultiArray(data=list(HOME_JOINTS) + [0.024, 0.024]))
    node.control_loop()
    assert node.state == 'MOVING_TO_PLACE'


def test_releasing_timeout_sets_timeout_code(node):
    node.current_task = dict(VALID_TASK)
    node.object_pos = [0.5, -0.2, 0.02]
    node.target_pos = [0.5, 0.3, PLATFORM_TOP]
    node.state = 'RELEASING'
    max_t = STATES['RELEASING'][3]
    node.state_start = time.time() - max_t - 0.5
    node.state_arm_target = list(HOME_JOINTS)
    node.joint_state_callback(
        Float64MultiArray(data=list(HOME_JOINTS) + [GRIPPER_CLOSED, GRIPPER_CLOSED]))
    node.control_loop()
    status = _last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'timeout'


def test_finish_unknown_default_and_validation(node):
    node.current_task = dict(VALID_TASK)
    node.finish('failure', 'Unexpected error')
    status = _last_status(node)
    assert status['reason_code'] == 'unknown'

    with pytest.raises(ValueError):
        node.finish('failure', 'Bad code', reason_code='not_a_real_code')


# ----------------------------------------------------------- retry-dedup check

def test_retry_identical_task_accepted_after_finish(node):
    _send_task(node, VALID_TASK)
    assert node.state == 'LOCATING'
    _send_dets(node, {
        'red_cube': _det3d(0.5, -0.2, CUBE),
        'blue_platform': _det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    assert node.state == 'MOVING_TO_PICK'

    node.finish('failure', 'Grasp failed', reason='gripper closed on nothing',
                reason_code='grasp_empty')
    assert node.state == 'IDLE'
    assert node.current_task is None
    assert _last_status(node)['task'] == VALID_TASK

    # Re-sending the exact same task dict must start a fresh LOCATING cycle.
    _send_task(node, dict(VALID_TASK))
    assert node.state == 'LOCATING'
    assert node.current_task == VALID_TASK
    assert node.object_pos is None
    assert node.target_pos is None
    assert node.prev_cmd is None
    assert node.detect_ema == {}
