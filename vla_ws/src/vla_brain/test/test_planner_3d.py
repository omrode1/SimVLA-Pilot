"""Tests for 3D detections, grasp/place heights and the 3D placement verifier."""

import json
import time

import pytest
from std_msgs.msg import String

from vla_brain.planner_node import (
    check_placement, DEFAULT_OBJECT_HEIGHT, grasp_z, parse_detections, place_z,
    VERIFY_TIMEOUT)

CUBE = 0.05
PLATFORM_TOP = 0.04


class FakePub:

    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


def det3d(x, y, top_z, extent=(0.05, 0.05), pixel=(320.0, 240.0)):
    return {'pixel': list(pixel), 'position': [x, y, top_z], 'top_z': top_z,
            'extent': list(extent), 'n_points': 200}


@pytest.fixture
def node(planner, monkeypatch):
    monkeypatch.setattr(planner, 'joint_pub', FakePub())
    monkeypatch.setattr(planner, 'status_pub', FakePub())
    planner.state = 'IDLE'
    planner.current_task = None
    planner.object_pos = None
    planner.target_pos = None
    planner.object_height = DEFAULT_OBJECT_HEIGHT
    planner.target_info = None
    planner.current_joints = None
    planner.detect_ema = {}
    planner.depth_image = None
    planner.prev_cmd = None
    planner.state_arm_target = None
    return planner


def send(node, detections):
    node.perception_callback(String(data=json.dumps(detections)))


def last_status(node):
    return json.loads(node.status_pub.msgs[-1].data)


def start_task(node, obj='red_cube', target='blue_platform'):
    task = {'action': 'pick_and_place', 'object': obj, 'target': target}
    node.task_callback(String(data=json.dumps(task)))
    assert node.state == 'LOCATING'


# ------------------------------------------------------------------ parsing

def test_parse_new_format():
    out = parse_detections({'red_cube': det3d(0.5, -0.2, 0.05, extent=(0.045, 0.04))})
    assert out['red_cube']['position'] == [0.5, -0.2, 0.05]
    assert out['red_cube']['top_z'] == 0.05
    assert out['red_cube']['extent'] == [0.045, 0.04]
    assert out['red_cube']['pixel'] == [320.0, 240.0]


def test_parse_drops_null_position():
    raw = {'red_cube': {'pixel': [100, 200], 'position': None, 'top_z': None,
                        'extent': None, 'n_points': None},
           'green_cube': det3d(0.4, 0.1, 0.05)}
    out = parse_detections(raw)
    assert 'red_cube' not in out
    assert 'green_cube' in out


def test_parse_old_pixel_format():
    out = parse_detections({'red_cube': [100, 200]})
    assert out['red_cube'] == {'pixel': [100.0, 200.0], 'position': None,
                               'top_z': None, 'extent': None}


def test_ema_on_xyz(node):
    start_task(node, obj='missing', target='blue_platform')
    node.state = 'IDLE'  # only exercise smoothing
    send(node, {'red_cube': det3d(0.50, 0.0, 0.05)})
    send(node, {'red_cube': det3d(0.60, 0.0, 0.05)})
    assert node.detect_ema['red_cube']['position'][0] == pytest.approx(0.52)
    # A pixel-only frame does not disturb the 3D estimate.
    send(node, {'red_cube': {'pixel': [1, 1], 'position': None}})
    assert node.detect_ema['red_cube']['position'][0] == pytest.approx(0.52)


# ---------------------------------------------------------- heights / locate

def test_grasp_z_for_cube():
    assert grasp_z(CUBE) == pytest.approx(0.02)


def test_place_cube_on_platform():
    assert place_z(PLATFORM_TOP, CUBE) == pytest.approx(0.07)


def test_place_cube_on_stacked_cube():
    # Red cube sitting on the platform: its top is at 0.04 + 0.05 = 0.09.
    assert place_z(PLATFORM_TOP + CUBE, CUBE) == pytest.approx(0.12)


def test_locate_uses_3d_positions(node):
    start_task(node)
    send(node, {'red_cube': det3d(0.45, -0.2, CUBE),
                'blue_platform': det3d(0.5, 0.2, PLATFORM_TOP, extent=(0.2, 0.2))})
    assert node.state == 'MOVING_TO_PICK'
    assert node.object_pos == pytest.approx([0.45, -0.2, 0.02])
    assert node.target_pos == pytest.approx([0.5, 0.2, PLATFORM_TOP])
    assert node.target_info['source'] == '3d'
    assert node.arm_target_position('place') == pytest.approx([0.5, 0.2, 0.07])


def test_locate_cube_on_cube(node):
    start_task(node, obj='green_cube', target='red_cube')
    send(node, {'green_cube': det3d(0.45, -0.2, CUBE),
                'red_cube': det3d(0.5, 0.2, PLATFORM_TOP + CUBE)})
    assert node.arm_target_position('place')[2] == pytest.approx(0.12)


def test_locate_ignores_null_positions(node):
    start_task(node)
    send(node, {'red_cube': {'pixel': [300, 300], 'position': None},
                'blue_platform': det3d(0.5, 0.2, PLATFORM_TOP)})
    assert node.state == 'LOCATING'
    assert node.object_pos is None


def test_locate_old_format_falls_back_to_pixels(node):
    start_task(node)
    send(node, {'red_cube': [300, 300], 'blue_platform': [330, 250]})
    assert node.state == 'MOVING_TO_PICK'
    assert node.object_pos[2] == pytest.approx(grasp_z(DEFAULT_OBJECT_HEIGHT))
    assert node.target_info['source'] == '2d'


# ----------------------------------------------------------------- verifier

def test_check_placement_on_top():
    result, reason, err = check_placement(
        [0.505, 0.2], PLATFORM_TOP + CUBE, [0.5, 0.2, PLATFORM_TOP], [0.2, 0.2], CUBE)
    assert result == 'success'
    assert err == pytest.approx(0.005)


def test_check_placement_beside_cube_target():
    red_top = PLATFORM_TOP + CUBE
    result, reason, err = check_placement(
        [0.525, 0.2], PLATFORM_TOP + CUBE, [0.5, 0.2, red_top], [0.05, 0.05], CUBE)
    assert result == 'failure'
    assert reason.startswith('object not on target (xy off by 2.5 cm')
    assert err == pytest.approx(0.025)


def test_check_placement_fallen():
    result, reason, _ = check_placement(
        [0.5, 0.2], CUBE, [0.5, 0.2, PLATFORM_TOP + CUBE], [0.05, 0.05], CUBE)
    assert result == 'failure'
    assert reason.startswith('object at wrong height')


def _enter_verifying(node, obj='green_cube', target='red_cube'):
    start_task(node, obj=obj, target=target)
    send(node, {obj: det3d(0.45, -0.2, CUBE),
                target: det3d(0.5, 0.2, PLATFORM_TOP + CUBE)})
    assert node.state == 'MOVING_TO_PICK'
    node.set_state('VERIFYING')
    assert node.detect_ema == {}


def test_verify_success_on_top(node):
    _enter_verifying(node)
    # The target is hidden under the stacked object: only the object is visible.
    send(node, {'green_cube': det3d(0.502, 0.2, PLATFORM_TOP + 2 * CUBE)})
    status = last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'success'
    assert status['placement_error_m'] == pytest.approx(0.002)
    assert 'reason' in status


def test_verify_beside_target_fails(node):
    _enter_verifying(node)
    send(node, {'green_cube': det3d(0.525, 0.2, CUBE)})
    status = last_status(node)
    assert status['result'] == 'failure'
    assert status['reason'].startswith('object not on target')
    assert status['placement_error_m'] == pytest.approx(0.025)


def test_verify_fallen_fails(node):
    _enter_verifying(node)
    send(node, {'green_cube': det3d(0.5, 0.2, CUBE)})
    status = last_status(node)
    assert status['result'] == 'failure'
    assert status['reason'].startswith('object at wrong height')


def test_verify_object_missing_times_out(node):
    _enter_verifying(node)
    send(node, {'red_cube': det3d(0.5, 0.2, PLATFORM_TOP + CUBE)})
    assert node.state == 'VERIFYING'
    node.state_start = time.time() - VERIFY_TIMEOUT - 1.0
    node.control_loop()
    status = last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason'] == 'object not visible'


def test_verify_2d_fallback(node):
    start_task(node)
    send(node, {'red_cube': [300, 300], 'blue_platform': [330, 250]})
    node.set_state('VERIFYING')
    send(node, {'red_cube': [332, 252]})
    status = last_status(node)
    assert status['result'] == 'success'
    assert status['reason'] == 'verified in 2D only'
