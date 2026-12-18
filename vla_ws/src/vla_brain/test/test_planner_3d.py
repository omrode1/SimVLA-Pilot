"""Tests for 3D detections, grasp/place heights and the 3D placement verifier."""

import json
import math
import time

import numpy as np
import pytest
from std_msgs.msg import String

from vla_brain.planner_node import (
    check_placement, choose_pick_yaw, DEFAULT_OBJECT_HEIGHT, grasp_z,
    parse_detections, place_z, VERIFY_TIMEOUT)
from vla_perception import camera_model

CUBE = 0.05
PLATFORM_TOP = 0.04


class FakePub:

    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


def det3d(x, y, top_z, extent=(0.05, 0.05), pixel=(320.0, 240.0),
          oriented_extent=None, yaw=None):
    det = {'pixel': list(pixel), 'position': [x, y, top_z], 'top_z': top_z,
           'extent': list(extent) if extent is not None else None, 'n_points': 200}
    if oriented_extent is not None:
        det['oriented_extent'] = list(oriented_extent)
    if yaw is not None:
        det['yaw'] = yaw
    return det


@pytest.fixture
def node(planner, monkeypatch):
    monkeypatch.setattr(planner, 'joint_pub', FakePub())
    monkeypatch.setattr(planner, 'status_pub', FakePub())
    planner.state = 'IDLE'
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


# ------------------------------------------------- fallen-object shape check

def test_check_placement_upright_cylinder_passes():
    result, reason, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.043, 0.042], expected_extent=[0.042, 0.042])
    assert result == 'success'
    assert reason == 'object on target'


def test_check_placement_lying_cylinder_fails():
    result, reason, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.048, 0.026], expected_extent=[0.042, 0.042])
    assert result == 'failure'
    assert reason == 'object fell over (top surface changed shape)'


def test_check_placement_cube_rotated_90_passes():
    result, _, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.046, 0.049], expected_extent=[0.049, 0.046])
    assert result == 'success'


@pytest.mark.parametrize('obj_ext,exp_ext', [
    (None, [0.042, 0.042]),
    ([0.048, 0.026], None),
    (None, None),
])
def test_check_placement_missing_extents_fallback(obj_ext, exp_ext):
    result, reason, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=obj_ext, expected_extent=exp_ext)
    assert result == 'success'
    assert reason == 'object on target'


def test_verify_lying_cylinder_fails(node):
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {'yellow_cylinder': det3d(0.49, -0.25, CUBE, extent=(0.042, 0.042)),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.set_state('VERIFYING')
    send(node, {'yellow_cylinder': det3d(0.505, 0.295, PLATFORM_TOP + CUBE,
                                         extent=(0.048, 0.026))})
    status = last_status(node)
    assert node.state == 'IDLE'
    assert status['result'] == 'failure'
    assert status['reason'] == 'object fell over (top surface changed shape)'


def test_retry_of_already_fallen_object_still_fails(node):
    # First attempt sees the cylinder upright, then knocks it over. The retry
    # locates it lying down; placing it lying must still fail the check.
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {'yellow_cylinder': det3d(0.49, -0.25, CUBE, extent=(0.042, 0.042)),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.finish('failure', 'Grasp failed', reason_code='grasp_empty')
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {'yellow_cylinder': det3d(0.47, -0.22, CUBE, extent=(0.048, 0.026)),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.set_state('VERIFYING')
    send(node, {'yellow_cylinder': det3d(0.505, 0.295, PLATFORM_TOP + CUBE,
                                         extent=(0.048, 0.026))})
    status = last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'fell_over'


def test_verify_cube_rotated_90_passes(node):
    start_task(node, obj='red_cube', target='blue_platform')
    send(node, {'red_cube': det3d(0.45, -0.2, CUBE, extent=(0.049, 0.046)),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.set_state('VERIFYING')
    send(node, {'red_cube': det3d(0.5, 0.3, PLATFORM_TOP + CUBE, extent=(0.046, 0.049))})
    status = last_status(node)
    assert status['result'] == 'success'


def test_verify_missing_extent_falls_back(node):
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {'yellow_cylinder': det3d(0.49, -0.25, CUBE, extent=None),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.set_state('VERIFYING')
    send(node, {'yellow_cylinder': det3d(0.5, 0.3, PLATFORM_TOP + CUBE, extent=(0.048, 0.026))})
    status = last_status(node)
    assert status['result'] == 'success'


# -------------------------------------------- real object height (from stack)

def test_locate_picked_from_stack_uses_first_seen_height(node):
    # Step 1: green_cube starts on the floor (height 0.05).
    start_task(node, obj='green_cube', target='red_cube')
    send(node, {'green_cube': det3d(0.6, -0.2, CUBE),
                'red_cube': det3d(0.5, -0.2, 0.04)})
    assert node.first_heights['green_cube'] == pytest.approx(CUBE)

    # Step 2: green_cube is now on a stack (top_z 0.09).
    node.finish('success', 'placed on stack')
    start_task(node, obj='green_cube', target='blue_platform')
    send(node, {'green_cube': det3d(0.5, -0.2, 0.09),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    assert node.object_pos == pytest.approx([0.5, -0.2, grasp_z(0.09)])
    assert node.object_height == pytest.approx(CUBE)
    assert node.arm_target_position('place')[2] == pytest.approx(place_z(PLATFORM_TOP, CUBE))

    node.set_state('VERIFYING')
    send(node, {'green_cube': det3d(0.5, 0.3, PLATFORM_TOP + CUBE)})
    assert last_status(node)['result'] == 'success'


def test_first_heights_per_label_not_overwritten(node):
    start_task(node, obj='green_cube', target='blue_platform')
    send(node, {'green_cube': det3d(0.6, -0.2, 0.05),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.finish('success', 'done')

    start_task(node, obj='red_cube', target='blue_platform')
    send(node, {'red_cube': det3d(0.5, -0.2, 0.07),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.finish('success', 'done')

    start_task(node, obj='green_cube', target='blue_platform')
    send(node, {'green_cube': det3d(0.5, -0.2, 0.10),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    assert node.first_heights == {'green_cube': pytest.approx(0.05),
                                  'red_cube': pytest.approx(0.07)}
    assert node.object_height == pytest.approx(0.05)


def test_unknown_label_uses_current_top_z(node):
    start_task(node, obj='mystery_box', target='blue_platform')
    send(node, {'mystery_box': det3d(0.5, -0.2, 0.08),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    assert node.object_height == pytest.approx(0.08)
    assert node.object_pos[2] == pytest.approx(grasp_z(0.08))
    assert node.arm_target_position('place')[2] == pytest.approx(place_z(PLATFORM_TOP, 0.08))


# -------------------------------------------- oriented fallen-object check

def test_parse_and_smooth_oriented_extent_and_yaw(node):
    raw = {'yellow_cylinder': det3d(0.5, -0.2, CUBE, extent=(0.042, 0.042),
                                    oriented_extent=(0.05, 0.03), yaw=0.785)}
    out = parse_detections(raw)
    assert out['yellow_cylinder']['oriented_extent'] == [0.05, 0.03]
    assert out['yellow_cylinder']['yaw'] == pytest.approx(0.785)

    start_task(node, obj='missing', target='blue_platform')
    node.state = 'IDLE'
    send(node, raw)
    send(node, {'yellow_cylinder': det3d(0.5, -0.2, CUBE, extent=(0.042, 0.042),
                                         oriented_extent=(0.06, 0.02), yaw=-0.5)})
    assert node.detect_ema['yellow_cylinder']['oriented_extent'] == pytest.approx([0.052, 0.028])
    assert node.detect_ema['yellow_cylinder']['yaw'] == pytest.approx(-0.5)


def test_check_placement_lying_cylinder_45deg_oriented_fails():
    # Axis-aligned extent looks square at 45 deg and would pass, but oriented catches it.
    result, reason, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.040, 0.039], expected_extent=[0.042, 0.042],
        obj_oriented_extent=[0.050, 0.029], expected_oriented_extent=[0.042, 0.042])
    assert result == 'failure'
    assert reason == 'object fell over (top surface changed shape)'


def test_check_placement_lying_cylinder_45deg_axis_aligned_fallback_passes():
    result, reason, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.040, 0.039], expected_extent=[0.042, 0.042])
    assert result == 'success'
    assert reason == 'object on target'


def test_check_placement_oriented_upright_and_rotated_cube_pass():
    res_cyl, _, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_oriented_extent=[0.043, 0.042], expected_oriented_extent=[0.042, 0.042])
    assert res_cyl == 'success'

    res_cube, _, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_oriented_extent=[0.052, 0.051], expected_oriented_extent=[0.048, 0.048])
    assert res_cube == 'success'


@pytest.mark.parametrize('obj_oe,exp_oe', [
    (None, [0.042, 0.042]),
    ([0.050, 0.029], None),
])
def test_check_placement_partial_oriented_falls_back_to_extent(obj_oe, exp_oe):
    result, _, _ = check_placement(
        [0.5, 0.3], PLATFORM_TOP + CUBE, [0.5, 0.3, PLATFORM_TOP], [0.15, 0.15], CUBE,
        obj_extent=[0.048, 0.026], expected_extent=[0.042, 0.042],
        obj_oriented_extent=obj_oe, expected_oriented_extent=exp_oe)
    assert result == 'failure'


def test_verify_oriented_lying_cylinder_45deg_fails(node):
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {
        'yellow_cylinder': det3d(0.49, -0.25, CUBE, extent=(0.042, 0.042),
                                 oriented_extent=(0.044, 0.041)),
        'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    node.set_state('VERIFYING')
    send(node, {
        'yellow_cylinder': det3d(0.5, 0.3, PLATFORM_TOP + CUBE, extent=(0.039, 0.039),
                                 oriented_extent=(0.051, 0.029), yaw=math.pi / 4),
    })
    status = last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'fell_over'


def test_verify_oriented_retry_keeps_upright_reference(node):
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {
        'yellow_cylinder': det3d(0.49, -0.25, CUBE, extent=(0.042, 0.042),
                                 oriented_extent=(0.044, 0.041)),
        'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    node.finish('failure', 'Grasp failed', reason_code='grasp_empty')
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {
        'yellow_cylinder': det3d(0.48, -0.22, CUBE, extent=(0.039, 0.039),
                                 oriented_extent=(0.051, 0.029), yaw=math.pi / 4),
        'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    node.set_state('VERIFYING')
    send(node, {
        'yellow_cylinder': det3d(0.5, 0.3, PLATFORM_TOP + CUBE, extent=(0.039, 0.039),
                                 oriented_extent=(0.051, 0.029), yaw=math.pi / 4),
    })
    status = last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'fell_over'


def test_verify_absent_oriented_extent_falls_back_to_extent(node):
    start_task(node, obj='yellow_cylinder', target='blue_platform')
    send(node, {'yellow_cylinder': det3d(0.49, -0.25, CUBE, extent=(0.042, 0.042)),
                'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15))})
    node.set_state('VERIFYING')
    send(node, {'yellow_cylinder': det3d(0.5, 0.3, PLATFORM_TOP + CUBE,
                                         extent=(0.048, 0.026))})
    status = last_status(node)
    assert status['result'] == 'failure'
    assert status['reason_code'] == 'fell_over'


# ------------------------------------------------ neighbour-aware pick yaw

def test_choose_pick_yaw_clear_defaults_zero():
    dets = {
        'red_cube': det3d(0.5, -0.2, CUBE),
        'cup': det3d(0.5, 0.0, 0.09, extent=(0.07, 0.07)),
    }
    assert choose_pick_yaw([0.5, -0.2], 'red_cube', dets) == pytest.approx(0.0)


def test_choose_pick_yaw_avoids_y_neighbour():
    dets = {
        'red_cube': det3d(0.428, -0.216, CUBE),
        'cup': det3d(0.432, -0.116, 0.09, extent=(0.07, 0.07)),
    }
    yaw = choose_pick_yaw([0.428, -0.216], 'red_cube', dets)
    assert math.isclose(abs(yaw), math.pi / 2.0, abs_tol=1e-6)


def test_choose_pick_yaw_keeps_zero_when_x_neighbour():
    dets = {
        'red_cube': det3d(0.45, -0.2, CUBE),
        'cup': det3d(0.55, -0.2, 0.09, extent=(0.07, 0.07)),
    }
    assert choose_pick_yaw([0.45, -0.2], 'red_cube', dets) == pytest.approx(0.0)


def test_locate_uses_pick_yaw_only_for_pick_states(node):
    start_task(node, obj='red_cube', target='blue_platform')
    send(node, {
        'red_cube': det3d(0.428, -0.216, CUBE),
        'cup': det3d(0.432, -0.116, 0.09, extent=(0.07, 0.07)),
        'blue_platform': det3d(0.5, 0.3, PLATFORM_TOP, extent=(0.15, 0.15)),
    })
    assert node.state == 'MOVING_TO_PICK'
    assert math.isclose(abs(node.pick_yaw), math.pi / 2.0, abs_tol=1e-6)
    node.control_loop()
    pick_hover_q = list(node.state_arm_target)
    node.set_state('MOVING_TO_PLACE')
    node.control_loop()
    place_hover_q = list(node.state_arm_target)
    expected_place_q = node.calculate_ik([0.5, 0.3, 0.25], yaw=0.0)
    assert place_hover_q == pytest.approx(expected_place_q, abs=1e-4)
    assert pick_hover_q != pytest.approx(
        node.calculate_ik([0.428, -0.216, 0.25], yaw=0.0), abs=0.1)


def test_choose_pick_yaw_uses_depth_for_unlabelled_obstacle():
    # Construct a synthetic depth map with an unlabelled 9 cm tall obstacle at +y (0.10 m away).
    obj_xy = [0.43, -0.22]
    cam_pos = camera_model.camera_position()
    fwd = camera_model.camera_forward()
    # Floor plane at z = 0 approximated around camera target depth, plus obstacle patch at z = 0.09
    depth_image = np.full((camera_model.HEIGHT, camera_model.WIDTH), 1.0, dtype=np.float32)
    xs = np.linspace(0.40, 0.46, 15)
    ys = np.linspace(-0.15, -0.09, 15)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.09)], axis=1)
    us, vs = camera_model.project(pts)
    depths = (pts - cam_pos) @ fwd
    for u, v, d in zip(us, vs, depths):
        iu, iv = int(round(u)), int(round(v))
        if 0 <= iu < camera_model.WIDTH and 0 <= iv < camera_model.HEIGHT:
            depth_image[iv - 2:iv + 3, iu - 2:iu + 3] = float(d)
    yaw = choose_pick_yaw(
        obj_xy, 'red_cube', {'red_cube': det3d(obj_xy[0], obj_xy[1], CUBE)},
        depth_image=depth_image, obj_extent=[0.05, 0.05], pick_z=0.02)
    assert math.isclose(abs(yaw), math.pi / 2.0, abs_tol=1e-6)
