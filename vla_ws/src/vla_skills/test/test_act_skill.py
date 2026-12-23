"""Unit tests for vla_skills.act_skill (ROS-free, torch-free)."""

import json
import sys

import numpy as np
import pytest

from vla_skills import act_skill


def test_import_is_torch_and_ros_free() -> None:
    """Importing act_skill must not pull in torch or rclpy."""
    assert 'torch' not in sys.modules
    assert 'rclpy' not in sys.modules


def test_build_state() -> None:
    """build_state packs 7 arm joints, finger width sum, object xy, and target xy."""
    joints = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, 0.03, 0.025]
    state = act_skill.build_state(joints, [0.45, -0.12], [0.55, 0.18])
    assert state.shape == (act_skill.STATE_DIM,)
    assert state.dtype == np.float32
    expected = np.array(
        [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, 0.055, 0.45, -0.12, 0.55, 0.18],
        dtype=np.float32,
    )
    assert np.allclose(state, expected, atol=1e-6)


def test_build_state_validation() -> None:
    """build_state rejects missing joints or wrong xy shapes."""
    with pytest.raises(ValueError):
        act_skill.build_state([0.0] * 8, [0.1, 0.2], [0.3, 0.4])
    with pytest.raises(ValueError):
        act_skill.build_state([0.0] * 9, [0.1], [0.3, 0.4])
    with pytest.raises(ValueError):
        act_skill.build_state([0.0] * 9, [0.1, 0.2], [0.3, 0.4, 0.5])


def test_action_to_joint_command() -> None:
    """Gripper action >= 0.5 closes both fingers to 0.0; < 0.5 opens to 0.04."""
    arm = [0.0, -0.5, 0.25, -1.5, 0.1, 1.2, 0.8]
    cmd_close = act_skill.action_to_joint_command(arm + [1.0])
    assert len(cmd_close) == act_skill.JOINT_COMMAND_DIM
    assert np.allclose(cmd_close[:7], arm, atol=1e-6)
    assert cmd_close[7:] == [0.0, 0.0]

    cmd_thresh = act_skill.action_to_joint_command(arm + [0.5])
    assert cmd_thresh[7:] == [0.0, 0.0]

    cmd_open_mid = act_skill.action_to_joint_command(arm + [0.49])
    assert cmd_open_mid[7:] == [0.04, 0.04]

    cmd_open = act_skill.action_to_joint_command(arm + [0.0])
    assert cmd_open[7:] == [0.04, 0.04]

    with pytest.raises(ValueError):
        act_skill.action_to_joint_command([0.0] * 7)


def test_release_detector_never_closes_times_out() -> None:
    """A rollout that never closes the gripper times out at max_seconds."""
    det = act_skill.ReleaseDetector(max_seconds=1.0)
    for step in range(9):
        out = det.update(gripper_command=0.0, measured_width=0.08, elapsed_seconds=0.1 * step)
        assert out is None
    assert det.update(gripper_command=0.0, measured_width=0.08, elapsed_seconds=1.0) == 'timeout'


def test_release_detector_short_close_not_released() -> None:
    """Closing for only 3 consecutive steps then opening must not trigger release."""
    det = act_skill.ReleaseDetector(max_seconds=5.0)
    for i in range(3):
        out = det.update(gripper_command=1.0, measured_width=0.04, elapsed_seconds=0.1 * i)
        assert out is None
    assert det.closed_streak == 3
    assert not det.had_grasp
    # Open for 20 steps: should never report released.
    for i in range(20):
        out = det.update(gripper_command=0.0, measured_width=0.08, elapsed_seconds=0.3 + 0.1 * i)
        assert out is None
    assert not det.released
    # Confirm closing 2 more steps after opening still does not reach 5 consecutive steps.
    assert det.update(gripper_command=1.0, measured_width=0.04, elapsed_seconds=2.4) is None
    assert det.update(gripper_command=1.0, measured_width=0.04, elapsed_seconds=2.5) is None
    assert det.closed_streak == 2
    assert not det.had_grasp


def test_release_detector_releases_after_retreat_steps() -> None:
    """Closing >= 5 steps then opening with width > 0.05 releases after 15 retreat steps."""
    det = act_skill.ReleaseDetector(max_seconds=30.0)
    # 5 consecutive closed steps.
    for i in range(act_skill.MIN_CLOSED_STEPS):
        out = det.update(gripper_command=1.0, measured_width=0.04, elapsed_seconds=0.1 * i)
        assert out is None
    assert det.had_grasp
    # Command open while fingers are still closed (width <= 0.05): not yet released.
    assert det.update(gripper_command=0.0, measured_width=0.05, elapsed_seconds=0.5) is None
    assert not det.released
    # Fingers physically open past 0.05 m: enters retreat phase.
    assert det.update(gripper_command=0.0, measured_width=0.051, elapsed_seconds=0.6) is None
    assert det.released
    # 14 more policy steps: still running.
    for i in range(act_skill.RETREAT_STEPS - 1):
        out = det.update(gripper_command=0.0, measured_width=0.08, elapsed_seconds=0.7 + 0.1 * i)
        assert out is None
    # 15th retreat step: released.
    out = det.update(gripper_command=0.0, measured_width=0.08, elapsed_seconds=2.1)
    assert out == act_skill.RESULT_RELEASED


def test_release_detector_cancel() -> None:
    """Cancelling the detector immediately yields 'cancelled'."""
    det = act_skill.ReleaseDetector(max_seconds=10.0)
    assert det.update(gripper_command=1.0, measured_width=0.04, elapsed_seconds=0.1) is None
    assert det.cancel() == act_skill.RESULT_CANCELLED
    assert det.update(gripper_command=0.0, measured_width=0.08, elapsed_seconds=0.2) == 'cancelled'


def test_image_bytes_to_rgb() -> None:
    """image_bytes_to_rgb decodes packed and padded rgb8 rows accurately."""
    raw = np.arange(2 * 3 * 3, dtype=np.uint8).reshape((2, 3, 3))
    decoded = act_skill.image_bytes_to_rgb(raw.tobytes(), height=2, width=3, step=9)
    assert np.array_equal(decoded, raw)

    # Row stride with padding bytes.
    padded = np.zeros((2, 12), dtype=np.uint8)
    padded[:, :9] = raw.reshape((2, 9))
    decoded_padded = act_skill.image_bytes_to_rgb(padded.tobytes(), height=2, width=3, step=12)
    assert np.array_equal(decoded_padded, raw)

    with pytest.raises(ValueError):
        act_skill.image_bytes_to_rgb(raw.tobytes(), height=2, width=3, step=9, encoding='bgr8')


def test_goal_cancel_and_result_json() -> None:
    """Goal/cancel parsers validate schemas and format_result emits required keys."""
    goal_json = json.dumps({
        'id': 7,
        'object': 'red_cube',
        'target': 'blue_platform',
        'object_xy': [0.4, -0.1],
        'target_xy': [0.5, 0.2],
        'target_top_z': 0.04,
        'max_seconds': 25.0,
    })
    parsed = act_skill.parse_goal(goal_json)
    assert parsed['id'] == 7
    assert parsed['object'] == 'red_cube'
    assert parsed['target'] == 'blue_platform'
    assert parsed['object_xy'] == [0.4, -0.1]
    assert parsed['target_xy'] == [0.5, 0.2]
    assert parsed['max_seconds'] == 25.0
    assert parsed['target_top_z'] == 0.04 and parsed['object_bottom_z'] == 0.0
    with pytest.raises(ValueError):
        act_skill.parse_goal(goal_json.replace('0.04', 'NaN'))

    with pytest.raises(ValueError):
        act_skill.parse_goal(json.dumps({
            'id': True,
            'object': 'red_cube',
            'target': 'blue_platform',
            'object_xy': [0.4, -0.1],
            'target_xy': [0.5, 0.2],
            'target_top_z': 0.04,
            'max_seconds': 25.0,
        }))

    assert act_skill.parse_cancel(json.dumps({'id': 7})) == 7
    result = json.loads(act_skill.format_result(7, 'released', 'released', 42))
    assert result == {
        'id': 7,
        'result': 'released',
        'message': 'released',
        'policy_steps': 42,
    }
