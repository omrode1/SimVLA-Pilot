"""Unit tests for policy camera rendering bit-identity and contract."""

import os
import sys

import numpy as np
import pybullet as p
import pybullet_data

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PERCEPTION_ROOT = os.path.abspath(os.path.join(PKG_ROOT, '..', 'vla_perception'))
for _path in (PKG_ROOT, PERCEPTION_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from vla_perception import camera_model  # noqa: E402
from vla_simulation import policy_cameras  # noqa: E402
from vla_simulation.scene import random_layout, spawn_scene  # noqa: E402

# Reference constants copied verbatim from pre-refactor generate_demos.py / eval_smolvla.py.
_REF_IMAGE_SIZE = 224
_REF_EE_LINK = 11
_REF_WRIST_FOV_DEG = 80.0
_REF_WRIST_NEAR = 0.01
_REF_WRIST_FAR = 2.0
_REF_WRIST_OFFSET_X = 0.06
_REF_WRIST_OFFSET_BACK = 0.045
_REF_WRIST_LOOK_AHEAD = 0.06

_TEST_ARM_POSES = (
    [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],  # home pose
    [0.25, -0.4, -0.2, -1.9, 0.3, 1.4, 0.5],       # reaching right/forward
    [-0.3, -0.5, 0.15, -2.1, -0.25, 1.65, 1.1],    # reaching left/tilted
)


def _reference_render(robot_id: int, client_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact pre-refactor camera rendering path copied from generate_demos.py / eval_smolvla.py."""
    front_view = camera_model.view_matrix()
    front_proj = list(p.computeProjectionMatrixFOV(
        fov=camera_model.FOV_DEG,
        aspect=1.0,
        nearVal=camera_model.NEAR,
        farVal=camera_model.FAR,
    ))
    wrist_proj = list(p.computeProjectionMatrixFOV(
        fov=_REF_WRIST_FOV_DEG,
        aspect=1.0,
        nearVal=_REF_WRIST_NEAR,
        farVal=_REF_WRIST_FAR,
    ))

    def _render_rgb(view_matrix: list[float], proj_matrix: list[float]) -> np.ndarray:
        images = p.getCameraImage(
            _REF_IMAGE_SIZE,
            _REF_IMAGE_SIZE,
            view_matrix,
            proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=client_id,
        )
        return np.reshape(
            images[2], (_REF_IMAGE_SIZE, _REF_IMAGE_SIZE, 4))[:, :, :3].astype(np.uint8)

    link_state = p.getLinkState(
        robot_id,
        _REF_EE_LINK,
        computeForwardKinematics=True,
        physicsClientId=client_id,
    )
    pos = np.asarray(link_state[4], dtype=np.float64)
    rot = np.asarray(p.getMatrixFromQuaternion(link_state[5]), dtype=np.float64).reshape(3, 3)
    x_axis = rot[:, 0]
    approach = rot[:, 2]
    eye = pos + _REF_WRIST_OFFSET_X * x_axis - _REF_WRIST_OFFSET_BACK * approach
    target = pos + _REF_WRIST_LOOK_AHEAD * approach
    up = -x_axis
    wrist_view = list(p.computeViewMatrix(
        cameraEyePosition=eye.tolist(),
        cameraTargetPosition=target.tolist(),
        cameraUpVector=up.tolist(),
    ))
    return _render_rgb(front_view, front_proj), _render_rgb(wrist_view, wrist_proj)


def test_front_constants_match_camera_model():
    assert list(policy_cameras.FRONT_TARGET) == list(camera_model.TARGET)
    assert policy_cameras.FRONT_DISTANCE == camera_model.DISTANCE
    assert policy_cameras.FRONT_YAW == camera_model.YAW
    assert policy_cameras.FRONT_PITCH == camera_model.PITCH
    assert policy_cameras.FRONT_ROLL == camera_model.ROLL
    assert policy_cameras.FRONT_UP_AXIS == camera_model.UP_AXIS
    assert policy_cameras.FRONT_FOV_DEG == camera_model.FOV_DEG
    assert policy_cameras.FRONT_NEAR == camera_model.NEAR
    assert policy_cameras.FRONT_FAR == camera_model.FAR
    assert policy_cameras.front_view_matrix(p) == camera_model.view_matrix()


def test_render_policy_cameras_bit_identical_to_reference():
    client = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        p.loadURDF('plane.urdf', physicsClientId=client)
        robot_id = p.loadURDF(
            'franka_panda/panda.urdf', useFixedBase=True, physicsClientId=client)
        spawn_scene(random_layout(7), client_id=client)

        for pose in _TEST_ARM_POSES:
            for i, q in enumerate(pose):
                p.resetJointState(robot_id, i, q, physicsClientId=client)
            for finger_idx in (9, 10):
                p.resetJointState(robot_id, finger_idx, 0.04, physicsClientId=client)

            ref_front, ref_wrist = _reference_render(robot_id, client)
            new_front, new_wrist = policy_cameras.render_policy_cameras(
                p, robot_id, client_id=client)

            assert new_front.shape == (_REF_IMAGE_SIZE, _REF_IMAGE_SIZE, 3)
            assert new_wrist.shape == (_REF_IMAGE_SIZE, _REF_IMAGE_SIZE, 3)
            assert new_front.dtype == np.uint8
            assert new_wrist.dtype == np.uint8
            assert new_front.flags['C_CONTIGUOUS']
            assert new_wrist.flags['C_CONTIGUOUS']
            assert np.array_equal(new_front, ref_front)
            assert np.array_equal(new_wrist, ref_wrist)
    finally:
        p.disconnect(client)
