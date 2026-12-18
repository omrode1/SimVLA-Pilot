"""Camera back-projection and IK tests for PlannerNode against PyBullet ground truth."""

import numpy as np
import pybullet as p
import pybullet_data
import pytest

from vla_brain.planner_node import HOME_JOINTS

W, H = 640, 480
NEAR, FAR = 0.1, 100.0


@pytest.fixture(scope='module')
def sim():
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.5, 0, 0], distance=1.0,
        yaw=90, pitch=-40, roll=0, upAxisIndex=2, physicsClientId=client)
    proj = p.computeProjectionMatrixFOV(
        fov=60, aspect=W / H, nearVal=NEAR, farVal=FAR, physicsClientId=client)
    yield client, view, proj
    p.disconnect(client)


def project(view, proj, point):
    vm = np.array(view).reshape(4, 4).T
    pm = np.array(proj).reshape(4, 4).T
    clip = pm @ vm @ np.array([point[0], point[1], point[2], 1.0])
    ndc = clip[:3] / clip[3]
    return (ndc[0] + 1.0) / 2.0 * W, (1.0 - ndc[1]) / 2.0 * H


@pytest.mark.parametrize('point', [
    (0.5, 0.0, 0.0),
    (0.5, 0.0, 0.025),
    (0.4, 0.2, 0.025),
    (0.65, -0.25, 0.04),
    (0.3, -0.3, 0.0),
])
def test_pixel_to_world_plane(planner, sim, point):
    _, view, proj = sim
    u, v = project(view, proj, point)
    assert 0 <= u < W and 0 <= v < H
    world = planner.pixel_to_world(u, v, plane_z=point[2])
    assert world is not None
    np.testing.assert_allclose(world, point, atol=1e-3)


def test_pixel_to_world_depth_off_centre(planner, sim):
    client, view, proj = sim
    half = 0.04
    centre = [0.40, 0.25, half]
    top_z = 2 * half
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3, physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half] * 3, physicsClientId=client)
    body = p.createMultiBody(0, col, vis, basePosition=centre, physicsClientId=client)
    try:
        _, _, _, depth_buf, _ = p.getCameraImage(
            W, H, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=client)
    finally:
        p.removeBody(body, physicsClientId=client)
    depth_buf = np.reshape(depth_buf, (H, W))
    depth_m = 2.0 * NEAR * FAR / (FAR + NEAR - (2.0 * depth_buf - 1.0) * (FAR - NEAR))

    u, v = project(view, proj, [centre[0], centre[1], top_z])
    # Off-centre enough that ray length and z-depth differ by several cm.
    assert abs(u - W / 2) > 100

    old_depth = planner.depth_image
    planner.depth_image = depth_m.astype(np.float32)
    try:
        iu, iv = int(u), int(v)
        d = planner.get_depth_at(iu, iv)
        assert d is not None
        world = planner.pixel_to_world(iu + 0.5, iv + 0.5, plane_z=0.0, depth_m=d)
    finally:
        planner.depth_image = old_depth

    expected = planner.pixel_to_world(iu + 0.5, iv + 0.5, plane_z=top_z)
    np.testing.assert_allclose(world, expected, atol=5e-3)
    np.testing.assert_allclose(world[:2], centre[:2], atol=5e-3)


@pytest.mark.parametrize('target', [
    [0.5, -0.2, 0.25],
    [0.5, -0.2, 0.005],
])
def test_calculate_ik_reaches_target(planner, target):
    planner.current_joints = list(HOME_JOINTS)
    joints = planner.calculate_ik(target)
    assert len(joints) == 7

    client = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
        robot = p.loadURDF('franka_panda/panda.urdf', useFixedBase=True,
                           physicsClientId=client)
        for i, q in enumerate(joints):
            p.resetJointState(robot, i, q, physicsClientId=client)
        pos = p.getLinkState(robot, 11, computeForwardKinematics=True,
                             physicsClientId=client)[4]
    finally:
        p.disconnect(client)
        planner.current_joints = None
    np.testing.assert_allclose(pos, target, atol=1e-2)
