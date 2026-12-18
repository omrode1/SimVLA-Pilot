"""Unit tests for the simulated camera model."""

import os
import sys

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from vla_perception import camera_model  # noqa: E402


def test_camera_constants():
    """Verify camera constants match simulation_node."""
    assert camera_model.WIDTH == 640
    assert camera_model.HEIGHT == 480
    assert camera_model.FOV_DEG == 60.0
    assert camera_model.NEAR == 0.1
    assert camera_model.FAR == 100.0
    assert camera_model.TARGET == [0.5, 0.0, 0.0]
    assert camera_model.DISTANCE == 1.0
    assert camera_model.YAW == 90.0
    assert camera_model.PITCH == -40.0
    assert camera_model.ROLL == 0.0
    assert camera_model.UP_AXIS == 2


def test_intrinsics_match_projection_matrix():
    """Verify pinhole intrinsics match the OpenGL projection matrix."""
    fx, fy, cx, cy = camera_model.intrinsics()
    pm = np.array(camera_model.projection_matrix()).reshape(4, 4).T
    assert fx == pytest.approx(fy, abs=1e-9)
    assert cx == pytest.approx(camera_model.WIDTH / 2.0, abs=1e-9)
    assert cy == pytest.approx(camera_model.HEIGHT / 2.0, abs=1e-9)
    assert fx == pytest.approx(pm[0, 0] * camera_model.WIDTH / 2.0, abs=1e-4)
    assert fy == pytest.approx(pm[1, 1] * camera_model.HEIGHT / 2.0, abs=1e-4)


def test_project_backproject_roundtrip():
    """Verify backproject -> project round-trips across centre and off-centre pixels."""
    us = np.array([320.0, 50.0, 600.0, 120.0, 520.0])
    vs = np.array([240.0, 80.0, 420.0, 400.0, 60.0])
    ds = np.array([1.0, 0.75, 1.5, 0.9, 1.8])

    pts = camera_model.backproject(us, vs, ds)
    assert pts.shape == (len(us), 3)

    # Depth is along the optical axis, not ray length.
    cam_pos = camera_model.camera_position()
    cam_fwd = camera_model.camera_forward()
    axial_depth = (pts - cam_pos) @ cam_fwd
    assert np.allclose(axial_depth, ds, atol=1e-9)

    u_rt, v_rt = camera_model.project(pts)
    assert np.allclose(u_rt, us, atol=1e-6)
    assert np.allclose(v_rt, vs, atol=1e-6)

    u0, v0 = camera_model.project(pts[0])
    assert u0 == pytest.approx(us[0], abs=1e-6)
    assert v0 == pytest.approx(vs[0], abs=1e-6)


def test_backproject_empty():
    """Verify empty input returns an empty (0, 3) array."""
    pts = camera_model.backproject([], [], [])
    assert pts.shape == (0, 3)


def test_backproject_rendered_depth_accuracy():
    """Verify backprojection of ER_TINY_RENDERER depth matches true points within 3 mm."""
    client = p.connect(p.DIRECT)
    try:
        p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[2.0, 2.0, 0.01]),
            p.createVisualShape(
                p.GEOM_BOX, halfExtents=[2.0, 2.0, 0.01], rgbaColor=[0.8, 0.8, 0.8, 1.0]
            ),
            [0.5, 0.0, -0.01],
            physicsClientId=client,
        )
        p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.02]),
            p.createVisualShape(
                p.GEOM_BOX, halfExtents=[0.15, 0.15, 0.02], rgbaColor=[0.0, 0.0, 1.0, 1.0]
            ),
            [0.5, 0.3, 0.02],
            physicsClientId=client,
        )
        p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025]),
            p.createVisualShape(
                p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025], rgbaColor=[1.0, 0.0, 0.0, 1.0]
            ),
            [0.554, 0.31, 0.065],
            physicsClientId=client,
        )
        p.createMultiBody(
            0,
            p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025]),
            p.createVisualShape(
                p.GEOM_BOX, halfExtents=[0.025, 0.025, 0.025], rgbaColor=[0.0, 1.0, 0.0, 1.0]
            ),
            [0.6, -0.2, 0.025],
            physicsClientId=client,
        )

        img = p.getCameraImage(
            camera_model.WIDTH,
            camera_model.HEIGHT,
            camera_model.view_matrix(),
            camera_model.projection_matrix(),
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=client,
        )
        dbuf = np.reshape(img[3], (camera_model.HEIGHT, camera_model.WIDTH))
        depth_m = camera_model.depth_buffer_to_metres(dbuf)
    finally:
        p.disconnect(client)

    # Known surface points including off-centre regions (platform and cubes).
    test_points = [
        np.array([0.554, 0.31, 0.09]),  # red cube top
        np.array([0.6, -0.2, 0.05]),    # green cube top
        np.array([0.4, 0.2, 0.04]),     # off-centre platform top
        np.array([0.45, 0.35, 0.04]),   # off-centre platform top
        np.array([0.5, 0.0, 0.0]),      # near-centre floor
    ]
    for pt in test_points:
        u, v = camera_model.project(pt)
        ui, vi = int(round(u)), int(round(v))
        d = float(depth_m[vi, ui])
        recovered = camera_model.backproject(ui, vi, d)[0]
        assert np.linalg.norm(recovered - pt) < 0.003
