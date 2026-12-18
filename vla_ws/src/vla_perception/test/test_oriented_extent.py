"""Tests for oriented top-surface footprint and axis yaw estimation."""

import math
import os
import sys

import cv2
import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from vla_perception import camera_model  # noqa: E402
from vla_perception.perception_node import (  # noqa: E402
    detect_objects,
    estimate_oriented_footprint,
)


def _axis_angle_error_deg(measured_rad: float, expected_deg: float) -> float:
    diff = (
        (measured_rad - math.radians(expected_deg) + math.pi / 2.0) % math.pi
        - math.pi / 2.0
    )
    return abs(math.degrees(diff))


def _make_rect_points(length: float, width: float, yaw_deg: float, n_side: int = 20):
    xs = np.linspace(-length / 2.0, length / 2.0, n_side)
    ys = np.linspace(-width / 2.0, width / 2.0, n_side)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    c = math.cos(math.radians(yaw_deg))
    s = math.sin(math.radians(yaw_deg))
    rot = np.array([[c, -s], [s, c]])
    return pts @ rot.T + np.array([0.5, -0.2])


def _render_scene(bodies):
    """Render (shape, params, rgba, pos, orn) bodies in PyBullet DIRECT mode."""
    client = p.connect(p.DIRECT)
    try:
        p.createMultiBody(
            0,
            p.createCollisionShape(
                p.GEOM_BOX, halfExtents=[2.0, 2.0, 0.01], physicsClientId=client
            ),
            p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[2.0, 2.0, 0.01],
                rgbaColor=[0.8, 0.8, 0.8, 1.0],
                physicsClientId=client,
            ),
            [0.5, 0.0, -0.01],
            physicsClientId=client,
        )
        for shape_type, params, rgba, pos, orn in bodies:
            if shape_type == 'box':
                col = p.createCollisionShape(
                    p.GEOM_BOX, halfExtents=params, physicsClientId=client
                )
                vis = p.createVisualShape(
                    p.GEOM_BOX, halfExtents=params, rgbaColor=rgba, physicsClientId=client
                )
            elif shape_type == 'cylinder':
                radius, height = params
                col = p.createCollisionShape(
                    p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=client
                )
                vis = p.createVisualShape(
                    p.GEOM_CYLINDER,
                    radius=radius,
                    length=height,
                    rgbaColor=rgba,
                    physicsClientId=client,
                )
            else:
                raise ValueError(f'Unknown shape_type: {shape_type}')
            p.createMultiBody(0, col, vis, pos, orn, physicsClientId=client)

        img = p.getCameraImage(
            camera_model.WIDTH,
            camera_model.HEIGHT,
            camera_model.view_matrix(),
            camera_model.projection_matrix(),
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=client,
        )
        rgb = np.reshape(
            img[2], (camera_model.HEIGHT, camera_model.WIDTH, 4)
        )[:, :, :3].astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        dbuf = np.reshape(img[3], (camera_model.HEIGHT, camera_model.WIDTH))
        depth_m = camera_model.depth_buffer_to_metres(dbuf)
        return bgr, depth_m
    finally:
        p.disconnect(client)


def test_empty_and_degenerate_point_sets():
    """Verify empty returns (None, None) and tiny/identical sets stay finite."""
    assert estimate_oriented_footprint(np.empty((0, 2))) == (None, None)

    ext1, yaw1 = estimate_oriented_footprint(np.array([[0.5, -0.2]]))
    assert ext1 == pytest.approx([0.0, 0.0])
    assert -math.pi / 2.0 <= yaw1 < math.pi / 2.0

    ext2, yaw2 = estimate_oriented_footprint(np.array([[0.5, -0.2], [0.55, -0.2]]))
    assert ext2 == pytest.approx([0.05, 0.0], abs=1e-6)
    assert _axis_angle_error_deg(yaw2, 0.0) < 1e-3

    same = np.tile([0.5, -0.2], (10, 1))
    ext_s, yaw_s = estimate_oriented_footprint(same)
    assert ext_s == pytest.approx([0.0, 0.0])
    assert -math.pi / 2.0 <= yaw_s < math.pi / 2.0


@pytest.mark.parametrize('yaw_deg', [-60, -45, -30, 0, 30, 45, 60, 90])
def test_synthetic_rect_rotated(yaw_deg):
    """Verify rotated synthetic rectangle recovers true size and yaw."""
    pts = _make_rect_points(0.08, 0.04, yaw_deg)
    ext, yaw = estimate_oriented_footprint(pts)
    assert ext[0] >= ext[1]
    assert abs(ext[0] - 0.08) < 0.001
    assert abs(ext[1] - 0.04) < 0.001
    assert -math.pi / 2.0 <= yaw < math.pi / 2.0
    assert _axis_angle_error_deg(yaw, yaw_deg) < 0.5


def test_synthetic_square_and_disk():
    """Verify square keeps true side lengths and disk has ratio near 1."""
    for yaw_deg in (0, 30, 45, 60):
        ext, yaw = estimate_oriented_footprint(_make_rect_points(0.05, 0.05, yaw_deg))
        assert abs(ext[0] - 0.05) < 0.001
        assert abs(ext[1] - 0.05) < 0.001
        assert -math.pi / 2.0 <= yaw < math.pi / 2.0

    angles = np.linspace(0.0, 2.0 * math.pi, 180, endpoint=False)
    radii = np.linspace(0.0, 0.025, 10)
    rr, aa = np.meshgrid(radii, angles)
    disk = np.stack([rr * np.cos(aa), rr * np.sin(aa)], axis=-1).reshape(-1, 2)
    ext, yaw = estimate_oriented_footprint(disk)
    assert ext[0] / ext[1] < 1.05
    assert abs(ext[0] - 0.05) < 0.001
    assert math.isfinite(yaw)
    assert -math.pi / 2.0 <= yaw < math.pi / 2.0


def test_synthetic_outliers_rejected():
    """Verify distant edge outliers do not inflate oriented_extent or yaw."""
    rng = np.random.default_rng(7)
    clean = _make_rect_points(0.08, 0.04, 45.0)
    outliers = np.array([0.5, -0.2]) + rng.choice([-0.15, 0.15], size=(8, 2))
    ext, yaw = estimate_oriented_footprint(np.vstack([clean, outliers]))
    assert abs(ext[0] - 0.08) < 0.002
    assert abs(ext[1] - 0.04) < 0.002
    assert _axis_angle_error_deg(yaw, 45.0) < 1.0


def test_render_axis_aligned_box():
    """Verify axis-aligned rendered box has consistent oriented_extent and yaw."""
    bgr, depth_m = _render_scene([
        ('box', [0.04, 0.02, 0.025], [1.0, 0.0, 0.0, 1.0], [0.5, -0.2, 0.025], [0, 0, 0, 1]),
    ])
    d = detect_objects(bgr, depth_m=depth_m)['red_cube']
    assert d['oriented_extent'][0] >= d['oriented_extent'][1]
    assert abs(d['oriented_extent'][0] - 0.08) < 0.003
    assert abs(d['oriented_extent'][1] - 0.04) < 0.003
    # extent uses p5-p95 (~0.9 * true size), so oriented_extent matches within ~5 mm.
    assert abs(d['oriented_extent'][0] - d['extent'][0]) < 0.006
    assert abs(d['oriented_extent'][1] - d['extent'][1]) < 0.004
    assert _axis_angle_error_deg(d['yaw'], 0.0) < 3.0


@pytest.mark.parametrize('yaw_deg', [30, 45, 60])
def test_render_rotated_box(yaw_deg):
    """Verify rendered rectangular box rotated 30/45/60 deg within 3 mm and 3 deg."""
    orn = p.getQuaternionFromEuler([0.0, 0.0, math.radians(yaw_deg)])
    bgr, depth_m = _render_scene([
        ('box', [0.04, 0.02, 0.025], [1.0, 0.0, 0.0, 1.0], [0.5, -0.2, 0.025], orn),
    ])
    d = detect_objects(bgr, depth_m=depth_m)['red_cube']
    assert d['oriented_extent'][0] >= d['oriented_extent'][1]
    assert abs(d['oriented_extent'][0] - 0.08) < 0.003
    assert abs(d['oriented_extent'][1] - 0.04) < 0.003
    assert -math.pi / 2.0 <= d['yaw'] < math.pi / 2.0
    assert _axis_angle_error_deg(d['yaw'], yaw_deg) < 3.0


def test_render_upright_cylinder_is_round():
    """Verify upright cylinder has near-unity oriented aspect ratio."""
    bgr, depth_m = _render_scene([
        ('cylinder', (0.025, 0.05), [1.0, 1.0, 0.0, 1.0], [0.4, -0.2, 0.025], [0, 0, 0, 1]),
    ])
    d = detect_objects(bgr, depth_m=depth_m)['yellow_cylinder']
    long_s, short_s = d['oriented_extent']
    assert long_s >= short_s
    assert long_s / short_s < 1.15
    assert abs(long_s - 0.05) < 0.003
    assert -math.pi / 2.0 <= d['yaw'] < math.pi / 2.0


@pytest.mark.parametrize('yaw_deg', [0, 45, 90])
def test_render_lying_cylinder(yaw_deg):
    """Verify lying cylinder has elongated oriented footprint and accurate yaw."""
    orn = p.getQuaternionFromEuler([0.0, math.pi / 2.0, math.radians(yaw_deg)])
    bgr, depth_m = _render_scene([
        ('cylinder', (0.025, 0.05), [1.0, 1.0, 0.0, 1.0], [0.4, -0.2, 0.025], orn),
    ])
    d = detect_objects(bgr, depth_m=depth_m)['yellow_cylinder']
    long_s, short_s = d['oriented_extent']
    assert long_s >= short_s
    assert abs(long_s - 0.05) < 0.003
    # Top 5 mm slice of a r=0.025 cylinder has chord width 2*sqrt(r^2-(r-0.005)^2) = 0.030 m
    # (narrower at yaw=90 where the camera views one side of the curved crown).
    assert 0.018 <= short_s <= 0.033
    assert long_s / short_s > 1.5
    assert -math.pi / 2.0 <= d['yaw'] < math.pi / 2.0
    assert _axis_angle_error_deg(d['yaw'], yaw_deg) < 3.0


def test_no_depth_and_no_points_return_none():
    """Verify 2D-only fallback and empty 3D regions set oriented_extent and yaw to None."""
    bgr, depth_m = _render_scene([
        ('box', [0.025, 0.025, 0.025], [1.0, 0.0, 0.0, 1.0], [0.5, -0.2, 0.025], [0, 0, 0, 1]),
    ])
    d_2d = detect_objects(bgr, depth_m=None)['red_cube']
    assert d_2d['oriented_extent'] is None
    assert d_2d['yaw'] is None

    # All-invalid depth map -> no valid points -> all 3D fields are None.
    nan_depth = np.full_like(depth_m, np.nan)
    d_empty = detect_objects(bgr, depth_m=nan_depth)['red_cube']
    assert d_empty['position'] is None
    assert d_empty['extent'] is None
    assert d_empty['oriented_extent'] is None
    assert d_empty['yaw'] is None
