"""3D object localisation tests for detect_objects on PyBullet-rendered scenes."""

import os
import sys

import cv2
import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from vla_perception import camera_model  # noqa: E402
from vla_perception.perception_node import detect_objects  # noqa: E402


def _render_scene(bodies):
    """Render a list of (shape_type, params, rgba, pos) in PyBullet DIRECT mode."""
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
        for shape_type, params, rgba, pos in bodies:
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
                    p.GEOM_CYLINDER, radius=radius, length=height,
                    rgbaColor=rgba, physicsClientId=client,
                )
            else:
                raise ValueError(f'Unknown shape_type: {shape_type}')
            p.createMultiBody(
                0, col, vis, pos, physicsClientId=client
            )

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


@pytest.mark.parametrize('x,y', [
    (0.5, -0.2),
    (0.6, -0.2),
    (0.4, -0.25),
])
def test_cube_on_floor_positions(x, y):
    """Verify 3D localisation and extent of a cube on the floor at multiple positions."""
    bgr, depth_m = _render_scene([
        ('box', [0.025, 0.025, 0.025], [0.0, 1.0, 0.0, 1.0], [x, y, 0.025]),
    ])
    dets = detect_objects(bgr, depth_m=depth_m)
    assert 'green_cube' in dets
    d = dets['green_cube']
    assert np.hypot(d['position'][0] - x, d['position'][1] - y) < 0.005
    assert abs(d['top_z'] - 0.05) < 0.003
    assert abs(d['position'][2] - 0.05) < 0.003
    assert abs(d['extent'][0] - 0.05) < 0.01
    assert abs(d['extent'][1] - 0.05) < 0.01
    assert d['n_points'] > 50


def test_full_scene_objects_accuracy():
    """Verify 3D localisation of red cube on platform, green cube, cylinder, and platform."""
    bgr, depth_m = _render_scene([
        ('box', [0.15, 0.15, 0.02], [0.0, 0.0, 1.0, 1.0], [0.5, 0.3, 0.02]),
        ('box', [0.025, 0.025, 0.025], [1.0, 0.0, 0.0, 1.0], [0.554, 0.31, 0.065]),
        ('box', [0.025, 0.025, 0.025], [0.0, 1.0, 0.0, 1.0], [0.6, -0.2, 0.025]),
        ('cylinder', (0.025, 0.05), [1.0, 1.0, 0.0, 1.0], [0.4, -0.2, 0.025]),
    ])
    dets = detect_objects(bgr, depth_m=depth_m)

    red = dets['red_cube']
    assert np.hypot(red['position'][0] - 0.554, red['position'][1] - 0.31) < 0.005
    assert abs(red['top_z'] - 0.09) < 0.003
    assert abs(red['extent'][0] - 0.05) < 0.01
    assert abs(red['extent'][1] - 0.05) < 0.01

    green = dets['green_cube']
    assert np.hypot(green['position'][0] - 0.6, green['position'][1] - (-0.2)) < 0.005
    assert abs(green['top_z'] - 0.05) < 0.003
    assert abs(green['extent'][0] - 0.05) < 0.01
    assert abs(green['extent'][1] - 0.05) < 0.01

    yellow = dets['yellow_cylinder']
    assert np.hypot(yellow['position'][0] - 0.4, yellow['position'][1] - (-0.2)) < 0.005
    assert abs(yellow['top_z'] - 0.05) < 0.003

    plat = dets['blue_platform']
    assert np.hypot(plat['position'][0] - 0.5, plat['position'][1] - 0.3) < 0.01
    assert abs(plat['top_z'] - 0.04) < 0.003


def test_platform_alone():
    """Verify unoccluded platform centre, top_z, and extent."""
    bgr, depth_m = _render_scene([
        ('box', [0.15, 0.15, 0.02], [0.0, 0.0, 1.0, 1.0], [0.5, 0.3, 0.02]),
    ])
    dets = detect_objects(bgr, depth_m=depth_m)
    plat = dets['blue_platform']
    assert np.hypot(plat['position'][0] - 0.5, plat['position'][1] - 0.3) < 0.01
    assert abs(plat['top_z'] - 0.04) < 0.003
    assert abs(plat['extent'][0] - 0.30) < 0.04
    assert abs(plat['extent'][1] - 0.30) < 0.04


def test_two_same_colour_objects_larger_wins():
    """Verify largest connected component wins without merging two same-colour objects."""
    bgr, depth_m = _render_scene([
        ('box', [0.04, 0.04, 0.025], [1.0, 0.0, 0.0, 1.0], [0.5, -0.15, 0.025]),
        ('box', [0.025, 0.025, 0.025], [1.0, 0.0, 0.0, 1.0], [0.5, 0.25, 0.025]),
    ])
    dets = detect_objects(bgr, depth_m=depth_m)
    red = dets['red_cube']
    assert np.hypot(red['position'][0] - 0.5, red['position'][1] - (-0.15)) < 0.005
    assert abs(red['extent'][0] - 0.08) < 0.015
    assert abs(red['extent'][1] - 0.08) < 0.015


def test_no_depth_returns_pixel_only():
    """Verify pixel centroids are returned with None 3D fields when depth is omitted."""
    bgr, _ = _render_scene([
        ('box', [0.025, 0.025, 0.025], [1.0, 0.0, 0.0, 1.0], [0.5, -0.2, 0.025]),
    ])
    dets = detect_objects(bgr, depth_m=None)
    assert 'red_cube' in dets
    red = dets['red_cube']
    assert len(red['pixel']) == 2
    assert isinstance(red['pixel'][0], int)
    assert isinstance(red['pixel'][1], int)
    assert red['position'] is None
    assert red['top_z'] is None
    assert red['extent'] is None
    assert red['n_points'] is None


def test_yolo_box_3d_localisation():
    """Verify YOLO box path extracts top-surface 3D position for a white cup cylinder."""
    bgr, depth_m = _render_scene([
        ('cylinder', (0.035, 0.09), [1.0, 1.0, 1.0, 1.0], [0.45, -0.05, 0.045]),
    ])
    # Project bounding corners of the cylinder to get a clean YOLO-style box.
    xs = [0.45 - 0.035, 0.45 + 0.035]
    ys = [-0.05 - 0.035, -0.05 + 0.035]
    zs = [0.0, 0.09]
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs])
    us, vs = camera_model.project(corners)
    box = (int(np.floor(us.min())), int(np.floor(vs.min())),
           int(np.ceil(us.max())), int(np.ceil(vs.max())))

    dets = detect_objects(bgr, depth_m=depth_m, yolo_boxes={'cup': box})
    assert 'cup' in dets
    cup = dets['cup']
    assert np.hypot(cup['position'][0] - 0.45, cup['position'][1] - (-0.05)) < 0.005
    assert abs(cup['top_z'] - 0.09) < 0.003
