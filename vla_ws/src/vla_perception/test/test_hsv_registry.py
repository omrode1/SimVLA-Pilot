"""Unit tests for registry-driven HSV colour segmentation."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

perception_node = pytest.importorskip('vla_perception.perception_node')
build_hsv_ranges = perception_node.build_hsv_ranges
detect_objects = perception_node.detect_objects
COLOR_RANGES = perception_node.COLOR_RANGES

PALETTE = {
    'red': [1.0, 0.0, 0.0],
    'orange': [1.0, 0.45, 0.0],
    'yellow': [1.0, 1.0, 0.0],
    'green': [0.0, 1.0, 0.0],
    'cyan': [0.0, 0.9, 0.9],
    'blue': [0.0, 0.0, 1.0],
    'purple': [0.65, 0.05, 0.95],
    'pink': [1.0, 0.2, 0.65],
}

FULL_REGISTRY = {
    f'{color}_obj': {
        'shape': 'box',
        'color_rgb': rgb,
        'size': [0.025, 0.025, 0.025],
        'static': color == 'blue',
    }
    for color, rgb in PALETTE.items()
}
FULL_REGISTRY['cup'] = {
    'shape': 'cylinder',
    'color_rgb': [1.0, 1.0, 1.0],
    'size': [0.035, 0.09],
    'static': False,
}


def _rgb_to_bgr(rgb, shade: float = 1.0):
    r, g, b = (int(round(c * 255.0 * shade)) for c in rgb)
    return (b, g, r)


def test_build_hsv_ranges_skips_achromatic_cup():
    ranges = build_hsv_ranges(FULL_REGISTRY)
    assert 'cup' not in ranges
    assert set(ranges) == {f'{c}_obj' for c in PALETTE}


def test_build_hsv_ranges_red_wraps_around_zero():
    ranges = build_hsv_ranges(FULL_REGISTRY)
    assert len(ranges['red_obj']) == 2
    lows = [int(lo[0]) for lo, _ in ranges['red_obj']]
    highs = [int(hi[0]) for _, hi in ranges['red_obj']]
    assert 0 in lows
    assert 179 in highs


def test_synthetic_palette_segments_without_bleed():
    ranges = build_hsv_ranges(FULL_REGISTRY)
    # Place each palette colour with three shading levels on a grey background.
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    size = 36
    expected = {}
    for idx, (color, rgb) in enumerate(PALETTE.items()):
        row, col = divmod(idx, 4)
        x = 40 + col * 140
        y = 60 + row * 180
        img[y:y + size, x:x + size] = _rgb_to_bgr(rgb, shade=0.7)
        img[y:y + size, x + 12:x + 24] = _rgb_to_bgr(rgb, shade=1.0)
        img[y:y + size, x + 24:x + size] = _rgb_to_bgr(rgb, shade=0.55)
        expected[f'{color}_obj'] = (x + size // 2, y + size // 2)

    # White cup patch must not be captured by any HSV range.
    img[380:420, 560:600] = (255, 255, 255)

    dets = detect_objects(img, hsv_ranges=ranges)
    assert set(dets) == set(expected)
    for label, (ex, ey) in expected.items():
        u, v = dets[label]['pixel']
        assert abs(u - ex) <= 2, f'{label} u={u} != {ex}'
        assert abs(v - ey) <= 2, f'{label} v={v} != {ey}'

    # Verify individual masks cover only their own square (no neighbour bleed).
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for label, bounds_list in ranges.items():
        mask = np.zeros((480, 640), dtype=np.uint8)
        for lo, hi in bounds_list:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
        assert int(np.count_nonzero(mask)) == size * size, f'{label} leaked outside its patch'


def test_real_pybullet_render_palette_clean():
    p = pytest.importorskip('pybullet')
    pybullet_data = pytest.importorskip('pybullet_data')
    client = p.connect(p.DIRECT)
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF('plane.urdf', physicsClientId=client)
        p.loadURDF('franka_panda/panda.urdf', useFixedBase=True, physicsClientId=client)

        positions = {
            'red': [0.50, -0.22, 0.025],
            'orange': [0.60, -0.22, 0.025],
            'yellow': [0.40, -0.22, 0.025],
            'green': [0.50, -0.10, 0.025],
            'cyan': [0.60, -0.10, 0.025],
            'purple': [0.40, -0.10, 0.025],
            'pink': [0.50, 0.02, 0.025],
            'blue': [0.50, 0.30, 0.020],
        }
        seg_ids = {}
        for color, rgb in PALETTE.items():
            size = [0.15, 0.15, 0.02] if color == 'blue' else [0.025, 0.025, 0.025]
            vis = p.createVisualShape(
                p.GEOM_BOX, halfExtents=size, rgbaColor=rgb + [1.0],
                physicsClientId=client)
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=size, physicsClientId=client)
            bid = p.createMultiBody(
                0 if color == 'blue' else 0.1, col, vis, positions[color],
                physicsClientId=client)
            seg_ids[f'{color}_obj'] = bid

        # White cup must not be picked up by HSV masks.
        cup_vis = p.createVisualShape(
            p.GEOM_CYLINDER, radius=0.035, length=0.09, rgbaColor=[1, 1, 1, 1],
            physicsClientId=client)
        cup_col = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=0.035, height=0.09, physicsClientId=client)
        p.createMultiBody(0.15, cup_col, cup_vis, [0.42, 0.04, 0.045], physicsClientId=client)

        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.5, 0, 0], distance=1.0,
            yaw=90, pitch=-40, roll=0, upAxisIndex=2)
        proj = p.computeProjectionMatrixFOV(
            fov=60.0, aspect=640 / 480, nearVal=0.1, farVal=100.0)
        img = p.getCameraImage(
            640, 480, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=client)
        rgb_img = np.reshape(img[2], (480, 640, 4))[:, :, :3].astype(np.uint8)
        seg = np.reshape(img[4], (480, 640))
        bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        ranges = build_hsv_ranges(FULL_REGISTRY)
        for label, bid in seg_ids.items():
            mask = np.zeros((480, 640), dtype=np.uint8)
            for lo, hi in ranges[label]:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
            gt = seg == bid
            assert int(gt.sum()) > 100
            iou = float(np.count_nonzero((mask > 0) & gt)) / float(
                np.count_nonzero((mask > 0) | gt))
            assert iou >= 0.98, f'{label} IoU={iou:.3f} under TINY_RENDERER'
            # Zero bleed onto any other palette object.
            for other_label, other_bid in seg_ids.items():
                if other_label == label:
                    continue
                bleed = int(np.count_nonzero((mask > 0) & (seg == other_bid)))
                assert bleed == 0, f'{label} bled {bleed} px onto {other_label}'

        dets = detect_objects(bgr, hsv_ranges=ranges)
        assert set(dets) == set(seg_ids)
    finally:
        p.disconnect(client)


def test_default_bgr_path_unchanged_without_registry():
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    img[50:90, 60:100] = (20, 20, 200)     # red_cube
    img[80:120, 400:440] = (20, 200, 20)   # green_cube
    img[300:340, 150:190] = (20, 200, 200)  # yellow_cylinder
    img[380:420, 500:540] = (200, 20, 20)  # blue_platform

    dets = detect_objects(img)
    assert set(dets) == set(COLOR_RANGES)
    assert set(dets['red_cube'].keys()) == {
        'pixel', 'position', 'top_z', 'extent', 'n_points', 'oriented_extent', 'yaw',
    }
