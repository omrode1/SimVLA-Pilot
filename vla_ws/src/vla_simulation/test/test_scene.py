"""Unit tests for the pure PyBullet scene module."""

import os
import sys

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from vla_simulation.scene import (  # noqa: E402
    DEFAULT_LAYOUT,
    MIN_OBJECT_SPACING,
    object_bottom_z,
    object_half_extents_xy,
    object_half_height,
    object_top_z,
    random_layout,
    RANDOM_X_RANGE,
    RANDOM_Y_RANGE,
    reset_layout,
    spawn_scene,
)


def test_default_layout_matches_original_positions():
    by_label = {obj['label']: obj for obj in DEFAULT_LAYOUT}
    assert set(by_label) == {
        'blue_platform', 'red_cube', 'green_cube', 'yellow_cylinder', 'cup',
    }
    assert by_label['blue_platform']['position'] == [0.5, 0.3, 0.02]
    assert by_label['blue_platform']['mass'] == 0
    assert by_label['blue_platform']['static'] is True
    assert by_label['red_cube']['position'] == [0.5, -0.2, 0.025]
    assert by_label['green_cube']['position'] == [0.6, -0.2, 0.025]
    assert by_label['yellow_cylinder']['position'] == [0.4, -0.2, 0.025]
    assert by_label['cup']['position'] == [0.45, -0.05, 0.045]


def test_random_layout_deterministic():
    assert random_layout(7) == random_layout(7)
    assert random_layout(7) != random_layout(8)


@pytest.mark.parametrize('seed', range(20))
def test_random_layout_bounds_and_spacing(seed):
    layout = random_layout(seed)
    default_by_label = {obj['label']: obj for obj in DEFAULT_LAYOUT}
    by_label = {obj['label']: obj for obj in layout}
    assert set(by_label) == set(default_by_label)

    # Platform stays fixed.
    assert by_label['blue_platform'] == default_by_label['blue_platform']

    movable = [obj for obj in layout if not obj['static']]
    assert len(movable) == 4
    for obj in movable:
        x, y, z = obj['position']
        assert RANDOM_X_RANGE[0] <= x <= RANDOM_X_RANGE[1]
        assert RANDOM_Y_RANGE[0] <= y <= RANDOM_Y_RANGE[1]
        assert z == pytest.approx(object_half_height(obj))

    for i, a in enumerate(movable):
        for b in movable[i + 1:]:
            dist = np.hypot(a['position'][0] - b['position'][0],
                            a['position'][1] - b['position'][1])
            assert dist >= MIN_OBJECT_SPACING - 1e-12


def test_spawn_scene_returns_all_labels():
    client = p.connect(p.DIRECT)
    try:
        bodies = spawn_scene(DEFAULT_LAYOUT, client_id=client)
        assert set(bodies) == {obj['label'] for obj in DEFAULT_LAYOUT}
        for obj in DEFAULT_LAYOUT:
            pos, _ = p.getBasePositionAndOrientation(
                bodies[obj['label']], physicsClientId=client)
            np.testing.assert_allclose(pos, obj['position'], atol=1e-6)
    finally:
        p.disconnect(client)


def test_object_size_helpers():
    by_label = {obj['label']: obj for obj in DEFAULT_LAYOUT}
    platform = by_label['blue_platform']
    red_cube = by_label['red_cube']
    cup = by_label['cup']

    assert object_half_height(platform) == pytest.approx(0.02)
    assert object_half_extents_xy(platform) == pytest.approx((0.15, 0.15))
    assert object_top_z(platform) == pytest.approx(0.04)
    assert object_bottom_z(platform) == pytest.approx(0.0)

    assert object_half_height(red_cube) == pytest.approx(0.025)
    assert object_half_extents_xy(red_cube) == pytest.approx((0.025, 0.025))
    assert object_top_z(red_cube, center_z=0.065) == pytest.approx(0.09)
    assert object_bottom_z(red_cube, center_z=0.065) == pytest.approx(0.04)

    assert object_half_height(cup) == pytest.approx(0.045)
    assert object_half_extents_xy(cup) == pytest.approx((0.035, 0.035))


def test_reset_layout_seed_or_default():
    layout, desc = reset_layout('{"seed": 3}')
    assert layout == random_layout(3) and desc == 'random layout 3'
    for raw in ('', '{}', 'not json', '{"seed": "3"}', '{"seed": true}', '[1]'):
        layout, desc = reset_layout(raw)
        assert layout == [dict(obj) for obj in DEFAULT_LAYOUT] and desc == 'default layout'
