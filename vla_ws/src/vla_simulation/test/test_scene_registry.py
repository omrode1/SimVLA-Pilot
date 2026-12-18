"""Unit tests for the scene object catalog, colour palette, and spawn rules."""

import os
import sys

import numpy as np
import pybullet as p
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from vla_simulation.scene import (  # noqa: E402
    color_from_label,
    COLOR_PALETTE,
    DEFAULT_LAYOUT,
    DEFAULT_MENU_SHAPES,
    find_free_spawn_position,
    is_position_free,
    layout_to_registry,
    make_spawn_spec,
    MIN_OBJECT_SPACING,
    object_half_extents_xy,
    object_half_height,
    RANDOM_X_RANGE,
    RANDOM_Y_RANGE,
    RESERVED_COLORS,
    ROBOT_BASE_CLEARANCE,
    SHAPE_CATALOG,
    spawn_object,
    SPAWNABLE_COLORS,
    used_colors,
)


def test_palette_and_reserved_colors():
    assert 'blue' in RESERVED_COLORS
    assert 'blue' not in SPAWNABLE_COLORS
    for color in ('red', 'green', 'yellow', 'orange', 'purple', 'cyan', 'pink', 'blue'):
        assert color in COLOR_PALETTE
        rgb = COLOR_PALETTE[color]
        assert len(rgb) == 3
        assert all(0.0 <= c <= 1.0 for c in rgb)


def test_shape_catalog_and_menu():
    assert set(SHAPE_CATALOG) == {'cube', 'cylinder', 'ball'}
    assert set(DEFAULT_MENU_SHAPES) == {'cube', 'cylinder', 'ball'}


def test_color_from_label_and_used_colors():
    assert color_from_label('red_cube') == 'red'
    assert color_from_label('blue_platform') == 'blue'
    assert color_from_label('orange_cylinder') == 'orange'
    assert color_from_label('cup') is None
    assert used_colors(list(DEFAULT_LAYOUT)) == {'blue', 'red', 'green', 'yellow'}


def test_layout_to_registry_schema():
    reg = layout_to_registry(list(DEFAULT_LAYOUT))
    assert set(reg) == {'blue_platform', 'red_cube', 'green_cube', 'yellow_cylinder', 'cup'}
    for label, entry in reg.items():
        assert set(entry) == {'shape', 'color_rgb', 'size', 'static'}
        assert len(entry['color_rgb']) == 3
        assert isinstance(entry['static'], bool)
    assert reg['blue_platform']['static'] is True
    assert reg['red_cube']['static'] is False


def test_is_position_free_rejects_base_platform_and_overlap():
    objs = list(DEFAULT_LAYOUT)
    ok, _ = is_position_free((0.05, 0.0), objs)
    assert not ok
    ok, _ = is_position_free((ROBOT_BASE_CLEARANCE - 0.05, 0.0), objs)
    assert not ok
    # Inside blue platform at (0.5, 0.3).
    ok, _ = is_position_free((0.5, 0.3), objs)
    assert not ok
    # On top of red cube at (0.5, -0.2).
    ok, _ = is_position_free((0.5, -0.2), objs)
    assert not ok
    # Outside reachable workspace.
    ok, _ = is_position_free((0.95, 0.0), objs)
    assert not ok
    # Clear reachable floor spot.
    ok, _ = is_position_free((0.62, -0.05), objs)
    assert ok


def test_find_free_spawn_position_respects_bounds_and_spacing():
    objs = list(DEFAULT_LAYOUT)
    rng = np.random.default_rng(42)
    for color, shape in (('orange', 'cylinder'), ('purple', 'cube'), ('cyan', 'cube')):
        xy = find_free_spawn_position(objs, rng=rng)
        assert xy is not None
        x, y = xy
        assert RANDOM_X_RANGE[0] <= x <= RANDOM_X_RANGE[1]
        assert RANDOM_Y_RANGE[0] <= y <= RANDOM_Y_RANGE[1]
        assert np.hypot(x, y) >= ROBOT_BASE_CLEARANCE
        for other in objs:
            if not other['static']:
                dist = np.hypot(x - other['position'][0], y - other['position'][1])
                assert dist >= MIN_OBJECT_SPACING - 1e-12
        objs.append(make_spawn_spec(shape, color, xy))


def test_make_spawn_spec_and_pybullet_spawn_all_shapes():
    client = p.connect(p.DIRECT)
    try:
        for shape, color in (('cube', 'purple'), ('cylinder', 'orange'), ('ball', 'cyan')):
            spec = make_spawn_spec(shape, color, (0.5, -0.1))
            assert spec['label'] == f'{color}_{shape}'
            assert spec['static'] is False
            assert object_half_height(spec) == pytest.approx(0.025)
            assert object_half_extents_xy(spec) == pytest.approx((0.025, 0.025))
            bid = spawn_object(spec, client_id=client)
            pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=client)
            np.testing.assert_allclose(pos, spec['position'], atol=1e-6)
    finally:
        p.disconnect(client)


def test_make_spawn_spec_rejects_unknown():
    with pytest.raises(ValueError):
        make_spawn_spec('pyramid', 'orange', (0.5, -0.1))
    with pytest.raises(ValueError):
        make_spawn_spec('cube', 'magenta', (0.5, -0.1))
