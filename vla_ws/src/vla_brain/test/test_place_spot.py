"""Tests for choosing a free spot on a large target (choose_place_xy)."""
import numpy as np
from vla_brain.planner_node import choose_place_xy

PLATFORM = [0.5, 0.3, 0.042]
PLATFORM_EXT = [0.30, 0.30]
CUBE_EXT = [0.05, 0.05]


def _det(x, y, top, ext=CUBE_EXT):
    return {'position': [x, y, top], 'top_z': top, 'extent': list(ext)}


def test_empty_platform_gives_centre():
    assert choose_place_xy(PLATFORM, PLATFORM_EXT, CUBE_EXT, {}) == [0.5, 0.3]


def test_small_target_gives_centre_even_if_occupied():
    cube = [0.4, -0.1, 0.05]
    dets = {'other': _det(0.4, -0.1, 0.1)}
    assert choose_place_xy(cube, CUBE_EXT, CUBE_EXT, dets) == [0.4, -0.1]


def test_missing_extents_give_centre():
    dets = {'a': _det(0.5, 0.3, 0.092)}
    assert choose_place_xy(PLATFORM, None, CUBE_EXT, dets) == [0.5, 0.3]
    assert choose_place_xy(PLATFORM, PLATFORM_EXT, None, dets) == [0.5, 0.3]


def test_occupied_centre_moves_away_with_clearance():
    dets = {'orange_cylinder': _det(0.5, 0.3, 0.095)}
    x, y = choose_place_xy(PLATFORM, PLATFORM_EXT, CUBE_EXT, dets)
    gap = np.hypot(x - 0.5, y - 0.3) - 0.025 - 0.025
    assert gap >= 0.03
    # stays inside the top face with the object's half width to spare
    assert abs(x - 0.5) <= 0.15 - 0.025 and abs(y - 0.3) <= 0.15 - 0.025


def test_two_occupants_keeps_clear_of_both():
    dets = {'a': _det(0.5, 0.3, 0.095), 'b': _det(0.58, 0.3, 0.092)}
    x, y = choose_place_xy(PLATFORM, PLATFORM_EXT, CUBE_EXT, dets)
    for ox, oy in ((0.5, 0.3), (0.58, 0.3)):
        assert np.hypot(x - ox, y - oy) - 0.05 >= 0.03


def test_ignores_floor_objects_excluded_labels_and_objects_off_the_face():
    dets = {
        'floor_cube': _det(0.5, 0.3, 0.05),        # not higher than the platform top
        'moving': _det(0.5, 0.3, 0.095),           # the object being placed
        'blue_platform': _det(0.5, 0.3, 0.042, PLATFORM_EXT),
        'far': _det(0.9, 0.9, 0.095),              # outside the top face
        'no_pos': {'position': None},
    }
    xy = choose_place_xy(PLATFORM, PLATFORM_EXT, CUBE_EXT, dets,
                         exclude=('moving', 'blue_platform'))
    assert xy == [0.5, 0.3]
