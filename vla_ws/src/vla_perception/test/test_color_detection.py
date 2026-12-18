"""Colour-threshold detection tests on a synthetic BGR image."""

import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

perception_node = pytest.importorskip('vla_perception.perception_node')
COLOR_RANGES = perception_node.COLOR_RANGES
mask_centroid = perception_node.mask_centroid

SIZE = 40
# label -> (BGR colour, top-left (x, y)), colours roughly as the sim renders them.
SQUARES = {
    'red_cube': ((20, 20, 200), (60, 50)),
    'green_cube': ((20, 200, 20), (400, 80)),
    'yellow_cylinder': ((20, 200, 200), (150, 300)),
    'blue_platform': ((200, 20, 20), (500, 380)),
}


@pytest.fixture(scope='module')
def image():
    img = np.full((480, 640, 3), 128, dtype=np.uint8)  # grey background
    for colour, (x, y) in SQUARES.values():
        img[y:y + SIZE, x:x + SIZE] = colour
    return img


def mask_for(image, label):
    lower, upper = COLOR_RANGES[label]
    return cv2.inRange(image, np.array(lower), np.array(upper))


def test_mask_centroid_empty():
    assert mask_centroid(np.zeros((10, 10), dtype=np.uint8)) is None


@pytest.mark.parametrize('label', sorted(SQUARES))
def test_centroid_at_square_centre(image, label):
    _, (x, y) = SQUARES[label]
    centroid = mask_centroid(mask_for(image, label))
    assert centroid is not None
    cx, cy = x + (SIZE - 1) / 2.0, y + (SIZE - 1) / 2.0
    assert abs(centroid[0] - cx) <= 2
    assert abs(centroid[1] - cy) <= 2


@pytest.mark.parametrize('label', sorted(SQUARES))
def test_mask_only_covers_own_square(image, label):
    mask = mask_for(image, label)
    assert int(np.count_nonzero(mask)) == SIZE * SIZE


@pytest.mark.parametrize('label', ['red_cube', 'green_cube'])
def test_yellow_does_not_leak(image, label):
    _, (x, y) = SQUARES['yellow_cylinder']
    mask = mask_for(image, label)
    assert not mask[y:y + SIZE, x:x + SIZE].any()
