"""Unit tests for vla_skills.placement (kinematic arm that tracks commands exactly)."""

import numpy as np
import pytest

from vla_skills import placement as pl

HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
DOWN = np.diag([1.0, -1.0, -1.0])


def _joints(xyz):
    return pl.solve_ik(xyz, DOWN, HOME, iterations=200)


def _step(corrector, q, close, width):
    return corrector.step(np.r_[q, width], np.r_[q, close].astype(np.float32))


def _grasp(corrector, xy, z=0.02):
    for _ in range(6):
        _step(corrector, _joints([*xy, z]), 1.0, 0.05)


def test_ik_reaches_pose() -> None:
    """The damped least-squares IK hits a pose in the workspace."""
    pos, rot, _ = pl.ee_kinematics(_joints([0.5, -0.2, 0.15]))
    assert np.allclose(pos, [0.5, -0.2, 0.15], atol=1e-4)
    assert np.allclose(rot, DOWN, atol=1e-3)


@pytest.mark.parametrize('bottom_z', [0.0, 0.05])
def test_centres_lowers_then_releases(bottom_z) -> None:
    """An off-centre release is held, centred, lowered to the right height, then opened."""
    target = np.array([0.55, 0.10])
    corrector = pl.PlacementCorrector(target, 0.05, bottom_z)
    _grasp(corrector, [0.4, -0.2], z=bottom_z + 0.02)
    q = _joints([0.57, 0.08, 0.12])
    action = _step(corrector, q, 0.0, 0.05)
    assert corrector.active and action[7] == 1.0
    assert corrector.correction == pytest.approx(np.hypot(0.02, 0.02), abs=1e-3)
    opened = None
    for _ in range(100):
        q = np.asarray(action[:7], dtype=float)
        if action[7] < 0.5 and opened is None:
            opened = pl.ee_kinematics(q)[0]
        if corrector.done:
            break
        action = _step(corrector, q, 0.0, 0.05)
    assert corrector.done
    assert np.allclose(opened, [*target, 0.05 + 0.02 + pl.RELEASE_CLEARANCE], atol=4e-3)
    assert pl.ee_kinematics(q)[0][2] > opened[2] + 0.1


@pytest.mark.parametrize('xyz,width', [
    ([0.57, 0.08, 0.12], 0.0),   # nothing in the gripper
    ([0.57, 0.08, 0.03], 0.05),  # not lifted
    ([0.40, -0.20, 0.12], 0.05),  # far from the target
])
def test_leaves_other_openings_alone(xyz, width) -> None:
    """Openings that are not a placement near the target pass through unchanged."""
    corrector = pl.PlacementCorrector([0.55, 0.10], 0.05)
    _grasp(corrector, [0.4, -0.2])
    action = _step(corrector, _joints(xyz), 0.0, width)
    assert action[7] == 0.0 and not corrector.active
