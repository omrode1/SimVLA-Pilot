"""Pure PyBullet scene definitions and spawning helpers (no ROS dependencies)."""

import copy

import numpy as np
import pybullet as p

RANDOM_X_RANGE = (0.35, 0.65)
RANDOM_Y_RANGE = (-0.30, -0.02)
MIN_OBJECT_SPACING = 0.09

LATERAL_FRICTION = 1.0
SPINNING_FRICTION = 0.001
ROLLING_FRICTION = 0.001

DEFAULT_LAYOUT = (
    {
        'label': 'blue_platform',
        'shape': 'box',
        'size': [0.15, 0.15, 0.02],
        'rgba': [0, 0, 1, 1],
        'position': [0.5, 0.3, 0.02],
        'mass': 0,
        'static': True,
    },
    {
        'label': 'red_cube',
        'shape': 'box',
        'size': [0.025, 0.025, 0.025],
        'rgba': [1, 0, 0, 1],
        'position': [0.5, -0.2, 0.025],
        'mass': 0.1,
        'static': False,
    },
    {
        'label': 'green_cube',
        'shape': 'box',
        'size': [0.025, 0.025, 0.025],
        'rgba': [0, 1, 0, 1],
        'position': [0.6, -0.2, 0.025],
        'mass': 0.1,
        'static': False,
    },
    {
        'label': 'yellow_cylinder',
        'shape': 'cylinder',
        'size': (0.025, 0.05),
        'rgba': [1, 1, 0, 1],
        'position': [0.4, -0.2, 0.025],
        'mass': 0.1,
        'static': False,
    },
    {
        'label': 'cup',
        'shape': 'cylinder',
        'size': (0.035, 0.09),
        'rgba': [1, 1, 1, 1],
        'position': [0.45, -0.05, 0.045],
        'mass': 0.15,
        'static': False,
    },
)


def object_half_height(obj: dict) -> float:
    """Return half the object's z height in metres."""
    if obj['shape'] == 'box':
        return float(obj['size'][2])
    if obj['shape'] == 'cylinder':
        return float(obj['size'][1]) / 2.0
    raise ValueError(f"Unknown shape: {obj['shape']!r}")


def object_half_extents_xy(obj: dict) -> tuple[float, float]:
    """Return the object's (hx, hy) half extents in the xy plane."""
    if obj['shape'] == 'box':
        return float(obj['size'][0]), float(obj['size'][1])
    if obj['shape'] == 'cylinder':
        radius = float(obj['size'][0])
        return radius, radius
    raise ValueError(f"Unknown shape: {obj['shape']!r}")


def object_top_z(obj: dict, center_z: float | None = None) -> float:
    """Return the z coordinate of the object's top face."""
    z = float(obj['position'][2]) if center_z is None else float(center_z)
    return z + object_half_height(obj)


def object_bottom_z(obj: dict, center_z: float | None = None) -> float:
    """Return the z coordinate of the object's bottom face."""
    z = float(obj['position'][2]) if center_z is None else float(center_z)
    return z - object_half_height(obj)


def random_layout(seed: int) -> list[dict]:
    """Return a deterministic scene layout with randomized movable object xy positions."""
    rng = np.random.default_rng(seed)
    layout = [copy.deepcopy(obj) for obj in DEFAULT_LAYOUT]
    movable = [obj for obj in layout if not obj['static']]

    for _ in range(100):
        placed = []
        ok = True
        for obj in movable:
            found = False
            for _ in range(500):
                x = float(rng.uniform(*RANDOM_X_RANGE))
                y = float(rng.uniform(*RANDOM_Y_RANGE))
                if all(np.hypot(x - px, y - py) >= MIN_OBJECT_SPACING for px, py in placed):
                    placed.append((x, y))
                    obj['position'] = [x, y, object_half_height(obj)]
                    found = True
                    break
            if not found:
                ok = False
                break
        if ok:
            return layout

    raise RuntimeError(f'Could not place movable objects for seed {seed}')


def _spawn_object(obj: dict, client_id: int) -> int:
    shape = obj['shape']
    size = obj['size']
    if shape == 'box':
        visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=size, rgbaColor=obj['rgba'],
            physicsClientId=client_id)
        collision = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=size, physicsClientId=client_id)
    elif shape == 'cylinder':
        radius, height = size
        visual = p.createVisualShape(
            p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=obj['rgba'],
            physicsClientId=client_id)
        collision = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=radius, height=height, physicsClientId=client_id)
    else:
        raise ValueError(f'Unknown shape: {shape!r}')

    body_id = p.createMultiBody(
        baseMass=obj['mass'],
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=obj['position'],
        physicsClientId=client_id,
    )
    if not obj['static']:
        p.changeDynamics(
            body_id,
            -1,
            lateralFriction=LATERAL_FRICTION,
            spinningFriction=SPINNING_FRICTION,
            rollingFriction=ROLLING_FRICTION,
            physicsClientId=client_id,
        )
    return body_id


def spawn_scene(layout, client_id: int = 0) -> dict[str, int]:
    """Spawn all scene objects in PyBullet and return {label: body_id}."""
    return {obj['label']: _spawn_object(obj, client_id) for obj in layout}
