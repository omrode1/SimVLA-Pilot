"""Pure PyBullet scene definitions and spawning helpers (no ROS dependencies)."""

import copy
import json

import numpy as np
import pybullet as p

RANDOM_X_RANGE = (0.35, 0.65)
RANDOM_Y_RANGE = (-0.30, -0.02)
MIN_OBJECT_SPACING = 0.09
ROBOT_BASE_CLEARANCE = 0.25
WORKSPACE_MAX_RADIUS = 0.78
PLATFORM_CLEARANCE_MARGIN = 0.04

LATERAL_FRICTION = 1.0
SPINNING_FRICTION = 0.001
ROLLING_FRICTION = 0.001

# Clearly separated hues in [0, 1] RGB (blue is reserved for the static platform).
COLOR_PALETTE = {
    'red': [1.0, 0.0, 0.0],
    'orange': [1.0, 0.45, 0.0],
    'yellow': [1.0, 1.0, 0.0],
    'green': [0.0, 1.0, 0.0],
    'cyan': [0.0, 0.9, 0.9],
    'purple': [0.65, 0.05, 0.95],
    'pink': [1.0, 0.2, 0.65],
    'blue': [0.0, 0.0, 1.0],
}
RESERVED_COLORS = ('blue',)
SPAWNABLE_COLORS = tuple(c for c in COLOR_PALETTE if c not in RESERVED_COLORS)

# Spawnable primitive shapes (meshes excluded: YOLOv8n did not detect them at ~6 cm).
SHAPE_CATALOG = {
    'cube': {'geom': 'box', 'size': [0.025, 0.025, 0.025], 'mass': 0.1},
    'cylinder': {'geom': 'cylinder', 'size': (0.025, 0.05), 'mass': 0.1},
    'ball': {'geom': 'sphere', 'size': [0.025], 'mass': 0.1},
}
DEFAULT_MENU_SHAPES = ('cube', 'cylinder', 'ball')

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
    if obj['shape'] == 'sphere':
        return float(obj['size'][0])
    raise ValueError(f"Unknown shape: {obj['shape']!r}")


def object_half_extents_xy(obj: dict) -> tuple[float, float]:
    """Return the object's (hx, hy) half extents in the xy plane."""
    if obj['shape'] == 'box':
        return float(obj['size'][0]), float(obj['size'][1])
    if obj['shape'] in ('cylinder', 'sphere'):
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


def color_from_label(label: str) -> str | None:
    """Return the palette colour prefix of a label (e.g. 'red_cube' -> 'red'), or None."""
    prefix = label.split('_', 1)[0]
    if prefix in COLOR_PALETTE and '_' in label:
        return prefix
    return None


def used_colors(objects: list[dict]) -> set[str]:
    """Return the set of palette colour names currently in use by scene objects."""
    colors = set()
    for obj in objects:
        color = obj.get('color') or color_from_label(obj['label'])
        if color:
            colors.add(color)
    return colors


def layout_to_registry(objects: list[dict]) -> dict[str, dict]:
    """Convert scene objects into the /sim/objects JSON payload schema."""
    return {
        obj['label']: {
            'shape': obj['shape'],
            'color_rgb': [float(c) for c in obj['rgba'][:3]],
            'size': [float(s) for s in obj['size']],
            'static': bool(obj['static']),
        }
        for obj in objects
    }


def is_position_free(
    xy: tuple[float, float],
    existing_objects: list[dict],
    min_spacing: float = MIN_OBJECT_SPACING,
    obj_radius: float = 0.025,
) -> tuple[bool, str]:
    """Check whether (x, y) is reachable and clear of the robot base, platform and bodies."""
    x, y = float(xy[0]), float(xy[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        return False, 'Position must be finite numbers.'

    dist_base = float(np.hypot(x, y))
    if dist_base < ROBOT_BASE_CLEARANCE:
        return False, f'Position too close to robot base ({dist_base:.2f} m).'
    if dist_base > WORKSPACE_MAX_RADIUS:
        return False, f'Position outside reachable workspace ({dist_base:.2f} m).'

    for obj in existing_objects:
        ox, oy = float(obj['position'][0]), float(obj['position'][1])
        if obj.get('static'):
            hx, hy = object_half_extents_xy(obj)
            margin = obj_radius + PLATFORM_CLEARANCE_MARGIN
            if abs(x - ox) < hx + margin and abs(y - oy) < hy + margin:
                return False, f"Position overlaps static object {obj['label']!r}."
        else:
            dist = float(np.hypot(x - ox, y - oy))
            if dist < min_spacing:
                return False, (
                    f"Position too close to {obj['label']!r} ({dist:.3f} m < {min_spacing} m)."
                )
    return True, ''


def find_free_spawn_position(
    existing_objects: list[dict],
    obj_radius: float = 0.025,
    rng: np.random.Generator | None = None,
    max_attempts: int = 500,
) -> tuple[float, float] | None:
    """Pick a free, reachable floor (x, y) using the random_layout bounds and spacing."""
    gen = np.random.default_rng() if rng is None else rng
    for _ in range(max_attempts):
        x = float(gen.uniform(*RANDOM_X_RANGE))
        y = float(gen.uniform(*RANDOM_Y_RANGE))
        ok, _ = is_position_free((x, y), existing_objects, obj_radius=obj_radius)
        if ok:
            return (x, y)
    return None


def make_spawn_spec(shape: str, color: str, xy: tuple[float, float]) -> dict:
    """Build a scene object dictionary for a catalog shape and palette colour."""
    if shape not in SHAPE_CATALOG:
        raise ValueError(f'Unknown shape: {shape!r}')
    if color not in COLOR_PALETTE:
        raise ValueError(f'Unknown color: {color!r}')
    spec = SHAPE_CATALOG[shape]
    obj = {
        'label': f'{color}_{shape}',
        'shape': spec['geom'],
        'color': color,
        'size': list(spec['size']),
        'rgba': list(COLOR_PALETTE[color]) + [1.0],
        'position': [float(xy[0]), float(xy[1]), 0.0],
        'mass': float(spec['mass']),
        'static': False,
    }
    obj['position'][2] = object_half_height(obj)
    return obj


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
    elif shape == 'sphere':
        radius = float(size[0])
        visual = p.createVisualShape(
            p.GEOM_SPHERE, radius=radius, rgbaColor=obj['rgba'],
            physicsClientId=client_id)
        collision = p.createCollisionShape(
            p.GEOM_SPHERE, radius=radius, physicsClientId=client_id)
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


def spawn_object(obj: dict, client_id: int = 0) -> int:
    """Spawn a single scene object in PyBullet and return its body ID."""
    return _spawn_object(obj, client_id)


def reset_layout(raw: str) -> tuple[list[dict], str]:
    """
    Return (layout, description) for a /sim/reset payload.

    '{}' or anything without an integer 'seed' gives DEFAULT_LAYOUT; {"seed": N} gives
    random_layout(N), so a test can replay the evaluation layouts through ROS.
    """
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        data = {}
    seed = data.get('seed') if isinstance(data, dict) else None
    if isinstance(seed, int) and not isinstance(seed, bool):
        return random_layout(seed), f'random layout {seed}'
    return [dict(obj) for obj in DEFAULT_LAYOUT], 'default layout'


def spawn_scene(layout, client_id: int = 0) -> dict[str, int]:
    """Spawn all scene objects in PyBullet and return {label: body_id}."""
    return {obj['label']: _spawn_object(obj, client_id) for obj in layout}
