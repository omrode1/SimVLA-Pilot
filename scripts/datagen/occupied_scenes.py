"""
Scenes that start with objects already on the platform or stacked (#30, ROS-free).

Shared by the demo generator (generate_demos.py --scene occupied) and the policy evaluation, so
both see the same kinds of scene. Built from scene.random_layout(seed): some of the three
pickable objects are moved, the one to pick always stays on the floor.
"""

import os
import sys

import numpy as np

_SIM_PKG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'vla_ws', 'src', 'vla_simulation')

PLATFORM = 'blue_platform'
CUBES = ('red_cube', 'green_cube')
PICKABLE = ('red_cube', 'green_cube', 'yellow_cylinder')

# kind -> share. one/two: objects side by side on the platform; tower: a stack of two on the
# platform; floor_stack: a stack of two on the floor, platform empty.
SCENE_KINDS = {'one': 0.5, 'two': 0.2, 'tower': 0.2, 'floor_stack': 0.1}
PLATFORM_TASK_PROB = 0.5
CENTRE_PROB = 0.7       # the first object usually stands at the platform centre (planner default)
CENTRE_SIGMA = 0.008    # m, placement scatter
STACK_SIGMA = 0.004     # m, scatter of a stacked object on its base
PLATFORM_INSET = 0.10   # m, half range for objects away from the centre
ON_PLATFORM_SPACING = 0.09


def occupied_scene(seed: int) -> tuple[list[dict], str, str, str]:
    """Return a deterministic (layout, object, target, kind) for the seed."""
    if _SIM_PKG not in sys.path:
        sys.path.insert(0, _SIM_PKG)
    from vla_simulation.scene import object_half_height, object_top_z, random_layout

    rng = np.random.default_rng(seed + 2_000_000)
    layout = random_layout(seed)
    by_label = {o['label']: o for o in layout}
    platform = by_label[PLATFORM]
    kind = str(rng.choice(list(SCENE_KINDS), p=list(SCENE_KINDS.values())))

    def put(label, xy, support):
        obj = by_label[label]
        z = object_top_z(support) + object_half_height(obj)
        obj['position'] = [float(xy[0]), float(xy[1]), float(z)]

    def near(xy, sigma):
        return np.asarray(xy[:2]) + np.clip(rng.normal(0, sigma, 2), -2 * sigma, 2 * sigma)

    def platform_spot():
        centre = platform['position']
        if rng.random() < CENTRE_PROB:
            return near(centre, CENTRE_SIGMA)
        return np.asarray(centre[:2]) + rng.uniform(-PLATFORM_INSET, PLATFORM_INSET, 2)

    covered = set()
    if kind == 'one':
        placed = [str(rng.choice(PICKABLE))]
        put(placed[0], platform_spot(), platform)
    elif kind == 'two':
        placed = [str(x) for x in rng.permutation(PICKABLE)[:2]]
        first = platform_spot()
        put(placed[0], first, platform)
        while True:
            spot = np.asarray(platform['position'][:2]) + rng.uniform(
                -PLATFORM_INSET, PLATFORM_INSET, 2)
            if np.hypot(*(spot - first)) >= ON_PLATFORM_SPACING:
                break
        put(placed[1], spot, platform)
    else:
        base = str(rng.choice(CUBES))
        top = str(rng.choice([x for x in PICKABLE if x != base]))
        placed = [base, top]
        if kind == 'tower':
            put(base, platform_spot(), platform)
        put(top, near(by_label[base]['position'], STACK_SIGMA), by_label[base])
        covered.add(base)

    obj = str(rng.choice([x for x in PICKABLE if x not in placed]))
    stacks = [c for c in CUBES if c != obj and c not in covered]
    if not stacks or rng.random() < PLATFORM_TASK_PROB:
        return layout, obj, PLATFORM, kind
    return layout, obj, str(rng.choice(stacks)), kind
