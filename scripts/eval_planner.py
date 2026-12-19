#!/usr/bin/env python3
"""
Offline eval of the VLM task planner against a fixed set of requests.

Needs a running Ollama server with the model pulled. Usage:
    python3 scripts/eval_planner.py [--model qwen2.5vl:3b] [--image scene.jpg] [-v]
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'vla_ws', 'src', 'vla_brain'))

from vla_brain.plan_executor import Attempt  # noqa: E402
from vla_brain.vlm_planner import OllamaPlanner, order_for_clearance  # noqa: E402

# The default simulation scene, as perception reports it (label -> pixel centroid).
SCENE = {
    'red_cube': [320, 300], 'green_cube': [320, 340], 'yellow_cylinder': [320, 260],
    'cup': [380, 280], 'blue_platform': [140, 300],
}
SCENE_3D = {
    'red_cube': {'pixel': [320, 300], 'position': [0.50, -0.08, 0.05], 'top_z': 0.05},
    'green_cube': {'pixel': [320, 340], 'position': [0.50, 0.08, 0.05], 'top_z': 0.05},
    'yellow_cylinder': {'pixel': [320, 260], 'position': [0.50, -0.20, 0.06], 'top_z': 0.06},
    'cup': {'pixel': [380, 280], 'position': [0.42, -0.18, 0.08], 'top_z': 0.08},
    'blue_platform': {'pixel': [140, 300], 'position': [0.40, 0.25, 0.04], 'top_z': 0.04},
}
STACKED_SCENE_3D = {
    'red_cube': {'pixel': [140, 300], 'position': [0.50, 0.30, 0.09], 'top_z': 0.09,
                 'extent': [0.05, 0.05]},
    'cyan_cube': {'pixel': [140, 270], 'position': [0.50, 0.30, 0.14], 'top_z': 0.14,
                  'extent': [0.05, 0.05]},
    'orange_cube': {'pixel': [140, 240], 'position': [0.50, 0.30, 0.19], 'top_z': 0.19,
                    'extent': [0.05, 0.05]},
    'blue_platform': {'pixel': [140, 330], 'position': [0.50, 0.30, 0.04], 'top_z': 0.04,
                      'extent': [0.30, 0.30]},
}
INFEASIBLE = None


def _step(obj, tgt):
    return {'action': 'pick_and_place', 'object': obj, 'target': tgt}


def _scene_with(**overrides):
    scene = {k: dict(v) for k, v in SCENE_3D.items()}
    for k, v in overrides.items():
        if v is None:
            scene.pop(k, None)
        else:
            scene[k] = v
    return scene


CASES = [
    # direct
    ('pick the red cube and place it on the blue platform', [('red_cube', 'blue_platform')]),
    ('put the green cube on the platform', [('green_cube', 'blue_platform')]),
    ('place the cylinder on the red cube', [('yellow_cylinder', 'red_cube')]),
    ('move the yellow thing onto the platform', [('yellow_cylinder', 'blue_platform')]),
    ('put the cup on the platform', [('cup', 'blue_platform')]),
    # multi-step
    ('put the red cube on the blue platform, then stack the green one on top of it',
     [('red_cube', 'blue_platform'), ('green_cube', 'red_cube')]),
    ('build a tower on the platform: red cube first, then green cube, then the cylinder',
     [('red_cube', 'blue_platform'), ('green_cube', 'red_cube'),
      ('yellow_cylinder', 'green_cube')]),
    ('put both cubes on the platform',
     [('red_cube', 'blue_platform'), ('green_cube', 'blue_platform')]),
    # infeasible: unknown object, other skill, nonsense, static object
    ('pick up the banana', INFEASIBLE),
    ('make me a sandwich', INFEASIBLE),
    ('pour water into the cup', INFEASIBLE),
    ('put the blue platform on the red cube', INFEASIBLE),
    ('push the green cube to the left', INFEASIBLE),
    # ambiguous
    ('put the cube on the platform', INFEASIBLE),
]

TABLE_CASES = [
    (
        'unstack the tower on the platform',
        STACKED_SCENE_3D,
        'exact',
        [('orange_cube', 'table'), ('cyan_cube', 'table'), ('red_cube', 'table')],
    ),
    (
        'take the orange cube off the platform',
        STACKED_SCENE_3D,
        'exact',
        [('orange_cube', 'table')],
    ),
    (
        'put the red cube on the table',
        SCENE_3D,
        'exact',
        [('red_cube', 'table')],
    ),
    (
        'put the cyan cube on the table',
        STACKED_SCENE_3D,
        'rejected_or_reordered',
        None,
    ),
    (
        'stand up the yellow cylinder',
        SCENE_3D,
        'exact',
        INFEASIBLE,
    ),
]

REPLAN_CASES = [
    (
        'dropped red cube -> retry same',
        'put the red cube on the blue platform',
        [Attempt(_step('red_cube', 'blue_platform'), 'failure', 'dropped',
                 'object lost after grasp')],
        _step('red_cube', 'blue_platform'),
        'dropped',
        'object lost after grasp',
        SCENE_3D,
        [('red_cube', 'blue_platform')],
    ),
    (
        'green cube moved -> plan with new info',
        'place the green cube on the blue platform',
        [Attempt(_step('green_cube', 'blue_platform'), 'failure', 'grasp_empty',
                 'gripper closed on nothing')],
        _step('green_cube', 'blue_platform'),
        'grasp_empty',
        'gripper closed on nothing',
        _scene_with(green_cube={'pixel': [390, 355], 'position': [0.58, 0.14, 0.05],
                                'top_z': 0.05}),
        [('green_cube', 'blue_platform')],
    ),
    (
        'target hidden/removed -> infeasible',
        'put the green cube on the yellow cylinder',
        [Attempt(_step('green_cube', 'yellow_cylinder'), 'failure', 'target_not_found',
                 'target not visible')],
        _step('green_cube', 'yellow_cylinder'),
        'target_not_found',
        'target not visible',
        _scene_with(yellow_cylinder=None),
        INFEASIBLE,
    ),
    (
        'step 1 done + step 2 failed -> only step 2 left',
        'put the red cube on the blue platform, then stack the green one on top of it',
        [Attempt(_step('red_cube', 'blue_platform'), 'success'),
         Attempt(_step('green_cube', 'red_cube'), 'failure', 'off_target',
                 'xy off by 4.0 cm')],
        _step('green_cube', 'red_cube'),
        'off_target',
        'xy off by 4.0 cm',
        _scene_with(red_cube={'pixel': [140, 300], 'position': [0.40, 0.25, 0.09],
                              'top_z': 0.09}),
        [('green_cube', 'red_cube')],
    ),
    (
        'object fell over on target -> re-place then finish remaining',
        'put the yellow cylinder on the blue platform, then put the green cube on the cylinder',
        [Attempt(_step('yellow_cylinder', 'blue_platform'), 'failure', 'fell_over',
                 'object fell over (top surface changed shape)')],
        _step('yellow_cylinder', 'blue_platform'),
        'fell_over',
        'object fell over (top surface changed shape)',
        _scene_with(yellow_cylinder={'pixel': [145, 295], 'position': [0.41, 0.24, 0.03],
                                     'top_z': 0.03}),
        [('yellow_cylinder', 'blue_platform'), ('green_cube', 'yellow_cylinder')],
    ),
    (
        'static object never moved -> infeasible',
        'put the blue platform on the red cube',
        [Attempt(_step('blue_platform', 'red_cube'), 'failure', 'unknown',
                 'cannot pick static object')],
        _step('blue_platform', 'red_cube'),
        'unknown',
        'cannot pick static object',
        SCENE_3D,
        INFEASIBLE,
    ),
    (
        'tower step 1 done + step 2 failed -> steps 2 and 3 left',
        'build a tower on the platform: red cube first, then green cube, then the cylinder',
        [Attempt(_step('red_cube', 'blue_platform'), 'success'),
         Attempt(_step('green_cube', 'red_cube'), 'failure', 'dropped',
                 'object lost after grasp')],
        _step('green_cube', 'red_cube'),
        'dropped',
        'object lost after grasp',
        _scene_with(red_cube={'pixel': [140, 300], 'position': [0.40, 0.25, 0.09],
                              'top_z': 0.09}),
        [('green_cube', 'red_cube'), ('yellow_cylinder', 'green_cube')],
    ),
]


def steps_of(plan):
    return [(s['object'], s['target']) for s in plan.steps]


def _latency_summary(latencies):
    lat = sorted(latencies)
    return f'median latency {lat[len(lat) // 2]:.1f}s, max {lat[-1]:.1f}s'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen2.5vl:3b')
    parser.add_argument('--host', default='http://localhost:11434')
    parser.add_argument('--image', help='optional scene image (JPEG) to send with each request')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args()

    image = open(args.image, 'rb').read() if args.image else None
    planner = OllamaPlanner(host=args.host, model=args.model)

    passed_plan, plan_latencies = 0, []
    for command, expected in CASES:
        start = time.time()
        plan = planner.plan(command, SCENE, image)
        dt = time.time() - start
        plan_latencies.append(dt)
        got = steps_of(plan) if plan.feasible else INFEASIBLE
        ok = got == expected
        passed_plan += ok
        if args.verbose or not ok:
            print(f"{'PASS' if ok else 'FAIL'} [plan] {command!r} ({dt:.1f}s)\n"
                  f'     expected {expected}\n     got      {got}  reply={plan.reply!r}')

    passed_replan, replan_latencies = 0, []
    for name, command, history, failed_step, code, reason, scene, expected in REPLAN_CASES:
        start = time.time()
        plan = planner.replan(command, history, failed_step, code, reason, scene, image)
        dt = time.time() - start
        replan_latencies.append(dt)
        got = steps_of(plan) if plan.feasible else INFEASIBLE
        ok = got == expected
        passed_replan += ok
        if args.verbose or not ok:
            print(f"{'PASS' if ok else 'FAIL'} [replan] {name}: {command!r} ({dt:.1f}s)\n"
                  f'     expected {expected}\n     got      {got}  reply={plan.reply!r}')

    passed_table, table_latencies = 0, []
    for command, scene, mode, expected in TABLE_CASES:
        start = time.time()
        plan = planner.plan(command, scene, image)
        dt = time.time() - start
        table_latencies.append(dt)
        got = steps_of(plan) if plan.feasible else INFEASIBLE
        if mode == 'rejected_or_reordered':
            if not plan.feasible:
                ok = True
            else:
                _, err = order_for_clearance(plan.steps, scene)
                objs = [s['object'] for s in plan.steps]
                ok = (err is None and 'orange_cube' in objs and 'cyan_cube' in objs
                      and objs.index('orange_cube') < objs.index('cyan_cube'))
            exp_label = 'rejected or orange_cube before cyan_cube'
        else:
            ok = got == expected
            exp_label = repr(expected)
        passed_table += ok
        if args.verbose or not ok:
            print(f"{'PASS' if ok else 'FAIL'} [table] {command!r} ({dt:.1f}s)\n"
                  f'     expected {exp_label}\n     got      {got}  reply={plan.reply!r}')

    total_passed = passed_plan + passed_replan + passed_table
    total_cases = len(CASES) + len(REPLAN_CASES) + len(TABLE_CASES)
    print(f'\n{args.model} plan:   {passed_plan}/{len(CASES)} passed, '
          f'{_latency_summary(plan_latencies)}')
    print(f'{args.model} replan: {passed_replan}/{len(REPLAN_CASES)} passed, '
          f'{_latency_summary(replan_latencies)}')
    print(f'{args.model} table:  {passed_table}/{len(TABLE_CASES)} passed, '
          f'{_latency_summary(table_latencies)}')
    print(f'{args.model} total:  {total_passed}/{total_cases} passed')
    return 0 if total_passed == total_cases else 1


if __name__ == '__main__':
    sys.exit(main())
