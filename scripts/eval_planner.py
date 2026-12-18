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

from vla_brain.vlm_planner import OllamaPlanner  # noqa: E402

# The default simulation scene, as perception reports it (label -> pixel centroid).
SCENE = {
    'red_cube': [320, 300], 'green_cube': [320, 340], 'yellow_cylinder': [320, 260],
    'cup': [380, 280], 'blue_platform': [140, 300],
}
INFEASIBLE = None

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


def steps_of(plan):
    return [(s['object'], s['target']) for s in plan.steps]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen2.5vl:3b')
    parser.add_argument('--host', default='http://localhost:11434')
    parser.add_argument('--image', help='optional scene image (JPEG) to send with each request')
    parser.add_argument('-v', '--verbose', action='store_true')
    args = parser.parse_args()

    image = open(args.image, 'rb').read() if args.image else None
    planner = OllamaPlanner(host=args.host, model=args.model)
    passed, latencies = 0, []
    for command, expected in CASES:
        start = time.time()
        plan = planner.plan(command, SCENE, image)
        latencies.append(time.time() - start)
        got = steps_of(plan) if plan.feasible else INFEASIBLE
        ok = got == expected
        passed += ok
        if args.verbose or not ok:
            print(f"{'PASS' if ok else 'FAIL'} {command!r}\n"
                  f'     expected {expected}\n     got      {got}  reply={plan.reply!r}')
    lat = sorted(latencies)
    print(f'\n{args.model}: {passed}/{len(CASES)} passed, '
          f'median latency {lat[len(lat) // 2]:.1f}s, max {lat[-1]:.1f}s')
    return 0 if passed == len(CASES) else 1


if __name__ == '__main__':
    sys.exit(main())
