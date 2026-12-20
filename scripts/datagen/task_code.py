"""
Task code appended to observation.state for policies without language input (ACT, #22).

One-hot of the object to pick followed by one-hot of the target. The dataset converter
(to_lerobot.py --task-code) and the evaluator (eval_smolvla.py) share this definition, so
keep the order fixed: changing it invalidates every checkpoint trained with it.
"""

import numpy as np

TASK_OBJECTS = ('red_cube', 'green_cube', 'yellow_cylinder')
TASK_TARGETS = ('blue_platform', 'red_cube', 'green_cube')
TASK_CODE_DIM = len(TASK_OBJECTS) + len(TASK_TARGETS)
TASK_CODE_NAMES = (
    [f'task_object_{name}' for name in TASK_OBJECTS]
    + [f'task_target_{name}' for name in TASK_TARGETS]
)


def task_code(obj: str, tgt: str) -> np.ndarray:
    """Return the float32 one-hot task code for picking obj and placing it on tgt."""
    if obj not in TASK_OBJECTS:
        raise ValueError(f'Unknown task object {obj!r} (expected one of {TASK_OBJECTS})')
    if tgt not in TASK_TARGETS:
        raise ValueError(f'Unknown task target {tgt!r} (expected one of {TASK_TARGETS})')
    if obj == tgt:
        raise ValueError(f'Object and target must differ: {obj!r}')
    code = np.zeros(TASK_CODE_DIM, dtype=np.float32)
    code[TASK_OBJECTS.index(obj)] = 1.0
    code[len(TASK_OBJECTS) + TASK_TARGETS.index(tgt)] = 1.0
    return code
