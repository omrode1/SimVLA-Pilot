"""
Task code appended to observation.state for policies without language input (ACT, #22).

The code is where to pick and where to place: [object x, object y, target x, target y] in
metres (world frame), taken from the scene layout at episode start. In the ROS stack the same
numbers come from perception (the planner already has them for the scripted skill).

A one-hot (object, target) code was tried first and ACT ignored it: from the same frame all
five tasks gave the same trajectory, closing between the objects (#22).

The dataset converter (to_lerobot.py --task-code) and the evaluator (eval_smolvla.py) share
this definition; changing it invalidates every checkpoint trained with it.
"""

import numpy as np

TASK_CODE_NAMES = ('task_object_x', 'task_object_y', 'task_target_x', 'task_target_y')
TASK_CODE_DIM = len(TASK_CODE_NAMES)


def task_code(layout: list[dict], obj: str, tgt: str) -> np.ndarray:
    """Return float32 [obj_x, obj_y, tgt_x, tgt_y] from a scene layout (scene.random_layout)."""
    if obj == tgt:
        raise ValueError(f'Object and target must differ: {obj!r}')
    by_label = {entry['label']: entry for entry in layout}
    for label in (obj, tgt):
        if label not in by_label:
            raise ValueError(f'{label!r} is not in the layout ({sorted(by_label)})')
    return np.asarray(
        list(by_label[obj]['position'][:2]) + list(by_label[tgt]['position'][:2]),
        dtype=np.float32)
