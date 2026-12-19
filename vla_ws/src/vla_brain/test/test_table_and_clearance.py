"""Tests for table target, clearance ordering, and table spot selection (issue #17)."""

import json
import re

import numpy as np
import pytest
from std_msgs.msg import String

from vla_brain.llm_node import parse_command
from vla_brain.plan_executor import Attempt, PlanExecutor
from vla_brain.planner_node import (
    choose_table_xy,
    PLACE_FINGER_CLEARANCE,
    place_z,
    PlannerNode,
    TABLE_BASE_CLEARANCE,
    TABLE_MAX_RADIUS,
    TABLE_TARGET,
    TABLE_VERIFY_XY_TOL,
    TABLE_X_RANGE,
    TABLE_Y_RANGE,
)
from vla_brain.vlm_planner import (
    build_messages,
    build_replan_messages,
    build_schema,
    drop_completed_steps,
    EXAMPLES,
    find_ambiguity,
    infer_support,
    keyword_replan,
    OllamaPlanner,
    order_for_clearance,
    Plan,
    scene_labels,
    still_in_place,
    SYSTEM_PROMPT,
    validate_plan,
)

REAL_LABELS = {'red_cube', 'green_cube', 'yellow_cylinder', 'cup', 'blue_platform'}

STACK_SCENE = {
    'blue_platform': {'position': [0.50, 0.30, 0.04], 'top_z': 0.04, 'extent': [0.30, 0.30]},
    'red_cube': {'position': [0.50, 0.30, 0.09], 'top_z': 0.09, 'extent': [0.05, 0.05]},
    'cyan_cube': {'position': [0.50, 0.30, 0.14], 'top_z': 0.14, 'extent': [0.05, 0.05]},
    'orange_cube': {'position': [0.50, 0.30, 0.19], 'top_z': 0.19, 'extent': [0.05, 0.05]},
}


def step(obj, tgt='table'):
    return {'action': 'pick_and_place', 'object': obj, 'target': tgt}


def _det(x, y, top_z, ext=(0.05, 0.05)):
    return {
        'pixel': [320, 240],
        'position': [x, y, top_z],
        'top_z': top_z,
        'extent': list(ext),
    }


class FakeResponse:

    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {'message': {'content': self.content}}


class FakePub:

    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


# ------------------------------------------------------- table in vlm_planner

def test_table_in_schema_target_only_and_not_in_scene_labels():
    pickable, targets = scene_labels(STACK_SCENE)
    assert TABLE_TARGET not in pickable
    assert TABLE_TARGET not in targets
    schema = build_schema(pickable, targets)
    props = schema['properties']['steps']['items']['properties']
    assert TABLE_TARGET not in props['object']['enum']
    assert TABLE_TARGET in props['target']['enum']


def test_validate_plan_allows_table_target_and_rejects_table_object():
    ok = validate_plan(
        {'feasible': True, 'steps': [step('orange_cube', 'table')], 'reply': 'ok'},
        STACK_SCENE,
    )
    assert ok.feasible and ok.steps == [step('orange_cube', 'table')]

    bad = validate_plan(
        {'feasible': True, 'steps': [step('table', 'blue_platform')], 'reply': 'no'},
        STACK_SCENE,
    )
    assert not bad.feasible and bad.steps == []
    assert 'table cannot be picked up' in bad.reply


def test_find_ambiguity_ignores_table_target():
    assert find_ambiguity(
        'put the orange cube on the table', [step('orange_cube', 'table')], STACK_SCENE) is None


def test_prompt_examples_do_not_use_real_labels_and_describe_table():
    assert 'table' in SYSTEM_PROMPT
    assert 'stand up' in SYSTEM_PROMPT
    texts = [SYSTEM_PROMPT]
    step_labels = set()
    for req, ans, on_text in EXAMPLES:
        texts.extend([req, json.dumps(ans), on_text])
        for st in ans.get('steps', []):
            step_labels.add(st['object'])
            step_labels.add(st['target'])
    assert not (step_labels & REAL_LABELS)
    combined = ' '.join(texts)
    for label in REAL_LABELS - {'cup'}:
        assert not re.search(rf'\b{re.escape(label)}\b', combined), (
            f'real label {label!r} leaked into prompt/examples')


def test_plan_messages_include_on_line_only_when_stacked():
    stacked_msgs = build_messages('unstack the tower on the platform', STACK_SCENE)
    assert 'On: cyan_cube on red_cube, orange_cube on cyan_cube, red_cube on blue_platform' in (
        stacked_msgs[-1]['content'])

    flat_scene = {
        'red_cube': _det(0.50, -0.20, 0.05),
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
    }
    flat_msgs = build_messages('put the red cube on the platform', flat_scene)
    assert 'On:' not in flat_msgs[-1]['content']

    replan_msgs = build_replan_messages(
        'unstack', [], step('orange_cube', 'table'), 'dropped', 'lost', STACK_SCENE)
    # Replans get no On: line (it made qwen2.5vl:3b drop the last step of a tower replan).
    assert 'On:' not in replan_msgs[-1]['content']


# ------------------------------------------------ infer_support & clearance

def test_infer_support_3_high_stack_and_floating():
    support = infer_support(STACK_SCENE)
    assert support == {
        'red_cube': 'blue_platform',
        'cyan_cube': 'red_cube',
        'orange_cube': 'cyan_cube',
    }

    floating = {
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
        'orange_cube': _det(0.50, 0.30, 0.19),  # 10 cm air gap above platform
    }
    assert infer_support(floating) == {}

    tall_on_plat = {
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
        'cup': _det(0.50, 0.30, 0.13, (0.07, 0.07)),
    }
    assert infer_support(tall_on_plat, heights={'cup': 0.09}) == {'cup': 'blue_platform'}


def test_order_for_clearance_reorders_covered_picks_stably():
    # Live demo bug: cyan picked before orange, red picked last.
    wrong = [
        step('cyan_cube', 'table'),
        step('orange_cube', 'table'),
        step('red_cube', 'table'),
    ]
    ordered, err = order_for_clearance(wrong, STACK_SCENE)
    assert err is None
    assert ordered == [
        step('orange_cube', 'table'),
        step('cyan_cube', 'table'),
        step('red_cube', 'table'),
    ]

    # Completely inverted bottom-up order.
    bottom_up = [
        step('red_cube', 'table'),
        step('cyan_cube', 'table'),
        step('orange_cube', 'table'),
    ]
    ordered2, err2 = order_for_clearance(bottom_up, STACK_SCENE)
    assert err2 is None
    assert ordered2 == [
        step('orange_cube', 'table'),
        step('cyan_cube', 'table'),
        step('red_cube', 'table'),
    ]


def test_order_for_clearance_rejects_unmoved_blocker():
    # Unstacking to the table: the blocker is moved to the table first (the 3B model
    # leaves out the top of a tower).
    steps, err = order_for_clearance([step('cyan_cube', 'table')], STACK_SCENE)
    assert err is None
    assert steps == [step('orange_cube', 'table'), step('cyan_cube', 'table')]
    steps_all, err_all = order_for_clearance(
        [step('cyan_cube', 'table'), step('red_cube', 'table')], STACK_SCENE)
    assert err_all is None
    assert steps_all == [step('orange_cube', 'table'), step('cyan_cube', 'table'),
                         step('red_cube', 'table')]

    # A covered pick to anywhere else is rejected.
    scene0 = dict(STACK_SCENE, green_cube=_det(0.40, -0.20, 0.05))
    steps0, err0 = order_for_clearance([step('cyan_cube', 'green_cube')], scene0)
    assert steps0 is None
    assert err0 == 'orange_cube is on top of cyan_cube; move it first'

    # Target covered by orange_cube.
    scene = dict(STACK_SCENE, green_cube=_det(0.40, -0.20, 0.05))
    steps2, err2 = order_for_clearance([step('green_cube', 'cyan_cube')], scene)
    assert steps2 is None
    assert err2 == 'orange_cube is on top of cyan_cube; move it first'

    # Reordered when a later step clears the target.
    steps3, err3 = order_for_clearance(
        [step('green_cube', 'cyan_cube'), step('orange_cube', 'table')], scene)
    assert err3 is None
    assert steps3 == [step('orange_cube', 'table'), step('green_cube', 'cyan_cube')]


def test_order_for_clearance_handles_platform_table_and_cycles():
    scene = dict(STACK_SCENE, green_cube=_det(0.40, -0.20, 0.05))
    # Placing onto blue_platform is allowed even when red_cube is already on it.
    ordered, err = order_for_clearance([step('green_cube', 'blue_platform')], scene)
    assert err is None and ordered == [step('green_cube', 'blue_platform')]

    # Re-placing orange_cube onto cyan_cube (e.g. fell_over replan) is allowed.
    ordered2, err2 = order_for_clearance([step('orange_cube', 'cyan_cube')], STACK_SCENE)
    assert err2 is None and ordered2 == [step('orange_cube', 'cyan_cube')]

    # Swap: cyan to the table, then orange back onto cyan. Moving 'orange onto cyan'
    # earlier would not clear cyan (it ended 'done' with orange on the table).
    swap = [step('cyan_cube', 'table'), step('orange_cube', 'cyan_cube')]
    steps_c, err_c = order_for_clearance(swap, STACK_SCENE)
    assert err_c is None
    assert steps_c == [step('orange_cube', 'table'), step('cyan_cube', 'table'),
                       step('orange_cube', 'cyan_cube')]

    # Covered pick to a non-table target whose blocker only moves onto it: rejected.
    scene2 = dict(STACK_SCENE, green_cube=_det(0.40, -0.20, 0.05))
    steps_r, err_r = order_for_clearance(
        [step('cyan_cube', 'green_cube'), step('orange_cube', 'cyan_cube')], scene2)
    assert steps_r is None and err_r is not None


def test_validate_plan_and_ollama_replan_enforce_clearance(monkeypatch):
    # Wrong order gets automatically reordered by validate_plan.
    plan = validate_plan(
        {'feasible': True,
         'steps': [step('cyan_cube', 'table'), step('orange_cube', 'table'),
                   step('red_cube', 'table')],
         'reply': 'unstacking'},
        STACK_SCENE,
    )
    assert plan.feasible
    assert [(s['object'], s['target']) for s in plan.steps] == [
        ('orange_cube', 'table'), ('cyan_cube', 'table'), ('red_cube', 'table')]

    # Missing blocker move when unstacking to the table: inserted, and the reply says so.
    fixed = validate_plan(
        {'feasible': True, 'steps': [step('cyan_cube', 'table')], 'reply': 'ok'},
        STACK_SCENE,
    )
    assert fixed.feasible
    assert fixed.steps == [step('orange_cube', 'table'), step('cyan_cube', 'table')]
    assert 'first moving orange_cube to the table' in fixed.reply

    # Covered pick onto another object is rejected.
    scene_g = dict(STACK_SCENE, green_cube=_det(0.40, -0.20, 0.05))
    bad = validate_plan(
        {'feasible': True, 'steps': [step('cyan_cube', 'green_cube')], 'reply': 'ok'},
        scene_g,
    )
    assert not bad.feasible
    assert 'orange_cube is on top of cyan_cube; move it first' in bad.reply

    # OllamaPlanner.replan clears a covered pick to the table the same way.
    monkeypatch.setattr(
        'vla_brain.vlm_planner.requests.post',
        lambda *a, **k: FakeResponse(json.dumps({
            'feasible': True,
            'steps': [step('cyan_cube', 'table')],
            'reply': 'trying cyan',
        })))
    replan = OllamaPlanner().replan(
        'unstack', [], step('cyan_cube', 'table'), 'grasp_empty', 'missed', STACK_SCENE)
    assert replan.feasible
    # The command is 'unstack', so the whole stack goes to the table, top-down.
    assert replan.steps == [step('orange_cube', 'table'), step('cyan_cube', 'table'),
                            step('red_cube', 'table')]


def test_keyword_replan_allows_table_and_reorders():
    steps = [
        step('cyan_cube', 'table'),
        step('orange_cube', 'table'),
        step('red_cube', 'table'),
    ]
    ex = PlanExecutor('unstack', steps)
    ex.start()
    ex.on_result('failure', 'fell_over')
    out = keyword_replan(ex, STACK_SCENE)
    assert out == [
        step('orange_cube', 'table'),
        step('cyan_cube', 'table'),
        step('red_cube', 'table'),
    ]

    # Single covered step to the table: the blocker goes to the table first.
    ex_tab = PlanExecutor('move cyan', [step('cyan_cube', 'table')])
    ex_tab.start()
    ex_tab.on_result('failure', 'grasp_empty')
    assert keyword_replan(ex_tab, STACK_SCENE) == [
        step('orange_cube', 'table'), step('cyan_cube', 'table')]

    # Covered step onto another object cannot be cleared -> returns None.
    scene_g = dict(STACK_SCENE, green_cube=_det(0.40, -0.20, 0.05))
    ex_bad = PlanExecutor('move cyan', [step('cyan_cube', 'green_cube')])
    ex_bad.start()
    ex_bad.on_result('failure', 'grasp_empty')
    assert keyword_replan(ex_bad, scene_g) is None


def test_still_in_place_and_drop_completed_steps_for_table():
    scene = {
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
        'orange_cube': _det(0.50, -0.05, 0.05),   # moved to floor
        'cyan_cube': _det(0.50, 0.30, 0.14),      # still on red
        'red_cube': _det(0.50, 0.30, 0.09),       # still on platform
    }
    assert still_in_place('orange_cube', 'table', scene) is True
    assert still_in_place('cyan_cube', 'table', scene) is False
    plan = Plan(True, [step('orange_cube', 'table'), step('cyan_cube', 'table')])
    hist = [Attempt(step('orange_cube', 'table'), 'success')]
    out = drop_completed_steps(plan, hist, scene)
    assert out.steps == [step('cyan_cube', 'table')]


# -------------------------------------------------------------- keyword parser

@pytest.mark.parametrize('command,expected', [
    ('put the red cube on the table',
     {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'table'}),
    ('place the green cube onto the table',
     {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'table'}),
    ('take the yellow cylinder off the blue platform',
     {'action': 'pick_and_place', 'object': 'yellow_cylinder', 'target': 'table'}),
    ('take the green cube off the red cube',
     {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'table'}),
    ('unstack the red cube off the blue platform',
     {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'table'}),
    ('pick the red cube and place it on the table',
     {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'table'}),
])
def test_parse_command_table_phrases(command, expected):
    assert parse_command(command) == expected


# ------------------------------------------------------------- choose_table_xy

def test_choose_table_xy_inside_bounds_and_avoids_obstacles():
    dets = {
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
        'orange_cube': _det(0.50, 0.30, 0.19),
        'cup': _det(0.50, -0.02, 0.09, (0.07, 0.07)),
    }
    xy = choose_table_xy([0.50, 0.30], [0.05, 0.05], dets, exclude=('orange_cube',))
    assert xy is not None
    x, y = xy
    assert TABLE_X_RANGE[0] <= x <= TABLE_X_RANGE[1]
    assert TABLE_Y_RANGE[0] <= y <= TABLE_Y_RANGE[1]
    r_base = np.hypot(x, y)
    assert TABLE_BASE_CLEARANCE <= r_base <= TABLE_MAX_RADIUS
    # Must stay clear of cup (radius 0.035) by >= cube_r (0.025) + finger clearance.
    dist_cup = np.hypot(x - 0.50, y - (-0.02))
    assert dist_cup >= 0.035 + 0.025 + PLACE_FINGER_CLEARANCE - 1e-6


def test_choose_table_xy_avoids_platform_overlapping_workspace():
    dets = {'blue_platform': _det(0.50, -0.10, 0.04, (0.30, 0.30))}
    xy = choose_table_xy([0.50, -0.10], [0.05, 0.05], dets, exclude=('red_cube',))
    assert xy is not None
    x, y = xy
    # Platform covers y in [-0.25, 0.05], x in [0.35, 0.65].
    assert abs(y - (-0.10)) > 0.15 + 0.025


def test_choose_table_xy_returns_none_when_completely_covered():
    dets = {'blue_platform': _det(0.50, -0.15, 0.04, (0.50, 0.50))}
    assert choose_table_xy([0.50, -0.15], [0.05, 0.05], dets, exclude=('red_cube',)) is None


def test_choose_table_xy_avoids_unlabelled_depth_obstacle():
    from vla_perception import camera_model
    depth = np.full((camera_model.HEIGHT, camera_model.WIDTH), 5.0, dtype=np.float32)
    # Paint an unlabelled tall obstacle (e.g. white cup) at [0.50, -0.11, 0.09].
    u0, v0 = camera_model.project([0.50, -0.11, 0.09])
    depth_val = float(np.dot(
        np.array([0.50, -0.11, 0.09]) - camera_model.camera_position(),
        camera_model.camera_forward()))
    ui, vi = int(round(u0)), int(round(v0))
    depth[vi - 12:vi + 12, ui - 12:ui + 12] = depth_val
    xy = choose_table_xy([0.50, 0.30], [0.05, 0.05], {}, depth_image=depth, place_target_z=0.03)
    assert xy is not None
    # Hand housing along Y reaches 0.108 m; must move sideways away from [0.50, -0.02].
    assert abs(xy[0] - 0.50) > 0.036 or abs(xy[1] - (-0.11)) > 0.108


# --------------------------------------------------- PlannerNode table target

@pytest.fixture
def planner_node(ros_context, monkeypatch):
    node = PlannerNode()
    monkeypatch.setattr(node, 'status_pub', FakePub())
    monkeypatch.setattr(node, 'joint_pub', FakePub())
    yield node
    node.destroy_node()


def _last_status(node):
    return json.loads(node.status_pub.msgs[-1].data)


def test_planner_node_locate_and_verify_table(planner_node):
    node = planner_node
    # First seen on floor so real height (0.05) is recorded.
    node.first_heights['orange_cube'] = 0.05
    node.first_extents['orange_cube'] = [0.05, 0.05]

    node.task_callback(String(data=json.dumps(step('orange_cube', 'table'))))
    assert node.state == 'LOCATING'
    node.locate({
        'orange_cube': _det(0.50, 0.30, 0.19),
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
    })
    assert node.state == 'MOVING_TO_PICK'
    assert node.target_pos[2] == 0.0
    assert node.place_xy == node.target_pos[:2]
    assert node.target_info['source'] == 'table'
    assert np.isclose(node.arm_target_position('place')[2], place_z(0.0, 0.05))

    # Successful verify at chosen spot on the floor.
    node.set_state('VERIFYING')
    cx, cy = node.place_xy
    node.verify({'orange_cube': _det(cx + 0.01, cy - 0.01, 0.05)})
    st = _last_status(node)
    assert st['result'] == 'success'

    # Failure verify when off target by more than TABLE_VERIFY_XY_TOL.
    node.task_callback(String(data=json.dumps(step('orange_cube', 'table'))))
    node.locate({
        'orange_cube': _det(0.50, 0.30, 0.19),
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
    })
    node.set_state('VERIFYING')
    cx, cy = node.place_xy
    node.verify({'orange_cube': _det(cx + TABLE_VERIFY_XY_TOL + 0.02, cy, 0.05)})
    st_off = _last_status(node)
    assert st_off['result'] == 'failure' and st_off['reason_code'] == 'off_target'

    # Failure verify when still raised off the floor (wrong height).
    node.task_callback(String(data=json.dumps(step('orange_cube', 'table'))))
    node.locate({
        'orange_cube': _det(0.50, 0.30, 0.19),
        'blue_platform': _det(0.50, 0.30, 0.04, (0.30, 0.30)),
    })
    node.set_state('VERIFYING')
    cx, cy = node.place_xy
    node.verify({'orange_cube': _det(cx, cy, 0.09)})
    st_z = _last_status(node)
    assert st_z['result'] == 'failure' and st_z['reason_code'] == 'wrong_height'


def test_unstack_steps_is_deterministic_and_top_down():
    from vla_brain.vlm_planner import unstack_steps
    top_down = [step('orange_cube', 'table'), step('cyan_cube', 'table'),
                step('red_cube', 'table')]
    # The live-demo command and the eval phrasing.
    assert unstack_steps('unstack orange cyan and red off the blue platform',
                         STACK_SCENE) == top_down
    assert unstack_steps('unstack the tower on the platform', STACK_SCENE) == top_down
    assert unstack_steps('take the cubes off the platform', STACK_SCENE) == top_down
    # Only the named object (its blocker is added later by order_for_clearance).
    assert unstack_steps('take the orange cube off', STACK_SCENE) == [
        step('orange_cube', 'table')]
    # Not an unstack request.
    assert unstack_steps('put the orange cube on the platform', STACK_SCENE) is None
    assert unstack_steps('take the orange cube off the cyan cube and put it on the platform',
                         STACK_SCENE) is None
    assert unstack_steps('unstack everything', {'blue_platform': STACK_SCENE['blue_platform']}) \
        is None

    # validate_plan overrides the model's tower rebuild (the #17 demo bug).
    rebuild = {'feasible': True, 'reply': 'Unstacking the tower.',
               'steps': [step('cyan_cube', 'blue_platform'), step('orange_cube', 'cyan_cube'),
                         step('red_cube', 'orange_cube')]}
    plan = validate_plan(rebuild, STACK_SCENE, command='unstack the tower on the platform')
    assert plan.feasible and plan.steps == top_down
    assert 'table' in plan.reply
