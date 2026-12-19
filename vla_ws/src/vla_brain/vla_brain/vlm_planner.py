"""
VLM task planner: natural-language request + scene -> validated list of skill steps.

ROS-free so it can be unit-tested and evaluated offline. Talks to a local model
served by Ollama (https://ollama.com) through its /api/chat endpoint, and uses
Ollama structured outputs (a JSON schema) so the model can only name objects
that perception currently sees.
"""

import base64
from dataclasses import dataclass, field
import json
import re

import requests

SKILLS = ['pick_and_place']
# Labels perception can report that the robot must never try to pick up.
STATIC_LABELS = {'blue_platform'}
# Pseudo-target label meaning a free spot on the table surface (never pickable).
TABLE_TARGET = 'table'
MAX_STEPS = 6

# Parameters for inferring on(A, B) from 3D detections (clearance check).
DEFAULT_OBJECT_HEIGHT = 0.05  # m; assumed height for stacked objects without known heights
ON_MIN_XY_TOL = 0.03          # m; minimum half-extent fallback when target extent is unknown
ON_MIN_DZ = 0.015             # m; A's top must sit at least this far above B's top
ON_Z_TOL = 0.015              # m; allowed gap between A's bottom and B's top

SYSTEM_PROMPT = """You are the task planner for a robot arm working on a tabletop.
The robot has exactly one skill: pick_and_place(object, target), which picks up one
object and puts it on top of the target.

You get the list of objects the camera sees right now (and maybe the camera image).
Objects marked (static) can be a target but can never be picked up.
table = put it down on a free spot of the table (always allowed as a target, never an object).
If an On: line is given, it lists which object is currently resting on which support.
Map the user's words to these labels: a colour or a shape word is enough when only
one listed object matches it ("the cylinder", "the red one", "the platform").

Decide:
- feasible=true when the request can be done as a sequence of pick_and_place steps on
  listed objects (or target table). List the steps in execution order.
  For building a tower / stacking A then B then C: put A on the base, B on A, C on B
  (each object goes on top of the previous object, not all on the base).
  For unstacking / taking objects off a support: list EVERY object in the stack in
  top-down order (top object first), and every target MUST be table (never the support
  it is sitting on).
  "All objects" means every object that can be picked up.
- feasible=false with no steps when the request needs another skill (stand up, push,
  slide, pouring, opening, cooking, cleaning...), or names an object not in the list.
  Never substitute table for push/slide/left/right.
- feasible=false with no steps when a word matches several listed objects; ask which
  one in reply.
reply is one short sentence for the user."""

# Few-shot examples use a different scene so the model learns the pattern, not the labels.
EXAMPLE_OBJECTS = 'green_box, orange_box, purple_ball, white_cup, wooden_tray (static)'
EXAMPLES = [
    ('put the ball on the tray',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'}],
      'reply': 'Putting the purple ball on the wooden tray.'},
     ''),
    ('stack the cup on the orange box, then put the ball on the cup',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'white_cup', 'target': 'orange_box'},
                {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'white_cup'}],
      'reply': 'Stacking the white cup on the orange box, then the ball on the cup.'},
     ''),
    ('build a tower on the tray: green box first, then orange box, then the ball',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'green_box', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'orange_box', 'target': 'green_box'},
                {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'orange_box'}],
      'reply': 'Building the tower: green box on tray, orange box on green, ball on orange.'},
     ''),
    ('clear the table: everything goes on the tray',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'green_box', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'orange_box', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'white_cup', 'target': 'wooden_tray'}],
      'reply': 'Moving all four objects onto the wooden tray.'},
     ''),
    ('unstack the tower on the tray',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'table'},
                {'action': 'pick_and_place', 'object': 'orange_box', 'target': 'table'},
                {'action': 'pick_and_place', 'object': 'green_box', 'target': 'table'}],
      'reply': 'Putting purple ball, orange box, and green box on the table from top to bottom.'},
     'green_box on wooden_tray, orange_box on green_box, purple_ball on orange_box'),
    ('take the white cup off the wooden tray',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'white_cup', 'target': 'table'}],
      'reply': 'Taking the white cup off the wooden tray onto the table.'},
     'white_cup on wooden_tray'),
    ('put the box on the tray',
     {'feasible': False, 'steps': [],
      'reply': 'Which box do you mean: the green box or the orange box?'},
     ''),
    ('put the wooden tray on the ball',
     {'feasible': False, 'steps': [],
      'reply': 'The wooden tray is fixed in place, so I cannot pick it up.'},
     ''),
    ('push the green box to the left',
     {'feasible': False, 'steps': [],
      'reply': 'I can only pick and place objects, so I cannot push the green box.'},
     ''),
    ('stand up the white cup',
     {'feasible': False, 'steps': [],
      'reply': 'I can only pick and place objects, so I cannot stand up the cup.'},
     ''),
    ('fill the cup with water',
     {'feasible': False, 'steps': [],
      'reply': 'I can only pick and place objects, so I cannot fill the cup.'},
     ''),
    ('put the banana on the tray',
     {'feasible': False, 'steps': [],
      'reply': 'I do not see a banana on the table.'},
     ''),
]

REPLAN_SYSTEM_PROMPT = """You are the task planner for a robot arm working on a tabletop.
The robot has exactly one skill: pick_and_place(object, target), which picks up one
object and puts it on top of the target.

You are replanning after a step failed during execution.
You receive:
- Objects: the exact list of objects the camera sees right now. Objects marked
  (static) can be a target but can never be picked up.
  table = put it down on a free spot of the table (always allowed as a target, never an object).
- Poses: current 3D positions and top heights (top_z) of those objects (and maybe the
  camera image).
- On (when shown): which object is currently resting on which support.
- Original request: what the user originally asked for.
- Completed steps: steps that already succeeded (do not repeat them unless Poses shows
  the object is no longer on its target).
- History: earlier attempts and outcomes.
- Failed step: the step that just failed and why.

Decide:
- feasible=true whenever the object and target needed for the remaining work ARE
  listed in Objects (or target is table), even if an earlier attempt dropped, missed,
  or tipped an object.
  List ALL remaining pick_and_place steps needed to finish Original request: the failed
  step (if still needed) followed by any later uncompleted steps in execution order.
  Move objects off a stack top-down (top object first).
- feasible=false with no steps ONLY when a needed object or target is NOT listed in
  Objects, when asked to pick up a (static) object, or when another skill is needed
  (stand up, push, open, pour, ...).
reply is one short sentence for the user."""

REPLAN_EXAMPLES = [
    (
        'put the purple ball on the tray',
        [{'step': {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'},
          'result': 'failure', 'reason_code': 'dropped',
          'reason': 'object lost after grasp'}],
        {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'},
        'dropped',
        'object lost after grasp',
        'green_box, orange_box, purple_ball, wooden_tray (static)',
        'green_box (0.50, 0.15, top_z=0.05), orange_box (0.50, -0.10, top_z=0.05), '
        'purple_ball (0.48, -0.05, top_z=0.05), wooden_tray (0.40, 0.25, top_z=0.04)',
        {'feasible': True,
         'steps': [{'action': 'pick_and_place', 'object': 'purple_ball',
                    'target': 'wooden_tray'}],
         'reply': 'Both are visible, so retrying placing the purple ball on the wooden tray.'},
    ),
    (
        'put the purple ball on the tray',
        [{'step': {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'},
          'result': 'failure', 'reason_code': 'not_found',
          'reason': 'object not visible'}],
        {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'},
        'not_found',
        'object not visible',
        'green_box, orange_box, wooden_tray (static)',
        'green_box (0.50, 0.15, top_z=0.05), orange_box (0.50, -0.10, top_z=0.05), '
        'wooden_tray (0.40, 0.25, top_z=0.04)',
        {'feasible': False, 'steps': [],
         'reply': 'I do not see the purple ball in Objects.'},
    ),
    (
        'stack the orange box on the tray, then put the purple ball on the orange box',
        [{'step': {'action': 'pick_and_place', 'object': 'orange_box', 'target': 'wooden_tray'},
          'result': 'success'},
         {'step': {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'orange_box'},
          'result': 'failure', 'reason_code': 'off_target',
          'reason': 'xy off by 3.5 cm'}],
        {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'orange_box'},
        'off_target',
        'xy off by 3.5 cm',
        'green_box, orange_box, purple_ball, white_mug, wooden_tray (static)',
        'green_box (0.50, 0.15, top_z=0.05), orange_box (0.40, 0.25, top_z=0.09), '
        'purple_ball (0.48, -0.05, top_z=0.05), white_mug (0.55, -0.15, top_z=0.08), '
        'wooden_tray (0.40, 0.25, top_z=0.04)',
        {'feasible': True,
         'steps': [{'action': 'pick_and_place', 'object': 'purple_ball',
                    'target': 'orange_box'}],
         'reply': 'Orange box is on the tray; placing the purple ball on the orange box.'},
    ),
    (
        'put the green box on the tray, then put the white mug on the green box',
        [{'step': {'action': 'pick_and_place', 'object': 'green_box', 'target': 'wooden_tray'},
          'result': 'failure', 'reason_code': 'fell_over',
          'reason': 'object fell over (top surface changed shape)'}],
        {'action': 'pick_and_place', 'object': 'green_box', 'target': 'wooden_tray'},
        'fell_over',
        'object fell over (top surface changed shape)',
        'green_box, orange_box, white_mug, wooden_tray (static)',
        'green_box (0.42, 0.20, top_z=0.05), orange_box (0.50, -0.10, top_z=0.05), '
        'white_mug (0.55, -0.15, top_z=0.08), wooden_tray (0.40, 0.25, top_z=0.04)',
        {'feasible': True,
         'steps': [{'action': 'pick_and_place', 'object': 'green_box',
                    'target': 'wooden_tray'},
                   {'action': 'pick_and_place', 'object': 'white_mug',
                    'target': 'green_box'}],
         'reply': 'Re-placing the green box on the wooden tray, then stacking the white mug.'},
    ),
]


@dataclass
class Plan:
    feasible: bool
    steps: list = field(default_factory=list)
    reply: str = ''
    source: str = 'vlm'


def scene_labels(detections):
    """Split detection labels into (pickable, all targets)."""
    labels = sorted(detections)
    pickable = [lbl for lbl in labels if lbl not in STATIC_LABELS]
    return pickable, labels


def describe_poses(detections):
    """Format 3D positions/heights (or 2D pixel fallback) for visible detections."""
    parts = []
    for label in sorted(detections):
        det = detections[label]
        if isinstance(det, dict):
            pos = det.get('position')
            top_z = det.get('top_z')
            pixel = det.get('pixel')
            if pos is not None and len(pos) >= 3:
                z = float(top_z) if top_z is not None else float(pos[2])
                parts.append(
                    f'{label} ({float(pos[0]):.2f}, {float(pos[1]):.2f}, top_z={z:.2f})')
            elif top_z is not None:
                parts.append(f'{label} (top_z={float(top_z):.2f})')
            elif pixel is not None and len(pixel) >= 2:
                parts.append(f'{label} (pixel=[{float(pixel[0]):.0f}, {float(pixel[1]):.0f}])')
            else:
                parts.append(label)
        elif isinstance(det, (list, tuple)) and len(det) >= 2:
            parts.append(f'{label} (pixel=[{float(det[0]):.0f}, {float(det[1]):.0f}])')
        else:
            parts.append(label)
    return ', '.join(parts)


def describe_scene(detections):
    parts = []
    for label in sorted(detections):
        parts.append(f'{label} (static)' if label in STATIC_LABELS else label)
    return ', '.join(parts)


def build_schema(pickable, targets):
    """JSON schema that restricts the model's output to labels in the scene plus table."""
    target_enum = list(targets)
    if TABLE_TARGET not in target_enum:
        target_enum.append(TABLE_TARGET)
    step = {
        'type': 'object',
        'properties': {
            'action': {'type': 'string', 'enum': SKILLS},
            # All visible labels, not just pickable ones: a grammar that cannot express
            # the user's request makes the model silently substitute another object.
            # validate_plan() rejects static objects with an explanation instead.
            'object': {'type': 'string', 'enum': targets or ['none']},
            'target': {'type': 'string', 'enum': target_enum},
        },
        'required': ['action', 'object', 'target'],
    }
    # Property order matters: the model decides feasibility before writing steps.
    return {
        'type': 'object',
        'properties': {
            'feasible': {'type': 'boolean'},
            'steps': {'type': 'array', 'items': step, 'maxItems': MAX_STEPS},
            'reply': {'type': 'string'},
        },
        'required': ['feasible', 'steps', 'reply'],
    }


def _format_step(step):
    if not step:
        return 'none'
    action = step.get('action', 'pick_and_place')
    return f'{action}({step.get("object")}, {step.get("target")})'


def _attempt_fields(entry):
    if isinstance(entry, dict):
        step = entry.get('step') or entry
        return (step, entry.get('result'), entry.get('reason_code'), entry.get('reason'))
    return (entry.step, entry.result, entry.reason_code, entry.reason)


def _is_xy_over(obj_det, tgt_det):
    """Return True if obj_det's xy centre lies inside tgt_det's top face."""
    ext = tgt_det.get('extent')
    tol_x = max(float(ext[0]) / 2.0, ON_MIN_XY_TOL) if ext and len(ext) >= 2 else ON_MIN_XY_TOL
    tol_y = max(float(ext[1]) / 2.0, ON_MIN_XY_TOL) if ext and len(ext) >= 2 else ON_MIN_XY_TOL
    dx = abs(float(obj_det['position'][0]) - float(tgt_det['position'][0]))
    dy = abs(float(obj_det['position'][1]) - float(tgt_det['position'][1]))
    return dx <= tol_x and dy <= tol_y


def infer_support(detections, heights=None):
    """
    Infer on(A, B) support relations from 3D detections as {obj: support_label}.

    For each 3D detection A, finds the highest 3D detection B strictly below A whose
    top face contains A's xy centre. Checks that A's bottom (top_z - height) is within
    ON_Z_TOL of B's top.

    Height assumption: when `heights` does not provide A's height, objects standing
    above another detection are assumed to have DEFAULT_OBJECT_HEIGHT (0.05 m, which
    matches all standard cubes and cylinders). Objects standing directly on the floor
    have no support below them and are omitted from the returned mapping.
    """
    items = {}
    for label, det in detections.items():
        if not isinstance(det, dict):
            continue
        pos = det.get('position')
        if pos is None or len(pos) < 3:
            continue
        top_z = det.get('top_z')
        items[label] = {
            'position': pos,
            'top_z': float(top_z) if top_z is not None else float(pos[2]),
            'extent': det.get('extent'),
        }

    support = {}
    for obj, o in items.items():
        o_top = o['top_z']
        best_tgt, best_top = None, -float('inf')
        for tgt, t in items.items():
            if tgt == obj:
                continue
            t_top = t['top_z']
            if t_top >= o_top - ON_MIN_DZ:
                continue
            if _is_xy_over(o, t) and t_top > best_top:
                best_tgt, best_top = tgt, t_top
        if best_tgt is None:
            continue
        height = float(heights[obj]) if heights and obj in heights else DEFAULT_OBJECT_HEIGHT
        obj_bottom = o_top - height
        if abs(obj_bottom - best_top) <= ON_Z_TOL:
            support[obj] = best_tgt
    return support


def describe_support(detections, heights=None):
    """Format inferred on(A, B) relations as a concise prompt string."""
    support = infer_support(detections, heights=heights)
    if not support:
        return ''
    return ', '.join(f'{obj} on {tgt}' for obj, tgt in sorted(support.items()))


def _blocker_of(label, on_map, ignore=None):
    """Return the first object resting directly on label (excluding ignore), or None."""
    for obj in sorted(on_map):
        if obj == ignore:
            continue
        if on_map[obj] == label:
            return obj
    return None


def order_for_clearance(steps, detections, heights=None):
    """
    Validate and stably reorder steps so no covered object is picked or placed onto.

    Simulates the plan step by step on the symbolic on(A, B) state derived from 3D
    detections:
    - The picked object must have nothing resting on it.
    - A target other than STATIC_LABELS and TABLE_TARGET must have nothing resting on it
      (ignoring the picked object itself so re-placing in place stays allowed).

    If a step is blocked and a later step in the same plan moves the blocking object,
    that later step is moved earlier (stable reorder). If the blocked step puts its object
    on the table (unstacking) and the plan never moves the blocker, a step moving the
    blocker to the table is inserted first (the 3B model tends to leave out the top of a
    tower). Returns (steps, None) on success, or (None, error_message) when a blocker is
    never moved, the plan would exceed MAX_STEPS, or ordering cycles.
    """
    if not steps:
        return [], None
    work = [dict(st) for st in steps]
    initial_on = infer_support(detections, heights=heights)
    seen_orders = set()

    while True:
        order_key = tuple((s.get('object'), s.get('target')) for s in work)
        if order_key in seen_orders:
            return None, 'plan has a circular stacking dependency'
        seen_orders.add(order_key)

        on_map = dict(initial_on)
        reordered = False
        for i, st in enumerate(work):
            obj = st.get('object')
            tgt = st.get('target')

            blocker = _blocker_of(obj, on_map)
            subject = obj
            if blocker is None and tgt not in STATIC_LABELS and tgt != TABLE_TARGET:
                blocker = _blocker_of(tgt, on_map, ignore=obj)
                subject = tgt

            if blocker is not None:
                # Only a later step that takes the blocker somewhere else clears the way
                # (moving it onto the very object it blocks would not).
                move_idx = next(
                    (j for j in range(i + 1, len(work))
                     if work[j].get('object') == blocker and work[j].get('target') != subject),
                    None)
                if move_idx is not None:
                    work.insert(i, work.pop(move_idx))
                elif (subject == obj and tgt == TABLE_TARGET
                        and blocker not in STATIC_LABELS and len(work) < MAX_STEPS):
                    work.insert(i, {'action': 'pick_and_place', 'object': blocker,
                                    'target': TABLE_TARGET})
                else:
                    return None, f'{blocker} is on top of {subject}; move it first'
                reordered = True
                break

            if tgt == TABLE_TARGET:
                on_map.pop(obj, None)
            else:
                on_map[obj] = tgt

        if not reordered:
            return work, None


def _format_replan_prompt(command, history, failed_step, reason_code, reason,
                          objects_text, poses_text, on_text=''):
    completed = []
    history_parts = []
    for i, entry in enumerate(history or [], start=1):
        step, result, code, rsn = _attempt_fields(entry)
        step_str = _format_step(step)
        if result == 'success':
            completed.append(step_str)
        detail = ': '.join(x for x in (code, rsn) if x)
        suffix = f' ({detail})' if detail else ''
        history_parts.append(f'{i}. {step_str} -> {result}{suffix}')

    code = reason_code or 'unknown'
    failure_detail = f'{code}: {reason}' if reason else code
    on_line = f'On: {on_text}\n' if on_text else ''
    return (
        f'Objects: {objects_text}\n'
        f'Poses: {poses_text}\n'
        f'{on_line}'
        f'Original request: {command}\n'
        f'Completed steps: {", ".join(completed) if completed else "none"}\n'
        f'History: {"; ".join(history_parts) if history_parts else "none"}\n'
        f'Failed step: {_format_step(failed_step)} ({failure_detail})'
    )


def build_replan_messages(command, history, failed_step, reason_code, reason,
                          detections, image_jpeg=None):
    """Build Ollama chat messages to replan the remaining task from the current scene."""
    messages = [{'role': 'system', 'content': REPLAN_SYSTEM_PROMPT}]
    for req, hist, f_step, r_code, rsn, obj_text, pos_text, answer in REPLAN_EXAMPLES:
        messages.append({
            'role': 'user',
            'content': _format_replan_prompt(
                req, hist, f_step, r_code, rsn, obj_text, pos_text),
        })
        messages.append({'role': 'assistant', 'content': json.dumps(answer)})
    user = {
        'role': 'user',
        'content': _format_replan_prompt(
            command, history, failed_step, reason_code, reason,
            describe_scene(detections), describe_poses(detections),
            on_text=describe_support(detections)),
    }
    if image_jpeg is not None:
        user['images'] = [base64.b64encode(image_jpeg).decode('ascii')]
    messages.append(user)
    return messages


def keyword_replan(executor, detections):
    """
    Re-issue all remaining steps if every one is still feasible, else None.

    All or nothing: dropping an infeasible step and running the rest would let the
    executor report 'done' for a task that was only partly carried out.
    """
    pickable, targets = scene_labels(detections)
    pickable_set = set(pickable)
    target_set = set(targets) | {TABLE_TARGET}
    kept = []
    for step in executor.remaining_steps:
        obj = step.get('object')
        tgt = step.get('target')
        if not (step.get('action') in SKILLS
                and obj in pickable_set
                and tgt in target_set
                and obj != tgt):
            return None
        kept.append({'action': step['action'], 'object': obj, 'target': tgt})
    if not kept:
        return None
    ordered, err = order_for_clearance(kept, detections)
    return None if err else ordered


def _format_plan_prompt(objects_text, command, on_text=''):
    on_line = f'On: {on_text}\n' if on_text else ''
    return f'Objects: {objects_text}\n{on_line}Request: {command}'


def build_messages(command, detections, image_jpeg=None):
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    for request, answer, on_text in EXAMPLES:
        messages.append({'role': 'user',
                         'content': _format_plan_prompt(EXAMPLE_OBJECTS, request, on_text)})
        messages.append({'role': 'assistant', 'content': json.dumps(answer)})
    user = {'role': 'user',
            'content': _format_plan_prompt(
                describe_scene(detections), command, describe_support(detections))}
    if image_jpeg is not None:
        user['images'] = [base64.b64encode(image_jpeg).decode('ascii')]
    messages.append(user)
    return messages


QUANTIFIERS = {'all', 'both', 'every', 'everything', 'each'}


def _words(text):
    words = set()
    for w in re.findall(r'[a-z]+', text.lower()):
        words.add(w)
        if w.endswith('s'):
            words.add(w[:-1])  # 'cubes' -> 'cube'
    return words


def find_ambiguity(command, steps, detections):
    """
    Return a clarifying question if a step uses an object the command never singled out.

    A label counts as singled out when the command contains one of its words that no
    other visible label shares (e.g. 'red' for red_cube when green_cube is also visible).
    Small models resolve 'the cube' to an arbitrary cube; this check makes them ask.
    """
    words = _words(command)
    if words & QUANTIFIERS:
        return None
    labels = sorted(detections)
    for step in steps:
        for label in (step['object'], step['target']):
            if label == TABLE_TARGET:
                continue
            own = set(label.split('_'))
            others = [set(o.split('_')) for o in labels if o != label]
            distinct = own - set().union(*others) if others else own
            if words & distinct:
                continue
            similar = [o for o in labels if o != label and own & set(o.split('_')) & words]
            if similar:
                options = ' or the '.join(x.replace('_', ' ') for x in [label] + similar)
                return f'Which one do you mean: the {options}?'
    return None


STILL_PLACED_XY_TOL = 0.03   # m, xy tolerance when the target's extent is unknown
STILL_PLACED_MIN_DZ = 0.01   # m, object top must be this far above the target top


def still_in_place(obj, tgt, detections):
    """Return True if detections show obj resting on tgt (both seen in 3D)."""
    if tgt == TABLE_TARGET:
        o = detections.get(obj)
        if not isinstance(o, dict) or o.get('position') is None:
            return False
        return obj not in infer_support(detections)
    o, t = detections.get(obj), detections.get(tgt)
    if not isinstance(o, dict) or not isinstance(t, dict):
        return False
    if o.get('position') is None or t.get('position') is None:
        return False
    ext = t.get('extent')
    tol_x = max(ext[0] / 2, STILL_PLACED_XY_TOL) if ext else STILL_PLACED_XY_TOL
    tol_y = max(ext[1] / 2, STILL_PLACED_XY_TOL) if ext else STILL_PLACED_XY_TOL
    dx = abs(o['position'][0] - t['position'][0])
    dy = abs(o['position'][1] - t['position'][1])
    o_top = o.get('top_z', o['position'][2])
    t_top = t.get('top_z', t['position'][2])
    return dx <= tol_x and dy <= tol_y and o_top >= t_top + STILL_PLACED_MIN_DZ


def drop_completed_steps(plan, history, detections):
    """
    Remove replanned steps that repeat a completed step that is still in place.

    The model sometimes re-plans the whole task from the start. Redoing a step whose
    result is still visible (red cube still on the platform) wastes time and picks an
    object off a stack, which the planner's height model does not support. A completed
    step that was undone (object no longer on its target) is kept.
    """
    done = {(a.step.get('object'), a.step.get('target'))
            for a in history if a.result == 'success'}
    if not plan.feasible or not done:
        return plan
    kept = [st for st in plan.steps
            if not ((st['object'], st['target']) in done
                    and still_in_place(st['object'], st['target'], detections))]
    if len(kept) == len(plan.steps):
        return plan
    return Plan(plan.feasible, kept, plan.reply, plan.source)


def unstack_steps(command, detections, heights=None):
    """
    Deterministic plan for unstacking requests, or None when the command is not one.

    An unstack request contains 'unstack', or 'off' without a new target ('on'/'onto').
    The objects to move are the stacked objects whose colour is named; when none is named,
    every object stacked on a named support (or, with no support named, every stacked
    object). They go to the table top-down. qwen2.5vl:3b rebuilt the tower in another
    order for "unstack ... off the platform" (#17), so this is not left to the model.
    """
    if not command:
        return None
    words = _words(command)
    if 'unstack' not in words and not ('off' in words and not words & {'on', 'onto'}):
        return None
    support = infer_support(detections, heights=heights)
    if not support:
        return None

    def named(label):
        parts = label.split('_')
        return parts[0] in words or (len(parts) > 1 and parts[-1] in words
                                     and sum(lb.endswith('_' + parts[-1])
                                             for lb in detections) == 1)

    def chain(label):
        out, seen = [], set()
        while label in support and label not in seen:
            seen.add(label)
            label = support[label]
            out.append(label)
        return out

    stacked = sorted(support)
    move = [lb for lb in stacked if named(lb)]
    if not move:
        bases = {lb for lb in detections if named(lb) and lb not in support}
        move = [lb for lb in stacked if not bases or bases & set(chain(lb))]
    if not move:
        return None

    def top_z(label):
        det = detections.get(label) or {}
        return float(det.get('top_z') or 0.0)

    move.sort(key=top_z, reverse=True)
    return [{'action': 'pick_and_place', 'object': lb, 'target': TABLE_TARGET} for lb in move]


def validate_plan(raw, detections, command=None, heights=None):
    """Turn raw model output into a Plan, dropping steps that cannot run."""
    forced = unstack_steps(command, detections, heights=heights)
    if forced:
        names = ', '.join(st['object'] for st in forced)
        raw = {'feasible': True, 'steps': forced,
               'reply': f'Unstacking top-down onto the table: {names}.'}
    pickable, targets = scene_labels(detections)
    allowed_targets = set(targets) | {TABLE_TARGET}
    steps, problems = [], []
    for step in raw.get('steps') or []:
        obj, tgt = step.get('object'), step.get('target')
        if step.get('action') not in SKILLS:
            problems.append(f'unknown action {step.get("action")!r}')
        elif obj not in pickable:
            problems.append(f'{obj} cannot be picked up')
        elif tgt not in allowed_targets:
            problems.append(f'{tgt} is not visible')
        elif obj == tgt:
            problems.append(f'{obj} cannot be placed on itself')
        else:
            steps.append({'action': 'pick_and_place', 'object': obj, 'target': tgt})

    feasible = bool(raw.get('feasible')) and bool(steps) and not problems
    reply = str(raw.get('reply', '')).strip()
    question = find_ambiguity(command, steps, detections) if feasible and command else None
    if question:
        return Plan(feasible=False, steps=[], reply=question, source='vlm+guard')
    if feasible:
        ordered, clearance_error = order_for_clearance(steps, detections, heights=heights)
        if clearance_error:
            return Plan(feasible=False, steps=[],
                        reply=f'I cannot do that plan: {clearance_error}.',
                        source='vlm+guard')
        added = [st['object'] for st in ordered
                 if (st['object'], st['target']) not in
                 {(s0['object'], s0['target']) for s0 in steps}]
        steps = ordered
        if added:
            reply = (f"{reply} (first moving {', '.join(added)} to the table: "
                     'it was on top)').strip()
    if problems:
        reply = 'I cannot do that plan: ' + '; '.join(problems) + '.'
    elif raw.get('feasible') and not steps:
        reply = reply or 'I could not turn that into any steps.'
    return Plan(feasible=feasible, steps=steps if feasible else [], reply=reply)


class OllamaPlanner:

    def __init__(self, host='http://localhost:11434', model='qwen2.5vl:3b',
                 timeout=120.0, keep_alive='30m'):
        self.host = host.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.keep_alive = keep_alive

    def plan(self, command, detections, image_jpeg=None):
        """Ask the model for a plan. Raises requests.RequestException if unreachable."""
        pickable, _ = scene_labels(detections)
        if not pickable:
            return Plan(False, [], 'I do not see any objects I can pick up.')
        return self._post_chat(build_messages(command, detections, image_jpeg),
                               detections, command)

    def replan(self, command, history, failed_step, reason_code, reason,
               detections, image_jpeg=None):
        """Ask the model for remaining steps after failure. Raises on HTTP errors."""
        pickable, _ = scene_labels(detections)
        if not pickable:
            return Plan(False, [], 'I do not see any objects I can pick up.')
        messages = build_replan_messages(
            command, history, failed_step, reason_code, reason, detections, image_jpeg)
        plan = self._post_chat(messages, detections, command)
        return drop_completed_steps(plan, history, detections)

    def _post_chat(self, messages, detections, command):
        pickable, targets = scene_labels(detections)
        response = requests.post(
            f'{self.host}/api/chat',
            json={
                'model': self.model,
                'messages': messages,
                'format': build_schema(pickable, targets),
                'stream': False,
                'keep_alive': self.keep_alive,
                'options': {'temperature': 0},
            },
            timeout=self.timeout)
        response.raise_for_status()
        content = response.json()['message']['content']
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            return Plan(False, [], 'The planner returned an unreadable answer.')
        return validate_plan(raw, detections, command)
