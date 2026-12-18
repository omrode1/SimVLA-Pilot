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
MAX_STEPS = 6

SYSTEM_PROMPT = """You are the task planner for a robot arm working on a tabletop.
The robot has exactly one skill: pick_and_place(object, target), which picks up one
object and puts it on top of the target.

You get the list of objects the camera sees right now (and maybe the camera image).
Objects marked (static) can be a target but can never be picked up.
Map the user's words to these labels: a colour or a shape word is enough when only
one listed object matches it ("the cylinder", "the red one", "the platform").

Decide:
- feasible=true when the request can be done as a sequence of pick_and_place steps on
  listed objects. List the steps in execution order. "All objects" means every object
  that can be picked up.
- feasible=false with no steps when the request needs another skill (pouring, opening,
  cooking, pushing, cleaning...), or names an object that is not in the list.
- feasible=false with no steps when a word matches several listed objects; ask which
  one in reply.
reply is one short sentence for the user."""

# Few-shot examples use a different scene so the model learns the pattern, not the labels.
EXAMPLE_OBJECTS = 'green_box, orange_box, purple_ball, white_cup, wooden_tray (static)'
EXAMPLES = [
    ('put the ball on the tray',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'}],
      'reply': 'Putting the purple ball on the wooden tray.'}),
    ('stack the cup on the orange box, then put the ball on the cup',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'white_cup', 'target': 'orange_box'},
                {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'white_cup'}],
      'reply': 'Stacking the white cup on the orange box, then the ball on the cup.'}),
    ('clear the table: everything goes on the tray',
     {'feasible': True,
      'steps': [{'action': 'pick_and_place', 'object': 'green_box', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'orange_box', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'purple_ball', 'target': 'wooden_tray'},
                {'action': 'pick_and_place', 'object': 'white_cup', 'target': 'wooden_tray'}],
      'reply': 'Moving all four objects onto the wooden tray.'}),
    ('put the box on the tray',
     {'feasible': False, 'steps': [],
      'reply': 'Which box do you mean: the green box or the orange box?'}),
    ('put the wooden tray on the ball',
     {'feasible': False, 'steps': [],
      'reply': 'The wooden tray is fixed in place, so I cannot pick it up.'}),
    ('fill the cup with water',
     {'feasible': False, 'steps': [],
      'reply': 'I can only pick and place objects, so I cannot fill the cup.'}),
    ('put the banana on the tray',
     {'feasible': False, 'steps': [],
      'reply': 'I do not see a banana on the table.'}),
]

REPLAN_SYSTEM_PROMPT = """You are the task planner for a robot arm working on a tabletop.
The robot has exactly one skill: pick_and_place(object, target), which picks up one
object and puts it on top of the target.

You are replanning after a step failed during execution.
You receive:
- Objects: the exact list of objects the camera sees right now. Objects marked
  (static) can be a target but can never be picked up.
- Poses: current 3D positions and top heights (top_z) of those objects (and maybe the
  camera image).
- Original request: what the user originally asked for.
- Completed steps: steps that already succeeded (do not repeat them unless Poses shows
  the object is no longer on its target).
- History: earlier attempts and outcomes.
- Failed step: the step that just failed and why.

Decide:
- feasible=true whenever the object and target needed for the remaining work ARE
  listed in Objects (even if an earlier attempt dropped, missed, or tipped an object).
  List ALL remaining pick_and_place steps needed to finish Original request: the failed
  step (if still needed) followed by any later uncompleted steps in execution order.
- feasible=false with no steps ONLY when a needed object or target is NOT listed in
  Objects, when asked to pick up a (static) object, or when another skill is needed.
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
    """JSON schema that restricts the model's output to labels in the scene."""
    step = {
        'type': 'object',
        'properties': {
            'action': {'type': 'string', 'enum': SKILLS},
            # All visible labels, not just pickable ones: a grammar that cannot express
            # the user's request makes the model silently substitute another object.
            # validate_plan() rejects static objects with an explanation instead.
            'object': {'type': 'string', 'enum': targets or ['none']},
            'target': {'type': 'string', 'enum': targets or ['none']},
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


def _format_replan_prompt(command, history, failed_step, reason_code, reason,
                          objects_text, poses_text):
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
    return (
        f'Objects: {objects_text}\n'
        f'Poses: {poses_text}\n'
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
            describe_scene(detections), describe_poses(detections)),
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
    target_set = set(targets)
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
    return kept or None


def build_messages(command, detections, image_jpeg=None):
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    for request, answer in EXAMPLES:
        messages.append({'role': 'user',
                         'content': f'Objects: {EXAMPLE_OBJECTS}\nRequest: {request}'})
        messages.append({'role': 'assistant', 'content': json.dumps(answer)})
    user = {'role': 'user',
            'content': f'Objects: {describe_scene(detections)}\nRequest: {command}'}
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


def validate_plan(raw, detections, command=None):
    """Turn raw model output into a Plan, dropping steps that cannot run."""
    pickable, targets = scene_labels(detections)
    steps, problems = [], []
    for step in raw.get('steps') or []:
        obj, tgt = step.get('object'), step.get('target')
        if step.get('action') not in SKILLS:
            problems.append(f'unknown action {step.get("action")!r}')
        elif obj not in pickable:
            problems.append(f'{obj} cannot be picked up')
        elif tgt not in targets:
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
