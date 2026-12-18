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
        pickable, targets = scene_labels(detections)
        if not pickable:
            return Plan(False, [], 'I do not see any objects I can pick up.')
        response = requests.post(
            f'{self.host}/api/chat',
            json={
                'model': self.model,
                'messages': build_messages(command, detections, image_jpeg),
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
