"""Tests for the ROS-free parts of the VLM planner (schema, validation, ambiguity guard)."""

import json

import pytest

from vla_brain.vlm_planner import (
    build_messages, build_schema, find_ambiguity, OllamaPlanner, scene_labels, validate_plan)

SCENE = {
    'red_cube': [320, 300], 'green_cube': [320, 340], 'yellow_cylinder': [320, 260],
    'cup': [380, 280], 'blue_platform': [140, 300],
}


def step(obj, tgt):
    return {'action': 'pick_and_place', 'object': obj, 'target': tgt}


def test_scene_labels_excludes_static_from_pickable():
    pickable, targets = scene_labels(SCENE)
    assert 'blue_platform' not in pickable
    assert 'blue_platform' in targets
    assert set(pickable) == {'red_cube', 'green_cube', 'yellow_cylinder', 'cup'}


def test_schema_allows_every_visible_label_as_object():
    # Restricting the object enum to pickable labels made the model silently
    # substitute another object when asked to move the platform.
    pickable, targets = scene_labels(SCENE)
    schema = build_schema(pickable, targets)
    item = schema['properties']['steps']['items']['properties']
    assert item['object']['enum'] == targets
    assert list(schema['properties']) == ['feasible', 'steps', 'reply']


def test_messages_include_scene_and_optional_image():
    msgs = build_messages('do it', SCENE)
    assert msgs[0]['role'] == 'system'
    assert 'blue_platform (static)' in msgs[-1]['content']
    assert 'images' not in msgs[-1]
    assert 'images' in build_messages('do it', SCENE, image_jpeg=b'\xff\xd8')[-1]


def test_validate_accepts_valid_plan():
    raw = {'feasible': True, 'steps': [step('red_cube', 'blue_platform')], 'reply': 'ok'}
    plan = validate_plan(raw, SCENE)
    assert plan.feasible and plan.steps == raw['steps'] and plan.reply == 'ok'


@pytest.mark.parametrize('bad_step', [
    step('blue_platform', 'red_cube'),      # static object
    step('banana', 'blue_platform'),        # not visible
    step('red_cube', 'purple_tray'),        # target not visible
    step('red_cube', 'red_cube'),           # onto itself
    {'action': 'push', 'object': 'red_cube', 'target': 'blue_platform'},
])
def test_validate_rejects_bad_steps(bad_step):
    plan = validate_plan({'feasible': True, 'steps': [bad_step], 'reply': 'sure'}, SCENE)
    assert not plan.feasible and plan.steps == []
    assert plan.reply.startswith('I cannot do that plan')


def test_validate_keeps_model_refusal():
    plan = validate_plan({'feasible': False, 'steps': [], 'reply': 'No banana.'}, SCENE)
    assert not plan.feasible and plan.reply == 'No banana.'


def test_validate_drops_steps_when_model_says_infeasible():
    raw = {'feasible': False, 'steps': [step('red_cube', 'blue_platform')], 'reply': 'no'}
    assert validate_plan(raw, SCENE).steps == []


@pytest.mark.parametrize('command,steps,ambiguous', [
    ('put the cube on the platform', [step('red_cube', 'blue_platform')], True),
    ('put the red cube on the platform', [step('red_cube', 'blue_platform')], False),
    ('put the cylinder on the platform', [step('yellow_cylinder', 'blue_platform')], False),
    ('put the yellow thing on the platform', [step('yellow_cylinder', 'blue_platform')], False),
    ('put both cubes on the platform',
     [step('red_cube', 'blue_platform'), step('green_cube', 'blue_platform')], False),
    ('place the cylinder on the cube', [step('yellow_cylinder', 'red_cube')], True),
    ('red cube on the platform, then the green one on top of it',
     [step('red_cube', 'blue_platform'), step('green_cube', 'red_cube')], False),
])
def test_find_ambiguity(command, steps, ambiguous):
    question = find_ambiguity(command, steps, SCENE)
    assert (question is not None) == ambiguous
    if ambiguous:
        assert question.startswith('Which one do you mean')


def test_validate_turns_ambiguous_plan_into_question():
    raw = {'feasible': True, 'steps': [step('red_cube', 'blue_platform')], 'reply': 'ok'}
    plan = validate_plan(raw, SCENE, command='put the cube on the platform')
    assert not plan.feasible and 'green cube' in plan.reply and 'red cube' in plan.reply


class FakeResponse:

    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {'message': {'content': self.content}}


def test_ollama_planner_parses_and_validates(monkeypatch):
    sent = {}

    def fake_post(url, **kwargs):
        sent.update(url=url, body=kwargs['json'])
        return FakeResponse(json.dumps(
            {'feasible': True, 'steps': [step('green_cube', 'blue_platform')], 'reply': 'ok'}))

    monkeypatch.setattr('vla_brain.vlm_planner.requests.post', fake_post)
    plan = OllamaPlanner(model='m').plan('green cube to the platform', SCENE)
    assert plan.feasible and plan.steps == [step('green_cube', 'blue_platform')]
    assert sent['url'].endswith('/api/chat')
    assert sent['body']['model'] == 'm' and sent['body']['format']['type'] == 'object'


def test_ollama_planner_handles_garbage(monkeypatch):
    monkeypatch.setattr('vla_brain.vlm_planner.requests.post',
                        lambda *a, **k: FakeResponse('not json'))
    assert not OllamaPlanner().plan('anything', SCENE).feasible


def test_ollama_planner_without_pickable_objects_skips_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError('model should not be called')
    monkeypatch.setattr('vla_brain.vlm_planner.requests.post', boom)
    assert not OllamaPlanner().plan('do it', {'blue_platform': [1, 2]}).feasible
