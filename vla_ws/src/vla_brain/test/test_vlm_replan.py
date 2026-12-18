"""Tests for VLM replanning (prompt, validation, keyword fallback, node logic)."""

import json
import re
import threading

import pytest
import requests
from std_msgs.msg import String

from vla_brain.plan_executor import Attempt, PlanExecutor
from vla_brain.vlm_planner import (
    build_replan_messages, keyword_replan, OllamaPlanner, Plan,
    REPLAN_EXAMPLES, REPLAN_SYSTEM_PROMPT, STATIC_LABELS)
from vla_brain.vlm_planner_node import (
    build_response_payload, format_history, match_status_update,
    REPLAN_DETECTIONS_WAIT, STEP_ACK_TIMEOUT, VLMPlannerNode)

REAL_LABELS = {'red_cube', 'green_cube', 'yellow_cylinder', 'cup', 'blue_platform'}

SCENE_3D = {
    'red_cube': {'pixel': [320, 300], 'position': [0.40, 0.25, 0.09], 'top_z': 0.09},
    'green_cube': {'pixel': [320, 340], 'position': [0.52, -0.05, 0.05], 'top_z': 0.05},
    'blue_platform': {'pixel': [140, 300], 'position': [0.40, 0.25, 0.04], 'top_z': 0.04},
}


def step(obj, tgt='blue_platform'):
    return {'action': 'pick_and_place', 'object': obj, 'target': tgt}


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


# ------------------------------------------------------------ prompt & schema

def test_replan_prompt_examples_do_not_use_real_labels():
    texts = [REPLAN_SYSTEM_PROMPT]
    for req, hist, f_step, code, rsn, obj_text, pos_text, ans in REPLAN_EXAMPLES:
        texts.extend([req, str(hist), str(f_step), code, rsn, obj_text, pos_text, json.dumps(ans)])
    combined = ' '.join(texts)
    for label in REAL_LABELS:
        assert not re.search(rf'\b{re.escape(label)}\b', combined), (
            f'real label {label!r} leaked into replan prompt/examples')


def test_build_replan_messages_includes_history_reason_poses_and_image():
    s1 = step('red_cube', 'blue_platform')
    s2 = step('green_cube', 'red_cube')
    history = [
        Attempt(s1, 'success'),
        Attempt(s2, 'failure', 'off_target', 'xy off by 4.0 cm'),
    ]
    msgs = build_replan_messages(
        'put red cube on platform, then stack green cube',
        history, s2, 'off_target', 'xy off by 4.0 cm', SCENE_3D, image_jpeg=b'\xff\xd8')
    assert msgs[0]['role'] == 'system'
    assert msgs[0]['content'] == REPLAN_SYSTEM_PROMPT
    user = msgs[-1]
    content = user['content']
    assert 'put red cube on platform, then stack green cube' in content
    assert 'Completed steps: pick_and_place(red_cube, blue_platform)' in content
    assert 'off_target' in content and 'xy off by 4.0 cm' in content
    assert 'red_cube (0.40, 0.25, top_z=0.09)' in content
    assert 'green_cube (0.52, -0.05, top_z=0.05)' in content
    assert 'blue_platform (static)' in content
    assert 'blue_platform (0.40, 0.25, top_z=0.04)' in content
    assert 'images' in user


def test_build_replan_messages_without_image_or_3d_poses():
    s1 = step('red_cube', 'blue_platform')
    msgs = build_replan_messages(
        'put red cube on platform', [Attempt(s1, 'failure', 'dropped', 'lost grasp')],
        s1, 'dropped', 'lost grasp',
        {'red_cube': [320, 300], 'blue_platform': [140, 300]})
    user = msgs[-1]
    assert 'images' not in user
    assert 'blue_platform (static), red_cube' in user['content']
    assert 'red_cube (pixel=[320, 300])' in user['content']
    assert 'blue_platform (pixel=[140, 300])' in user['content']


# ------------------------------------------------------ OllamaPlanner.replan

def test_ollama_replan_sends_schema_and_validates(monkeypatch):
    sent = {}

    def fake_post(url, **kwargs):
        sent.update(url=url, body=kwargs['json'])
        return FakeResponse(json.dumps({
            'feasible': True,
            'steps': [step('green_cube', 'red_cube')],
            'reply': 'Stacking green cube on red cube.',
        }))

    monkeypatch.setattr('vla_brain.vlm_planner.requests.post', fake_post)
    s1 = step('red_cube', 'blue_platform')
    s2 = step('green_cube', 'red_cube')
    plan = OllamaPlanner(model='m').replan(
        'red cube on platform, then green cube on red cube',
        [Attempt(s1, 'success'), Attempt(s2, 'failure', 'dropped', 'lost')],
        s2, 'dropped', 'lost', SCENE_3D)
    assert plan.feasible and plan.steps == [s2]
    assert sent['url'].endswith('/api/chat')
    enum = sent['body']['format']['properties']['steps']['items']['properties']['object']['enum']
    assert set(enum) == {'red_cube', 'green_cube', 'blue_platform'}


@pytest.mark.parametrize('bad_step', [
    step('blue_platform', 'red_cube'),
    step('yellow_cylinder', 'blue_platform'),
    step('red_cube', 'red_cube'),
])
def test_ollama_replan_rejects_invalid_model_steps(monkeypatch, bad_step):
    monkeypatch.setattr(
        'vla_brain.vlm_planner.requests.post',
        lambda *a, **k: FakeResponse(json.dumps({
            'feasible': True, 'steps': [bad_step], 'reply': 'ok',
        })))
    plan = OllamaPlanner().replan(
        'move red cube to platform', [], step('red_cube'), 'unknown', 'err', SCENE_3D)
    assert not plan.feasible and plan.steps == []


def test_ollama_replan_skips_http_without_pickable(monkeypatch):
    def boom(*a, **k):
        raise AssertionError('model should not be called')

    monkeypatch.setattr('vla_brain.vlm_planner.requests.post', boom)
    static_only = {lbl: SCENE_3D[lbl] for lbl in STATIC_LABELS}
    plan = OllamaPlanner().replan(
        'move red cube', [], step('red_cube'), 'not_found', 'gone', static_only)
    assert not plan.feasible


def test_ollama_replan_handles_bad_json(monkeypatch):
    monkeypatch.setattr(
        'vla_brain.vlm_planner.requests.post',
        lambda *a, **k: FakeResponse('not json'))
    plan = OllamaPlanner().replan(
        'move red cube to platform', [], step('red_cube'), 'dropped', 'lost', SCENE_3D)
    assert not plan.feasible


# ------------------------------------------------------------ keyword_replan

def test_keyword_replan_keeps_only_remaining_visible_steps():
    s1 = step('red_cube', 'blue_platform')
    s2 = step('green_cube', 'red_cube')
    ex = PlanExecutor('stack', [s1, s2])
    ex.start()
    assert ex.on_result('success').kind == 'send'
    assert ex.on_result('failure', 'fell_over').kind == 'replan'

    assert keyword_replan(ex, SCENE_3D) == [s2]
    # If green_cube is gone, nothing remains executable.
    no_green = {k: v for k, v in SCENE_3D.items() if k != 'green_cube'}
    assert keyword_replan(ex, no_green) is None
    # Static object cannot be picked.
    ex_static = PlanExecutor('bad', [step('blue_platform', 'red_cube')])
    assert keyword_replan(ex_static, SCENE_3D) is None


def test_keyword_replan_is_all_or_nothing():
    # Step 1 still feasible, step 2's object vanished: re-issuing only step 1
    # would end in a false 'done', so the fallback must give up instead.
    s1 = step('red_cube', 'blue_platform')
    s2 = step('green_cube', 'red_cube')
    ex = PlanExecutor('stack', [s1, s2])
    ex.start()
    assert ex.on_result('failure', 'not_found').kind == 'replan'
    no_green = {k: v for k, v in SCENE_3D.items() if k != 'green_cube'}
    assert keyword_replan(ex, no_green) is None
    assert keyword_replan(ex, SCENE_3D) == [s1, s2]


# ---------------------------------------------------------- pure node helpers

def test_match_status_update_ignores_stale_results_before_ack():
    s1 = step('red_cube')
    assert match_status_update({'task': s1, 'result': 'failure'}, s1, False, False) == 'ignore'
    # Stale terminal result before LOCATING ack for retry MUST be ignored.
    assert match_status_update({'task': s1, 'result': 'failure'}, s1, True, False) == 'ignore'
    # First non-result message acks the step.
    assert match_status_update({'state': 'LOCATING', 'task': s1}, s1, True, False) == 'ack'
    # Intermediate progress after ack.
    assert match_status_update({'state': 'GRASPING', 'task': s1}, s1, True, True) == 'progress'
    # Terminal result after ack.
    assert match_status_update({'state': 'IDLE', 'task': s1, 'result': 'success'},
                               s1, True, True) == 'result'
    # Mismatched task ignored.
    assert match_status_update({'state': 'IDLE', 'task': step('green_cube'), 'result': 'success'},
                               s1, True, True) == 'ignore'


def test_format_history_and_response_payload():
    s1, s2 = step('red_cube'), step('green_cube', 'red_cube')
    hist = format_history([
        Attempt(s1, 'failure', 'dropped', 'lost'),
        Attempt(s1, 'success'),
        Attempt(s2, 'success'),
    ])
    assert hist == [
        {'object': 'red_cube', 'target': 'blue_platform', 'result': 'failure',
         'reason_code': 'dropped', 'reason': 'lost'},
        {'object': 'red_cube', 'target': 'blue_platform', 'result': 'success'},
        {'object': 'green_cube', 'target': 'red_cube', 'result': 'success'},
    ]
    payload = build_response_payload('done', 'All steps done.', 'stack',
                                     plan=Plan(True, [s1], 'ok', 'vlm'), history=hist)
    assert payload['status'] == 'done'
    assert payload['history'] == hist
    assert payload['steps'] == [s1]
    assert payload['source'] == 'vlm'


# ------------------------------------------- node execution (no ros spin)

@pytest.fixture
def vlm_node(ros_context, monkeypatch):
    node = VLMPlannerNode()
    node.use_image = False
    monkeypatch.setattr(node, 'task_pub', FakePub())
    monkeypatch.setattr(node, 'response_pub', FakePub())
    yield node
    node.destroy_node()


def _responses(node):
    return [json.loads(m.data) for m in node.response_pub.msgs]


def _published_tasks(node):
    return [json.loads(m.data) for m in node.task_pub.msgs]


def test_node_retry_ignores_stale_status_then_succeeds(vlm_node, monkeypatch):
    sim_t = [10.0]
    monkeypatch.setattr(vlm_node, 'now', lambda: sim_t[0])
    s1 = step('red_cube')
    vlm_node.busy = True
    vlm_node.command = 'put red cube on platform'
    vlm_node.plan_executor = PlanExecutor(vlm_node.command, [s1])
    d = vlm_node.plan_executor.start()
    vlm_node.send_step(d.step)

    # Attempt 1 acked then fails with retryable 'dropped'.
    vlm_node.status_callback(String(data=json.dumps({'state': 'LOCATING', 'task': s1})))
    vlm_node.status_callback(String(data=json.dumps({
        'state': 'IDLE', 'task': s1, 'result': 'failure',
        'reason_code': 'dropped', 'reason': 'lost grasp',
    })))
    assert len(_published_tasks(vlm_node)) == 2  # re-published retry

    # Stale failure from attempt 1 arriving before attempt 2 is acked must be ignored.
    vlm_node.status_callback(String(data=json.dumps({
        'state': 'IDLE', 'task': s1, 'result': 'failure',
        'reason_code': 'dropped', 'reason': 'stale',
    })))
    assert vlm_node.busy is True

    # Attempt 2 acked then succeeds.
    vlm_node.status_callback(String(data=json.dumps({'state': 'LOCATING', 'task': s1})))
    vlm_node.status_callback(String(data=json.dumps({
        'state': 'IDLE', 'task': s1, 'result': 'success',
    })))
    assert vlm_node.busy is False
    final = _responses(vlm_node)[-1]
    assert final['status'] == 'done'
    assert [h['result'] for h in final['history']] == ['failure', 'success']


def test_node_replan_async_worker_waits_for_fresh_detections(vlm_node, monkeypatch):
    sim_t = [20.0]
    monkeypatch.setattr(vlm_node, 'now', lambda: sim_t[0])
    s1 = step('red_cube')
    s2 = step('green_cube', 'red_cube')

    replan_called = threading.Event()
    done_event = threading.Event()

    def fake_replan(command, history, failed_step, reason_code, reason, detections, image=None):
        replan_called.set()
        assert len(history) == 2
        assert reason_code == 'fell_over'
        return Plan(True, [s2], 'Re-trying green cube.', 'vlm')

    monkeypatch.setattr(vlm_node.planner, 'replan', fake_replan)

    orig_publish = vlm_node.response_pub.publish

    def spy_publish(msg):
        orig_publish(msg)
        if json.loads(msg.data).get('status') == 'done':
            done_event.set()

    monkeypatch.setattr(vlm_node.response_pub, 'publish', spy_publish)

    vlm_node.detections = dict(SCENE_3D)
    vlm_node.detections_stamp = 19.5
    vlm_node.busy = True
    vlm_node.command = 'stack cubes'
    vlm_node.plan_executor = PlanExecutor(vlm_node.command, [s1, s2])
    vlm_node.send_step(vlm_node.plan_executor.start().step)

    # Step 1 succeeds.
    vlm_node.status_callback(String(data=json.dumps({'state': 'LOCATING', 'task': s1})))
    vlm_node.status_callback(String(data=json.dumps({
        'state': 'IDLE', 'task': s1, 'result': 'success',
    })))
    # Step 2 fails with REPLAN_FIRST reason_code -> triggers replanning on worker thread.
    vlm_node.status_callback(String(data=json.dumps({'state': 'LOCATING', 'task': s2})))
    vlm_node.status_callback(String(data=json.dumps({
        'state': 'IDLE', 'task': s2, 'result': 'failure',
        'reason_code': 'fell_over', 'reason': 'tipped',
    })))
    assert _responses(vlm_node)[-1]['status'] == 'replanning'
    assert not replan_called.is_set()  # still waiting for fresh detections

    # Watchdog must NOT fire while waiting/replanning.
    sim_t[0] = 40.0
    vlm_node.watchdog()
    assert vlm_node.busy is True

    # Fresh detections arrive after failure_stamp (20.0).
    sim_t[0] = 40.5
    vlm_node.detections_callback(String(data=json.dumps(SCENE_3D)))
    assert replan_called.wait(timeout=2.0)

    # Wait until worker sends replanned step 2, then finish it.
    deadline = threading.Event()
    while len(_published_tasks(vlm_node)) < 3 and not deadline.is_set():
        deadline.wait(0.02)
    assert _published_tasks(vlm_node)[-1] == s2

    vlm_node.status_callback(String(data=json.dumps({'state': 'LOCATING', 'task': s2})))
    vlm_node.status_callback(String(data=json.dumps({
        'state': 'IDLE', 'task': s2, 'result': 'success',
    })))
    assert done_event.is_set()
    final = _responses(vlm_node)[-1]
    assert final['status'] == 'done'
    assert [h['result'] for h in final['history']] == ['success', 'failure', 'success']


def test_node_replan_keyword_fallback_and_missing_detections_fail(vlm_node, monkeypatch):
    sim_t = [10.0]
    monkeypatch.setattr(vlm_node, 'now', lambda: sim_t[0])
    s1 = step('red_cube')

    # Case A: Ollama unreachable -> keyword_replan falls back and re-issues visible step.
    def boom(*a, **k):
        raise requests.ConnectionError('down')

    monkeypatch.setattr(vlm_node.planner, 'replan', boom)
    vlm_node.detections = dict(SCENE_3D)
    vlm_node.detections_stamp = 11.0
    vlm_node.busy = True
    vlm_node.command = 'move red'
    vlm_node.plan_executor = PlanExecutor(vlm_node.command, [s1])
    vlm_node.plan_executor.start()
    vlm_node.plan_executor.on_result('failure', 'fell_over', 'tipped')
    vlm_node.replan_and_resume(10.0, s1, 'fell_over', 'tipped')
    assert _responses(vlm_node)[-2]['source'] == 'keyword'
    assert _published_tasks(vlm_node)[-1] == s1

    # Case B: no fresh detections arrive within REPLAN_DETECTIONS_WAIT -> fails cleanly.
    vlm_node.detections_stamp = 9.0
    sim_t[0] = 10.0 + REPLAN_DETECTIONS_WAIT + 0.1
    vlm_node.plan_executor = PlanExecutor('move red', [s1])
    vlm_node.plan_executor.start()
    vlm_node.plan_executor.on_result('failure', 'fell_over', 'tipped')
    vlm_node.replan_and_resume(10.0, s1, 'fell_over', 'tipped')
    assert vlm_node.busy is False
    assert _responses(vlm_node)[-1]['status'] == 'failed'


def test_node_watchdog_fails_when_step_not_acked(vlm_node, monkeypatch):
    sim_t = [5.0]
    monkeypatch.setattr(vlm_node, 'now', lambda: sim_t[0])
    s1 = step('red_cube')
    vlm_node.busy = True
    vlm_node.command = 'move red'
    vlm_node.plan_executor = PlanExecutor(vlm_node.command, [s1])
    vlm_node.send_step(vlm_node.plan_executor.start().step)

    sim_t[0] = 5.0 + STEP_ACK_TIMEOUT + 0.5
    vlm_node.watchdog()
    assert vlm_node.busy is False
    assert _responses(vlm_node)[-1]['status'] == 'failed'


# ------------------------------------------------------- drop_completed_steps

def _att(obj, tgt, result='success'):
    from vla_brain.plan_executor import Attempt
    return Attempt(step(obj, tgt), result)


def test_drop_completed_step_still_in_place():
    from vla_brain.vlm_planner import drop_completed_steps
    scene = {'red_cube': {'position': [0.40, 0.25, 0.09], 'top_z': 0.09},
             'blue_platform': {'position': [0.40, 0.25, 0.04], 'top_z': 0.04,
                               'extent': [0.3, 0.3]},
             'green_cube': {'position': [0.5, -0.1, 0.05], 'top_z': 0.05}}
    plan = Plan(True, [step('red_cube', 'blue_platform'), step('green_cube', 'red_cube')])
    hist = [_att('red_cube', 'blue_platform'), _att('green_cube', 'red_cube', 'failure')]
    out = drop_completed_steps(plan, hist, scene)
    assert out.steps == [step('green_cube', 'red_cube')]


def test_keep_completed_step_that_was_undone():
    from vla_brain.vlm_planner import drop_completed_steps
    # red_cube was knocked back onto the floor: redoing step 1 is right.
    scene = {'red_cube': {'position': [0.55, -0.2, 0.05], 'top_z': 0.05},
             'blue_platform': {'position': [0.40, 0.25, 0.04], 'top_z': 0.04,
                               'extent': [0.3, 0.3]}}
    plan = Plan(True, [step('red_cube', 'blue_platform')])
    out = drop_completed_steps(plan, [_att('red_cube', 'blue_platform')], scene)
    assert out.steps == plan.steps


def test_keep_failed_step_even_if_it_looks_placed():
    from vla_brain.vlm_planner import drop_completed_steps
    # Only *successful* steps are dropped; a failed one (e.g. fell over) is re-done.
    scene = {'yellow_cylinder': {'position': [0.40, 0.25, 0.09], 'top_z': 0.09},
             'blue_platform': {'position': [0.40, 0.25, 0.04], 'top_z': 0.04}}
    plan = Plan(True, [step('yellow_cylinder', 'blue_platform')])
    hist = [_att('yellow_cylinder', 'blue_platform', 'failure')]
    assert drop_completed_steps(plan, hist, scene).steps == plan.steps
