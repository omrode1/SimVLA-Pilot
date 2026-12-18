"""Tests for PlanExecutor decision paths, recovery budgets and bounds."""

import pytest

from vla_brain.plan_executor import (
    EXTRA_STEP_BUDGET, MAX_REPLANS, MAX_RETRIES_PER_STEP, PlanExecutor,
    REASON_CODES, REPLAN_FIRST, RETRYABLE)


def step(obj, tgt='blue_platform'):
    return {'action': 'pick_and_place', 'object': obj, 'target': tgt}


def test_empty_plan_starts_done():
    ex = PlanExecutor('nothing', [])
    d = ex.start()
    assert d.kind == 'done'
    assert ex.current_step is None


def test_all_steps_succeed():
    s1, s2 = step('red_cube'), step('green_cube', 'red_cube')
    ex = PlanExecutor('stack', [s1, s2])
    assert ex.start().kind == 'send'
    assert ex.start().step == s1

    d1 = ex.on_result('success')
    assert d1.kind == 'send' and d1.step == s2
    assert ex.completed_steps == [s1]
    assert ex.remaining_steps == [s2]

    d2 = ex.on_result('success')
    assert d2.kind == 'done'
    assert ex.completed_steps == [s1, s2]
    assert ex.remaining_steps == []
    assert len(ex.history) == 2


@pytest.mark.parametrize('code', sorted(RETRYABLE))
def test_retryable_failure_retries_once_then_replans(code):
    s1 = step('red_cube')
    ex = PlanExecutor('move red', [s1])
    ex.start()

    d1 = ex.on_result('failure', code, 'oops')
    assert d1.kind == 'retry' and d1.step == s1 and d1.reason_code == code

    d2 = ex.on_result('failure', code, 'oops again')
    assert d2.kind == 'replan' and d2.step is None and d2.reason_code == code
    assert ex.pending_replan is True


@pytest.mark.parametrize('code', sorted(REPLAN_FIRST))
def test_replan_first_skips_retry(code):
    s1 = step('red_cube')
    ex = PlanExecutor('move red', [s1])
    ex.start()

    d = ex.on_result('failure', code, 'scene changed')
    assert d.kind == 'replan' and d.reason_code == code
    assert ex.retries == 0
    assert ex.pending_replan is True


@pytest.mark.parametrize('bad_code', [None, '', 'something_new'])
def test_missing_or_unknown_reason_code_maps_to_unknown(bad_code):
    ex = PlanExecutor('move red', [step('red_cube')])
    ex.start()
    d = ex.on_result('failure', bad_code, 'failed')
    assert d.kind == 'retry'
    assert d.reason_code == 'unknown'
    assert ex.history[-1].reason_code == 'unknown'


def test_retry_resets_per_step_on_success():
    s1, s2 = step('red_cube'), step('green_cube')
    ex = PlanExecutor('both', [s1, s2])
    ex.start()
    assert ex.on_result('failure', 'dropped').kind == 'retry'
    assert ex.on_result('success').kind == 'send'
    assert ex.retries == 0
    assert ex.on_result('failure', 'grasp_empty').kind == 'retry'


def test_success_after_replan():
    s1, s2 = step('red_cube'), step('green_cube', 'red_cube')
    ex = PlanExecutor('stack', [s1, s2])
    ex.start()
    assert ex.on_result('success').kind == 'send'
    assert ex.on_result('failure', 'fell_over', 'tipped').kind == 'replan'

    # A replan that swaps the target (green on the platform instead of on red)
    # must not replace the requested step: green -> red is still appended.
    s2_new = step('green_cube', 'blue_platform')
    d = ex.apply_replan([s2_new])
    assert d.kind == 'send' and d.step == s2_new
    assert ex.steps == [s1, s2_new, s2]
    assert ex.completed_steps == [s1]
    assert ex.on_result('success').step == s2
    assert ex.on_result('success').kind == 'done'


@pytest.mark.parametrize('empty_plan', [[], None])
def test_apply_replan_empty_fails(empty_plan):
    ex = PlanExecutor('move', [step('red_cube')])
    ex.start()
    assert ex.on_result('failure', 'not_found', 'missing').kind == 'replan'
    d = ex.apply_replan(empty_plan)
    assert d.kind == 'failed'
    assert 'replanner found no plan' in d.message


def test_invalid_state_guards():
    ex = PlanExecutor('move', [step('red_cube')])
    assert ex.apply_replan([step('red_cube')]).kind == 'failed'

    ex.start()
    assert ex.on_result('failure', 'not_found').kind == 'replan'
    assert ex.on_result('failure', 'not_found').kind == 'failed'
    ex.apply_replan([step('red_cube')])
    assert ex.on_result('success').kind == 'done'
    assert ex.on_result('success').kind == 'failed'


@pytest.mark.parametrize('code', REASON_CODES)
def test_failure_loop_always_terminates_within_budget(code):
    original = [step('red_cube'), step('green_cube')]
    ex = PlanExecutor('loop test', original)
    d = ex.start()
    steps_seen = 0
    while d.kind in ('send', 'retry', 'replan'):
        if d.kind == 'replan':
            d = ex.apply_replan([step('red_cube'), step('green_cube')])
        else:
            steps_seen += 1
            d = ex.on_result('failure', code, 'still failing')
        assert steps_seen <= 2 * len(original) + EXTRA_STEP_BUDGET + 1
    assert d.kind == 'failed'
    assert len(ex.history) <= ex.max_total_steps
    assert ex.replans <= MAX_REPLANS
    assert ex.retries <= MAX_RETRIES_PER_STEP


def test_replan_that_drops_a_remaining_step_gets_it_appended():
    # Seen with qwen2.5vl:3b: step 1 failed and the replan only redid step 1;
    # without the guard the executor reported 'done' with no stack built.
    s1 = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}
    s2 = {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'red_cube'}
    ex = PlanExecutor('stack', [s1, s2], max_retries_per_step=0)
    ex.start()
    assert ex.on_result('failure', 'grasp_empty').kind == 'replan'
    d = ex.apply_replan([s1])
    assert d.kind == 'send' and d.step == s1
    assert ex.appended_steps == [s2]
    assert ex.on_result('success').step == s2
    assert ex.on_result('success').kind == 'done'


def test_replan_may_reorder_without_appending():
    s1 = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}
    s2 = {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'blue_platform'}
    ex = PlanExecutor('both', [s1, s2], max_retries_per_step=0)
    ex.start()
    ex.on_result('failure', 'not_found')
    ex.apply_replan([s2, s1])
    assert ex.appended_steps == []
    assert ex.remaining_steps == [s2, s1]
