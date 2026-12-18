"""Tests for scripts/sim_harness.py CLI, replanners, summaries and --inject none."""

import json
import os
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
for pkg in ('vla_simulation', 'vla_brain', 'vla_perception'):
    pkg_dir = os.path.join(REPO_ROOT, 'vla_ws', 'src', pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from scripts import sim_harness  # noqa: E402
from vla_brain.plan_executor import PlanExecutor  # noqa: E402
from vla_brain.vlm_planner import OllamaPlanner, Plan  # noqa: E402


def test_parse_seeds():
    assert sim_harness.parse_seeds('0') == [0]
    assert sim_harness.parse_seeds('0-3') == [0, 1, 2, 3]
    assert sim_harness.parse_seeds('0-1, 4, 6-7') == [0, 1, 4, 6, 7]


def test_keyword_replan_filters_by_visibility():
    steps = [
        {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'},
        {'action': 'pick_and_place', 'object': 'green_cube', 'target': 'red_cube'},
    ]
    ex = PlanExecutor('stack cubes', steps)
    ex.on_result('success')
    assert ex.remaining_steps == [steps[1]]

    # Both green_cube and red_cube visible -> step re-issued.
    dets = {'green_cube': {}, 'red_cube': {}, 'blue_platform': {}}
    assert sim_harness.keyword_replan(ex, dets) == [steps[1]]

    # red_cube missing -> cannot re-issue green_cube -> red_cube.
    assert sim_harness.keyword_replan(ex, {'green_cube': {}, 'blue_platform': {}}) == []


def test_vlm_replanner_falls_back_when_replan_missing(capsys):
    assert not hasattr(OllamaPlanner, 'replan')
    name, fn = sim_harness.build_replanner('vlm')
    out = capsys.readouterr().out
    assert name == 'keyword'
    assert 'fallback' in out.lower() or 'falling back' in out.lower()

    step = {'action': 'pick_and_place', 'object': 'red_cube', 'target': 'blue_platform'}
    ex = PlanExecutor('put red cube on platform', [step])
    assert fn(ex, {'red_cube': {}, 'blue_platform': {}}, None) == [step]


def test_vlm_replanner_calls_replan_when_present(monkeypatch):
    expected = [{'action': 'pick_and_place', 'object': 'green_cube', 'target': 'blue_platform'}]

    def fake_replan(self, command, detections, completed=None, remaining=None):
        return Plan(feasible=True, steps=expected, reply='ok')

    monkeypatch.setattr(OllamaPlanner, 'replan', fake_replan, raising=False)
    name, fn = sim_harness.build_replanner('vlm')
    assert name == 'vlm'
    ex = PlanExecutor('put green cube on platform', expected)
    assert fn(ex, {'green_cube': {}, 'blue_platform': {}}, b'jpeg') == expected


def test_summarize_episodes_single_and_recovery(capsys):
    single_ep = {
        'scenario': 'single',
        'gt_success': True,
        'planner_success': True,
        'false_success': False,
        'false_failure': False,
        'xy_error': 0.01,
        'steps': [{'xy_error': 0.01}],
    }
    rec_eps = [
        {
            'scenario': 'recovery',
            'inject': 'drop',
            'gt_success': True,
            'done': True,
            'false_done': False,
            'attempts': 2,
        },
        {
            'scenario': 'recovery',
            'seed': 0,
            'inject': 'drop',
            'gt_success': False,
            'done': False,
            'false_done': False,
            'attempts': 3,
            'task': 'red_cube -> blue_platform',
            'final_decision': 'failed',
            'history': [{'object': 'red_cube', 'target': 'blue_platform',
                         'result': 'failure', 'reason_code': 'dropped'}],
        },
    ]
    std_rows = sim_harness.summarize_episodes([single_ep])
    assert [r['scenario'] for r in std_rows] == ['single']
    assert set(std_rows[0]) == {
        'scenario', 'episodes', 'gt_success_count', 'gt_success_rate',
        'planner_success_count', 'planner_success_rate', 'false_successes',
        'false_failures', 'mean_xy_error', 'max_xy_error',
    }

    rows = sim_harness.summarize_episodes([single_ep] + rec_eps)
    rec = [r for r in rows if r['scenario'] == 'recovery']
    assert len(rec) == 1
    assert rec[0]['episodes'] == 2
    assert rec[0]['gt_success_rate'] == pytest.approx(0.5)
    assert rec[0]['done_rate'] == pytest.approx(0.5)
    assert rec[0]['false_done'] == 0
    assert rec[0]['mean_attempts'] == pytest.approx(2.5)
    assert rec[0]['max_attempts'] == 3

    sim_harness.print_summary(rows, [single_ep] + rec_eps)
    printed = capsys.readouterr().out
    assert 'FalseSucc' in printed
    assert 'FalseDone' in printed
    assert 'MeanAtt' in printed


def test_cli_rejects_invalid_inject():
    with pytest.raises(SystemExit):
        sim_harness.main(['--inject', 'bogus'])


def test_inject_none_matches_default_single_episode(tmp_path):
    out_default = tmp_path / 'default.json'
    out_none = tmp_path / 'none.json'

    rc1 = sim_harness.main([
        '--scenario', 'single', '--layout', 'default', '--seeds', '0',
        '--out', str(out_default),
    ])
    rc2 = sim_harness.main([
        '--scenario', 'single', '--layout', 'default', '--seeds', '0',
        '--inject', 'none', '--out', str(out_none),
    ])
    assert rc1 == 0 and rc2 == 0
    d1 = json.loads(out_default.read_text(encoding='utf-8'))
    d2 = json.loads(out_none.read_text(encoding='utf-8'))
    assert d1 == d2
    assert d1['summary'][0]['scenario'] == 'single'
    assert d1['summary'][0]['gt_success_count'] == 3
    assert d1['summary'][0]['false_successes'] == 0
