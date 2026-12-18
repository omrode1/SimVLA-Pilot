"""
ROS-free bookkeeping for executing a multi-step plan with bounded recovery.

The owner (vlm_planner_node, or scripts/sim_harness.py) sends steps to the motion
planner and feeds each step result back through on_result(). The executor answers
with a Decision:

    send     run decision.step (the next step of the plan)
    retry    run decision.step again (same step, cheap deterministic retry)
    replan   ask a replanner for the remaining steps, then call apply_replan()
    done     all steps succeeded
    failed   give up; decision.message says why

Every path is bounded by MAX_RETRIES_PER_STEP, MAX_REPLANS and a cap on the
total number of executed steps, so recovery can never loop.
"""

from dataclasses import dataclass, field

# reason_code values published by planner_node on /task_status (issue #5)
REASON_CODES = (
    'not_found',         # object to pick not visible
    'target_not_found',  # place target not visible
    'grasp_empty',       # fingers closed on nothing
    'dropped',           # object lost after a successful grasp, before release
    'off_target',        # placed, but xy outside the target's top face
    'fell_over',         # placed, but top-surface shape changed (object tipped)
    'wrong_height',      # placed, but not at the expected height
    'timeout',           # a motion state hit its max time
    'unknown',           # failure without a code (old planner_node, ack timeout, ...)
)

# Failures worth one more identical attempt before asking the VLM.
RETRYABLE = {'grasp_empty', 'dropped', 'off_target', 'timeout', 'unknown'}
# Failures where the scene changed: retrying the same step is pointless.
REPLAN_FIRST = {'not_found', 'target_not_found', 'fell_over', 'wrong_height'}

MAX_RETRIES_PER_STEP = 1
MAX_REPLANS = 2
EXTRA_STEP_BUDGET = 4   # total executed steps <= 2 * len(original plan) + this


@dataclass
class Decision:
    """What the owner must do next."""

    kind: str                 # send | retry | replan | done | failed
    step: dict | None = None  # for send / retry
    message: str = ''
    reason_code: str | None = None


@dataclass
class Attempt:
    """One executed step and its outcome."""

    step: dict
    result: str               # success | failure
    reason_code: str | None = None
    reason: str | None = None


@dataclass
class PlanExecutor:
    """Track plan progress, history and recovery budgets for one command."""

    command: str
    steps: list
    max_retries_per_step: int = MAX_RETRIES_PER_STEP
    max_replans: int = MAX_REPLANS
    history: list = field(default_factory=list)
    index: int = 0
    retries: int = 0          # retries used on the current step
    replans: int = 0
    pending_replan: bool = False
    appended_steps: list = field(default_factory=list)  # added by the last replan

    def __post_init__(self):
        self.steps = list(self.steps)
        self.max_total_steps = 2 * len(self.steps) + EXTRA_STEP_BUDGET

    # ---------------------------------------------------------------- queries

    @property
    def current_step(self):
        """Return the step being executed, or None when finished."""
        return self.steps[self.index] if self.index < len(self.steps) else None

    @property
    def completed_steps(self):
        """Return the steps that succeeded, in order."""
        return [a.step for a in self.history if a.result == 'success']

    @property
    def remaining_steps(self):
        """Return the current and later steps of the plan."""
        return self.steps[self.index:]

    # ---------------------------------------------------------------- driving

    def start(self):
        """Return the first decision (send the first step, or done for an empty plan)."""
        if not self.steps:
            return Decision('done', message='Nothing to do.')
        return Decision('send', self.current_step, f'Step 1/{len(self.steps)}')

    def on_result(self, result, reason_code=None, reason=None):
        """Record the current step's result and decide what to do next."""
        step = self.current_step
        if step is None or self.pending_replan:
            return Decision('failed', message='Result received while no step was running.')
        code = reason_code if reason_code in REASON_CODES else (
            None if result == 'success' else 'unknown')
        self.history.append(Attempt(step, result, code, reason))

        if result == 'success':
            self.index += 1
            self.retries = 0
            if self.index >= len(self.steps):
                return Decision('done', message='All steps done.')
            return self._send_current()

        if len(self.history) >= self.max_total_steps:
            return self._fail(step, code, reason, 'step budget used up')
        if code in RETRYABLE and self.retries < self.max_retries_per_step:
            self.retries += 1
            return Decision('retry', step, self._describe(step, code, reason, 'retrying'), code)
        if self.replans < self.max_replans:
            self.replans += 1
            self.pending_replan = True
            return Decision('replan', None, self._describe(step, code, reason, 'replanning'),
                            code)
        return self._fail(step, code, reason, 'no recovery left')

    def apply_replan(self, new_steps):
        """Replace the remaining steps with the replanner's answer (None/[] means give up)."""
        if not self.pending_replan:
            return Decision('failed', message='apply_replan() without a pending replan.')
        self.pending_replan = False
        last = self.history[-1] if self.history else None
        if not new_steps:
            return self._fail(last.step if last else None, last.reason_code if last else None,
                              last.reason if last else None, 'the replanner found no plan')
        new_steps = list(new_steps)
        # Completeness: the replanner may fix or reorder the rest of the task but not drop
        # part of it. A remaining step it left out is appended, so 'done' still means the
        # whole original task ran (a replan that only redid the failed step gave false 'done').
        planned = {(s.get('object'), s.get('target')) for s in new_steps}
        missing = [s for s in self.remaining_steps
                   if (s.get('object'), s.get('target')) not in planned]
        self.appended_steps = missing
        self.steps = self.steps[:self.index] + new_steps + missing
        self.retries = 0
        return self._send_current()

    # ---------------------------------------------------------------- helpers

    def _send_current(self):
        n = len(self.steps)
        return Decision('send', self.current_step, f'Step {self.index + 1}/{n}')

    def _fail(self, step, code, reason, why):
        return Decision('failed', None, self._describe(step, code, reason, why), code)

    @staticmethod
    def _describe(step, code, reason, what):
        where = f'{step["object"]} -> {step["target"]}' if step else 'plan'
        detail = reason or code or 'unknown reason'
        return f'{where} failed ({detail}); {what}.'
