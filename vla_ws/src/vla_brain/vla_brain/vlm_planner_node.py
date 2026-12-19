"""
VLM planner node: natural-language command -> multi-step plan -> executed step by step.

Subscribes /user_command, /camera/image_raw, /perception/detections and /task_status.
Publishes one pick_and_place step at a time on /task_plan (consumed by planner_node),
and progress / replies for the user as JSON on /planner/response.
"""

import json
import queue
import threading
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
import requests
from sensor_msgs.msg import Image
from std_msgs.msg import String

from vla_brain.llm_node import parse_command
from vla_brain.plan_executor import PlanExecutor
from vla_brain.vlm_planner import (
    keyword_replan, OllamaPlanner, order_for_clearance, Plan, validate_plan)

DETECTIONS_MAX_AGE = 2.0      # s; older detections are not trusted for planning
STEP_ACK_TIMEOUT = 15.0       # s for planner_node to accept a published step
REPLAN_DETECTIONS_WAIT = 3.0  # s sim time to wait for fresh detections after failure
REPLAN_WALL_TIMEOUT = 60.0    # s wall-time safety cap if /clock stalls during wait


def format_history(history):
    """Convert PlanExecutor Attempt records into compact JSON-serialisable dicts."""
    items = []
    for entry in history or []:
        item = {
            'object': entry.step.get('object'),
            'target': entry.step.get('target'),
            'result': entry.result,
        }
        if entry.reason_code:
            item['reason_code'] = entry.reason_code
        if entry.reason:
            item['reason'] = entry.reason
        items.append(item)
    return items


def build_response_payload(status, message, command, plan=None, history=None):
    """Build a /planner/response JSON payload dictionary."""
    payload = {'status': status, 'message': message, 'command': command}
    if plan is not None:
        payload['steps'] = plan.steps
        payload['source'] = plan.source
    if history is not None:
        payload['history'] = history
    return payload


def match_status_update(status, step, step_in_flight, step_acked):
    """
    Classify an incoming /task_status message for the currently active step.

    Returns 'ignore', 'ack', 'progress', or 'result'. Results arriving before
    the new step is acknowledged are ignored so stale messages from a previous
    attempt cannot be mistaken for a retry's outcome.
    """
    if not step_in_flight or step is None or status.get('task') != step:
        return 'ignore'
    has_result = status.get('result') is not None
    if not step_acked:
        return 'ignore' if has_result else 'ack'
    return 'result' if has_result else 'progress'


class VLMPlannerNode(Node):

    def __init__(self):
        super().__init__('vlm_planner_node')
        self.declare_parameter('model', 'qwen2.5vl:3b')
        self.declare_parameter('ollama_host', 'http://localhost:11434')
        self.declare_parameter('use_image', True)
        self.declare_parameter('request_timeout', 120.0)
        self.declare_parameter('keyword_fallback', True)
        param = self.get_parameter
        self.planner = OllamaPlanner(
            host=param('ollama_host').value, model=param('model').value,
            timeout=float(param('request_timeout').value))
        self.use_image = bool(param('use_image').value)
        self.keyword_fallback = bool(param('keyword_fallback').value)

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.detections_cv = threading.Condition(self.lock)
        self.latest_image = None
        self.detections = {}
        self.detections_stamp = None
        self.busy = False
        self.command = None
        self.plan_executor = None
        self.step_sent_at = None
        self.step_acked = False
        self.step_in_flight = False

        self.worker_queue = queue.Queue()
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()

        self.create_subscription(String, '/user_command', self.command_callback, 10)
        self.create_subscription(Image, '/camera/image_raw', self.image_callback, 1)
        self.create_subscription(String, '/perception/detections', self.detections_callback, 10)
        self.create_subscription(String, '/task_status', self.status_callback, 10)
        self.task_pub = self.create_publisher(String, '/task_plan', 10)
        self.response_pub = self.create_publisher(String, '/planner/response', 10)
        self.create_timer(1.0, self.watchdog)
        self.get_logger().info(
            f'VLM Planner Ready (model {self.planner.model} at {self.planner.host}).')

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def _worker_loop(self):
        while True:
            job = self.worker_queue.get()
            if job is None:
                return
            fn, args = job
            try:
                fn(*args)
            except Exception as e:
                self.get_logger().error(f'Planner worker failed unexpectedly: {e}')
                with self.lock:
                    still_busy = self.busy
                    history = (format_history(self.plan_executor.history)
                               if self.plan_executor else None)
                if still_busy:
                    self.end('error', f'Internal planner error: {e}', history=history)

    # -------------------------------------------------------------- inputs

    def image_callback(self, msg):
        self.latest_image = msg

    def detections_callback(self, msg):
        try:
            detections = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            self.detections = detections
            self.detections_stamp = self.now()
            self.detections_cv.notify_all()

    def command_callback(self, msg):
        command = msg.data.strip()
        with self.lock:
            if self.busy:
                self.respond('busy', f'Still working on "{self.command}"; ignoring "{command}".')
                return
            fresh = (self.detections_stamp is not None
                     and self.now() - self.detections_stamp < DETECTIONS_MAX_AGE)
            if not fresh:
                self.respond('error', 'No recent detections from perception; cannot plan.')
                return
            self.busy = True
            self.command = command
            self.plan_executor = None
            self.step_sent_at = None
            self.step_acked = False
            self.step_in_flight = False
            detections = dict(self.detections)
        image = self.encode_image() if self.use_image else None
        self.get_logger().info(f'Planning: "{command}" with objects {sorted(detections)}')
        self.respond('planning', f'Planning "{command}"...')
        self.worker_queue.put((self.plan_and_start, (command, detections, image)))

    def encode_image(self):
        msg = self.latest_image
        if msg is None:
            return None
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:  # cv_bridge raises several exception types
            self.get_logger().warn(f'Could not convert camera image: {e}')
            return None
        ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes() if ok else None

    # ------------------------------------------------------------- planning

    def plan_and_start(self, command, detections, image):
        try:
            plan = self.planner.plan(command, detections, image)
        except requests.RequestException as e:
            if not self.keyword_fallback:
                self.end('error', f'VLM planner unreachable: {e}')
                return
            self.get_logger().warn(f'VLM unreachable ({e}); using keyword parser.')
            plan = self.keyword_plan(command, detections)

        if not plan.feasible:
            self.end('rejected', plan.reply, plan)
            return
        with self.lock:
            if not self.busy:
                return
            self.plan_executor = PlanExecutor(command, plan.steps)
            decision = self.plan_executor.start()
            history = format_history(self.plan_executor.history)
        if decision.kind == 'done':
            self.end('done', decision.message, plan, history=history)
            return
        self.respond('accepted', plan.reply, plan)
        self.send_step(decision.step)

    def wait_for_fresh_detections(self, after_stamp, timeout_sim=REPLAN_DETECTIONS_WAIT):
        """Wait until detections_stamp > after_stamp or timeout_sim sim-seconds elapse."""
        deadline_wall = time.monotonic() + REPLAN_WALL_TIMEOUT
        with self.lock:
            while self.busy:
                if self.detections_stamp is not None and self.detections_stamp > after_stamp:
                    return True
                if self.now() - after_stamp >= timeout_sim:
                    return False
                if time.monotonic() >= deadline_wall:
                    return False
                self.detections_cv.wait(timeout=0.1)
        return False

    def replan_and_resume(self, failure_stamp, failed_step, reason_code, reason):
        """Gather fresh scene data on the worker thread, replan, and resume or fail."""
        fresh = self.wait_for_fresh_detections(failure_stamp)
        with self.lock:
            if not self.busy or self.plan_executor is None:
                return
            executor = self.plan_executor
            command = executor.command
            history = list(executor.history)
            detections = dict(self.detections)
            if not fresh:
                decision = executor.apply_replan(None)
                hist = format_history(executor.history)
            else:
                decision = None
                hist = None
        if decision is not None:
            self.get_logger().warn(
                f'No fresh detections within {REPLAN_DETECTIONS_WAIT:.1f}s sim time; stopping.')
            self.end('failed', 'No fresh detections after failure; cannot replan.',
                     history=hist)
            return

        image = self.encode_image() if self.use_image else None
        self.get_logger().info(
            f'Replanning "{command}" after {failed_step} ({reason_code}) '
            f'with objects {sorted(detections)}')

        source = 'vlm'
        try:
            plan = self.planner.replan(
                command, history, failed_step, reason_code, reason, detections, image)
            new_steps = plan.steps if plan.feasible else []
            reply = plan.reply
            source = plan.source
        except requests.RequestException as e:
            if not self.keyword_fallback:
                with self.lock:
                    if not self.busy or self.plan_executor is not executor:
                        return
                    executor.apply_replan(None)
                    hist = format_history(executor.history)
                self.end('failed', f'VLM replan unreachable: {e}', history=hist)
                return
            self.get_logger().warn(f'VLM replan unreachable ({e}); using keyword fallback.')
            new_steps = keyword_replan(executor, detections)
            source = 'keyword'
            reply = ('Retrying remaining steps (keyword fallback).'
                     if new_steps else 'Cannot complete remaining steps (keyword fallback).')

        with self.lock:
            if not self.busy or self.plan_executor is not executor:
                return
            decision = executor.apply_replan(new_steps)
            hist = format_history(executor.history) if decision.kind == 'failed' else None
            queued = list(executor.remaining_steps)
            appended = list(executor.appended_steps)

        if decision.kind == 'failed':
            msg = f'{decision.message} {reply}'.strip() if reply else decision.message
            self.end('failed', msg, history=hist)
            return

        if appended:
            self.get_logger().warn(f'Replan left out {appended}; appended them.')
            with self.lock:
                if self.busy and self.plan_executor is executor:
                    ordered, err = order_for_clearance(executor.remaining_steps, detections)
                    if not err and ordered is not None:
                        executor.steps[executor.index:] = ordered
                        queued = list(executor.remaining_steps)
            reply = f'{reply} (kept the remaining requested steps)'.strip()
        replan_obj = Plan(True, queued, reply, source)
        self.respond('accepted', reply, replan_obj)
        self.send_step(decision.step)

    def keyword_plan(self, command, detections):
        task = parse_command(command)
        if task.get('action') != 'pick_and_place':
            return Plan(False, [], 'I did not understand that (keyword fallback).', 'keyword')
        plan = validate_plan({'feasible': True, 'steps': [task], 'reply': ''}, detections)
        plan.source = 'keyword'
        if plan.feasible:
            plan.reply = f'Moving the {task["object"]} onto the {task["target"]}.'
        return plan

    # ------------------------------------------------------------ execution

    def send_step(self, step, status_message=None):
        with self.lock:
            if not self.busy or self.plan_executor is None:
                return
            self.step_sent_at = self.now()
            self.step_acked = False
            self.step_in_flight = True
            idx = self.plan_executor.index + 1
            total = len(self.plan_executor.steps)
        msg = status_message or f'Step {idx}/{total}: {step["object"]} -> {step["target"]}'
        self.get_logger().info(f'Step {idx}/{total}: {step}')
        self.respond('executing', msg)
        self.task_pub.publish(String(data=json.dumps(step)))

    def status_callback(self, msg):
        try:
            status = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            if not self.busy or self.plan_executor is None:
                return
            step = self.plan_executor.current_step
            kind = match_status_update(status, step, self.step_in_flight, self.step_acked)
            if kind in ('ignore', 'progress'):
                return
            if kind == 'ack':
                self.step_acked = True
                return
            self.step_in_flight = False
            self.step_acked = False
            result = status.get('result')
            reason_code = status.get('reason_code')
            reason = status.get('reason')
            failure_stamp = self.now()
            decision = self.plan_executor.on_result(result, reason_code, reason)
            history = (format_history(self.plan_executor.history)
                       if decision.kind in ('done', 'failed') else None)

        if decision.kind in ('done', 'failed'):
            self.end(decision.kind, decision.message, history=history)
        elif decision.kind == 'send':
            self.send_step(decision.step)
        elif decision.kind == 'retry':
            self.send_step(decision.step, status_message=decision.message)
        elif decision.kind == 'replan':
            self.respond('replanning', decision.message)
            self.worker_queue.put(
                (self.replan_and_resume, (failure_stamp, step, decision.reason_code, reason)))

    def watchdog(self):
        with self.lock:
            waiting = self.busy and self.step_in_flight and not self.step_acked
            stalled = waiting and (self.now() - self.step_sent_at > STEP_ACK_TIMEOUT)
            history = (format_history(self.plan_executor.history)
                       if (stalled and self.plan_executor is not None) else None)
        if stalled:
            self.end('failed', 'The motion planner did not accept the step; stopping.',
                     history=history)

    # -------------------------------------------------------------- replies

    def end(self, status, message, plan=None, history=None):
        with self.lock:
            self.busy = False
            self.plan_executor = None
            self.step_sent_at = None
            self.step_acked = False
            self.step_in_flight = False
            self.detections_cv.notify_all()
        self.respond(status, message, plan, history=history)

    def respond(self, status, message, plan=None, history=None):
        if status in ('error', 'failed'):
            self.get_logger().warn(f'[{status}] {message}')
        else:
            self.get_logger().info(f'[{status}] {message}')
        payload = build_response_payload(status, message, self.command, plan=plan, history=history)
        self.response_pub.publish(String(data=json.dumps(payload)))

    def destroy_node(self):
        with self.lock:
            self.busy = False
            self.detections_cv.notify_all()
        self.worker_queue.put(None)
        if self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VLMPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
