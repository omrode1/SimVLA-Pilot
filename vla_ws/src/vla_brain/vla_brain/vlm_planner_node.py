"""
VLM planner node: natural-language command -> multi-step plan -> executed step by step.

Subscribes /user_command, /camera/image_raw, /perception/detections and /task_status.
Publishes one pick_and_place step at a time on /task_plan (consumed by planner_node),
and progress / replies for the user as JSON on /planner/response.
"""

import json
import threading

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
import requests
from sensor_msgs.msg import Image
from std_msgs.msg import String

from vla_brain.llm_node import parse_command
from vla_brain.vlm_planner import OllamaPlanner, Plan, validate_plan

DETECTIONS_MAX_AGE = 2.0  # s; older detections are not trusted for planning
STEP_ACK_TIMEOUT = 15.0   # s for planner_node to accept a published step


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
        self.latest_image = None
        self.detections = {}
        self.detections_stamp = None
        self.busy = False
        self.steps = []
        self.step_index = 0
        self.step_sent_at = None
        self.step_acked = False
        self.command = None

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
            detections = dict(self.detections)
        image = self.encode_image() if self.use_image else None
        self.get_logger().info(f'Planning: "{command}" with objects {sorted(detections)}')
        self.respond('planning', f'Planning "{command}"...')
        threading.Thread(target=self.plan_and_start, args=(command, detections, image),
                         daemon=True).start()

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
            self.steps = plan.steps
            self.step_index = 0
        self.respond('accepted', plan.reply, plan)
        self.send_step()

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

    def send_step(self):
        with self.lock:
            step = self.steps[self.step_index]
            self.step_sent_at = self.now()
            self.step_acked = False
        self.get_logger().info(f'Step {self.step_index + 1}/{len(self.steps)}: {step}')
        self.respond('executing', f'Step {self.step_index + 1}/{len(self.steps)}: '
                     f'{step["object"]} -> {step["target"]}')
        self.task_pub.publish(String(data=json.dumps(step)))

    def status_callback(self, msg):
        try:
            status = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            if not self.busy or not self.steps:
                return
            step = self.steps[self.step_index]
            if status.get('task') != step:
                return
            self.step_acked = True
            result = status.get('result')
            if result is None:
                return
            if result != 'success':
                done, message = True, (f'Step {self.step_index + 1} failed '
                                       f'({step["object"]} -> {step["target"]}); stopping.')
                status_word = 'failed'
            elif self.step_index + 1 >= len(self.steps):
                done, message, status_word = True, 'All steps done.', 'done'
            else:
                self.step_index += 1
                done = False
        if done:
            self.end(status_word, message)
        else:
            self.send_step()

    def watchdog(self):
        with self.lock:
            waiting = self.busy and self.steps and not self.step_acked
            stalled = waiting and self.now() - self.step_sent_at > STEP_ACK_TIMEOUT
        if stalled:
            self.end('failed', 'The motion planner did not accept the step; stopping.')

    # -------------------------------------------------------------- replies

    def end(self, status, message, plan=None):
        with self.lock:
            self.busy = False
            self.steps = []
            self.step_index = 0
        self.respond(status, message, plan)

    def respond(self, status, message, plan=None):
        log = self.get_logger().warn if status in ('error', 'failed') else self.get_logger().info
        log(f'[{status}] {message}')
        payload = {'status': status, 'message': message, 'command': self.command}
        if plan is not None:
            payload['steps'] = plan.steps
            payload['source'] = plan.source
        self.response_pub.publish(String(data=json.dumps(payload)))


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
