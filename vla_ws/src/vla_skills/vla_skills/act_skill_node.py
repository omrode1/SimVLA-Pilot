"""
ROS 2 node that executes the learned ACT pick-and-place skill on synchronized policy frames.

Run under venv-lerobot with the colcon install on PYTHONPATH:
  venv-lerobot/bin/python -m vla_skills.act_skill_node --ros-args -p checkpoint:=<dir>
"""

import json
from typing import Any

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String

from vla_skills.act_skill import (
    action_to_joint_command,
    build_state,
    format_result,
    image_bytes_to_rgb,
    JOINT_STATE_DIM,
    load_policy,
    NUM_ARM_JOINTS,
    parse_cancel,
    parse_goal,
    PROPRIO_DIM,
    ReleaseDetector,
    RESULT_CANCELLED,
    RESULT_ERROR,
    RESULT_RELEASED,
    select_policy_action,
    warmup_policy,
)
from vla_skills.placement import PlacementCorrector

JOINT_STATES_TOPIC = '/joint_states'
JOINT_COMMANDS_TOPIC = '/joint_commands'
FRONT_IMAGE_TOPIC = '/camera/policy/front'
WRIST_IMAGE_TOPIC = '/camera/policy/wrist'
GOAL_TOPIC = '/skill/act/goal'
CANCEL_TOPIC = '/skill/act/cancel'
RESULT_TOPIC = '/skill/act/result'

DEFAULT_DEVICE = 'cuda'
QOS_DEPTH = 10
MAX_PENDING_FRAMES = 4
NS_PER_SECOND = 1_000_000_000


def _stamp_ns(msg: Image) -> int:
    stamp = msg.header.stamp
    return int(stamp.sec) * NS_PER_SECOND + int(stamp.nanosec)


class ActSkillNode(Node):
    """Execute /skill/act/goal requests using a LeRobot ACT policy."""

    def __init__(self) -> None:
        """Declare parameters, load and warm up the policy, and wire ROS interfaces."""
        super().__init__('act_skill_node')
        if not self.get_parameter('use_sim_time').get_parameter_value().bool_value:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('checkpoint', '')
        self.declare_parameter('device', DEFAULT_DEVICE)
        checkpoint = self.get_parameter('checkpoint').get_parameter_value().string_value
        device = self.get_parameter('device').get_parameter_value().string_value
        if not checkpoint:
            raise ValueError('Parameter "checkpoint" is required')

        self.get_logger().info(f'Loading ACT policy from {checkpoint} on {device}...')
        self.policy, self.preprocessor, self.postprocessor = load_policy(
            checkpoint, device=device
        )
        warmup_policy(self.policy, self.preprocessor, self.postprocessor)
        self.get_logger().info('ACT policy loaded and warmed up.')

        self._latest_joints: np.ndarray | None = None
        self._pending_front: dict[int, np.ndarray] = {}
        self._pending_wrist: dict[int, np.ndarray] = {}
        self._last_processed_stamp_ns: int | None = None
        self._active_goal: dict[str, Any] | None = None
        self._detector: ReleaseDetector | None = None
        self._corrector: PlacementCorrector | None = None

        self.joint_cmd_pub = self.create_publisher(
            Float64MultiArray, JOINT_COMMANDS_TOPIC, QOS_DEPTH
        )
        self.result_pub = self.create_publisher(String, RESULT_TOPIC, QOS_DEPTH)

        self.create_subscription(
            Float64MultiArray, JOINT_STATES_TOPIC, self._on_joint_states, QOS_DEPTH
        )
        self.create_subscription(
            Image, FRONT_IMAGE_TOPIC, self._on_front_image, QOS_DEPTH
        )
        self.create_subscription(
            Image, WRIST_IMAGE_TOPIC, self._on_wrist_image, QOS_DEPTH
        )
        self.create_subscription(String, GOAL_TOPIC, self._on_goal, QOS_DEPTH)
        self.create_subscription(String, CANCEL_TOPIC, self._on_cancel, QOS_DEPTH)

    def _now_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _publish_result(self, goal_id: int, result: str, message: str, policy_steps: int) -> None:
        payload = format_result(goal_id, result, message, policy_steps)
        self.result_pub.publish(String(data=payload))
        self.get_logger().info(
            f'Goal {goal_id} end: result={result} policy_steps={policy_steps} ({message})'
        )

    def _finish_active_goal(self, result: str, message: str) -> None:
        goal = self._active_goal
        if goal is None:
            return
        self._active_goal = None
        self._detector = None
        self._corrector = None
        self._pending_front.clear()
        self._pending_wrist.clear()
        self._publish_result(goal['id'], result, message, goal['policy_steps'])

    def _on_joint_states(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= JOINT_STATE_DIM:
            self._latest_joints = np.asarray(msg.data[:JOINT_STATE_DIM], dtype=np.float32)

    def _on_goal(self, msg: String) -> None:
        try:
            parsed = parse_goal(msg.data)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            error_id = -1
            try:
                raw = json.loads(msg.data)
                if isinstance(raw, dict) and isinstance(raw.get('id'), int) and not isinstance(
                    raw.get('id'), bool
                ):
                    error_id = raw['id']
            except (ValueError, TypeError):
                pass
            self._publish_result(error_id, RESULT_ERROR, f'invalid goal: {exc}', 0)
            return

        if self._active_goal is not None:
            if self._detector is not None:
                self._detector.cancel()
            self._finish_active_goal(RESULT_CANCELLED, 'preempted by new goal')

        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        self._pending_front.clear()
        self._pending_wrist.clear()
        self._last_processed_stamp_ns = None

        now_ns = self._now_ns()
        parsed['start_sim_ns'] = now_ns if now_ns > 0 else None
        parsed['policy_steps'] = 0
        self._active_goal = parsed
        self._detector = ReleaseDetector(max_seconds=parsed['max_seconds'])
        self._corrector = PlacementCorrector(
            parsed['target_xy'], parsed['target_top_z'], parsed['object_bottom_z'])
        self.get_logger().info(
            f"Goal {parsed['id']} start: {parsed['object']} {parsed['object_xy']} -> "
            f"{parsed['target']} {parsed['target_xy']}, max_seconds={parsed['max_seconds']:.2f}"
        )

    def _on_cancel(self, msg: String) -> None:
        try:
            cancel_id = parse_cancel(msg.data)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self.get_logger().warn(f'Ignoring invalid cancel message: {exc}')
            return

        if self._active_goal is not None and cancel_id == self._active_goal['id']:
            if self._detector is not None:
                self._detector.cancel()
            self._finish_active_goal(RESULT_CANCELLED, 'cancelled by request')

    def _store_frame(self, buffer: dict[int, np.ndarray], msg: Image) -> None:
        if self._active_goal is None:
            return
        stamp = _stamp_ns(msg)
        if self._last_processed_stamp_ns is not None and stamp <= self._last_processed_stamp_ns:
            return
        try:
            rgb = image_bytes_to_rgb(msg.data, msg.height, msg.width, msg.step, msg.encoding)
        except ValueError as exc:
            self._finish_active_goal(RESULT_ERROR, f'invalid image: {exc}')
            return
        buffer[stamp] = rgb
        while len(buffer) > MAX_PENDING_FRAMES:
            oldest = min(buffer)
            del buffer[oldest]
        self._try_step_matched_pair(stamp)

    def _on_front_image(self, msg: Image) -> None:
        self._store_frame(self._pending_front, msg)

    def _on_wrist_image(self, msg: Image) -> None:
        self._store_frame(self._pending_wrist, msg)

    def _try_step_matched_pair(self, stamp: int) -> None:
        if self._active_goal is None or self._detector is None:
            return
        if stamp not in self._pending_front or stamp not in self._pending_wrist:
            return
        if self._latest_joints is None:
            return

        front_rgb = self._pending_front.pop(stamp)
        wrist_rgb = self._pending_wrist.pop(stamp)
        self._pending_front = {k: v for k, v in self._pending_front.items() if k > stamp}
        self._pending_wrist = {k: v for k, v in self._pending_wrist.items() if k > stamp}
        self._last_processed_stamp_ns = stamp

        goal = self._active_goal
        detector = self._detector
        corrector = self._corrector
        now_ns = self._now_ns()
        if goal['start_sim_ns'] is None:
            goal['start_sim_ns'] = now_ns if now_ns > 0 else stamp
        ref_ns = now_ns if now_ns > 0 else stamp
        elapsed_s = max(0.0, (ref_ns - goal['start_sim_ns']) / NS_PER_SECOND)

        joints = self._latest_joints
        try:
            state = build_state(joints, goal['object_xy'], goal['target_xy'])
            action = select_policy_action(
                self.policy,
                self.preprocessor,
                self.postprocessor,
                front_rgb,
                wrist_rgb,
                state,
                task='',
            )
            following = not corrector.active
            action = corrector.step(state[:PROPRIO_DIM], action)
            if following and corrector.active:
                self.get_logger().info(
                    f"Goal {goal['id']}: centring before release, "
                    f'{corrector.correction * 100:.1f} cm off')
            command = action_to_joint_command(action)
        except Exception as exc:  # noqa: BLE001
            self._finish_active_goal(RESULT_ERROR, f'policy step failed: {exc}')
            return

        self.joint_cmd_pub.publish(Float64MultiArray(data=command))
        goal['policy_steps'] += 1

        measured_width = float(joints[NUM_ARM_JOINTS] + joints[NUM_ARM_JOINTS + 1])
        outcome = detector.update(
            gripper_command=float(action[NUM_ARM_JOINTS]),
            measured_width=measured_width,
            elapsed_seconds=elapsed_s,
        )
        if corrector.done:
            outcome = RESULT_RELEASED
        elif corrector.active and outcome == RESULT_RELEASED:
            outcome = None  # let the scripted retreat finish
        if outcome is not None:
            self._finish_active_goal(outcome, outcome)


def main(args: Any = None) -> None:
    """Run the ACT skill node until interrupted."""
    rclpy.init(args=args)
    node = ActSkillNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
