#!/usr/bin/env python3
"""End-to-end check for act_skill_node using fake camera, joint_states, and /clock."""

import json
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String

DEFAULT_CHECKPOINT = (
    '/home/omrode/Om/simvla-data/train_act_xy/checkpoints/030000/pretrained_model'
)
IMAGE_SIZE = 224
NS_PER_STEP = 100_000_000  # 10 Hz policy rate (0.1 s sim time)
HOME_JOINTS = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]


def _make_rgb_image(rgb: np.ndarray, stamp_ns: int, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp.sec = stamp_ns // 1_000_000_000
    msg.header.stamp.nanosec = stamp_ns % 1_000_000_000
    msg.header.frame_id = frame_id
    msg.height = rgb.shape[0]
    msg.width = rgb.shape[1]
    msg.encoding = 'rgb8'
    msg.is_bigendian = False
    msg.step = rgb.shape[1] * 3
    msg.data = rgb.tobytes()
    return msg


class E2EHarnessNode(Node):
    """Publish fake sim topics and capture /joint_commands and /skill/act/result."""

    def __init__(self) -> None:
        """Create publishers and subscribers matching the simulation interfaces."""
        super().__init__('act_skill_e2e_check')
        self.commands: list[list[float]] = []
        self.results: list[dict] = []

        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.joints_pub = self.create_publisher(Float64MultiArray, '/joint_states', 10)
        self.front_pub = self.create_publisher(Image, '/camera/policy/front', 10)
        self.wrist_pub = self.create_publisher(Image, '/camera/policy/wrist', 10)
        self.goal_pub = self.create_publisher(String, '/skill/act/goal', 10)

        self.create_subscription(Float64MultiArray, '/joint_commands', self._on_cmd, 10)
        self.create_subscription(String, '/skill/act/result', self._on_result, 10)

    def _on_cmd(self, msg: Float64MultiArray) -> None:
        self.commands.append(list(msg.data))

    def _on_result(self, msg: String) -> None:
        self.results.append(json.loads(msg.data))

    def publish_clock(self, stamp_ns: int) -> None:
        """Publish a /clock message at stamp_ns."""
        clock_msg = Clock()
        clock_msg.clock.sec = stamp_ns // 1_000_000_000
        clock_msg.clock.nanosec = stamp_ns % 1_000_000_000
        self.clock_pub.publish(clock_msg)

    def wait_for_subscribers(self, timeout_s: float = 60.0) -> None:
        """Block until act_skill_node subscribes to all required input topics."""
        deadline = time.monotonic() + timeout_s
        pubs = (self.goal_pub, self.joints_pub, self.front_pub, self.wrist_pub, self.clock_pub)
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if all(pub.get_subscription_count() > 0 for pub in pubs):
                return
        counts = {p.topic_name: p.get_subscription_count() for p in pubs}
        raise TimeoutError(f'Timed out waiting for act_skill_node subscribers: {counts}')


def main() -> None:
    """Launch act_skill_node as a subprocess and verify commands and timeout result."""
    checkpoint = os.environ.get('ACT_CHECKPOINT', DEFAULT_CHECKPOINT)
    device = os.environ.get('ACT_DEVICE', 'cuda')
    env = os.environ.copy()
    env.setdefault('ROS_DOMAIN_ID', '42')

    cmd = [
        sys.executable,
        '-m',
        'vla_skills.act_skill_node',
        '--ros-args',
        '-p',
        f'checkpoint:={checkpoint}',
        '-p',
        f'device:={device}',
    ]
    proc = subprocess.Popen(cmd, env=env)
    rclpy.init()
    node = E2EHarnessNode()
    try:
        node.wait_for_subscribers(timeout_s=90.0)
        sim_ns = 1_000_000_000
        node.publish_clock(sim_ns)
        node.joints_pub.publish(Float64MultiArray(data=HOME_JOINTS))
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.05)

        goal = {
            'id': 1,
            'object': 'red_cube',
            'target': 'blue_platform',
            'object_xy': [0.45, -0.10],
            'target_xy': [0.55, 0.15],
            'target_top_z': 0.05,
            'max_seconds': 1.0,
        }
        node.goal_pub.publish(String(data=json.dumps(goal)))
        for _ in range(5):
            rclpy.spin_once(node, timeout_sec=0.05)

        rng = np.random.default_rng(0)
        front_rgb = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        wrist_rgb = rng.integers(0, 256, size=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

        for step in range(1, 25):
            if node.results:
                break
            sim_ns += NS_PER_STEP
            node.publish_clock(sim_ns)
            node.joints_pub.publish(Float64MultiArray(data=HOME_JOINTS))
            node.front_pub.publish(_make_rgb_image(front_rgb, sim_ns, 'policy_front'))
            node.wrist_pub.publish(_make_rgb_image(wrist_rgb, sim_ns, 'policy_wrist'))
            wait_until = time.monotonic() + 0.25
            while time.monotonic() < wait_until and len(node.commands) < step:
                rclpy.spin_once(node, timeout_sec=0.02)
                if node.results:
                    break

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not node.results:
            rclpy.spin_once(node, timeout_sec=0.05)

        assert node.commands, 'No /joint_commands received from act_skill_node'
        for joint_cmd in node.commands:
            assert len(joint_cmd) == 9, f'Expected 9 joint targets, got {len(joint_cmd)}'
            assert all(np.isfinite(v) for v in joint_cmd), f'Non-finite command: {joint_cmd}'
            assert joint_cmd[7] in (0.0, 0.04) and joint_cmd[8] in (0.0, 0.04)

        assert node.results, 'No /skill/act/result received from act_skill_node'
        res = node.results[0]
        assert res['id'] == 1, f'Unexpected goal id: {res}'
        assert res['result'] == 'timeout', f'Expected timeout result, got: {res}'
        assert res['policy_steps'] >= 1, f'Expected >= 1 policy step, got: {res}'
        print(
            f'E2E check passed: {len(node.commands)} joint commands, '
            f'result={res}'
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == '__main__':
    main()
