"""Scripted ROS 2 demo recorder: spawns objects, runs commands, and writes an MP4 video."""

import argparse
import json
import os
import threading
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from vla_demo.demo_ui_node import draw_detection_overlays

TERMINAL_STATUSES = {'done', 'rejected', 'failed', 'error'}
DEFAULT_SPAWNS = (
    ('cylinder', 'orange'),
    ('cube', 'purple'),
    ('cube', 'cyan'),
)
DEFAULT_COMMANDS = (
    'put the orange cylinder on the blue platform',
    'stack the purple cube on the cyan cube',
    'put the red cube on the platform',
)


class DemoRecorderNode(Node):
    """Drives a scripted demo session and writes annotated camera frames to an MP4."""

    def __init__(self, output_path: str, fps: float, frames_dir: str | None = None):
        super().__init__('demo_recorder')
        self.output_path = output_path
        self.fps = fps
        self.frames_dir = frames_dir
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_bgr = None
        self.detections = {}
        self.objects = {}
        self.latest_response = None
        self.responses = []
        self.events = []
        self.writer = None
        self.frame_count = 0

        objects_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Image, '/camera/image_raw', self._image_cb, 10)
        self.create_subscription(String, '/perception/detections', self._detections_cb, 10)
        self.create_subscription(String, '/sim/objects', self._objects_cb, objects_qos)
        self.create_subscription(String, '/planner/response', self._response_cb, 10)
        self.create_subscription(String, '/sim/events', self._events_cb, 10)

        self.command_pub = self.create_publisher(String, '/user_command', 10)
        self.spawn_pub = self.create_publisher(String, '/sim/spawn', 10)
        self.reset_pub = self.create_publisher(String, '/sim/reset', 10)

    def _image_cb(self, msg: Image) -> None:
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'CV bridge error: {exc}')
            return
        with self.lock:
            self.latest_bgr = bgr
            detections = dict(self.detections)
            objects = dict(self.objects)
            latest_resp = dict(self.latest_response) if self.latest_response else None
        annotated = draw_detection_overlays(bgr, detections, objects, latest_resp)
        if self.writer is None:
            parent = os.path.dirname(os.path.abspath(self.output_path))
            os.makedirs(parent, exist_ok=True)
            h, w = annotated.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))
        self.writer.write(annotated)
        self.frame_count += 1

    def _detections_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.detections = data

    def _objects_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.objects = data

    def _response_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.latest_response = data
            self.responses.append(data)

    def _events_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.events.append(data)

    def save_keyframe(self, filename: str) -> str | None:
        """Save the current annotated frame to frames_dir/filename if configured."""
        if not self.frames_dir:
            return None
        os.makedirs(self.frames_dir, exist_ok=True)
        with self.lock:
            if self.latest_bgr is None:
                return None
            bgr = self.latest_bgr.copy()
            detections = dict(self.detections)
            objects = dict(self.objects)
            latest_resp = dict(self.latest_response) if self.latest_response else None
        annotated = draw_detection_overlays(bgr, detections, objects, latest_resp)
        path = os.path.join(self.frames_dir, filename)
        cv2.imwrite(path, annotated)
        return path

    def close(self) -> None:
        """Release the VideoWriter if opened."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def _wait_until(predicate, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def run_demo(
    node: DemoRecorderNode,
    spawns=DEFAULT_SPAWNS,
    commands=DEFAULT_COMMANDS,
    cmd_timeout_s: float = 150.0,
) -> dict:
    """Execute reset, spawns, detection checks, and commands, returning a summary dict."""
    summary = {
        'spawns': [],
        'detection_latency_s': None,
        'detections': {},
        'commands': [],
        'keyframes': [],
        'frames_written': 0,
    }

    if not _wait_until(
            lambda: node.latest_bgr is not None and bool(node.objects), 45.0):
        raise RuntimeError('Timed out waiting for /camera/image_raw and /sim/objects')

    # Reset scene to DEFAULT_LAYOUT.
    with node.lock:
        ev_idx = len(node.events)
    node.reset_pub.publish(String(data='{}'))
    _wait_until(lambda: len(node.events) > ev_idx, 15.0)
    time.sleep(1.0)

    # Spawn requested objects.
    spawn_labels = []
    for shape, color in spawns:
        with node.lock:
            ev_idx = len(node.events)
        node.spawn_pub.publish(String(data=json.dumps({'shape': shape, 'color': color})))
        ok = _wait_until(lambda idx=ev_idx: len(node.events) > idx, 15.0)
        event = node.events[-1] if ok else {'ok': False, 'message': 'timeout'}
        summary['spawns'].append(event)
        if event.get('ok') and event.get('label'):
            spawn_labels.append(event['label'])

    # Wait for spawned labels to appear in /perception/detections.
    t0 = time.monotonic()
    _wait_until(
        lambda: all(lbl in node.detections for lbl in spawn_labels), 15.0)
    summary['detection_latency_s'] = round(time.monotonic() - t0, 3)
    with node.lock:
        summary['detections'] = {
            lbl: node.detections.get(lbl) for lbl in spawn_labels
        }

    time.sleep(1.0)
    kf = node.save_keyframe('frame_1_spawned.png')
    if kf:
        summary['keyframes'].append(kf)

    # Execute commands sequentially.
    for idx, cmd in enumerate(commands):
        with node.lock:
            resp_idx = len(node.responses)
        node.command_pub.publish(String(data=cmd))

        final_resp = None
        deadline = time.monotonic() + cmd_timeout_s
        saved_mid = False
        while time.monotonic() < deadline:
            with node.lock:
                new_resps = list(node.responses[resp_idx:])
            if idx == 0 and not saved_mid and any(
                    r.get('status') == 'executing' for r in new_resps):
                time.sleep(3.0)
                kf = node.save_keyframe('frame_2_executing.png')
                if kf:
                    summary['keyframes'].append(kf)
                saved_mid = True
            for r in reversed(new_resps):
                if r.get('command') == cmd and r.get('status') in TERMINAL_STATUSES:
                    final_resp = r
                    break
            if final_resp is not None:
                break
            time.sleep(0.2)

        summary['commands'].append({
            'command': cmd,
            'final_response': final_resp or {'status': 'timeout', 'message': 'command timed out'},
        })
        time.sleep(1.0)

    kf = node.save_keyframe('frame_3_final.png')
    if kf:
        summary['keyframes'].append(kf)

    summary['frames_written'] = node.frame_count
    return summary


def main(args=None):
    """Parse CLI arguments and record the scripted demo."""
    parser = argparse.ArgumentParser(description='Record scripted SimVLA-Pilot demo to MP4.')
    parser.add_argument('--output', required=True, help='Output MP4 file path.')
    parser.add_argument(
        '--frames-dir', default=None, help='Optional directory for key PNG frames.')
    parser.add_argument('--fps', type=float, default=10.0, help='Video frame rate.')
    parser.add_argument('--cmd-timeout', type=float, default=150.0,
                        help='Timeout per command in seconds.')
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = DemoRecorderNode(parsed.output, fps=parsed.fps, frames_dir=parsed.frames_dir)
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    try:
        summary = run_demo(node, cmd_timeout_s=parsed.cmd_timeout)
        print(json.dumps(summary, indent=2))
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
