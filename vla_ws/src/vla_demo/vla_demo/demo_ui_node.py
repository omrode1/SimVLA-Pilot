"""Flask web UI and ROS 2 bridge node for the interactive SimVLA-Pilot demo."""

import collections
import datetime
import json
import os
import signal
import threading

import cv2
from cv_bridge import CvBridge
from flask import Flask, jsonify, request, Response
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

from vla_simulation.scene import DEFAULT_MENU_SHAPES, SPAWNABLE_COLORS

DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8080
MAX_RESPONSES = 100
MAX_EVENTS = 30
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
STREAM_FPS = 15.0
JPEG_QUALITY = 85

_STATUS_COLORS_BGR = {
    'done': (113, 204, 46),
    'accepted': (226, 173, 93),
    'executing': (226, 173, 93),
    'planning': (15, 196, 241),
    'replanning': (15, 196, 241),
    'busy': (189, 105, 165),
    'rejected': (60, 76, 231),
    'failed': (60, 76, 231),
    'error': (60, 76, 231),
}


def _color_rgb_to_bgr(rgb) -> tuple[int, int, int]:
    """Convert an RGB sequence (0..1 or 0..255) to an integer BGR tuple."""
    if not rgb or len(rgb) < 3:
        return (200, 200, 200)
    scale = 255.0 if max(float(c) for c in rgb[:3]) <= 1.0 else 1.0
    r, g, b = (int(round(max(0.0, min(255.0, float(c) * scale)))) for c in rgb[:3])
    return (b, g, r)


def _boxes_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _free_label_y(placed, tx, ty, tw, th, height) -> int:
    """Move a label up (then down) until it does not cover an already drawn label."""
    step = th + 7
    for direction in (-1, 1):
        y = ty
        while th + 6 <= y <= height - 4:
            box = (tx - 2, y - th - 4, tx + tw + 4, y + 2)
            if not any(_boxes_overlap(box, other) for other in placed):
                return y
            y += direction * step
    return ty


def draw_detection_overlays(
    bgr: np.ndarray,
    detections: dict,
    objects: dict | None = None,
    latest_response: dict | None = None,
) -> np.ndarray:
    """Return a copy of the BGR frame with detection markers and status banner."""
    canvas = bgr.copy()
    objects = objects or {}
    placed_labels: list[tuple[int, int, int, int]] = []

    for label, det in (detections or {}).items():
        pixel = det.get('pixel')
        if not pixel or len(pixel) < 2:
            continue
        u, v = int(pixel[0]), int(pixel[1])
        obj_meta = objects.get(label, {})
        color = _color_rgb_to_bgr(obj_meta.get('color_rgb'))

        half = 18 if label != 'blue_platform' else 36
        cv2.rectangle(canvas, (u - half, v - half), (u + half, v + half), color, 2)
        cv2.circle(canvas, (u, v), 4, color, -1)
        cv2.circle(canvas, (u, v), 5, (0, 0, 0), 1)

        pos = det.get('position')
        text = label if pos is None else f'{label} z={pos[2]:.2f}m'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = max(2, min(canvas.shape[1] - tw - 6, u - tw // 2))
        ty = max(th + 6, v - half - 6)
        ty = _free_label_y(placed_labels, tx, ty, tw, th, canvas.shape[0])
        placed_labels.append((tx - 2, ty - th - 4, tx + tw + 4, ty + 2))
        cv2.rectangle(canvas, (tx - 2, ty - th - 4), (tx + tw + 4, ty + 2), (20, 20, 20), -1)
        cv2.rectangle(canvas, (tx - 2, ty - th - 4), (tx + 1, ty + 2), color, -1)
        cv2.putText(canvas, text, (tx, ty - 1), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)

    if latest_response:
        status = str(latest_response.get('status', '')).lower()
        msg = str(latest_response.get('message', ''))[:72]
        banner_color = _STATUS_COLORS_BGR.get(status, (200, 200, 200))
        h, w = canvas.shape[:2]
        cv2.rectangle(canvas, (0, h - 28), (w, h), (15, 18, 24), -1)
        cv2.rectangle(canvas, (0, h - 28), (6, h), banner_color, -1)
        line = f'[{status.upper()}] {msg}' if status else msg
        cv2.putText(canvas, line, (14, h - 9), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (240, 240, 240), 1, cv2.LINE_AA)

    return canvas


def _placeholder_frame() -> np.ndarray:
    """Create a dark placeholder image displayed before the first camera frame arrives."""
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 18, dtype=np.uint8)
    text = 'Waiting for /camera/image_raw ...'
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(
        frame, text, ((FRAME_WIDTH - tw) // 2, (FRAME_HEIGHT + th) // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (170, 180, 195), 2, cv2.LINE_AA)
    return frame


def load_index_html() -> str:
    """Load the index.html template from package data or source directory."""
    candidates = [
        os.path.join(os.path.dirname(__file__), 'templates', 'index.html'),
    ]
    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory('vla_demo')
        candidates.insert(0, os.path.join(share_dir, 'templates', 'index.html'))
    except Exception:
        pass
    for path in candidates:
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                return f.read()
    raise FileNotFoundError(f'Could not find index.html in {candidates}')


class DemoState:
    """Thread-safe snapshot of camera, detections, objects, planner responses and events."""

    def __init__(self, shapes=None, colors=None):
        self.lock = threading.Lock()
        self.latest_bgr = None
        self.detections = {}
        self.objects = {}
        self.responses = collections.deque(maxlen=MAX_RESPONSES)
        self.events = collections.deque(maxlen=MAX_EVENTS)
        self.shapes = list(DEFAULT_MENU_SHAPES if shapes is None else shapes)
        self.colors = list(SPAWNABLE_COLORS if colors is None else colors)

    def set_image(self, bgr: np.ndarray) -> None:
        """Store the most recent BGR camera frame."""
        with self.lock:
            self.latest_bgr = bgr

    def set_detections(self, detections: dict) -> None:
        """Store the most recent perception detections dictionary."""
        with self.lock:
            self.detections = detections

    def set_objects(self, objects: dict) -> None:
        """Store the most recent /sim/objects registry dictionary."""
        with self.lock:
            self.objects = objects

    def add_response(self, payload: dict) -> None:
        """Append a /planner/response payload with a local wall-clock timestamp."""
        entry = dict(payload)
        entry['time'] = datetime.datetime.now().strftime('%H:%M:%S')
        with self.lock:
            self.responses.append(entry)

    def add_event(self, payload: dict) -> None:
        """Append a /sim/events payload with a local wall-clock timestamp."""
        entry = dict(payload)
        entry['time'] = datetime.datetime.now().strftime('%H:%M:%S')
        with self.lock:
            self.events.append(entry)

    def snapshot(self) -> dict:
        """Return a JSON-serialisable copy of current state for /api/state."""
        with self.lock:
            return {
                'has_image': self.latest_bgr is not None,
                'detections': dict(self.detections),
                'objects': dict(self.objects),
                'responses': list(self.responses),
                'events': list(self.events),
                'catalog': {
                    'shapes': list(self.shapes),
                    'colors': list(self.colors),
                },
            }

    def render_annotated_jpeg(self) -> bytes:
        """Render the latest camera frame (or placeholder) with overlays as JPEG bytes."""
        with self.lock:
            bgr = None if self.latest_bgr is None else self.latest_bgr.copy()
            detections = dict(self.detections)
            objects = dict(self.objects)
            latest_resp = self.responses[-1] if self.responses else None
        frame = (
            _placeholder_frame()
            if bgr is None
            else draw_detection_overlays(bgr, detections, objects, latest_resp)
        )
        ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            raise RuntimeError('Failed to JPEG-encode camera frame')
        return buf.tobytes()


class DemoBridgeNode(Node):
    """Single ROS 2 node bridging web UI requests to sim, perception and planner topics."""

    def __init__(self, state: DemoState):
        super().__init__('demo_ui_node')
        self.declare_parameter('host', DEFAULT_HOST)
        self.declare_parameter('port', DEFAULT_PORT)

        self.state = state
        self.bridge = CvBridge()

        objects_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.create_subscription(Image, '/camera/image_raw', self._image_cb, 10)
        self.create_subscription(String, '/perception/detections', self._detections_cb, 10)
        self.create_subscription(String, '/planner/response', self._response_cb, 10)
        self.create_subscription(String, '/sim/objects', self._objects_cb, objects_qos)
        self.create_subscription(String, '/sim/events', self._events_cb, 10)

        self.command_pub = self.create_publisher(String, '/user_command', 10)
        self.spawn_pub = self.create_publisher(String, '/sim/spawn', 10)
        self.remove_pub = self.create_publisher(String, '/sim/remove', 10)
        self.reset_pub = self.create_publisher(String, '/sim/reset', 10)
        self.get_logger().info('Demo UI ROS bridge ready.')

    def _image_cb(self, msg: Image) -> None:
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'CV bridge error: {exc}')
            return
        self.state.set_image(bgr)

    def _detections_cb(self, msg: String) -> None:
        try:
            self.state.set_detections(json.loads(msg.data))
        except ValueError as exc:
            self.get_logger().warning(f'Invalid /perception/detections JSON: {exc}')

    def _response_cb(self, msg: String) -> None:
        try:
            self.state.add_response(json.loads(msg.data))
        except ValueError as exc:
            self.get_logger().warning(f'Invalid /planner/response JSON: {exc}')

    def _objects_cb(self, msg: String) -> None:
        try:
            self.state.set_objects(json.loads(msg.data))
        except ValueError as exc:
            self.get_logger().warning(f'Invalid /sim/objects JSON: {exc}')

    def _events_cb(self, msg: String) -> None:
        try:
            self.state.add_event(json.loads(msg.data))
        except ValueError as exc:
            self.get_logger().warning(f'Invalid /sim/events JSON: {exc}')

    def send_command(self, command: str) -> None:
        """Publish a natural-language request to /user_command."""
        self.command_pub.publish(String(data=command))

    def send_spawn(self, shape: str, color: str, position=None) -> None:
        """Publish a spawn request to /sim/spawn."""
        payload = {'shape': shape, 'color': color}
        if position is not None:
            payload['position'] = position
        self.spawn_pub.publish(String(data=json.dumps(payload)))

    def send_remove(self, label: str) -> None:
        """Publish a remove request to /sim/remove."""
        self.remove_pub.publish(String(data=json.dumps({'label': label})))

    def send_reset(self) -> None:
        """Publish a reset request to /sim/reset."""
        self.reset_pub.publish(String(data='{}'))


def create_app(state: DemoState, bridge, stop_event: threading.Event | None = None) -> Flask:
    """Create the Flask application wired to a DemoState and ROS bridge."""
    app = Flask(__name__)
    html_content = load_index_html()
    shutdown_flag = stop_event or threading.Event()

    @app.get('/')
    def index():
        return Response(html_content, mimetype='text/html')

    @app.get('/video_feed')
    def video_feed():
        def generate():
            period = 1.0 / STREAM_FPS
            while not shutdown_flag.is_set():
                frame = state.render_annotated_jpeg()
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
                )
                shutdown_flag.wait(period)

        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.get('/api/state')
    def api_state():
        return jsonify(state.snapshot())

    @app.post('/api/command')
    def api_command():
        body = request.get_json(silent=True) or {}
        cmd = str(body.get('command', '')).strip()
        if not cmd:
            return jsonify({'ok': False, 'message': 'Command must not be empty.'}), 400
        bridge.send_command(cmd)
        return jsonify({'ok': True, 'message': f'Sent command: {cmd}'})

    @app.post('/api/spawn')
    def api_spawn():
        body = request.get_json(silent=True) or {}
        shape = str(body.get('shape', '')).strip()
        color = str(body.get('color', '')).strip()
        position = body.get('position')
        if not shape or not color:
            return jsonify({'ok': False, 'message': 'shape and color are required.'}), 400
        if position is not None:
            if not isinstance(position, (list, tuple)) or len(position) != 2:
                return jsonify({'ok': False, 'message': 'position must be [x, y].'}), 400
            try:
                position = [float(position[0]), float(position[1])]
            except (TypeError, ValueError):
                return jsonify({'ok': False, 'message': 'position must contain numbers.'}), 400
        bridge.send_spawn(shape, color, position=position)
        return jsonify({'ok': True, 'message': f'Spawn requested: {color}_{shape}'})

    @app.post('/api/remove')
    def api_remove():
        body = request.get_json(silent=True) or {}
        label = str(body.get('label', '')).strip()
        if not label:
            return jsonify({'ok': False, 'message': 'label is required.'}), 400
        bridge.send_remove(label)
        return jsonify({'ok': True, 'message': f'Remove requested: {label}'})

    @app.post('/api/reset')
    def api_reset():
        bridge.send_reset()
        return jsonify({'ok': True, 'message': 'Scene reset requested.'})

    return app


def main(args=None):
    """Run the ROS bridge in a background thread and the Flask server on the main thread."""
    rclpy.init(args=args)
    state = DemoState()
    node = DemoBridgeNode(state)
    host = node.get_parameter('host').get_parameter_value().string_value
    port = int(node.get_parameter('port').get_parameter_value().integer_value)
    stop_event = threading.Event()

    def _spin():
        try:
            rclpy.spin(node)
        except Exception:
            pass

    spin_thread = threading.Thread(target=_spin, daemon=True)
    spin_thread.start()

    def _handle_signal(_signum, _frame):
        stop_event.set()
        if rclpy.ok():
            rclpy.shutdown()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    app = create_app(state, node, stop_event=stop_event)
    node.get_logger().info(f'Serving SimVLA-Pilot Demo UI at http://{host}:{port}')
    try:
        app.run(host=host, port=port, threaded=True, use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == '__main__':
    main()
