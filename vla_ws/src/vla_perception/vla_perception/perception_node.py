"""Perception node: YOLOv8 + colour-threshold 3D detections from RGB-D."""

from collections import OrderedDict
import json

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO

from vla_perception import camera_model

# COCO classes we report, mapped to our labels.
YOLO_CLASSES = {
    'cup': 'cup',
    'bottle': 'bottle',
    'bowl': 'bowl',
    'wine glass': 'wine_glass',
}
YOLO_CONF_THRESHOLD = 0.35

# BGR colour ranges for the simulated primitives: label -> (lower, upper).
COLOR_RANGES = {
    'red_cube': ([0, 0, 100], [50, 50, 255]),
    'green_cube': ([0, 100, 0], [50, 255, 50]),
    'yellow_cylinder': ([0, 100, 100], [50, 255, 255]),
    'blue_platform': ([100, 0, 0], [255, 50, 50]),
}

MIN_COMPONENT_AREA = 50
FLOOR_Z_THRESHOLD = 0.005
TOP_SURFACE_BAND = 0.005
MAX_DEPTH_CACHE = 10


def mask_centroid(mask):
    """Return integer (u, v) centroid of a binary mask, or None if empty."""
    m = cv2.moments(mask)
    if m['m00'] > 0:
        return int(m['m10'] / m['m00']), int(m['m01'] / m['m00'])
    return None


def _estimate_region_3d(us, vs, depth_m):
    """Estimate top-surface 3D position, top_z, xy extent, and point count."""
    if depth_m is None or us.size == 0:
        return None, None, None, None

    ds = depth_m[vs, us]
    valid = np.isfinite(ds) & (ds > 0.0) & (ds < camera_model.FAR)
    if not np.any(valid):
        return None, None, None, None

    pts = camera_model.backproject(us[valid], vs[valid], ds[valid])
    pts = pts[pts[:, 2] >= FLOOR_Z_THRESHOLD]
    if pts.shape[0] == 0:
        return None, None, None, None

    max_z = float(np.max(pts[:, 2]))
    top = pts[pts[:, 2] >= max_z - TOP_SURFACE_BAND]
    if top.shape[0] == 0:
        return None, None, None, None

    top_z = float(np.median(top[:, 2]))
    # Midpoint of 5th-95th percentiles resists edge noise and avoids perspective
    # pixel-density bias that shifts medians ~3 cm camera-ward on wide targets.
    p5_x, p95_x = np.percentile(top[:, 0], [5.0, 95.0])
    p5_y, p95_y = np.percentile(top[:, 1], [5.0, 95.0])
    position = [0.5 * float(p5_x + p95_x), 0.5 * float(p5_y + p95_y), top_z]
    extent = [float(p95_x - p5_x), float(p95_y - p5_y)]
    return position, top_z, extent, int(top.shape[0])


def _build_detection(pixel, us, vs, depth_m):
    position, top_z, extent, n_points = _estimate_region_3d(us, vs, depth_m)
    return {
        'pixel': [int(pixel[0]), int(pixel[1])],
        'position': position,
        'top_z': top_z,
        'extent': extent,
        'n_points': n_points,
    }


def detect_objects(bgr, depth_m=None, yolo_boxes=None) -> dict:
    """Detect objects from a BGR image, optional depth map, and optional YOLO boxes."""
    detections = {}
    h, w = bgr.shape[:2]

    if yolo_boxes:
        items = yolo_boxes.items() if isinstance(yolo_boxes, dict) else yolo_boxes
        for label, box in items:
            if label in detections:
                continue
            x1, y1, x2, y2 = (int(v) for v in box)
            x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
            y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
            if x2 <= x1 or y2 <= y1:
                continue
            pixel = ((x1 + x2) // 2, (y1 + y2) // 2)
            if depth_m is not None:
                ys, xs = np.mgrid[y1:y2, x1:x2]
                us, vs = xs.ravel(), ys.ravel()
            else:
                us = vs = np.empty(0, dtype=np.intp)
            detections[label] = _build_detection(pixel, us, vs, depth_m)

    for label, (lower, upper) in COLOR_RANGES.items():
        if label in detections:
            continue
        mask = cv2.inRange(bgr, np.array(lower), np.array(upper))
        num_labels, comp_labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if num_labels <= 1:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = 1 + int(np.argmax(areas))
        if int(stats[best_idx, cv2.CC_STAT_AREA]) < MIN_COMPONENT_AREA:
            continue
        pixel = (int(centroids[best_idx, 0]), int(centroids[best_idx, 1]))
        if depth_m is not None:
            vs, us = np.where(comp_labels == best_idx)
        else:
            us = vs = np.empty(0, dtype=np.intp)
        detections[label] = _build_detection(pixel, us, vs, depth_m)

    return detections


def _stamp_key(msg) -> tuple[int, int]:
    return int(msg.header.stamp.sec), int(msg.header.stamp.nanosec)


class PerceptionNode(Node):
    """ROS 2 perception node pairing RGB and depth frames to publish 3D detections."""

    def __init__(self):
        super().__init__('perception_node')
        self.get_logger().info('Initializing Perception Node...')

        self.declare_parameter('yolo_model', 'yolov8n.pt')
        model_path = self.get_parameter('yolo_model').get_parameter_value().string_value

        self.bridge = CvBridge()
        self.model = YOLO(model_path)  # downloads the weights on first run
        self.depth_by_stamp = OrderedDict()
        self.has_received_depth = False
        self.pending_rgb = None

        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        self.depth_sub = self.create_subscription(
            Image, '/camera/depth/image_raw', self.depth_callback, 10)
        self.detection_pub = self.create_publisher(String, '/perception/detections', 10)
        self.get_logger().info('Perception Node Ready.')

    def _extract_yolo_boxes(self, cv_image):
        h, w = cv_image.shape[:2]
        boxes = {}
        for result in self.model(cv_image, verbose=False):
            for box in result.boxes:
                cls_name = self.model.names.get(int(box.cls[0].item()), '')
                if cls_name not in YOLO_CLASSES:
                    continue
                if float(box.conf[0].item()) < YOLO_CONF_THRESHOLD:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].cpu().numpy())
                x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
                y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
                if x2 <= x1 or y2 <= y1:
                    continue
                label = YOLO_CLASSES[cls_name]
                if label not in boxes:
                    boxes[label] = (x1, y1, x2, y2)
        return boxes

    def _publish_detections(self, bgr, depth_m, yolo_boxes):
        detections = detect_objects(bgr, depth_m=depth_m, yolo_boxes=yolo_boxes)
        if detections:
            self.detection_pub.publish(String(data=json.dumps(detections)))

    def depth_callback(self, msg):
        """Cache depth frames by timestamp and process matching buffered RGB frames."""
        try:
            depth_m = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        except Exception as e:  # cv_bridge raises CvBridgeError and others
            self.get_logger().error(f'Depth CV Bridge Error: {e}')
            return

        self.has_received_depth = True
        key = _stamp_key(msg)
        depth_arr = np.asarray(depth_m, dtype=np.float32)
        self.depth_by_stamp[key] = depth_arr
        self.depth_by_stamp.move_to_end(key)
        while len(self.depth_by_stamp) > MAX_DEPTH_CACHE:
            self.depth_by_stamp.popitem(last=False)

        if self.pending_rgb is not None and self.pending_rgb[0] == key:
            _, bgr, yolo_boxes = self.pending_rgb
            self.pending_rgb = None
            self._publish_detections(bgr, depth_arr, yolo_boxes)

    def image_callback(self, msg):
        """Detect objects from incoming RGB frames paired with matching depth."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:  # cv_bridge raises CvBridgeError and others
            self.get_logger().error(f'CV Bridge Error: {e}')
            return

        yolo_boxes = self._extract_yolo_boxes(cv_image)
        key = _stamp_key(msg)
        depth_m = self.depth_by_stamp.get(key)
        if depth_m is not None:
            self.pending_rgb = None
            self._publish_detections(cv_image, depth_m, yolo_boxes)
            return

        if not self.has_received_depth:
            self.pending_rgb = (key, cv_image, yolo_boxes)
            self._publish_detections(cv_image, None, yolo_boxes)
            return

        # Depth usually arrives right after RGB for the same stamp; flush any
        # prior unmatched RGB as pixel-only before buffering this frame.
        if self.pending_rgb is not None:
            _, old_bgr, old_boxes = self.pending_rgb
            self._publish_detections(old_bgr, None, old_boxes)
        self.pending_rgb = (key, cv_image, yolo_boxes)


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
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
