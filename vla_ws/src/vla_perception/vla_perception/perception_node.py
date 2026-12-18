"""Perception node: YOLOv8 + colour-threshold detections from the sim camera."""

import json

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO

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


def mask_centroid(mask):
    m = cv2.moments(mask)
    if m['m00'] > 0:
        return int(m['m10'] / m['m00']), int(m['m01'] / m['m00'])
    return None


class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception_node')
        self.get_logger().info('Initializing Perception Node...')

        self.declare_parameter('yolo_model', 'yolov8n.pt')
        model_path = self.get_parameter('yolo_model').get_parameter_value().string_value

        self.bridge = CvBridge()
        self.model = YOLO(model_path)  # downloads the weights on first run

        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        self.detection_pub = self.create_publisher(String, '/perception/detections', 10)
        self.get_logger().info('Perception Node Ready.')

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:  # cv_bridge raises CvBridgeError and others
            self.get_logger().error(f'CV Bridge Error: {e}')
            return

        detections = {}
        h, w = cv_image.shape[:2]

        # YOLO boxes for the COCO classes we care about.
        for result in self.model(cv_image, verbose=False):
            for box in result.boxes:
                cls_name = self.model.names.get(int(box.cls[0].item()), '')
                if cls_name not in YOLO_CLASSES:
                    continue
                if float(box.conf[0].item()) < YOLO_CONF_THRESHOLD:
                    continue
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].cpu().numpy())
                x1, x2 = max(0, min(x1, w - 1)), max(0, min(x2, w - 1))
                y1, y2 = max(0, min(y1, h - 1)), max(0, min(y2, h - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                label = YOLO_CLASSES[cls_name]
                if label not in detections:
                    detections[label] = ((x1 + x2) // 2, (y1 + y2) // 2)

        # Colour thresholds for the primitives YOLO does not know.
        for label, (lower, upper) in COLOR_RANGES.items():
            if label in detections:
                continue
            centroid = mask_centroid(cv2.inRange(cv_image, np.array(lower), np.array(upper)))
            if centroid:
                detections[label] = centroid

        if detections:
            self.detection_pub.publish(String(data=json.dumps(detections)))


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
