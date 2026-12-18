"""PyBullet simulation node: Franka Panda, tabletop scene and a fixed RGB-D camera."""

import json

from cv_bridge import CvBridge
import numpy as np
import pybullet as p
import pybullet_data
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64MultiArray, String

from vla_simulation.scene import DEFAULT_LAYOUT, random_layout, spawn_scene

PHYSICS_HZ = 240
CAMERA_EVERY_N_STEPS = 24      # 10 Hz in simulated time
JOINT_STATE_EVERY_N_STEPS = 8  # 30 Hz in simulated time

HOME_JOINTS = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]

CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FOV_DEG = 60.0  # vertical field of view, as PyBullet defines it
CAM_NEAR = 0.1
CAM_FAR = 100.0

# Soft position control: low gain plus damping keeps the arm from buzzing.
MOTOR_FORCE = 60.0
MOTOR_POSITION_GAIN = 0.06
MOTOR_VELOCITY_GAIN = 1.2
# The fingers need a stiffer servo than the arm, or a grasp takes seconds to close.
FINGER_FORCE = 40.0
FINGER_POSITION_GAIN = 0.3
FINGER_VELOCITY_GAIN = 1.0
NUM_ARM_JOINTS = 7


class VLASimulationNode(Node):

    def __init__(self):
        super().__init__('vla_simulation_node')
        self.get_logger().info('Initializing VLA Simulation Node...')

        self.declare_parameter('use_gui', True)
        self.use_gui = self.get_parameter('use_gui').get_parameter_value().bool_value
        self.declare_parameter('scene_seed', -1)
        self.scene_seed = self.get_parameter('scene_seed').get_parameter_value().integer_value
        # Testing only: lets an end-to-end test inject failures by moving objects.
        self.declare_parameter('debug_topics', False)
        self.debug_topics = self.get_parameter('debug_topics').get_parameter_value().bool_value

        self.physics_client = p.connect(p.GUI if self.use_gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setRealTimeSimulation(0)  # stepped manually by a timer

        self.plane_id = p.loadURDF('plane.urdf')
        self.robot_id = p.loadURDF('franka_panda/panda.urdf', useFixedBase=True)
        for i, q in enumerate(HOME_JOINTS):
            p.resetJointState(self.robot_id, i, q)

        # Movable joints: 7 arm joints followed by the 2 finger joints.
        self.movable_joints = []
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            if info[2] != p.JOINT_FIXED:
                self.movable_joints.append(i)
            if b'finger' in info[1]:
                p.changeDynamics(self.robot_id, i, lateralFriction=2.0, spinningFriction=0.1)

        self.spawn_scene()
        self.setup_camera()

        self.joint_sub = self.create_subscription(
            Float64MultiArray, '/joint_commands', self.joint_callback, 10)
        self.joint_pub = self.create_publisher(Float64MultiArray, '/joint_states', 10)
        if self.debug_topics:
            self.create_subscription(String, '/sim/debug/set_pose', self.set_pose_callback, 10)
            self.get_logger().warn('Debug topic /sim/debug/set_pose enabled (testing only).')

        # The simulator owns time: it publishes /clock, and the other nodes run with
        # use_sim_time, so their timing is right however fast the physics runs.
        # Camera and joint states are emitted every N physics steps, i.e. in sim time.
        self.clock_pub = self.create_publisher(Clock, '/clock', 10)
        self.step_count = 0
        self.physics_timer = self.create_timer(1.0 / PHYSICS_HZ, self.step_simulation)

        self.get_logger().info('VLA Simulation Node Ready.')

    def setup_camera(self):
        self.bridge = CvBridge()
        self.image_pub = self.create_publisher(Image, '/camera/image_raw', 10)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 10)
        self.cam_info_pub = self.create_publisher(CameraInfo, '/camera/camera_info', 10)

        # Fixed camera above the table, looking down at an angle.
        self.view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.5, 0, 0], distance=1.0,
            yaw=90, pitch=-40, roll=0, upAxisIndex=2)
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=CAM_FOV_DEG, aspect=CAM_WIDTH / CAM_HEIGHT, nearVal=CAM_NEAR, farVal=CAM_FAR)

        # Intrinsics: the FOV is vertical and pixels are square.
        fy = (CAM_HEIGHT / 2.0) / np.tan(np.deg2rad(CAM_FOV_DEG) / 2.0)
        fx = fy
        cx = CAM_WIDTH / 2.0
        cy = CAM_HEIGHT / 2.0
        self.cam_info = CameraInfo()
        self.cam_info.height = CAM_HEIGHT
        self.cam_info.width = CAM_WIDTH
        self.cam_info.distortion_model = 'plumb_bob'
        self.cam_info.d = [0.0] * 5
        self.cam_info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.cam_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.cam_info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

    def spawn_scene(self):
        layout = DEFAULT_LAYOUT if self.scene_seed < 0 else random_layout(self.scene_seed)
        self.scene_bodies = spawn_scene(layout, client_id=self.physics_client)
        self.platform_id = self.scene_bodies['blue_platform']
        self.cube_id = self.scene_bodies['red_cube']
        self.green_cube_id = self.scene_bodies['green_cube']
        self.yellow_cyl_id = self.scene_bodies['yellow_cylinder']
        self.cup_id = self.scene_bodies['cup']

        self.get_logger().info(
            'Scene Spawned: Red/Green Cubes, Yellow Cylinder, Blue Platform, White Cup.')

    def joint_callback(self, msg):
        # Expected: 7 arm joints + 2 finger joints, in movable-joint order.
        count = min(len(msg.data), len(self.movable_joints))
        if count == 0:
            return
        n_arm = min(count, NUM_ARM_JOINTS)
        p.setJointMotorControlArray(
            self.robot_id,
            self.movable_joints[:n_arm],
            p.POSITION_CONTROL,
            targetPositions=list(msg.data[:n_arm]),
            forces=[MOTOR_FORCE] * n_arm,
            positionGains=[MOTOR_POSITION_GAIN] * n_arm,
            velocityGains=[MOTOR_VELOCITY_GAIN] * n_arm,
        )
        n_fingers = count - n_arm
        if n_fingers > 0:
            p.setJointMotorControlArray(
                self.robot_id,
                self.movable_joints[n_arm:count],
                p.POSITION_CONTROL,
                targetPositions=list(msg.data[n_arm:count]),
                forces=[FINGER_FORCE] * n_fingers,
                positionGains=[FINGER_POSITION_GAIN] * n_fingers,
                velocityGains=[FINGER_VELOCITY_GAIN] * n_fingers,
            )

    def set_pose_callback(self, msg):
        """Teleport an object upright to {"label", "position": [x, y, z]} (testing only)."""
        try:
            req = json.loads(msg.data)
            body = self.scene_bodies[req['label']]
            pos = [float(v) for v in req['position'][:3]]
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().error(f'Bad /sim/debug/set_pose request {msg.data!r}: {e}')
            return
        p.resetBasePositionAndOrientation(body, pos, [0, 0, 0, 1])
        p.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0])
        self.get_logger().warn(f'Debug: moved {req["label"]} to {pos}')

    def sim_time(self):
        return Time(nanoseconds=self.step_count * 1_000_000_000 // PHYSICS_HZ)

    def step_simulation(self):
        p.stepSimulation()
        self.step_count += 1
        self.clock_pub.publish(Clock(clock=self.sim_time().to_msg()))
        if self.step_count % JOINT_STATE_EVERY_N_STEPS == 0:
            self.publish_joint_states()
        if self.step_count % CAMERA_EVERY_N_STEPS == 0:
            self.publish_camera_feed()

    def publish_camera_feed(self):
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self.use_gui else p.ER_TINY_RENDERER
        images = p.getCameraImage(CAM_WIDTH, CAM_HEIGHT, self.view_matrix, self.proj_matrix,
                                  renderer=renderer)

        rgb = np.reshape(images[2], (CAM_HEIGHT, CAM_WIDTH, 4))[:, :, :3].astype(np.uint8)
        ros_image = self.bridge.cv2_to_imgmsg(rgb, encoding='rgb8')
        ros_image.header.stamp = self.sim_time().to_msg()
        ros_image.header.frame_id = 'camera_link'
        self.image_pub.publish(ros_image)

        self.cam_info.header = ros_image.header
        self.cam_info_pub.publish(self.cam_info)

        # OpenGL depth buffer -> metric depth along the optical axis.
        depth_buffer = np.reshape(images[3], (CAM_HEIGHT, CAM_WIDTH))
        depth_m = (2.0 * CAM_NEAR * CAM_FAR) / (
            CAM_FAR + CAM_NEAR - (2.0 * depth_buffer - 1.0) * (CAM_FAR - CAM_NEAR))
        depth_msg = Image()
        depth_msg.header = ros_image.header
        depth_msg.height = CAM_HEIGHT
        depth_msg.width = CAM_WIDTH
        depth_msg.encoding = '32FC1'
        depth_msg.is_bigendian = False
        depth_msg.step = CAM_WIDTH * 4
        depth_msg.data = depth_m.astype(np.float32).tobytes()
        self.depth_pub.publish(depth_msg)

    def publish_joint_states(self):
        states = p.getJointStates(self.robot_id, self.movable_joints)
        msg = Float64MultiArray()
        msg.data = [float(s[0]) for s in states]
        self.joint_pub.publish(msg)

    def destroy_node(self):
        if p.isConnected(self.physics_client):
            p.disconnect(self.physics_client)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VLASimulationNode()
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
