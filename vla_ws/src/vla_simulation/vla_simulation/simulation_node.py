"""PyBullet simulation node: Franka Panda, tabletop scene and a fixed RGB-D camera."""

import collections
import copy
import json

from cv_bridge import CvBridge
import numpy as np
import pybullet as p
import pybullet_data
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64MultiArray, String

from vla_simulation.policy_cameras import render_policy_cameras
from vla_simulation.scene import (
    DEFAULT_LAYOUT,
    find_free_spawn_position,
    is_position_free,
    layout_to_registry,
    make_spawn_spec,
    object_half_height,
    random_layout,
    RESERVED_COLORS,
    reset_layout,
    SHAPE_CATALOG,
    spawn_object,
    spawn_scene,
    used_colors,
)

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
# Mechanical rack-and-pinion coupling of the Panda fingers (PyBullet ignores URDF <mimic>).
FINGER_GEAR_RATIO = -1.0
FINGER_GEAR_ERP = 0.2
FINGER_GEAR_MAX_FORCE = 100.0
NUM_ARM_JOINTS = 7


def couple_panda_fingers(
    robot_id: int,
    finger_joints: list[int] | tuple[int, ...],
    client_id: int = 0,
) -> int:
    """Couple the two Panda prismatic fingers so they move symmetrically (q1 == q2)."""
    constraint_id = p.createConstraint(
        robot_id,
        finger_joints[0],
        robot_id,
        finger_joints[1],
        jointType=p.JOINT_GEAR,
        jointAxis=[0, 1, 0],
        parentFramePosition=[0, 0, 0],
        childFramePosition=[0, 0, 0],
        physicsClientId=client_id,
    )
    p.changeConstraint(
        constraint_id,
        gearRatio=FINGER_GEAR_RATIO,
        erp=FINGER_GEAR_ERP,
        maxForce=FINGER_GEAR_MAX_FORCE,
        physicsClientId=client_id,
    )
    return constraint_id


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
        # Off by default so existing stacks pay no extra software-render cost.
        self.declare_parameter('policy_cameras', False)
        self.policy_cameras = (
            self.get_parameter('policy_cameras').get_parameter_value().bool_value
        )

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
        if len(self.movable_joints) >= NUM_ARM_JOINTS + 2:
            self.finger_gear_id = couple_panda_fingers(
                self.robot_id,
                self.movable_joints[NUM_ARM_JOINTS:NUM_ARM_JOINTS + 2],
                client_id=self.physics_client,
            )

        self.pending_scene_commands = collections.deque()
        self.scene_objects = {}
        self.scene_bodies = {}

        objects_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.objects_pub = self.create_publisher(String, '/sim/objects', objects_qos)
        self.events_pub = self.create_publisher(String, '/sim/events', 10)

        self.spawn_scene()
        self.setup_camera()

        self.joint_sub = self.create_subscription(
            Float64MultiArray, '/joint_commands', self.joint_callback, 10)
        self.joint_pub = self.create_publisher(Float64MultiArray, '/joint_states', 10)
        self.create_subscription(String, '/sim/spawn', self._queue_spawn, 10)
        self.create_subscription(String, '/sim/remove', self._queue_remove, 10)
        self.create_subscription(String, '/sim/reset', self._queue_reset, 10)
        if self.debug_topics:
            self.create_subscription(String, '/sim/debug/set_pose', self.set_pose_callback, 10)
            self.poses_pub = self.create_publisher(String, '/sim/debug/poses', 10)
            self.create_subscription(
                String, '/sim/debug/get_poses', self._queue_get_poses, 10)
            self.get_logger().warn(
                'Debug topics /sim/debug/set_pose and /sim/debug/get_poses enabled (testing only).'
            )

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
        if self.policy_cameras:
            self.policy_front_pub = self.create_publisher(Image, '/camera/policy/front', 10)
            self.policy_wrist_pub = self.create_publisher(Image, '/camera/policy/wrist', 10)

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

    def spawn_scene(self, layout=None):
        if layout is None:
            layout = DEFAULT_LAYOUT if self.scene_seed < 0 else random_layout(self.scene_seed)
        copied = [copy.deepcopy(obj) for obj in layout]
        self.scene_bodies = spawn_scene(copied, client_id=self.physics_client)
        self.scene_objects = {obj['label']: obj for obj in copied}
        self.platform_id = self.scene_bodies.get('blue_platform')
        self.cube_id = self.scene_bodies.get('red_cube')
        self.green_cube_id = self.scene_bodies.get('green_cube')
        self.yellow_cyl_id = self.scene_bodies.get('yellow_cylinder')
        self.cup_id = self.scene_bodies.get('cup')
        self._publish_objects()

        self.get_logger().info(
            'Scene Spawned: ' + ', '.join(sorted(self.scene_bodies)) + '.')

    def _publish_objects(self):
        payload = layout_to_registry(list(self.scene_objects.values()))
        self.objects_pub.publish(String(data=json.dumps(payload)))

    def _publish_event(self, ok: bool, message: str, label: str | None = None):
        payload = {'ok': bool(ok), 'message': message}
        if label is not None:
            payload['label'] = label
        self.events_pub.publish(String(data=json.dumps(payload)))

    def _queue_spawn(self, msg):
        self.pending_scene_commands.append(('spawn', msg.data))

    def _queue_remove(self, msg):
        self.pending_scene_commands.append(('remove', msg.data))

    def _queue_reset(self, msg):
        self.pending_scene_commands.append(('reset', msg.data))

    def _queue_get_poses(self, msg):
        self.pending_scene_commands.append(('get_poses', msg.data))

    def _process_scene_commands(self):
        while self.pending_scene_commands:
            kind, raw = self.pending_scene_commands.popleft()
            if kind == 'spawn':
                self._handle_spawn(raw)
            elif kind == 'remove':
                self._handle_remove(raw)
            elif kind == 'reset':
                self._handle_reset(raw)
            elif kind == 'get_poses':
                self._handle_get_poses()

    def _handle_spawn(self, raw: str):
        try:
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError('expected JSON object')
            shape = str(req['shape']).strip()
            color = str(req['color']).strip()
        except (ValueError, KeyError, TypeError) as e:
            self._publish_event(False, f'Invalid spawn request: {e}')
            return

        if shape not in SHAPE_CATALOG:
            self._publish_event(False, f'Unknown shape {shape!r}.')
            return
        if color in RESERVED_COLORS:
            self._publish_event(False, f'Color {color!r} is reserved for the platform.')
            return
        if color in used_colors(list(self.scene_objects.values())):
            self._publish_event(False, f'Color {color!r} is already in use.')
            return

        try:
            spec = make_spawn_spec(shape, color, (0.0, 0.0))
        except ValueError as e:
            self._publish_event(False, str(e))
            return

        existing = list(self.scene_objects.values())
        pos_req = req.get('position')
        if pos_req is None:
            xy = find_free_spawn_position(existing)
            if xy is None:
                self._publish_event(False, 'No free reachable spot available on the table.')
                return
        else:
            if not isinstance(pos_req, (list, tuple)) or len(pos_req) != 2:
                self._publish_event(False, 'position must be [x, y].')
                return
            try:
                xy = (float(pos_req[0]), float(pos_req[1]))
            except (TypeError, ValueError):
                self._publish_event(False, 'position must contain numbers.')
                return
            ok, reason = is_position_free(xy, existing)
            if not ok:
                self._publish_event(False, reason)
                return

        spec['position'][0] = float(xy[0])
        spec['position'][1] = float(xy[1])
        body_id = spawn_object(spec, client_id=self.physics_client)
        label = spec['label']
        self.scene_bodies[label] = body_id
        self.scene_objects[label] = spec
        self._publish_objects()
        top_z = spec['position'][2] + object_half_height(spec)
        msg = (
            f'Spawned {label} at ({xy[0]:.3f}, {xy[1]:.3f}, {spec["position"][2]:.3f}) '
            f'top_z={top_z:.3f}.'
        )
        self.get_logger().info(msg)
        self._publish_event(True, msg, label=label)

    def _handle_remove(self, raw: str):
        try:
            req = json.loads(raw)
            if not isinstance(req, dict):
                raise ValueError('expected JSON object')
            label = str(req['label']).strip()
        except (ValueError, KeyError, TypeError) as e:
            self._publish_event(False, f'Invalid remove request: {e}')
            return

        if label not in self.scene_objects:
            self._publish_event(False, f'Unknown object {label!r}.', label=label)
            return
        if self.scene_objects[label].get('static'):
            self._publish_event(False, f'Cannot remove static object {label!r}.', label=label)
            return

        body_id = self.scene_bodies.pop(label)
        self.scene_objects.pop(label)
        p.removeBody(body_id, physicsClientId=self.physics_client)
        self._publish_objects()
        msg = f'Removed {label}.'
        self.get_logger().info(msg)
        self._publish_event(True, msg, label=label)

    def _handle_reset(self, raw: str = ''):
        for body_id in self.scene_bodies.values():
            p.removeBody(body_id, physicsClientId=self.physics_client)
        self.scene_bodies.clear()
        self.scene_objects.clear()
        layout, description = reset_layout(raw)
        self.spawn_scene(layout=layout)
        self._publish_event(True, f'Scene reset to {description}.')

    def _handle_get_poses(self):
        poses = {}
        for label, body_id in self.scene_bodies.items():
            pos, _ = p.getBasePositionAndOrientation(body_id, physicsClientId=self.physics_client)
            half_h = object_half_height(self.scene_objects[label])
            poses[label] = {
                'position': [float(v) for v in pos],
                'top_z': float(pos[2] + half_h),
            }
        self.poses_pub.publish(String(data=json.dumps(poses)))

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
        self._process_scene_commands()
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

        if self.policy_cameras:
            # Always use ER_TINY_RENDERER here, even with the GUI, to match demos/eval.
            front_rgb, wrist_rgb = render_policy_cameras(
                p, self.robot_id, client_id=self.physics_client)
            for pub, frame_id, policy_rgb in (
                (self.policy_front_pub, 'policy_front', front_rgb),
                (self.policy_wrist_pub, 'policy_wrist', wrist_rgb),
            ):
                policy_msg = self.bridge.cv2_to_imgmsg(policy_rgb, encoding='rgb8')
                policy_msg.header.stamp = ros_image.header.stamp
                policy_msg.header.frame_id = frame_id
                pub.publish(policy_msg)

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
