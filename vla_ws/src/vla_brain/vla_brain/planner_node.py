"""Planner node: turns a task plan plus detections into joint commands."""

from collections import deque
import json

import numpy as np
import pybullet as p
import pybullet_data
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float64MultiArray, String

HOME_JOINTS = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
EE_LINK = 11  # panda_grasptarget in pybullet_data's panda.urdf
NUM_ARM_JOINTS = 7

# Panda finger joint limits are [0, 0.04] m per finger.
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0

HOVER_Z = 0.25
# Grasp target height (m). The fingertips reach ~7 mm below the grasp target, so this keeps
# them off the floor (floor contact pins them open) and closes them around the object's middle.
PICK_Z = 0.02
PLACE_CLEARANCE = 0.04   # grasp target height above the target surface (m)
HOME_POS = [0.5, 0.0, 0.5]
OBJECT_PLANE_Z = 0.025   # height of object centres, used for the ray-plane fallback

CONTROL_DT = 0.02         # 50 Hz control loop
MAX_JOINT_SPEED = 0.8     # rad/s, rate limit on arm commands
REACHED_TOL = 0.03        # rad, max joint error to count a motion as done
LOCATE_TIMEOUT = 10.0     # s
VERIFY_TIMEOUT = 5.0      # s
VERIFY_PX_THRESHOLD = 100.0
EMA_ALPHA = 0.2

GRASP_EMPTY_WIDTH = 0.003  # per finger (m): closed further than this means nothing held
FINGER_STABLE_WINDOW = 0.3  # s of finger samples that must not move to call a grasp done
FINGER_STABLE_TOL = 5e-4    # m

# All times are ROS time, which follows the simulator's /clock when use_sim_time is set,
# so behaviour does not depend on how fast the simulation runs.
# state: (arm target key, gripper command, min seconds, max seconds, next state)
# A state advances once min seconds have passed and its goal is reached, or when max
# seconds pass (with a warning). Motion states wait for the arm to reach its target;
# GRASPING waits for the fingers to stop moving; RELEASING waits for them to open.
STATES = {
    'MOVING_TO_PICK': ('pick_hover', GRIPPER_OPEN, 1.0, 8.0, 'DESCENDING_PICK'),
    'DESCENDING_PICK': ('pick', GRIPPER_OPEN, 1.0, 6.0, 'GRASPING'),
    'GRASPING': ('pick', GRIPPER_CLOSED, 0.5, 4.0, 'LIFTING'),
    'LIFTING': ('pick_hover', GRIPPER_CLOSED, 1.0, 6.0, 'MOVING_TO_PLACE'),
    'MOVING_TO_PLACE': ('place_hover', GRIPPER_CLOSED, 1.0, 8.0, 'DESCENDING_PLACE'),
    'DESCENDING_PLACE': ('place', GRIPPER_CLOSED, 1.0, 6.0, 'RELEASING'),
    'RELEASING': ('place', GRIPPER_OPEN, 0.3, 3.0, 'RETREATING'),
    # Back straight up before going home, so the open fingers do not drag the object.
    'RETREATING': ('place_hover', GRIPPER_OPEN, 0.5, 6.0, 'HOME'),
    'HOME': ('home', GRIPPER_OPEN, 1.0, 8.0, 'VERIFYING'),
}


class PlannerNode(Node):

    def __init__(self):
        super().__init__('planner_node')
        self.get_logger().info('Initializing Planner Node...')

        self.task_sub = self.create_subscription(
            String, '/task_plan', self.task_callback, 10)
        self.perception_sub = self.create_subscription(
            String, '/perception/detections', self.perception_callback, 10)
        self.depth_sub = self.create_subscription(
            Image, '/camera/depth/image_raw', self.depth_callback, 10)
        self.joint_state_sub = self.create_subscription(
            Float64MultiArray, '/joint_states', self.joint_state_callback, 10)
        self.joint_pub = self.create_publisher(Float64MultiArray, '/joint_commands', 10)
        self.status_pub = self.create_publisher(String, '/task_status', 10)

        self.state = 'IDLE'
        self.state_start = self.now()
        self.current_task = None
        self.object_pos = None
        self.target_pos = None
        self.current_joints = None
        self.detect_ema = {}
        self.depth_image = None
        self.prev_cmd = None
        self.state_arm_target = None
        self.finger_history = deque(maxlen=30)  # (time, (left, right))

        # IK solver in its own headless PyBullet instance.
        self.ik_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.ik_client)
        self.robot_id = p.loadURDF(
            'franka_panda/panda.urdf', useFixedBase=True, physicsClientId=self.ik_client)
        for i, q in enumerate(HOME_JOINTS):
            p.resetJointState(self.robot_id, i, q, physicsClientId=self.ik_client)

        # Camera model (must match simulation_node).
        self.cam_width = 640
        self.cam_height = 480
        view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.5, 0, 0], distance=1.0,
            yaw=90, pitch=-40, roll=0, upAxisIndex=2)
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=self.cam_width / self.cam_height, nearVal=0.1, farVal=100.0)
        vm = np.array(view_matrix).reshape(4, 4).T
        pm = np.array(proj_matrix).reshape(4, 4).T
        self.inv_viewproj = np.linalg.inv(pm @ vm)
        inv_view = np.linalg.inv(vm)
        self.cam_pos = inv_view[:3, 3]
        # OpenGL cameras look down their -z axis.
        self.cam_forward = -inv_view[:3, 2] / np.linalg.norm(inv_view[:3, 2])

        self.timer = self.create_timer(CONTROL_DT, self.control_loop)
        self.get_logger().info('Planner Node Ready.')

    # ------------------------------------------------------------------ state

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def set_state(self, state):
        self.state = state
        self.state_start = self.now()
        self.state_arm_target = None
        if state == 'VERIFYING':
            self.detect_ema = {}  # judge the final scene, not lagged averages
        self.publish_status()

    def publish_status(self, result=None):
        status = {'state': self.state}
        if self.current_task:
            status['task'] = self.current_task
        if result is not None:
            status['result'] = result
        self.status_pub.publish(String(data=json.dumps(status)))

    def finish(self, result, message):
        if result == 'success':
            self.get_logger().info(message)
        else:
            self.get_logger().warn(message)
        self.state = 'IDLE'
        self.publish_status(result)
        self.current_task = None

    # -------------------------------------------------------------- callbacks

    def task_callback(self, msg):
        try:
            task = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'Failed to parse task: {e}')
            return
        self.get_logger().info(f'Received Task: {task}')
        if task.get('action') != 'pick_and_place':
            self.get_logger().warn(f"Unsupported action: {task.get('action')}")
            return
        if 'unknown' in (task.get('object'), task.get('target')):
            self.get_logger().warn('Task has an unknown object or target; ignoring.')
            return
        if self.state != 'IDLE':
            self.get_logger().warn(f'Busy ({self.state}); ignoring new task.')
            return
        self.current_task = task
        self.object_pos = None
        self.target_pos = None
        self.detect_ema = {}
        self.prev_cmd = None  # re-seed the command ramp from the measured joints
        self.set_state('LOCATING')

    def joint_state_callback(self, msg):
        self.current_joints = list(msg.data)
        if len(self.current_joints) >= NUM_ARM_JOINTS + 2:
            fingers = tuple(self.current_joints[NUM_ARM_JOINTS:NUM_ARM_JOINTS + 2])
            self.finger_history.append((self.now(), fingers))

    def depth_callback(self, msg):
        try:
            self.depth_image = np.frombuffer(msg.data, dtype=np.float32).reshape(
                (msg.height, msg.width))
        except ValueError as e:
            self.get_logger().error(f'Depth parse error: {e}')

    def perception_callback(self, msg):
        try:
            detections = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'Perception parse error: {e}')
            return

        # Smooth pixel detections (EMA) to reduce jitter.
        for name, pix in detections.items():
            prev = self.detect_ema.get(name)
            if prev is None:
                self.detect_ema[name] = [float(pix[0]), float(pix[1])]
            else:
                self.detect_ema[name] = [prev[0] + EMA_ALPHA * (pix[0] - prev[0]),
                                         prev[1] + EMA_ALPHA * (pix[1] - prev[1])]
        detections = {k: v for k, v in self.detect_ema.items() if k in detections}

        if self.state == 'LOCATING' and self.current_task:
            self.locate(detections)
        elif self.state == 'VERIFYING' and self.current_task:
            self.verify(detections)

    def locate(self, detections):
        obj_name = self.current_task['object']
        tgt_name = self.current_task['target']

        if obj_name in detections:
            u, v = detections[obj_name]
            obj_world = self.pixel_to_world(u, v, plane_z=OBJECT_PLANE_Z)
            if obj_world:
                self.object_pos = [obj_world[0], obj_world[1], PICK_Z]

        if tgt_name in detections:
            u, v = detections[tgt_name]
            depth_m = self.get_depth_at(u, v, k=2)
            tgt_world = self.pixel_to_world(u, v, plane_z=0.04, depth_m=depth_m)
            if tgt_world:
                self.target_pos = tgt_world

        if self.object_pos and self.target_pos:
            self.get_logger().info(
                f'Located {obj_name} at {np.round(self.object_pos, 3).tolist()}, '
                f'{tgt_name} at {np.round(self.target_pos, 3).tolist()}')
            self.set_state('MOVING_TO_PICK')

    def verify(self, detections):
        obj_name = self.current_task['object']
        tgt_name = self.current_task['target']
        if obj_name not in detections or tgt_name not in detections:
            return
        dist = float(np.linalg.norm(
            np.array(detections[obj_name]) - np.array(detections[tgt_name])))
        self.get_logger().info(f'Verification distance: {dist:.1f} px')
        if dist < VERIFY_PX_THRESHOLD:
            self.finish('success', 'SUCCESS: Object placed on target!')
        else:
            self.finish('failure', 'FAILURE: Object not on target.')

    # --------------------------------------------------------------- geometry

    def get_depth_at(self, u, v, k=1):
        if self.depth_image is None:
            return None
        u, v = int(u), int(v)
        patch = self.depth_image[max(0, v - k):v + k + 1, max(0, u - k):u + k + 1]
        patch = patch[np.isfinite(patch) & (patch > 0)]
        if patch.size == 0:
            return None
        return float(np.median(patch))

    def pixel_to_world(self, u, v, plane_z, depth_m=None):
        """
        Back-project pixel (u, v) into the world frame.

        With depth_m (camera z-depth in metres) the point is placed along the
        pixel ray at that depth; otherwise the ray is intersected with z = plane_z.
        """
        ndc_x = (2.0 * u) / self.cam_width - 1.0
        ndc_y = 1.0 - (2.0 * v) / self.cam_height
        near_world = self.inv_viewproj @ np.array([ndc_x, ndc_y, -1.0, 1.0])
        far_world = self.inv_viewproj @ np.array([ndc_x, ndc_y, 1.0, 1.0])
        near_world /= near_world[3]
        far_world /= far_world[3]
        ray_dir = far_world[:3] - near_world[:3]
        norm = np.linalg.norm(ray_dir)
        if norm < 1e-8:
            return None
        ray_dir /= norm

        if depth_m is not None and depth_m > 0:
            # Depth is measured along the optical axis, not along the ray.
            cos_angle = float(np.dot(ray_dir, self.cam_forward))
            if cos_angle > 1e-6:
                point = self.cam_pos + ray_dir * (depth_m / cos_angle)
                return [float(x) for x in point]

        if abs(ray_dir[2]) < 1e-6:
            return None
        t = (plane_z - near_world[2]) / ray_dir[2]
        point = near_world[:3] + t * ray_dir
        return [float(point[0]), float(point[1]), float(plane_z)]

    def calculate_ik(self, target_pos):
        target_orn = p.getQuaternionFromEuler([np.pi, 0, 0])  # gripper pointing down
        # Seed IK with the measured joints to avoid jumps between solutions.
        if self.current_joints is not None:
            for i in range(min(NUM_ARM_JOINTS, len(self.current_joints))):
                p.resetJointState(self.robot_id, i, self.current_joints[i],
                                  physicsClientId=self.ik_client)
        joint_poses = p.calculateInverseKinematics(
            self.robot_id, EE_LINK, target_pos, target_orn,
            residualThreshold=0.001, maxNumIterations=100,
            physicsClientId=self.ik_client)
        return list(joint_poses)[:NUM_ARM_JOINTS]

    def arm_target_position(self, key):
        if key == 'pick_hover':
            return [self.object_pos[0], self.object_pos[1], HOVER_Z]
        if key == 'pick':
            return list(self.object_pos)
        if key == 'place_hover':
            return [self.target_pos[0], self.target_pos[1], HOVER_Z]
        if key == 'place':
            return [self.target_pos[0], self.target_pos[1],
                    self.target_pos[2] + PLACE_CLEARANCE]
        return list(HOME_POS)

    # ---------------------------------------------------------------- control

    def control_loop(self):
        elapsed = self.now() - self.state_start

        if self.state == 'LOCATING':
            if elapsed > LOCATE_TIMEOUT:
                self.finish('failure', 'Could not locate object/target; giving up.')
            return
        if self.state == 'VERIFYING':
            if elapsed > VERIFY_TIMEOUT:
                self.finish('failure', 'Could not see object/target to verify.')
            return
        if self.state not in STATES:
            return

        target_key, gripper, min_t, max_t, next_state = STATES[self.state]
        if self.state_arm_target is None:
            # Solve IK once per state, seeded from the measured configuration.
            self.state_arm_target = self.calculate_ik(self.arm_target_position(target_key))

        self.publish_joints(self.state_arm_target, gripper)

        if elapsed < min_t:
            return
        if self.goal_reached():
            if self.state == 'GRASPING' and self.grasp_is_empty():
                self.finish('failure', 'Grasp failed: the gripper closed on nothing.')
                return
            self.get_logger().info(f'{self.state} done -> {next_state}')
            self.set_state(next_state)
        elif elapsed > max_t:
            self.get_logger().warn(
                f'{self.state} timed out after {max_t:.0f}s -> {next_state}')
            self.set_state(next_state)

    def goal_reached(self):
        if self.state == 'GRASPING':
            return self.fingers_stable()
        if self.state == 'RELEASING':
            fingers = self.latest_fingers()
            return fingers is not None and min(fingers) > GRIPPER_OPEN - 0.005
        return self.arm_reached(self.state_arm_target)

    def latest_fingers(self):
        return self.finger_history[-1][1] if self.finger_history else None

    def fingers_stable(self):
        recent = [f for t, f in self.finger_history
                  if t >= self.now() - FINGER_STABLE_WINDOW and t >= self.state_start]
        if len(recent) < 3:
            return False
        spread = np.ptp(np.array(recent), axis=0)
        return bool(spread.max() < FINGER_STABLE_TOL)

    def grasp_is_empty(self):
        fingers = self.latest_fingers()
        return fingers is not None and max(fingers) < GRASP_EMPTY_WIDTH

    def arm_reached(self, target):
        if self.prev_cmd is None or self.current_joints is None:
            return False
        if len(self.current_joints) < NUM_ARM_JOINTS:
            return False
        cmd_done = np.allclose(self.prev_cmd[:NUM_ARM_JOINTS], target, atol=1e-6)
        err = np.abs(np.array(self.current_joints[:NUM_ARM_JOINTS]) - np.array(target))
        return bool(cmd_done and err.max() < REACHED_TOL)

    def publish_joints(self, arm_target, gripper):
        # Start the ramp from where the arm actually is.
        if self.prev_cmd is None:
            if self.current_joints is not None and len(self.current_joints) >= NUM_ARM_JOINTS:
                self.prev_cmd = list(self.current_joints[:NUM_ARM_JOINTS])
            else:
                self.prev_cmd = list(arm_target)

        # Rate-limit arm joints; the gripper command passes straight through.
        max_step = MAX_JOINT_SPEED * CONTROL_DT
        arm_cmd = []
        for q_prev, q_target in zip(self.prev_cmd, arm_target):
            arm_cmd.append(q_prev + float(np.clip(q_target - q_prev, -max_step, max_step)))
        self.prev_cmd = arm_cmd

        msg = Float64MultiArray()
        msg.data = [float(x) for x in arm_cmd] + [float(gripper), float(gripper)]
        self.joint_pub.publish(msg)

    def destroy_node(self):
        if p.isConnected(self.ik_client):
            p.disconnect(self.ik_client)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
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
