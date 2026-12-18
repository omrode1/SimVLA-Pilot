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
from vla_perception import camera_model

HOME_JOINTS = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
EE_LINK = 11  # panda_grasptarget in pybullet_data's panda.urdf
NUM_ARM_JOINTS = 7

# Panda finger joint limits are [0, 0.04] m per finger.
GRIPPER_OPEN = 0.04
GRIPPER_CLOSED = 0.0

HOVER_Z = 0.25
# Grasp target depth below the object's top surface (m). The fingertips reach ~7 mm below the
# grasp target, so for a 5 cm cube (grasp target z = 0.02) this keeps them off the floor (floor
# contact pins them open) and closes them around the object's middle.
GRASP_DEPTH = 0.03
# Gap between the held object's bottom and the target's top surface at release (m).
PLACE_CLEARANCE = 0.01
HOME_POS = [0.5, 0.0, 0.5]
OBJECT_PLANE_Z = 0.025   # height of object centres, used for the 2D (pixel-only) fallback
DEFAULT_OBJECT_HEIGHT = 0.05  # object height assumed when only 2D detections are available

CONTROL_DT = 0.02         # 50 Hz control loop
MAX_JOINT_SPEED = 0.8     # rad/s, rate limit on arm commands
REACHED_TOL = 0.03        # rad, max joint error to count a motion as done
LOCATE_TIMEOUT = 10.0     # s
VERIFY_TIMEOUT = 5.0      # s
VERIFY_PX_THRESHOLD = 100.0  # only for the 2D fallback when no 3D positions are available
VERIFY_XY_MARGIN = 0.005     # m, inset from the target's half extent
VERIFY_MIN_XY_TOL = 0.01     # m, floor of the per-axis xy tolerance
VERIFY_Z_TOL = 0.015         # m, allowed error of the object's top height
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


def parse_detections(raw):
    """
    Normalise a /perception/detections message to {label: detection}.

    A detection is {'pixel': [u, v] | None, 'position': [x, y, top_z] | None,
    'top_z': float | None, 'extent': [dx, dy] | None}. New-format entries
    ({"pixel", "position", ...}) whose position is null are dropped (pixel-only
    frames happen); old-format [u, v] entries are kept as pixel-only detections.
    """
    out = {}
    for label, entry in raw.items():
        if isinstance(entry, dict):
            pos = entry.get('position')
            if pos is None or len(pos) < 3:
                continue
            pos = [float(c) for c in pos[:3]]
            top_z = entry.get('top_z')
            extent = entry.get('extent')
            pixel = entry.get('pixel')
            out[label] = {
                'pixel': [float(c) for c in pixel[:2]] if pixel is not None else None,
                'position': pos,
                'top_z': float(top_z) if top_z is not None else pos[2],
                'extent': [float(c) for c in extent[:2]] if extent is not None else None,
            }
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            out[label] = {'pixel': [float(entry[0]), float(entry[1])], 'position': None,
                          'top_z': None, 'extent': None}
    return out


def _ema(prev, new):
    if new is None:
        return prev
    if prev is None:
        return list(new)
    return [a + EMA_ALPHA * (b - a) for a, b in zip(prev, new)]


def smooth_detection(prev, det):
    """EMA-smooth a detection against the previous smoothed one (per field)."""
    if prev is None:
        return {k: (list(v) if isinstance(v, list) else v) for k, v in det.items()}
    out = {
        'pixel': _ema(prev['pixel'], det['pixel']),
        'position': _ema(prev['position'], det['position']),
        'extent': _ema(prev['extent'], det['extent']),
    }
    top = _ema(None if prev['top_z'] is None else [prev['top_z']],
               None if det['top_z'] is None else [det['top_z']])
    out['top_z'] = top[0] if top is not None else None
    return out


def grasp_z(object_top_z):
    """Grasp-target height for an object whose top surface is at object_top_z."""
    return object_top_z - GRASP_DEPTH


def place_z(target_top_z, object_height):
    """Grasp-target height that leaves the held object PLACE_CLEARANCE above the target."""
    return target_top_z + object_height - GRASP_DEPTH + PLACE_CLEARANCE


def check_placement(obj_pos, obj_top_z, target_pos, target_extent, object_height):
    """
    3D placement check.

    Success iff the object's xy is within the target's extent (per axis, inset by
    VERIFY_XY_MARGIN, at least VERIFY_MIN_XY_TOL) and its top is at
    target top + object height (within VERIFY_Z_TOL).
    Returns (result, reason, placement_error_m), placement error being the xy distance.
    """
    dx = obj_pos[0] - target_pos[0]
    dy = obj_pos[1] - target_pos[1]
    err = float(np.hypot(dx, dy))
    if target_extent is not None:
        tol = [max(e / 2.0 - VERIFY_XY_MARGIN, VERIFY_MIN_XY_TOL) for e in target_extent[:2]]
    else:
        tol = [VERIFY_MIN_XY_TOL, VERIFY_MIN_XY_TOL]
    if abs(dx) > tol[0] or abs(dy) > tol[1]:
        return 'failure', f'object not on target (xy off by {err * 100:.1f} cm)', err
    dz = obj_top_z - (target_pos[2] + object_height)
    if abs(dz) > VERIFY_Z_TOL:
        return 'failure', f'object at wrong height (dz {dz * 100:.1f} cm)', err
    return 'success', 'object on target', err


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
        self.object_pos = None   # grasp target [x, y, z]
        self.target_pos = None   # target top-surface centre [x, y, top_z]
        self.object_height = DEFAULT_OBJECT_HEIGHT
        self.target_info = None  # {'source': '3d'|'2d', 'extent', 'pixel'} stored at LOCATING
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

        # Camera geometry is shared with the simulator and perception via camera_model.
        self.cam_pos = camera_model.camera_position()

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

    def publish_status(self, result=None, reason=None, placement_error_m=None):
        status = {'state': self.state}
        if self.current_task:
            status['task'] = self.current_task
        if result is not None:
            status['result'] = result
        if reason is not None:
            status['reason'] = reason
        if placement_error_m is not None:
            status['placement_error_m'] = placement_error_m
        self.status_pub.publish(String(data=json.dumps(status)))

    def finish(self, result, message, reason=None, placement_error_m=None):
        if reason is not None:
            message = f'{message} ({reason})'
        if placement_error_m is not None:
            message = f'{message} [placement error {placement_error_m * 100:.1f} cm]'
        if result == 'success':
            self.get_logger().info(message)
        else:
            self.get_logger().warn(message)
        self.state = 'IDLE'
        self.publish_status(result, reason, placement_error_m)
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
        self.object_height = DEFAULT_OBJECT_HEIGHT
        self.target_info = None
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
            raw = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f'Perception parse error: {e}')
            return
        if not isinstance(raw, dict):
            self.get_logger().error('Perception message is not a JSON object.')
            return

        detections = parse_detections(raw)
        for name, det in detections.items():
            self.detect_ema[name] = smooth_detection(self.detect_ema.get(name), det)
        detections = {k: self.detect_ema[k] for k in detections}

        if self.state == 'LOCATING' and self.current_task:
            self.locate(detections)
        elif self.state == 'VERIFYING' and self.current_task:
            self.verify(detections)

    def locate(self, detections):
        obj_name = self.current_task['object']
        tgt_name = self.current_task['target']

        obj = detections.get(obj_name)
        if obj is not None:
            if obj['position'] is not None:
                # Assumption: objects are picked from the floor (z = 0), so the object's
                # height equals its top_z.
                height = obj['top_z']
                xy = obj['position'][:2]
            else:
                world = self.pixel_to_world(*obj['pixel'], plane_z=OBJECT_PLANE_Z)
                height = DEFAULT_OBJECT_HEIGHT
                xy = world[:2] if world else None
            if xy is not None:
                self.object_height = height
                self.object_pos = [xy[0], xy[1], grasp_z(height)]

        tgt = detections.get(tgt_name)
        if tgt is not None:
            if tgt['position'] is not None:
                self.target_pos = list(tgt['position'][:2]) + [tgt['top_z']]
                self.target_info = {'source': '3d', 'extent': tgt['extent'],
                                    'pixel': tgt['pixel']}
            else:
                u, v = tgt['pixel']
                depth_m = self.get_depth_at(u, v, k=2)
                world = self.pixel_to_world(u, v, plane_z=0.04, depth_m=depth_m)
                if world:
                    self.target_pos = world
                    self.target_info = {'source': '2d', 'extent': None, 'pixel': [u, v]}

        if self.object_pos and self.target_pos:
            self.get_logger().info(
                f'Located {obj_name} (height {self.object_height:.3f}) grasp at '
                f'{np.round(self.object_pos, 3).tolist()}, {tgt_name} top at '
                f'{np.round(self.target_pos, 3).tolist()} ({self.target_info["source"]})')
            self.set_state('MOVING_TO_PICK')

    def verify(self, detections):
        obj = detections.get(self.current_task['object'])
        if obj is None:
            return  # keep waiting; the control loop fails after VERIFY_TIMEOUT
        info = self.target_info or {}
        # The target pose comes from LOCATING: a stacked object hides its target's top.
        if obj['position'] is not None and info.get('source') == '3d':
            result, reason, err = check_placement(
                obj['position'], obj['top_z'], self.target_pos,
                info.get('extent'), self.object_height)
            self.finish(result, f'{result.upper()}: placement check', reason, err)
            return
        # 2D fallback: no 3D position for the object or the target.
        if obj['pixel'] is None or info.get('pixel') is None:
            return
        dist = float(np.linalg.norm(np.array(obj['pixel']) - np.array(info['pixel'])))
        self.get_logger().info(f'2D verification distance: {dist:.1f} px')
        if dist < VERIFY_PX_THRESHOLD:
            self.finish('success', 'SUCCESS: placement check', 'verified in 2D only')
        else:
            self.finish('failure', 'FAILURE: placement check',
                        f'object not on target ({dist:.0f} px off, 2D only)')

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
        if depth_m is not None and depth_m > 0:
            return [float(x) for x in camera_model.backproject([u], [v], [depth_m])[0]]
        ray_dir = camera_model.backproject([u], [v], [1.0])[0] - self.cam_pos
        ray_dir /= np.linalg.norm(ray_dir)
        if abs(ray_dir[2]) < 1e-6:
            return None
        t = (plane_z - self.cam_pos[2]) / ray_dir[2]
        if t <= 0:
            return None
        point = self.cam_pos + t * ray_dir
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
                    place_z(self.target_pos[2], self.object_height)]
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
                self.finish('failure', 'FAILURE: placement check', 'object not visible')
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
