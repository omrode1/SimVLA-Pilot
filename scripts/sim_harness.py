#!/usr/bin/env python3
"""
In-process PyBullet + PlannerNode evaluation harness (no ROS transport).

Usage:
    python3 scripts/sim_harness.py --scenario all --seeds 0-9 --layout random --out results.json
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import pybullet as p
import pybullet_data
import rclpy
from std_msgs.msg import Float64MultiArray, String

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
for pkg in ('vla_simulation', 'vla_brain', 'vla_perception'):
    pkg_dir = os.path.join(REPO_ROOT, 'vla_ws', 'src', pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from vla_brain.plan_executor import MAX_RETRIES_PER_STEP, PlanExecutor  # noqa: E402
from vla_brain.planner_node import (  # noqa: E402
    CONTROL_DT, place_z, PlannerNode, TABLE_TARGET, TABLE_VERIFY_XY_TOL)
from vla_brain.vlm_planner import keyword_replan, OllamaPlanner  # noqa: E402
from vla_perception.perception_node import (  # noqa: E402
    COLOR_RANGES, detect_objects, mask_centroid)
from vla_simulation.scene import (  # noqa: E402
    DEFAULT_LAYOUT,
    MIN_OBJECT_SPACING,
    object_bottom_z,
    object_half_extents_xy,
    object_half_height,
    object_top_z,
    random_layout,
    RANDOM_X_RANGE,
    RANDOM_Y_RANGE,
    spawn_scene,
)
from vla_simulation.simulation_node import (  # noqa: E402
    CAM_FAR,
    CAM_FOV_DEG,
    CAM_HEIGHT,
    CAM_NEAR,
    CAM_WIDTH,
    CAMERA_EVERY_N_STEPS,
    couple_panda_fingers,
    FINGER_FORCE,
    FINGER_POSITION_GAIN,
    FINGER_VELOCITY_GAIN,
    HOME_JOINTS,
    JOINT_STATE_EVERY_N_STEPS,
    MOTOR_FORCE,
    MOTOR_POSITION_GAIN,
    MOTOR_VELOCITY_GAIN,
    NUM_ARM_JOINTS,
    PHYSICS_HZ,
)

SETTLE_SIM_SECONDS = 1.0
EPISODE_TIMEOUT_SECONDS = 90.0
UPRIGHT_MAX_TILT_DEG = 15.0
Z_CLEARANCE_TOL = 0.01  # 1 cm

SINGLE_OBJECTS = ('red_cube', 'green_cube', 'yellow_cylinder')
STACK_STEPS = (
    ('red_cube', 'blue_platform'),
    ('green_cube', 'red_cube'),
)
RESTACK_STEPS = (
    ('green_cube', 'red_cube'),
    ('green_cube', 'blue_platform'),
)
# Cubes at the bottom, the cylinder on top (a cube on a cylinder slides off its round top).
UNSTACK_BUILD_STEPS = (
    ('red_cube', 'blue_platform'),
    ('green_cube', 'red_cube'),
    ('yellow_cylinder', 'green_cube'),
)
UNSTACK_STEPS = (
    ('yellow_cylinder', 'table'),
    ('green_cube', 'table'),
    ('red_cube', 'table'),
)
DISTURB_MAX_DRIFT = 0.02  # m
INJECT_MODES = ('drop', 'nudge', 'move', 'tip')
TIP_YAW_CHOICES_DEG = (0, 30, 45, 60, 90)
NUDGE_MIN_OFFSET = 0.08
NUDGE_EDGE_CLEARANCE = 0.02
MOVE_FALLBACK_SPACING = 0.075


PERCEPTION_MODE = '3d'  # '3d': perception_node.detect_objects; '2d': old pixel centroids


def detect(bgr: np.ndarray, depth_m: np.ndarray) -> dict:
    """Detect objects the way perception_node does ('3d') or as before issue #3 ('2d')."""
    if PERCEPTION_MODE == '3d':
        return detect_objects(bgr, depth_m)
    detections = {}
    for label, (lower, upper) in COLOR_RANGES.items():
        mask = cv2.inRange(bgr, np.array(lower), np.array(upper))
        centroid = mask_centroid(mask)
        if centroid is not None:
            detections[label] = [int(centroid[0]), int(centroid[1])]
    return detections


def parse_seeds(spec: str) -> list[int]:
    """Parse a seed specification like '0', '0-9', or '0-3,5' into a list of ints."""
    seeds = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            start_s, end_s = part.split('-', 1)
            start, end = int(start_s), int(end_s)
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(part))
    return seeds


def _tilt_and_upright(obj_orn, spec: dict) -> tuple[float, bool]:
    rot = np.array(p.getMatrixFromQuaternion(obj_orn)).reshape(3, 3)
    # Angle between world z and the closest axis that can stand up: any axis of a
    # cube (it rests flat on every face), the long axis (either end) otherwise.
    is_cube = spec['shape'] == 'box' and len(set(np.round(spec['size'], 6))) == 1
    up = np.max(np.abs(rot[2, :])) if is_cube else abs(rot[2, 2])
    tilt_deg = float(np.degrees(np.arccos(np.clip(up, -1.0, 1.0))))
    return tilt_deg, bool(tilt_deg < UPRIGHT_MAX_TILT_DEG)


def evaluate_table_placement(
    obj_label: str,
    body_ids: dict[str, int],
    layout_by_label: dict[str, dict],
    client_id: int,
    target_xy: list[float] | tuple[float, float] | None = None,
) -> dict:
    """Evaluate ground-truth placement criteria for placing an object on the table floor."""
    obj_pos, obj_orn = p.getBasePositionAndOrientation(
        body_ids[obj_label], physicsClientId=client_id)
    spec = layout_by_label[obj_label]
    tilt_deg, upright = _tilt_and_upright(obj_orn, spec)

    obj_bottom = object_bottom_z(spec, center_z=obj_pos[2])
    dz = float(abs(obj_bottom - 0.0))
    on_floor = bool(dz <= Z_CLEARANCE_TOL)

    not_over_platform = True
    if 'blue_platform' in body_ids:
        plat_pos, _ = p.getBasePositionAndOrientation(
            body_ids['blue_platform'], physicsClientId=client_id)
        plat_hx, plat_hy = object_half_extents_xy(layout_by_label['blue_platform'])
        obj_hx, obj_hy = object_half_extents_xy(spec)
        if (abs(obj_pos[0] - plat_pos[0]) < plat_hx + obj_hx
                and abs(obj_pos[1] - plat_pos[1]) < plat_hy + obj_hy):
            not_over_platform = False

    if target_xy is not None:
        dx = float(abs(obj_pos[0] - target_xy[0]))
        dy = float(abs(obj_pos[1] - target_xy[1]))
        xy_error = float(np.hypot(dx, dy))
        within_xy = bool(dx <= TABLE_VERIFY_XY_TOL and dy <= TABLE_VERIFY_XY_TOL)
        tgt_out = [float(target_xy[0]), float(target_xy[1]), 0.0]
    else:
        dx = dy = xy_error = 0.0
        within_xy = True
        tgt_out = [float(obj_pos[0]), float(obj_pos[1]), 0.0]

    return {
        'gt_success': bool(upright and on_floor and not_over_platform and within_xy),
        'upright': bool(upright),
        'tilt_deg': tilt_deg,
        'within_xy': within_xy,
        'within_z': on_floor,
        'on_floor': on_floor,
        'not_over_platform': not_over_platform,
        'xy_error': xy_error,
        'dx': dx,
        'dy': dy,
        'dz': dz,
        'object_pos': [float(v) for v in obj_pos],
        'target_pos': tgt_out,
    }


def evaluate_placement(
    obj_label: str,
    tgt_label: str,
    body_ids: dict[str, int],
    layout_by_label: dict[str, dict],
    client_id: int,
) -> dict:
    """Evaluate ground-truth placement criteria from PyBullet body poses."""
    obj_pos, obj_orn = p.getBasePositionAndOrientation(
        body_ids[obj_label], physicsClientId=client_id)
    tgt_pos, _ = p.getBasePositionAndOrientation(
        body_ids[tgt_label], physicsClientId=client_id)

    spec = layout_by_label[obj_label]
    tilt_deg, upright = _tilt_and_upright(obj_orn, spec)

    dx = float(abs(obj_pos[0] - tgt_pos[0]))
    dy = float(abs(obj_pos[1] - tgt_pos[1]))
    xy_error = float(np.hypot(dx, dy))
    tgt_hx, tgt_hy = object_half_extents_xy(layout_by_label[tgt_label])
    within_xy = bool(dx < tgt_hx and dy < tgt_hy)

    obj_bottom = object_bottom_z(layout_by_label[obj_label], center_z=obj_pos[2])
    tgt_top = object_top_z(layout_by_label[tgt_label], center_z=tgt_pos[2])
    dz = float(abs(obj_bottom - tgt_top))
    within_z = bool(dz <= Z_CLEARANCE_TOL)

    return {
        'gt_success': bool(upright and within_xy and within_z),
        'upright': bool(upright),
        'tilt_deg': tilt_deg,
        'within_xy': within_xy,
        'within_z': within_z,
        'xy_error': xy_error,
        'dx': dx,
        'dy': dy,
        'dz': dz,
        'object_pos': [float(v) for v in obj_pos],
        'target_pos': [float(v) for v in tgt_pos],
    }


class SimSession:
    """Single headless PyBullet + in-process PlannerNode simulation episode."""

    def __init__(
        self,
        layout: list[dict] | tuple[dict, ...],
        inject_mode: str = 'none',
        inject_seed: int = 0,
    ):
        self.layout = layout
        self.layout_by_label = {obj['label']: obj for obj in layout}
        self.inject_mode = inject_mode
        self.inject_seed = inject_seed
        self.injected = False
        self.injected_yaw_deg = None
        self._prev_node_state = 'IDLE'
        self.sim_client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.sim_client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.sim_client)
        p.setRealTimeSimulation(0, physicsClientId=self.sim_client)

        self.plane_id = p.loadURDF('plane.urdf', physicsClientId=self.sim_client)
        self.robot_id = p.loadURDF(
            'franka_panda/panda.urdf', useFixedBase=True, physicsClientId=self.sim_client)
        for i, q in enumerate(HOME_JOINTS):
            p.resetJointState(self.robot_id, i, q, physicsClientId=self.sim_client)

        self.movable_joints = []
        for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.sim_client)):
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self.sim_client)
            if info[2] != p.JOINT_FIXED:
                self.movable_joints.append(i)
            if b'finger' in info[1]:
                p.changeDynamics(
                    self.robot_id,
                    i,
                    lateralFriction=2.0,
                    spinningFriction=0.1,
                    physicsClientId=self.sim_client,
                )
        if len(self.movable_joints) >= NUM_ARM_JOINTS + 2:
            self.finger_gear_id = couple_panda_fingers(
                self.robot_id,
                self.movable_joints[NUM_ARM_JOINTS:NUM_ARM_JOINTS + 2],
                client_id=self.sim_client,
            )

        self.body_ids = spawn_scene(layout, client_id=self.sim_client)

        self.view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.5, 0, 0],
            distance=1.0,
            yaw=90,
            pitch=-40,
            roll=0,
            upAxisIndex=2,
        )
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=CAM_FOV_DEG,
            aspect=CAM_WIDTH / CAM_HEIGHT,
            nearVal=CAM_NEAR,
            farVal=CAM_FAR,
        )

        self.step_count = 0
        self.control_calls = 0
        self.sim_clock = [0.0]
        self._step_result = None
        self._step_reason_code = None
        self._step_reason = None
        self._timeout_warnings = []

        self._orig_now = PlannerNode.now
        clock_ref = self.sim_clock
        PlannerNode.now = lambda _self: clock_ref[0]
        self.node = PlannerNode()

        self.node.joint_pub.publish = self._on_joint_command
        self.node.status_pub.publish = self._on_status

        logger = self.node.get_logger()
        orig_warn = logger.warn

        def capture_warn(msg: str) -> None:
            if 'timed out after' in msg:
                self._timeout_warnings.append(str(msg))
            orig_warn(msg)

        logger.warn = capture_warn

    def close(self) -> None:
        """Destroy PlannerNode, restore PlannerNode.now, and disconnect PyBullet."""
        try:
            self.node.destroy_node()
        finally:
            PlannerNode.now = self._orig_now
            if p.isConnected(self.sim_client):
                p.disconnect(self.sim_client)

    def _on_joint_command(self, msg: Float64MultiArray) -> None:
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
            physicsClientId=self.sim_client,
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
                physicsClientId=self.sim_client,
            )

    def _on_status(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if 'result' in payload:
            self._step_result = payload['result']
            self._step_reason_code = payload.get('reason_code')
            self._step_reason = payload.get('reason')

    def _reset_body_upright(self, body_id: int, x: float, y: float, z: float) -> None:
        p.resetBasePositionAndOrientation(
            body_id,
            [x, y, z],
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.sim_client,
        )
        p.resetBaseVelocity(
            body_id,
            linearVelocity=[0.0, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.sim_client,
        )

    def _inject_drop(self) -> None:
        task = self.node.current_task or {}
        obj_label = task.get('object')
        if not obj_label or obj_label not in self.body_ids:
            return
        body_id = self.body_ids[obj_label]
        spec = self.layout_by_label[obj_label]
        if self.node.object_pos is not None:
            drop_x, drop_y = float(self.node.object_pos[0]), float(self.node.object_pos[1])
        else:
            pos, _ = p.getBasePositionAndOrientation(body_id, physicsClientId=self.sim_client)
            drop_x, drop_y = float(pos[0]), float(pos[1])
        self._reset_body_upright(body_id, drop_x, drop_y, object_half_height(spec))

    def _inject_nudge(self) -> None:
        task = self.node.current_task or {}
        obj_label = task.get('object')
        tgt_label = task.get('target')
        if not obj_label or obj_label not in self.body_ids:
            return
        body_id = self.body_ids[obj_label]
        spec = self.layout_by_label[obj_label]
        pos, _ = p.getBasePositionAndOrientation(body_id, physicsClientId=self.sim_client)
        _, obj_hy = object_half_extents_xy(spec)
        if tgt_label in self.body_ids:
            tgt_pos, _ = p.getBasePositionAndOrientation(
                self.body_ids[tgt_label], physicsClientId=self.sim_client)
            _, tgt_hy = object_half_extents_xy(self.layout_by_label[tgt_label])
            offset_y = max(NUDGE_MIN_OFFSET, tgt_hy + obj_hy + NUDGE_EDGE_CLEARANCE)
            new_x, new_y = float(tgt_pos[0]), float(tgt_pos[1]) - offset_y
        else:
            new_x, new_y = float(pos[0]), float(pos[1]) - NUDGE_MIN_OFFSET
        self._reset_body_upright(body_id, new_x, new_y, object_half_height(spec))

    def _inject_move(self) -> None:
        task = self.node.current_task or {}
        obj_label = task.get('object')
        if not obj_label or obj_label not in self.body_ids:
            return
        body_id = self.body_ids[obj_label]
        spec = self.layout_by_label[obj_label]
        cur_pos, _ = p.getBasePositionAndOrientation(body_id, physicsClientId=self.sim_client)
        occupied = [(float(cur_pos[0]), float(cur_pos[1]))]
        for label, bid in self.body_ids.items():
            if label == obj_label:
                continue
            pos, _ = p.getBasePositionAndOrientation(bid, physicsClientId=self.sim_client)
            occupied.append((float(pos[0]), float(pos[1])))

        rng = np.random.default_rng(self.inject_seed + 1000)
        new_xy = None
        for min_sep in (MIN_OBJECT_SPACING, MOVE_FALLBACK_SPACING):
            for _ in range(500):
                x = float(rng.uniform(*RANDOM_X_RANGE))
                y = float(rng.uniform(*RANDOM_Y_RANGE))
                if all(np.hypot(x - ox, y - oy) >= min_sep for ox, oy in occupied):
                    new_xy = (x, y)
                    break
            if new_xy is not None:
                break
        if new_xy is not None:
            self._reset_body_upright(body_id, new_xy[0], new_xy[1], object_half_height(spec))

    def _inject_tip(self) -> bool:
        task = self.node.current_task or {}
        obj_label = task.get('object')
        tgt_label = task.get('target')
        if not obj_label or obj_label not in self.body_ids:
            return False
        if not tgt_label or tgt_label not in self.body_ids:
            return False
        spec = self.layout_by_label[obj_label]
        if spec.get('shape') != 'cylinder':
            return False
        tgt_pos, _ = p.getBasePositionAndOrientation(
            self.body_ids[tgt_label], physicsClientId=self.sim_client)
        tgt_top = object_top_z(self.layout_by_label[tgt_label], center_z=tgt_pos[2])
        radius = float(spec['size'][0])
        rng = np.random.default_rng(self.inject_seed + 2000)
        yaw_deg = int(rng.choice(TIP_YAW_CHOICES_DEG))
        orn = p.getQuaternionFromEuler([0.0, np.pi / 2.0, float(np.deg2rad(yaw_deg))])
        body_id = self.body_ids[obj_label]
        p.resetBasePositionAndOrientation(
            body_id,
            [float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_top + radius)],
            orn,
            physicsClientId=self.sim_client,
        )
        p.resetBaseVelocity(
            body_id,
            linearVelocity=[0.0, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.sim_client,
        )
        self.injected_yaw_deg = yaw_deg
        return True

    def _maybe_inject(self) -> None:
        cur = self.node.state
        prev = self._prev_node_state
        self._prev_node_state = cur
        if self.inject_mode == 'none' or self.injected or cur == prev:
            return
        if self.inject_mode == 'drop' and cur == 'MOVING_TO_PLACE':
            self._inject_drop()
            self.injected = True
        elif self.inject_mode == 'nudge' and prev == 'RELEASING' and cur == 'RETREATING':
            self._inject_nudge()
            self.injected = True
        elif self.inject_mode == 'move' and prev == 'LOCATING' and cur == 'MOVING_TO_PICK':
            self._inject_move()
            self.injected = True
        elif self.inject_mode == 'tip' and prev == 'RELEASING' and cur == 'RETREATING':
            if self._inject_tip():
                self.injected = True

    def _render_camera(self) -> tuple[np.ndarray, np.ndarray]:
        images = p.getCameraImage(
            CAM_WIDTH,
            CAM_HEIGHT,
            self.view_matrix,
            self.proj_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.sim_client,
        )
        rgb = np.reshape(images[2], (CAM_HEIGHT, CAM_WIDTH, 4))[:, :, :3].astype(np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        depth_buffer = np.reshape(images[3], (CAM_HEIGHT, CAM_WIDTH))
        depth_m = (2.0 * CAM_NEAR * CAM_FAR) / (
            CAM_FAR + CAM_NEAR - (2.0 * depth_buffer - 1.0) * (CAM_FAR - CAM_NEAR)
        )
        return bgr, depth_m

    def capture_observation(self) -> tuple[dict, bytes | None]:
        """Return the arm to home if needed, render one RGB-D frame, return detections + JPEG."""
        home_target = list(HOME_JOINTS) + [0.04, 0.04]
        max_steps = int(round(3.0 * PHYSICS_HZ))
        for _ in range(max_steps):
            states = p.getJointStates(
                self.robot_id, self.movable_joints[:NUM_ARM_JOINTS],
                physicsClientId=self.sim_client)
            err = np.abs(np.array([float(s[0]) for s in states]) - np.array(HOME_JOINTS))
            if err.max() < 0.05:
                break
            self._on_joint_command(Float64MultiArray(data=home_target))
            p.stepSimulation(physicsClientId=self.sim_client)
            self.step_count += 1
            self.sim_clock[0] = self.step_count / PHYSICS_HZ
        bgr, depth_m = self._render_camera()
        detections = detect(bgr, depth_m)
        ok, jpeg = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return detections, (jpeg.tobytes() if ok else None)

    def _tick_one_physics_step(self) -> None:
        p.stepSimulation(physicsClientId=self.sim_client)
        self.step_count += 1
        self.sim_clock[0] = self.step_count / PHYSICS_HZ

        if self.step_count % JOINT_STATE_EVERY_N_STEPS == 0:
            states = p.getJointStates(
                self.robot_id, self.movable_joints, physicsClientId=self.sim_client)
            self.node.joint_state_callback(
                Float64MultiArray(data=[float(s[0]) for s in states]))

        if self.step_count % CAMERA_EVERY_N_STEPS == 0:
            bgr, depth_m = self._render_camera()
            self.node.depth_image = depth_m.astype(np.float32)
            detections = detect(bgr, depth_m)
            if detections:
                self.node.perception_callback(String(data=json.dumps(detections)))
            self._maybe_inject()

        while self.sim_clock[0] + 1e-12 >= (self.control_calls + 1) * CONTROL_DT:
            self.control_calls += 1
            self.node.control_loop()
            self._maybe_inject()
            if self._step_result is not None:
                break

    def settle(self, seconds: float = SETTLE_SIM_SECONDS) -> None:
        """Advance physics for the given simulated seconds before tasks start."""
        target_steps = int(round(seconds * PHYSICS_HZ))
        for _ in range(target_steps):
            self._tick_one_physics_step()

    def run_step(self, obj_label: str, tgt_label: str) -> dict:
        """Execute one pick_and_place task and return step metrics."""
        self._step_result = None
        self._step_reason_code = None
        self._step_reason = None
        self._timeout_warnings = []
        start_time = self.sim_clock[0]
        task = {'action': 'pick_and_place', 'object': obj_label, 'target': tgt_label}
        self.node.task_callback(String(data=json.dumps(task)))
        self._prev_node_state = self.node.state

        while self._step_result is None:
            self._tick_one_physics_step()
            if self._step_result is not None:
                break
            if self.sim_clock[0] - start_time >= EPISODE_TIMEOUT_SECONDS:
                self._step_result = 'timeout'
                break

        elapsed = self.sim_clock[0] - start_time
        if tgt_label == TABLE_TARGET:
            gt = evaluate_table_placement(
                obj_label, self.body_ids, self.layout_by_label, self.sim_client,
                target_xy=self.node.place_xy)
        else:
            gt = evaluate_placement(
                obj_label, tgt_label, self.body_ids, self.layout_by_label, self.sim_client)
        planner_ok = self._step_result == 'success'
        return {
            'object': obj_label,
            'target': tgt_label,
            'planner_result': self._step_result,
            'reason_code': self._step_reason_code,
            'reason': self._step_reason,
            'gt_success': gt['gt_success'],
            'agreement': bool(planner_ok == gt['gt_success']),
            'false_success': bool(planner_ok and not gt['gt_success']),
            'false_failure': bool((not planner_ok) and gt['gt_success']),
            'xy_error': gt['xy_error'],
            'sim_time': float(elapsed),
            'timeout_warnings': list(self._timeout_warnings),
            'gt_details': gt,
        }


OLLAMA = OllamaPlanner()


def _call_vlm_replan(planner, executor: PlanExecutor, detections: dict, image_jpeg) -> list[dict]:
    """Ask OllamaPlanner.replan() for the remaining steps ([] when it finds none)."""
    last = executor.history[-1]
    res = planner.replan(executor.command, executor.history, last.step, last.reason_code,
                         last.reason, detections, image_jpeg)
    return list(res.steps) if res.feasible else []


def build_replanner(mode: str):
    """Return (effective_mode, replan_fn(executor, detections, image_jpeg) -> list[dict])."""
    def keyword(ex, dets, _img):
        return keyword_replan(ex, dets) or []
    if mode == 'vlm':
        return 'vlm', lambda ex, dets, img: _call_vlm_replan(OLLAMA, ex, dets, img)
    return 'keyword', keyword


def run_recovery_episode(
    layout_mode: str,
    seed: int,
    steps: list[dict],
    command: str,
    inject_mode: str,
    replanner_name: str,
    replan_fn,
    max_retries: int = MAX_RETRIES_PER_STEP,
) -> dict:
    """Run one recovery episode driven by PlanExecutor with failure injection."""
    layout = DEFAULT_LAYOUT if layout_mode == 'default' else random_layout(seed)
    session = SimSession(layout, inject_mode=inject_mode, inject_seed=seed)
    executor = PlanExecutor(command, steps, max_retries_per_step=max_retries)
    step_records = []
    retries_used = 0
    try:
        session.settle()
        decision = executor.start()
        while decision.kind in ('send', 'retry'):
            step = decision.step
            step_res = session.run_step(step['object'], step['target'])
            step_res['reason_code'] = session._step_reason_code
            step_res['reason'] = session._step_reason
            step_records.append(step_res)

            reason_code = session._step_reason_code
            reason = session._step_reason
            exec_result = 'success' if step_res['planner_result'] == 'success' else 'failure'
            if step_res['planner_result'] == 'timeout' and not reason_code:
                reason_code = 'timeout'
                reason = 'episode step timeout'

            decision = executor.on_result(exec_result, reason_code=reason_code, reason=reason)
            if decision.kind == 'retry':
                retries_used += 1
            elif decision.kind == 'replan':
                fresh_dets, image_jpeg = session.capture_observation()
                new_steps = replan_fn(executor, fresh_dets, image_jpeg)
                decision = executor.apply_replan(new_steps)

        final_gts = [
            evaluate_placement(
                s['object'],
                s['target'],
                session.body_ids,
                session.layout_by_label,
                session.sim_client,
            )
            for s in steps
        ]
        gt_success = all(g['gt_success'] for g in final_gts)
    finally:
        session.close()

    done = decision.kind == 'done'
    task_str = ', '.join(f"{s['object']} -> {s['target']}" for s in steps)
    history = [
        {
            'object': a.step['object'],
            'target': a.step['target'],
            'result': a.result,
            'reason_code': a.reason_code,
            'reason': a.reason,
        }
        for a in executor.history
    ]
    return {
        'scenario': 'recovery',
        'layout': layout_mode,
        'seed': seed,
        'inject': inject_mode,
        'replanner': replanner_name,
        'task': task_str,
        'steps': step_records,
        'history': history,
        'final_decision': decision.kind,
        'final_message': decision.message,
        'attempts': len(executor.history),
        'retries_used': retries_used,
        'replans_used': executor.replans,
        'done': done,
        'gt_success': gt_success,
        'false_done': bool(done and not gt_success),
        'within_budget': len(executor.history) <= executor.max_total_steps,
        'injected': session.injected,
        'injected_yaw_deg': session.injected_yaw_deg,
        'sim_time': float(sum(s['sim_time'] for s in step_records)),
    }


def run_single_episode(
    layout_mode: str,
    seed: int,
    obj_label: str,
    inject_mode: str = 'none',
) -> dict:
    """Run one single-object pick-and-place episode."""
    layout = DEFAULT_LAYOUT if layout_mode == 'default' else random_layout(seed)
    session = SimSession(layout, inject_mode=inject_mode, inject_seed=seed)
    try:
        session.settle()
        step = session.run_step(obj_label, 'blue_platform')
    finally:
        session.close()

    return {
        'scenario': 'single',
        'layout': layout_mode,
        'seed': seed,
        'task': f'{obj_label} -> blue_platform',
        'steps': [step],
        'planner_success': step['planner_result'] == 'success',
        'gt_success': step['gt_success'],
        'agreement': step['agreement'],
        'false_success': step['false_success'],
        'false_failure': step['false_failure'],
        'xy_error': step['xy_error'],
        'injected': session.injected,
        'injected_yaw_deg': session.injected_yaw_deg,
        'sim_time': step['sim_time'],
        'timeout_warnings': step['timeout_warnings'],
    }


def run_stack_episode(
    layout_mode: str,
    seed: int,
    inject_mode: str = 'none',
) -> dict:
    """Run the two-step stacking episode (red -> platform, then green -> red)."""
    layout = DEFAULT_LAYOUT if layout_mode == 'default' else random_layout(seed)
    session = SimSession(layout, inject_mode=inject_mode, inject_seed=seed)
    steps = []
    try:
        session.settle()
        step1 = session.run_step(*STACK_STEPS[0])
        steps.append(step1)
        final_step1_ok = step1['gt_success']
        if step1['planner_result'] == 'success':
            step2 = session.run_step(*STACK_STEPS[1])
            steps.append(step2)
            # Re-check base cube at episode end in case step 2 knocked it off.
            final_step1 = evaluate_placement(
                STACK_STEPS[0][0],
                STACK_STEPS[0][1],
                session.body_ids,
                session.layout_by_label,
                session.sim_client,
            )
            final_step1_ok = final_step1['gt_success']
    finally:
        session.close()

    planner_success = (
        len(steps) == len(STACK_STEPS)
        and all(s['planner_result'] == 'success' for s in steps)
    )
    gt_success = (
        len(steps) == len(STACK_STEPS)
        and final_step1_ok
        and all(s['gt_success'] for s in steps)
    )
    all_warnings = [w for s in steps for w in s['timeout_warnings']]
    return {
        'scenario': 'stack',
        'layout': layout_mode,
        'seed': seed,
        'task': 'red_cube -> blue_platform, green_cube -> red_cube',
        'steps': steps,
        'planner_success': planner_success,
        'gt_success': gt_success,
        'agreement': bool(planner_success == gt_success),
        'false_success': bool(planner_success and not gt_success),
        'false_failure': bool((not planner_success) and gt_success),
        'xy_error': steps[-1]['xy_error'],
        'injected': session.injected,
        'injected_yaw_deg': session.injected_yaw_deg,
        'sim_time': float(sum(s['sim_time'] for s in steps)),
        'timeout_warnings': all_warnings,
    }


def run_restack_episode(
    layout_mode: str,
    seed: int,
    inject_mode: str = 'none',
) -> dict:
    """Run restack: green -> red (floor), then green -> blue_platform (from stack)."""
    layout = DEFAULT_LAYOUT if layout_mode == 'default' else random_layout(seed)
    session = SimSession(layout, inject_mode=inject_mode, inject_seed=seed)
    steps = []
    step1_ok = False
    step2_planner_ok = False
    step2_gt_ok = False
    planner_object_height = None
    planner_place_z = None
    planner_pick_z = None
    true_object_height = 2.0 * object_half_height(session.layout_by_label[RESTACK_STEPS[1][0]])
    true_place_z = None
    try:
        session.settle()
        step1 = session.run_step(*RESTACK_STEPS[0])
        steps.append(step1)
        step1_ok = bool(step1['planner_result'] == 'success' and step1['gt_success'])
        if step1_ok:
            step2 = session.run_step(*RESTACK_STEPS[1])
            steps.append(step2)
            step2_planner_ok = step2['planner_result'] == 'success'
            step2_gt_ok = bool(step2['gt_success'])
            planner_object_height = float(session.node.object_height)
            if session.node.object_pos is not None:
                planner_pick_z = float(session.node.object_pos[2])
            if session.node.target_pos is not None:
                planner_place_z = float(session.node.arm_target_position('place')[2])
            tgt_label = RESTACK_STEPS[1][1]
            tgt_pos, _ = p.getBasePositionAndOrientation(
                session.body_ids[tgt_label], physicsClientId=session.sim_client)
            tgt_top = object_top_z(session.layout_by_label[tgt_label], center_z=tgt_pos[2])
            true_place_z = float(place_z(tgt_top, true_object_height))
    finally:
        session.close()

    all_warnings = [w for s in steps for w in s['timeout_warnings']]
    step1_false_success = bool(steps[0]['false_success'])
    return {
        'scenario': 'restack',
        'layout': layout_mode,
        'seed': seed,
        'inject': inject_mode,
        'task': 'green_cube -> red_cube, green_cube -> blue_platform',
        'steps': steps,
        'step1_ok': step1_ok,
        'step1_failed': not step1_ok,
        'step1_false_success': step1_false_success,
        'planner_success': step2_planner_ok,
        'gt_success': step2_gt_ok,
        'agreement': bool(step2_planner_ok == step2_gt_ok) if step1_ok else None,
        'false_success': (
            bool(step2_planner_ok and not step2_gt_ok) if step1_ok else False
        ),
        'false_failure': (
            bool((not step2_planner_ok) and step2_gt_ok) if step1_ok else False
        ),
        'xy_error': steps[-1]['xy_error'],
        'planner_object_height': planner_object_height,
        'true_object_height': float(true_object_height),
        'planner_pick_z': planner_pick_z,
        'planner_place_z': planner_place_z,
        'true_place_z': true_place_z,
        'sim_time': float(sum(s['sim_time'] for s in steps)),
        'timeout_warnings': all_warnings,
    }


def run_unstack_episode(
    layout_mode: str,
    seed: int,
    inject_mode: str = 'none',
) -> dict:
    """Build a 3-object stack on the platform, then unstack top-down to table."""
    layout = DEFAULT_LAYOUT if layout_mode == 'default' else random_layout(seed)
    session = SimSession(layout, inject_mode=inject_mode, inject_seed=seed)
    build_steps = []
    unstack_steps = []
    setup_failed = False
    other_disturbed = False
    disturb_details = {}
    unstacked_labels = {obj for obj, _ in UNSTACK_STEPS}
    other_labels = [
        obj['label'] for obj in layout
        if not obj['static'] and obj['label'] not in unstacked_labels
    ]
    try:
        session.settle()
        for obj_label, tgt_label in UNSTACK_BUILD_STEPS:
            res = session.run_step(obj_label, tgt_label)
            build_steps.append(res)
            if not (res['planner_result'] == 'success' and res['gt_success']):
                setup_failed = True
                break
        if not setup_failed:
            for obj_label, tgt_label in UNSTACK_BUILD_STEPS:
                chk = evaluate_placement(
                    obj_label, tgt_label,
                    session.body_ids, session.layout_by_label, session.sim_client)
                if not chk['gt_success']:
                    setup_failed = True
                    break

        initial_other_pos = {}
        if not setup_failed:
            for lbl in other_labels:
                pos, _ = p.getBasePositionAndOrientation(
                    session.body_ids[lbl], physicsClientId=session.sim_client)
                initial_other_pos[lbl] = np.array(pos, dtype=float)
            # Driven by PlanExecutor like the ROS node: one retry per step, keyword replan.
            executor = PlanExecutor(
                'unstack', [{'action': 'pick_and_place', 'object': o, 'target': t}
                            for o, t in UNSTACK_STEPS])
            decision = executor.start()
            while decision.kind in ('send', 'retry'):
                step = decision.step
                res = session.run_step(step['object'], step['target'])
                unstack_steps.append(res)
                reason_code = session._step_reason_code
                if res['planner_result'] == 'timeout' and not reason_code:
                    reason_code = 'timeout'
                decision = executor.on_result(
                    'success' if res['planner_result'] == 'success' else 'failure',
                    reason_code=reason_code, reason=session._step_reason)
                if decision.kind == 'replan':
                    fresh_dets, _ = session.capture_observation()
                    decision = executor.apply_replan(keyword_replan(executor, fresh_dets))
            unstack_done = decision.kind == 'done'

            final_gts = [
                evaluate_table_placement(
                    obj_label, session.body_ids, session.layout_by_label,
                    session.sim_client, target_xy=None)
                for obj_label, _ in UNSTACK_STEPS
            ]
            for lbl in other_labels:
                pos, orn = p.getBasePositionAndOrientation(
                    session.body_ids[lbl], physicsClientId=session.sim_client)
                drift = float(np.linalg.norm(
                    np.array(pos, dtype=float) - initial_other_pos[lbl]))
                tilt_deg, upright = _tilt_and_upright(orn, session.layout_by_label[lbl])
                ok = bool(drift <= DISTURB_MAX_DRIFT and upright)
                if not ok:
                    other_disturbed = True
                disturb_details[lbl] = {
                    'drift_m': drift, 'tilt_deg': tilt_deg, 'upright': upright, 'ok': ok,
                }
            gt_success = all(g['gt_success'] for g in final_gts) and not other_disturbed
            planner_success = unstack_done
        else:
            gt_success = False
            planner_success = False
    finally:
        session.close()

    all_steps = build_steps + unstack_steps
    all_warnings = [w for s in all_steps for w in s['timeout_warnings']]
    xy_err = (float(np.max([s['xy_error'] for s in unstack_steps]))
              if unstack_steps else 0.0)
    return {
        'scenario': 'unstack',
        'layout': layout_mode,
        'seed': seed,
        'inject': inject_mode,
        'task': ', '.join(f'{o} -> {t}' for o, t in UNSTACK_STEPS),
        'build_steps': build_steps,
        'steps': unstack_steps,
        'setup_failed': setup_failed,
        'other_disturbed': other_disturbed,
        'disturb_details': disturb_details,
        'planner_success': planner_success,
        'gt_success': gt_success,
        'agreement': bool(planner_success == gt_success) if not setup_failed else None,
        'false_success': (
            bool(planner_success and not gt_success) if not setup_failed else False
        ),
        'false_failure': (
            bool((not planner_success) and gt_success) if not setup_failed else False
        ),
        'xy_error': xy_err,
        'sim_time': float(sum(s['sim_time'] for s in all_steps)),
        'timeout_warnings': all_warnings,
    }


def summarize_episodes(episodes: list[dict]) -> list[dict]:
    """Compute per-scenario summary metrics across episodes."""
    rows = []
    for scenario in ('single', 'stack'):
        eps = [ep for ep in episodes if ep['scenario'] == scenario]
        if not eps:
            continue
        n = len(eps)
        gt_ok = sum(1 for ep in eps if ep['gt_success'])
        plan_ok = sum(1 for ep in eps if ep['planner_success'])
        false_succ = sum(1 for ep in eps if ep['false_success'])
        false_fail = sum(1 for ep in eps if ep['false_failure'])
        step_xy = [s['xy_error'] for ep in eps for s in ep['steps']]
        rows.append({
            'scenario': scenario,
            'episodes': n,
            'gt_success_count': gt_ok,
            'gt_success_rate': gt_ok / n,
            'planner_success_count': plan_ok,
            'planner_success_rate': plan_ok / n,
            'false_successes': false_succ,
            'false_failures': false_fail,
            'mean_xy_error': float(np.mean(step_xy)) if step_xy else 0.0,
            'max_xy_error': float(np.max(step_xy)) if step_xy else 0.0,
        })

    rec_eps = [ep for ep in episodes if ep['scenario'] == 'recovery']
    if rec_eps:
        seen_injects = []
        for ep in rec_eps:
            if ep['inject'] not in seen_injects:
                seen_injects.append(ep['inject'])
        for inj in seen_injects:
            eps = [ep for ep in rec_eps if ep['inject'] == inj]
            n = len(eps)
            gt_ok = sum(1 for ep in eps if ep['gt_success'])
            done_ok = sum(1 for ep in eps if ep['done'])
            false_done = sum(1 for ep in eps if ep['false_done'])
            attempts = [ep['attempts'] for ep in eps]
            rows.append({
                'scenario': 'recovery',
                'inject': inj,
                'episodes': n,
                'gt_success_count': gt_ok,
                'gt_success_rate': gt_ok / n,
                'done_count': done_ok,
                'done_rate': done_ok / n,
                'false_done': false_done,
                'mean_attempts': float(np.mean(attempts)),
                'max_attempts': int(np.max(attempts)),
            })

    restack_eps = [ep for ep in episodes if ep['scenario'] == 'restack']
    if restack_eps:
        n = len(restack_eps)
        s1_fail = sum(1 for ep in restack_eps if ep.get('step1_failed'))
        s1_fs = sum(1 for ep in restack_eps if ep.get('step1_false_success'))
        ran = [ep for ep in restack_eps if not ep.get('step1_failed')]
        n_ran = len(ran)
        gt_ok = sum(1 for ep in ran if ep['gt_success'])
        plan_ok = sum(1 for ep in ran if ep['planner_success'])
        false_succ = sum(1 for ep in ran if ep['false_success'])
        false_fail = sum(1 for ep in ran if ep['false_failure'])
        xy = [ep['xy_error'] for ep in ran]
        ph = [ep['planner_object_height'] for ep in ran
              if ep.get('planner_object_height') is not None]
        th = [ep['true_object_height'] for ep in ran
              if ep.get('true_object_height') is not None]
        ppz = [ep['planner_place_z'] for ep in ran
               if ep.get('planner_place_z') is not None]
        tpz = [ep['true_place_z'] for ep in ran
               if ep.get('true_place_z') is not None]
        rows.append({
            'scenario': 'restack',
            'episodes': n,
            'step1_failed_count': s1_fail,
            'step1_false_successes': s1_fs,
            'step2_episodes': n_ran,
            'gt_success_count': gt_ok,
            'gt_success_rate': (gt_ok / n_ran) if n_ran else 0.0,
            'planner_success_count': plan_ok,
            'planner_success_rate': (plan_ok / n_ran) if n_ran else 0.0,
            'false_successes': false_succ,
            'false_failures': false_fail,
            'mean_xy_error': float(np.mean(xy)) if xy else 0.0,
            'max_xy_error': float(np.max(xy)) if xy else 0.0,
            'mean_planner_object_height': float(np.mean(ph)) if ph else None,
            'mean_true_object_height': float(np.mean(th)) if th else None,
            'mean_planner_place_z': float(np.mean(ppz)) if ppz else None,
            'mean_true_place_z': float(np.mean(tpz)) if tpz else None,
        })

    unstack_eps = [ep for ep in episodes if ep['scenario'] == 'unstack']
    if unstack_eps:
        n = len(unstack_eps)
        setup_fail = sum(1 for ep in unstack_eps if ep.get('setup_failed'))
        ran = [ep for ep in unstack_eps if not ep.get('setup_failed')]
        n_ran = len(ran)
        gt_ok = sum(1 for ep in ran if ep['gt_success'])
        plan_ok = sum(1 for ep in ran if ep['planner_success'])
        false_succ = sum(1 for ep in ran if ep['false_success'])
        false_fail = sum(1 for ep in ran if ep['false_failure'])
        disturbed = sum(1 for ep in ran if ep.get('other_disturbed'))
        step_xy = [s['xy_error'] for ep in ran for s in ep['steps']]
        rows.append({
            'scenario': 'unstack',
            'episodes': n,
            'setup_failed_count': setup_fail,
            'unstack_episodes': n_ran,
            'gt_success_count': gt_ok,
            'gt_success_rate': (gt_ok / n_ran) if n_ran else 0.0,
            'planner_success_count': plan_ok,
            'planner_success_rate': (plan_ok / n_ran) if n_ran else 0.0,
            'false_successes': false_succ,
            'false_failures': false_fail,
            'other_disturbed_count': disturbed,
            'mean_xy_error': float(np.mean(step_xy)) if step_xy else 0.0,
            'max_xy_error': float(np.max(step_xy)) if step_xy else 0.0,
        })
    return rows


def summarize_tip_by_yaw(episodes: list[dict]) -> list[dict]:
    """Summarize fell_over detection rate per injected cylinder yaw."""
    groups: dict[tuple[str, int], list[dict]] = {}
    for ep in episodes:
        yaw = ep.get('injected_yaw_deg')
        if yaw is None:
            continue
        key = (ep['scenario'], int(yaw))
        groups.setdefault(key, []).append(ep)

    rows = []
    for (scenario, yaw_deg) in sorted(groups):
        eps = groups[(scenario, yaw_deg)]
        detected = 0
        false_count = 0
        reasons: dict[str, int] = {}
        for ep in eps:
            if scenario == 'recovery':
                hist = ep.get('history') or []
                codes = [h.get('reason_code') or 'ok' for h in hist]
                if any(c == 'fell_over' for c in codes):
                    detected += 1
                if ep.get('false_done'):
                    false_count += 1
                code = codes[0] if codes else 'none'
            else:
                step = (ep.get('steps') or [{}])[-1]
                code = step.get('reason_code') or (
                    'ok' if step.get('planner_result') == 'success' else 'none')
                if step.get('planner_result') == 'failure' and code == 'fell_over':
                    detected += 1
                if ep.get('false_success'):
                    false_count += 1
            reasons[code] = reasons.get(code, 0) + 1
        n = len(eps)
        rows.append({
            'scenario': scenario,
            'yaw_deg': yaw_deg,
            'episodes': n,
            'detected_count': detected,
            'detection_rate': detected / n,
            'false_count': false_count,
            'reason_codes': reasons,
        })
    return rows


def print_summary(rows: list[dict], episodes: list[dict]) -> None:
    """Print the summary table and any false-success or failed recovery episodes."""
    std_rows = [r for r in rows if r['scenario'] in ('single', 'stack')]
    if std_rows:
        header = (
            f"{'scenario':<10} {'n':>4} {'GT%':>8} {'Plan%':>8} "
            f"{'FalseSucc':>10} {'FalseFail':>10} {'MeanXY(m)':>10} {'MaxXY(m)':>10}"
        )
        print(header)
        print('-' * len(header))
        for r in std_rows:
            print(
                f"{r['scenario']:<10} {r['episodes']:>4} "
                f"{100.0 * r['gt_success_rate']:>7.1f}% "
                f"{100.0 * r['planner_success_rate']:>7.1f}% "
                f"{r['false_successes']:>10} {r['false_failures']:>10} "
                f"{r['mean_xy_error']:>10.4f} {r['max_xy_error']:>10.4f}"
            )

    rec_rows = [r for r in rows if r['scenario'] == 'recovery']
    if rec_rows:
        if std_rows:
            print()
        rec_header = (
            f"{'scenario':<10} {'inject':<8} {'n':>4} {'GT%':>8} {'Done%':>8} "
            f"{'FalseDone':>10} {'MeanAtt':>8} {'MaxAtt':>8}"
        )
        print(rec_header)
        print('-' * len(rec_header))
        for r in rec_rows:
            print(
                f"{r['scenario']:<10} {r['inject']:<8} {r['episodes']:>4} "
                f"{100.0 * r['gt_success_rate']:>7.1f}% "
                f"{100.0 * r['done_rate']:>7.1f}% "
                f"{r['false_done']:>10} {r['mean_attempts']:>8.2f} {r['max_attempts']:>8}"
            )

    restack_rows = [r for r in rows if r['scenario'] == 'restack']
    if restack_rows:
        if std_rows or rec_rows:
            print()
        rs_header = (
            f"{'scenario':<10} {'n':>4} {'s1_fail':>8} {'s2_n':>5} {'GT%':>8} {'Plan%':>8} "
            f"{'FalseSucc':>10} {'FalseFail':>10} {'PlanH(m)':>9} {'TrueH(m)':>9} "
            f"{'PlanPlcZ':>9} {'TruePlcZ':>9}"
        )
        print(rs_header)
        print('-' * len(rs_header))
        for r in restack_rows:
            ph = (f"{r['mean_planner_object_height']:.4f}"
                  if r['mean_planner_object_height'] is not None else 'n/a')
            th = (f"{r['mean_true_object_height']:.4f}"
                  if r['mean_true_object_height'] is not None else 'n/a')
            ppz = (f"{r['mean_planner_place_z']:.4f}"
                   if r['mean_planner_place_z'] is not None else 'n/a')
            tpz = (f"{r['mean_true_place_z']:.4f}"
                   if r['mean_true_place_z'] is not None else 'n/a')
            print(
                f"{r['scenario']:<10} {r['episodes']:>4} {r['step1_failed_count']:>8} "
                f"{r['step2_episodes']:>5} {100.0 * r['gt_success_rate']:>7.1f}% "
                f"{100.0 * r['planner_success_rate']:>7.1f}% "
                f"{r['false_successes']:>10} {r['false_failures']:>10} "
                f'{ph:>9} {th:>9} {ppz:>9} {tpz:>9}'
            )

    unstack_rows = [r for r in rows if r['scenario'] == 'unstack']
    if unstack_rows:
        if std_rows or rec_rows or restack_rows:
            print()
        us_header = (
            f"{'scenario':<10} {'n':>4} {'set_fail':>9} {'run_n':>6} {'GT%':>8} {'Plan%':>8} "
            f"{'FalseSucc':>10} {'FalseFail':>10} {'Disturb':>8} "
            f"{'MeanXY(m)':>10} {'MaxXY(m)':>10}"
        )
        print(us_header)
        print('-' * len(us_header))
        for r in unstack_rows:
            print(
                f"{r['scenario']:<10} {r['episodes']:>4} {r['setup_failed_count']:>9} "
                f"{r['unstack_episodes']:>6} {100.0 * r['gt_success_rate']:>7.1f}% "
                f"{100.0 * r['planner_success_rate']:>7.1f}% "
                f"{r['false_successes']:>10} {r['false_failures']:>10} "
                f"{r['other_disturbed_count']:>8} "
                f"{r['mean_xy_error']:>10.4f} {r['max_xy_error']:>10.4f}"
            )

    tip_rows = summarize_tip_by_yaw(episodes)
    if tip_rows:
        print('\nTip detection by yaw:')
        tip_header = (
            f"{'scenario':<10} {'yaw':>5} {'n':>4} {'det':>4} {'det%':>8} "
            f"{'False':>6}  {'reasons'}"
        )
        print(tip_header)
        print('-' * len(tip_header))
        for r in tip_rows:
            reason_str = ', '.join(f'{k}:{v}' for k, v in sorted(r['reason_codes'].items()))
            print(
                f"{r['scenario']:<10} {r['yaw_deg']:>5} {r['episodes']:>4} "
                f"{r['detected_count']:>4} {100.0 * r['detection_rate']:>7.1f}% "
                f"{r['false_count']:>6}  {reason_str}"
            )

    false_succs = [ep for ep in episodes if ep.get('false_success')]
    if false_succs:
        print('\nFalse-success episodes:')
        for ep in false_succs:
            step_str = '; '.join(
                f"{s['object']}->{s['target']}: plan={s['planner_result']}, "
                f"gt={s['gt_success']}, xy={s['xy_error']:.4f}m, "
                f"tilt={s['gt_details']['tilt_deg']:.1f}deg, "
                f"dz={s['gt_details']['dz']:.4f}m"
                for s in ep['steps']
            )
            print(
                f"  [{ep['scenario']}] layout={ep['layout']} seed={ep['seed']} | {step_str}"
            )

    rec_fails = [
        ep for ep in episodes
        if ep['scenario'] == 'recovery' and (not ep['gt_success'] or ep['false_done'])
    ]
    if rec_fails:
        print('\nFailed recovery episodes:')
        for ep in rec_fails:
            hist_str = '; '.join(
                f"{h['object']}->{h['target']}:{h['result']}({h['reason_code'] or 'ok'})"
                for h in ep['history']
            )
            print(
                f"  [recovery/{ep['inject']}] seed={ep['seed']} task={ep['task']} "
                f"dec={ep['final_decision']} gt={ep['gt_success']} "
                f"false_done={ep['false_done']} | {hist_str}"
            )

    restack_fails = [
        ep for ep in episodes
        if ep['scenario'] == 'restack'
        and (ep.get('step1_failed') or not ep['gt_success']
             or ep.get('false_success') or ep.get('step1_false_success'))
    ]
    if restack_fails:
        print('\nFailed/skipped restack episodes:')
        for ep in restack_fails:
            if ep.get('step1_failed'):
                s1 = ep['steps'][0]
                print(
                    f"  [restack] seed={ep['seed']} step1_failed "
                    f"plan={s1['planner_result']} gt={s1['gt_success']} "
                    f"xy={s1['xy_error']:.4f}m dz={s1['gt_details']['dz']:.4f}m"
                )
            else:
                s2 = ep['steps'][-1]
                print(
                    f"  [restack] seed={ep['seed']} step2 "
                    f"plan={s2['planner_result']} gt={s2['gt_success']} "
                    f"plan_h={ep.get('planner_object_height')} "
                    f"plan_place_z={ep.get('planner_place_z')} "
                    f"xy={s2['xy_error']:.4f}m dz={s2['gt_details']['dz']:.4f}m"
                )

    unstack_fails = [
        ep for ep in episodes
        if ep['scenario'] == 'unstack'
        and (ep.get('setup_failed') or not ep['gt_success'] or ep.get('false_success'))
    ]
    if unstack_fails:
        print('\nFailed/skipped unstack episodes:')
        for ep in unstack_fails:
            if ep.get('setup_failed'):
                last_b = ep['build_steps'][-1] if ep.get('build_steps') else {}
                print(
                    f"  [unstack] seed={ep['seed']} setup_failed "
                    f"step={last_b.get('object')}->{last_b.get('target')} "
                    f"plan={last_b.get('planner_result')} gt={last_b.get('gt_success')} "
                    f"reason={last_b.get('reason_code')}"
                )
            else:
                step_str = '; '.join(
                    f"{s['object']}->{s['target']}:plan={s['planner_result']}"
                    f"({s.get('reason_code') or 'ok'}),gt={s['gt_success']},"
                    f"xy={s['xy_error']:.4f}m,dz={s['gt_details']['dz']:.4f}m,"
                    f"tilt={s['gt_details']['tilt_deg']:.1f}deg"
                    for s in ep['steps']
                )
                print(
                    f"  [unstack] seed={ep['seed']} disturbed={ep.get('other_disturbed')} "
                    f"false_succ={ep.get('false_success')} | {step_str}"
                )


def _recovery_tasks() -> list[tuple[str, list[dict]]]:
    tasks = []
    for obj_label in SINGLE_OBJECTS:
        cmd = f'put the {obj_label.replace("_", " ")} on the blue platform'
        steps = [{'action': 'pick_and_place', 'object': obj_label, 'target': 'blue_platform'}]
        tasks.append((cmd, steps))
    stack_cmd = 'put the red cube on the blue platform, then stack the green cube on the red cube'
    stack_steps = [
        {'action': 'pick_and_place', 'object': obj, 'target': tgt}
        for obj, tgt in STACK_STEPS
    ]
    tasks.append((stack_cmd, stack_steps))
    return tasks


def main(argv: list[str] | None = None) -> int:
    """Run the simulation evaluation harness."""
    parser = argparse.ArgumentParser(description='Headless PyBullet + PlannerNode harness.')
    parser.add_argument(
        '--scenario',
        choices=('single', 'stack', 'recovery', 'restack', 'unstack', 'all'),
        default='all',
        help='Which scenario(s) to evaluate.',
    )
    parser.add_argument(
        '--seeds',
        default='0-9',
        help="Seed spec such as '0', '0-9', or '0-3,5'.",
    )
    parser.add_argument(
        '--layout',
        choices=('default', 'random'),
        default='default',
        help='Scene layout mode.',
    )
    parser.add_argument(
        '--perception',
        choices=('3d', '2d'),
        default='3d',
        help="'3d': current perception (top-surface 3D positions); "
             "'2d': pixel centroids as before issue #3, to reproduce the baseline.",
    )
    parser.add_argument(
        '--inject',
        choices=('none', 'drop', 'nudge', 'move', 'tip', 'all'),
        default='none',
        help='Failure injection mode (once per episode).',
    )
    parser.add_argument(
        '--replanner',
        choices=('keyword', 'vlm'),
        default='keyword',
        help='Replanner to call when PlanExecutor requests replan.',
    )
    parser.add_argument(
        '--max-retries',
        type=int,
        default=MAX_RETRIES_PER_STEP,
        help='Same-step retries before replanning (0 = every failure goes to the replanner).',
    )
    parser.add_argument(
        '--out',
        default=None,
        help='Optional JSON path to write detailed results.',
    )
    args = parser.parse_args(argv)
    global PERCEPTION_MODE
    PERCEPTION_MODE = args.perception

    seeds = parse_seeds(args.seeds)
    if args.scenario == 'all':
        scenarios = (
            ('single', 'stack', 'recovery') if args.inject != 'none' else ('single', 'stack')
        )
    else:
        scenarios = (args.scenario,)
    inject_modes = INJECT_MODES if args.inject == 'all' else (args.inject,)
    if 'recovery' in scenarios:
        replanner_name, replan_fn = build_replanner(args.replanner)
    else:
        replanner_name, replan_fn = args.replanner, None

    rclpy.init()
    episodes = []
    try:
        for seed in seeds:
            if 'single' in scenarios:
                for inj in inject_modes:
                    for obj_label in SINGLE_OBJECTS:
                        episodes.append(run_single_episode(args.layout, seed, obj_label, inj))
            if 'stack' in scenarios:
                for inj in inject_modes:
                    episodes.append(run_stack_episode(args.layout, seed, inj))
            if 'restack' in scenarios:
                for inj in inject_modes:
                    episodes.append(run_restack_episode(args.layout, seed, inj))
            if 'unstack' in scenarios:
                for inj in inject_modes:
                    episodes.append(run_unstack_episode(args.layout, seed, inj))
            if 'recovery' in scenarios:
                for inj in inject_modes:
                    for cmd, steps in _recovery_tasks():
                        episodes.append(run_recovery_episode(
                            args.layout, seed, steps, cmd, inj, replanner_name, replan_fn,
                            args.max_retries))
    finally:
        if rclpy.ok():
            rclpy.shutdown()

    summary = summarize_episodes(episodes)
    print_summary(summary, episodes)

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        payload = {
            'config': {
                'scenario': args.scenario,
                'seeds': seeds,
                'layout': args.layout,
            },
            'summary': summary,
            'episodes': episodes,
        }
        tip_by_yaw = summarize_tip_by_yaw(episodes)
        if tip_by_yaw:
            payload['tip_by_yaw'] = tip_by_yaw
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)

    return 0


if __name__ == '__main__':
    sys.exit(main())
