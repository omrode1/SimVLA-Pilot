#!/usr/bin/env python3
"""
In-process PyBullet + PlannerNode evaluation harness (no ROS transport).

Usage:
    python3 scripts/sim_harness.py --scenario all --seeds 0-9 --layout random --out results.json
"""

import argparse
import inspect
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

from vla_brain.plan_executor import PlanExecutor  # noqa: E402
from vla_brain.planner_node import CONTROL_DT, PlannerNode  # noqa: E402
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
INJECT_MODES = ('drop', 'nudge', 'move')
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

    rot = np.array(p.getMatrixFromQuaternion(obj_orn)).reshape(3, 3)
    # Angle between world z and the closest axis that can stand up: any axis of a
    # cube (it rests flat on every face), the long axis (either end) otherwise.
    spec = layout_by_label[obj_label]
    is_cube = spec['shape'] == 'box' and len(set(np.round(spec['size'], 6))) == 1
    up = np.max(np.abs(rot[2, :])) if is_cube else abs(rot[2, 2])
    tilt_deg = float(np.degrees(np.arccos(np.clip(up, -1.0, 1.0))))
    upright = tilt_deg < UPRIGHT_MAX_TILT_DEG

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
        gt = evaluate_placement(
            obj_label, tgt_label, self.body_ids, self.layout_by_label, self.sim_client)
        planner_ok = self._step_result == 'success'
        return {
            'object': obj_label,
            'target': tgt_label,
            'planner_result': self._step_result,
            'gt_success': gt['gt_success'],
            'agreement': bool(planner_ok == gt['gt_success']),
            'false_success': bool(planner_ok and not gt['gt_success']),
            'false_failure': bool((not planner_ok) and gt['gt_success']),
            'xy_error': gt['xy_error'],
            'sim_time': float(elapsed),
            'timeout_warnings': list(self._timeout_warnings),
            'gt_details': gt,
        }


def keyword_replan(executor: PlanExecutor, detections: dict) -> list[dict]:
    """Re-issue remaining steps whose object and target are visible in detections."""
    visible = set(detections.keys())
    return [
        dict(step)
        for step in executor.remaining_steps
        if step.get('object') in visible and step.get('target') in visible
    ]


def _call_vlm_replan(planner, executor: PlanExecutor, detections: dict, image_jpeg) -> list[dict]:
    """Call OllamaPlanner.replan() adapting to its parameter signature."""
    last = executor.history[-1] if executor.history else None
    candidates = {
        'command': executor.command,
        'detections': detections,
        'completed': executor.completed_steps,
        'completed_steps': executor.completed_steps,
        'remaining': executor.remaining_steps,
        'remaining_steps': executor.remaining_steps,
        'history': executor.history,
        'failure': last,
        'reason_code': last.reason_code if last else None,
        'reason': last.reason if last else None,
        'image': image_jpeg,
        'image_jpeg': image_jpeg,
    }
    sig = inspect.signature(planner.replan)
    kwargs = {k: v for k, v in candidates.items() if k in sig.parameters}
    res = planner.replan(**kwargs)
    if hasattr(res, 'feasible'):
        return list(res.steps) if res.feasible else []
    return list(res or [])


def build_replanner(mode: str):
    """Return (effective_mode, replan_fn(executor, detections, image_jpeg) -> list[dict])."""
    if mode == 'vlm':
        try:
            from vla_brain.vlm_planner import OllamaPlanner
        except ImportError as e:
            print(f'VLM replanner unavailable ({e}); falling back to keyword replanner.')
            return 'keyword', lambda ex, dets, _img: keyword_replan(ex, dets)
        if not hasattr(OllamaPlanner, 'replan'):
            print(
                'OllamaPlanner.replan is not available; '
                'falling back to keyword replanner.'
            )
            return 'keyword', lambda ex, dets, _img: keyword_replan(ex, dets)
        planner = OllamaPlanner()
        return 'vlm', lambda ex, dets, img: _call_vlm_replan(planner, ex, dets, img)
    return 'keyword', lambda ex, dets, _img: keyword_replan(ex, dets)


def run_recovery_episode(
    layout_mode: str,
    seed: int,
    steps: list[dict],
    command: str,
    inject_mode: str,
    replanner_name: str,
    replan_fn,
) -> dict:
    """Run one recovery episode driven by PlanExecutor with failure injection."""
    layout = DEFAULT_LAYOUT if layout_mode == 'default' else random_layout(seed)
    session = SimSession(layout, inject_mode=inject_mode, inject_seed=seed)
    executor = PlanExecutor(command, steps)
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
        'sim_time': float(sum(s['sim_time'] for s in steps)),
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
        choices=('single', 'stack', 'recovery', 'all'),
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
        choices=('none', 'drop', 'nudge', 'move', 'all'),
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
            if 'recovery' in scenarios:
                for inj in inject_modes:
                    for cmd, steps in _recovery_tasks():
                        episodes.append(run_recovery_episode(
                            args.layout, seed, steps, cmd, inj, replanner_name, replan_fn))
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
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)

    return 0


if __name__ == '__main__':
    sys.exit(main())
