"""Shared 224x224 front and wrist policy camera rendering for PyBullet."""

import numpy as np

IMAGE_SIZE = 224
EE_LINK = 11  # panda_grasptarget in pybullet_data's panda.urdf

# Front camera matches vla_perception.camera_model with square aspect so 224x224 is unstretched.
FRONT_TARGET = (0.5, 0.0, 0.0)
FRONT_DISTANCE = 1.0
FRONT_YAW = 90.0
FRONT_PITCH = -40.0
FRONT_ROLL = 0.0
FRONT_UP_AXIS = 2
FRONT_FOV_DEG = 60.0
FRONT_NEAR = 0.1
FRONT_FAR = 100.0

# Wrist camera mounted just forward/behind panda_grasptarget looking along approach axis (+z).
WRIST_FOV_DEG = 80.0
WRIST_NEAR = 0.01
WRIST_FAR = 2.0
WRIST_OFFSET_X = 0.06
WRIST_OFFSET_BACK = 0.045
WRIST_LOOK_AHEAD = 0.06


def front_view_matrix(pb) -> list[float]:
    """Return the front camera 4x4 column-major view matrix as a flat list."""
    return list(pb.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=list(FRONT_TARGET),
        distance=FRONT_DISTANCE,
        yaw=FRONT_YAW,
        pitch=FRONT_PITCH,
        roll=FRONT_ROLL,
        upAxisIndex=FRONT_UP_AXIS,
    ))


def front_projection_matrix(pb) -> list[float]:
    """Return the square-aspect front camera projection matrix as a flat list."""
    return list(pb.computeProjectionMatrixFOV(
        fov=FRONT_FOV_DEG,
        aspect=1.0,
        nearVal=FRONT_NEAR,
        farVal=FRONT_FAR,
    ))


def wrist_projection_matrix(pb) -> list[float]:
    """Return the square-aspect wrist camera projection matrix as a flat list."""
    return list(pb.computeProjectionMatrixFOV(
        fov=WRIST_FOV_DEG,
        aspect=1.0,
        nearVal=WRIST_NEAR,
        farVal=WRIST_FAR,
    ))


def wrist_view_matrix(pb, robot_id: int, client_id: int = 0) -> list[float]:
    """Compute the wrist camera view matrix from the robot end-effector link pose."""
    link_state = pb.getLinkState(
        robot_id,
        EE_LINK,
        computeForwardKinematics=True,
        physicsClientId=client_id,
    )
    pos = np.asarray(link_state[4], dtype=np.float64)
    rot = np.asarray(pb.getMatrixFromQuaternion(link_state[5]), dtype=np.float64).reshape(3, 3)
    x_axis = rot[:, 0]
    approach = rot[:, 2]
    eye = pos + WRIST_OFFSET_X * x_axis - WRIST_OFFSET_BACK * approach
    target = pos + WRIST_LOOK_AHEAD * approach
    up = -x_axis
    return list(pb.computeViewMatrix(
        cameraEyePosition=eye.tolist(),
        cameraTargetPosition=target.tolist(),
        cameraUpVector=up.tolist(),
    ))


def render_rgb(
    pb,
    view_matrix: list[float],
    proj_matrix: list[float],
    client_id: int = 0,
    image_size: int = IMAGE_SIZE,
) -> np.ndarray:
    """Render a square RGB uint8 image with PyBullet's tiny software renderer."""
    images = pb.getCameraImage(
        image_size,
        image_size,
        view_matrix,
        proj_matrix,
        renderer=pb.ER_TINY_RENDERER,
        physicsClientId=client_id,
    )
    return np.reshape(images[2], (image_size, image_size, 4))[:, :, :3].astype(np.uint8)


def render_policy_cameras(
    pb,
    robot_id: int,
    client_id: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render (front, wrist) uint8 (224, 224, 3) RGB images matching demo and eval cameras."""
    front = render_rgb(
        pb,
        front_view_matrix(pb),
        front_projection_matrix(pb),
        client_id=client_id,
    )
    wrist = render_rgb(
        pb,
        wrist_view_matrix(pb, robot_id, client_id=client_id),
        wrist_projection_matrix(pb),
        client_id=client_id,
    )
    return front, wrist
