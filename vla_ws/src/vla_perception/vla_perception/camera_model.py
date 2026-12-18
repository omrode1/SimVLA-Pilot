"""Single source of truth for the simulated RGB-D camera geometry."""

import numpy as np
import pybullet as p

WIDTH = 640
HEIGHT = 480
FOV_DEG = 60.0  # vertical field of view, as PyBullet defines it
NEAR = 0.1
FAR = 100.0

TARGET = [0.5, 0.0, 0.0]
DISTANCE = 1.0
YAW = 90.0
PITCH = -40.0
ROLL = 0.0
UP_AXIS = 2


def view_matrix() -> list[float]:
    """Return the PyBullet 4x4 column-major view matrix as a flat list."""
    return list(p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=list(TARGET),
        distance=DISTANCE,
        yaw=YAW,
        pitch=PITCH,
        roll=ROLL,
        upAxisIndex=UP_AXIS,
    ))


def projection_matrix() -> list[float]:
    """Return the PyBullet 4x4 column-major projection matrix as a flat list."""
    return list(p.computeProjectionMatrixFOV(
        fov=FOV_DEG,
        aspect=WIDTH / HEIGHT,
        nearVal=NEAR,
        farVal=FAR,
    ))


def intrinsics() -> tuple[float, float, float, float]:
    """Return square-pixel pinhole focal lengths and principal point."""
    fy = (HEIGHT / 2.0) / float(np.tan(np.deg2rad(FOV_DEG) / 2.0))
    fx = fy
    cx = WIDTH / 2.0
    cy = HEIGHT / 2.0
    return float(fx), float(fy), float(cx), float(cy)


def depth_buffer_to_metres(buf) -> np.ndarray:
    """Convert an OpenGL depth buffer [0, 1] to optical-axis depth in metres."""
    z_buf = np.asarray(buf, dtype=np.float64)
    return (2.0 * NEAR * FAR) / (
        FAR + NEAR - (2.0 * z_buf - 1.0) * (FAR - NEAR)
    )


def _view_4x4() -> np.ndarray:
    return np.array(view_matrix(), dtype=np.float64).reshape(4, 4).T


def _inv_view_4x4() -> np.ndarray:
    return np.linalg.inv(_view_4x4())


def camera_position() -> np.ndarray:
    """Return the camera world-frame position (3,)."""
    return _inv_view_4x4()[:3, 3].copy()


def camera_forward() -> np.ndarray:
    """Return the unit camera optical-axis vector in world frame (3,)."""
    # OpenGL cameras look along -z in camera coordinates.
    fwd = -_inv_view_4x4()[:3, 2]
    return fwd / np.linalg.norm(fwd)


def backproject(us, vs, depth_m) -> np.ndarray:
    """Back-project pixels (us, vs) with optical-axis depth_m to (N, 3) world points."""
    u = np.asarray(us, dtype=np.float64).ravel()
    v = np.asarray(vs, dtype=np.float64).ravel()
    d = np.asarray(depth_m, dtype=np.float64).ravel()
    if u.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    fx, fy, cx, cy = intrinsics()
    x_cam = (u - cx) / fx * d
    y_cam = -(v - cy) / fy * d
    z_cam = -d

    pts_cam = np.stack([x_cam, y_cam, z_cam, np.ones_like(x_cam)], axis=0)
    pts_world = (_inv_view_4x4() @ pts_cam)[:3].T
    return pts_world


def project(points):
    """Project world-frame point(s) (3,) or (N, 3) to pixel coordinates (u, v)."""
    pts = np.asarray(points, dtype=np.float64)
    single = pts.ndim == 1
    pts_2d = np.atleast_2d(pts)
    if pts_2d.shape[0] == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    ones = np.ones((pts_2d.shape[0], 1), dtype=np.float64)
    pts_h = np.concatenate([pts_2d, ones], axis=1)
    pts_cam = (_view_4x4() @ pts_h.T)[:3]

    depth = -pts_cam[2]
    safe_depth = np.where(depth > 1e-9, depth, np.nan)
    fx, fy, cx, cy = intrinsics()
    u = cx + fx * (pts_cam[0] / safe_depth)
    v = cy - fy * (pts_cam[1] / safe_depth)

    if single:
        return float(u[0]), float(v[0])
    return u, v
