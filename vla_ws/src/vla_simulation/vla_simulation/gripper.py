"""ROS-free Panda gripper physics shared by the ROS sim, the harness and the policy eval."""

import pybullet as p

# Mechanical rack-and-pinion coupling of the Panda fingers (PyBullet ignores URDF <mimic>).
FINGER_GEAR_RATIO = -1.0
FINGER_GEAR_ERP = 0.2
FINGER_GEAR_MAX_FORCE = 100.0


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
