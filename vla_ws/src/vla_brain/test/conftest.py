"""Shared fixtures for vla_brain tests."""

import os
import sys

import pytest

# Allow `import vla_brain.*` straight from the source tree, without a colcon build.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# vla_perception (camera_model) is a sibling package in the same source tree.
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'vla_perception')))


@pytest.fixture(scope='session')
def ros_context():
    rclpy = pytest.importorskip('rclpy')
    rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


@pytest.fixture(scope='session')
def planner(ros_context):
    from vla_brain.planner_node import PlannerNode
    node = PlannerNode()
    yield node
    node.destroy_node()
