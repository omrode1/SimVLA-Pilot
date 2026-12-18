"""Task parser node: turns a natural-language command into a JSON task plan."""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

OBJECTS = {
    'red cube': 'red_cube',
    'green cube': 'green_cube',
    'yellow cylinder': 'yellow_cylinder',
}
TARGETS = {
    'blue platform': 'blue_platform',
}


def parse_command(command):
    """Keyword-based mock parser (to be replaced by a VLM planner)."""
    command = command.lower()
    if 'pick' not in command or 'place' not in command:
        return {'action': 'unknown'}
    obj = next((v for k, v in OBJECTS.items() if k in command), 'unknown')
    tgt = next((v for k, v in TARGETS.items() if k in command), 'unknown')
    return {'action': 'pick_and_place', 'object': obj, 'target': tgt}


class LLMNode(Node):

    def __init__(self):
        super().__init__('llm_node')
        self.subscription = self.create_subscription(
            String, '/user_command', self.command_callback, 10)
        self.publisher = self.create_publisher(String, '/task_plan', 10)
        self.get_logger().info('LLM Node Ready. Waiting for commands...')

    def command_callback(self, msg):
        self.get_logger().info(f'Received command: {msg.data}')
        task_str = json.dumps(parse_command(msg.data))
        self.publisher.publish(String(data=task_str))
        self.get_logger().info(f'Published Plan: {task_str}')


def main(args=None):
    rclpy.init(args=args)
    node = LLMNode()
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
