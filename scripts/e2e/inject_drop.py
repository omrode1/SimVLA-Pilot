"""
End-to-end failure injection: drop red_cube while it is being carried.

Teleports red_cube back to its pick spot (default layout) each time the planner
starts carrying it, up to TIMES times, via /sim/debug/set_pose. Needs the stack
launched with sim_debug:=True. Two drops force retry -> replan (issue #5):

    ros2 launch vla_simulation vla_system.launch.py use_gui:=False sim_debug:=True
    python3 scripts/e2e/inject_drop.py 900 2 &
    ros2 topic pub --once /user_command std_msgs/msg/String \
        "{data: 'put the red cube on the blue platform, then stack the green one on it'}"
"""
import json
import sys

import rclpy
from std_msgs.msg import String

LABEL, POS = 'red_cube', [0.5, -0.2, 0.0255]
TIMES = int(sys.argv[2]) if len(sys.argv) > 2 else 1


def main():
    rclpy.init()
    node = rclpy.create_node('inject_drop')
    pub = node.create_publisher(String, '/sim/debug/set_pose', 10)
    done = {'v': 0, 'carrying': False}

    def on_status(msg):
        s = json.loads(msg.data)
        task = s.get('task') or {}
        carrying = s.get('state') == 'MOVING_TO_PLACE' and task.get('object') == LABEL
        if carrying and not done['carrying'] and done['v'] < TIMES:
            pub.publish(String(data=json.dumps({'label': LABEL, 'position': POS})))
            done['v'] += 1
            print(f'INJECTED drop {done["v"]}', flush=True)
        done['carrying'] = carrying

    node.create_subscription(String, '/task_status', on_status, 10)
    end = node.get_clock().now().nanoseconds + int(float(sys.argv[1]) * 1e9)
    while rclpy.ok() and node.get_clock().now().nanoseconds < end:
        rclpy.spin_once(node, timeout_sec=0.2)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
