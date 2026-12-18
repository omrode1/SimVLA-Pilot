from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_gui_arg = DeclareLaunchArgument(
        'use_gui',
        default_value='True',
        description='Whether to run PyBullet in GUI mode'
    )

    planner_arg = DeclareLaunchArgument(
        'planner',
        default_value='vlm',
        choices=['vlm', 'keyword'],
        description='Language planner: local VLM via Ollama, or the keyword parser'
    )
    model_arg = DeclareLaunchArgument(
        'model',
        default_value='qwen2.5vl:3b',
        description='Ollama model used by the VLM planner'
    )

    sim_debug_arg = DeclareLaunchArgument(
        'sim_debug',
        default_value='False',
        description='Testing only: enable /sim/debug/set_pose to inject failures'
    )

    demo_arg = DeclareLaunchArgument(
        'demo',
        default_value='False',
        description='Start the interactive Flask demo UI at http://localhost:8080'
    )

    return LaunchDescription([
        use_gui_arg,
        sim_debug_arg,
        demo_arg,
        planner_arg,
        model_arg,
        Node(
            package='vla_simulation',
            executable='simulation_node',
            name='simulation_node',
            output='screen',
            parameters=[{'use_gui': LaunchConfiguration('use_gui'),
                         'debug_topics': LaunchConfiguration('sim_debug')}]
        ),
        Node(
            package='vla_perception',
            executable='perception_node',
            name='perception_node',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='vla_brain',
            executable='llm_node',
            name='llm_node',
            output='screen',
            parameters=[{'use_sim_time': True}],
            condition=LaunchConfigurationEquals('planner', 'keyword'),
        ),
        Node(
            package='vla_brain',
            executable='vlm_planner_node',
            name='vlm_planner_node',
            output='screen',
            parameters=[{'use_sim_time': True, 'model': LaunchConfiguration('model')}],
            condition=LaunchConfigurationEquals('planner', 'vlm'),
        ),
        Node(
            package='vla_brain',
            executable='planner_node',
            name='planner_node',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='vla_demo',
            executable='demo_ui_node',
            name='demo_ui_node',
            output='screen',
            condition=IfCondition(LaunchConfiguration('demo')),
        ),
    ])
