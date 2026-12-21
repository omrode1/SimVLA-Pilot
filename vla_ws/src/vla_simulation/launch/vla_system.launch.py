import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _resolve_repo_root():
    """
    Resolve the SimVLA-Pilot repository root for venv-lerobot lookup.

    Uses VLA_REPO when set. Otherwise walks upward from this file (which may
    live in vla_ws/src/... or vla_ws/install/.../share/...): prefers the first
    ancestor containing venv-lerobot/bin/python, then falls back to the parent
    of the vla_ws ancestor.
    """
    env_repo = os.environ.get('VLA_REPO', '').strip()
    if env_repo:
        return Path(env_repo).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / 'venv-lerobot' / 'bin' / 'python').is_file():
            return parent
    for parent in here.parents:
        if parent.name == 'vla_ws':
            return parent.parent
    return here.parents[min(4, len(here.parents) - 1)]


def _launch_setup(context, *_args, **_kwargs):
    skill = LaunchConfiguration('skill').perform(context).strip().lower()
    checkpoint = LaunchConfiguration('checkpoint').perform(context).strip()
    policy_cameras = skill == 'act'

    actions = [
        Node(
            package='vla_simulation',
            executable='simulation_node',
            name='simulation_node',
            output='screen',
            parameters=[{
                'use_gui': LaunchConfiguration('use_gui'),
                'debug_topics': LaunchConfiguration('sim_debug'),
                'policy_cameras': policy_cameras,
            }],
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
            parameters=[{'use_sim_time': True, 'skill': skill}],
        ),
        Node(
            package='vla_demo',
            executable='demo_ui_node',
            name='demo_ui_node',
            output='screen',
            condition=IfCondition(LaunchConfiguration('demo')),
        ),
    ]

    if skill == 'act':
        if not checkpoint:
            raise RuntimeError(
                "Launch argument 'checkpoint' must be set when skill:=act.")
        repo_root = _resolve_repo_root()
        lerobot_python = repo_root / 'venv-lerobot' / 'bin' / 'python'
        if not lerobot_python.is_file():
            raise RuntimeError(
                f'Could not find {lerobot_python}. Set VLA_REPO to the '
                'SimVLA-Pilot repository root containing venv-lerobot.')
        actions.append(
            ExecuteProcess(
                cmd=[
                    str(lerobot_python),
                    '-m', 'vla_skills.act_skill_node',
                    '--ros-args',
                    '-p', 'use_sim_time:=true',
                    '-p', f'checkpoint:={checkpoint}',
                ],
                name='act_skill_node',
                output='screen',
            )
        )

    return actions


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

    skill_arg = DeclareLaunchArgument(
        'skill',
        default_value='scripted',
        choices=['scripted', 'act'],
        description='Pick-and-place skill executor: scripted or learned ACT policy'
    )

    checkpoint_arg = DeclareLaunchArgument(
        'checkpoint',
        default_value='',
        description='Path to LeRobot pretrained_model directory (required when skill:=act)'
    )

    return LaunchDescription([
        use_gui_arg,
        sim_debug_arg,
        demo_arg,
        planner_arg,
        model_arg,
        skill_arg,
        checkpoint_arg,
        OpaqueFunction(function=_launch_setup),
    ])
