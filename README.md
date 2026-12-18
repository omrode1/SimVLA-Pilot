SimVLA Pilot
============

Vision-language-action sandbox in ROS 2. A PyBullet Franka Panda tabletop scene, YOLOv8 perception, a
local vision-language model (VLM) planner and a state-machine controller work together: type a request
such as "put the red cube on the platform, then stack the green one on it" and the robot plans and
executes it step by step.

Current limits: the only skill is pick-and-place; perception uses colour thresholds for the primitives
(YOLO only finds COCO objects such as the cup); stacking small objects is not reliable yet. It is a
modular pipeline, not an end-to-end learned VLA policy.

Demo
----
![Pick and place simulation](demo.gif)

Run the interactive web demo (live MJPEG camera with detection overlays, natural-language command
box, scrolling planner log, object spawner, remove/reset controls, and detected-object list):

```bash
ros2 launch vla_simulation vla_system.launch.py demo:=True            # with PyBullet GUI
ros2 launch vla_simulation vla_system.launch.py use_gui:=False demo:=True  # headless
```

Open `http://localhost:8080`. The UI node can also be run standalone (optionally exposing on your
LAN with `-p host:=0.0.0.0`):

```bash
ros2 run vla_demo demo_ui_node --ros-args -p host:=127.0.0.1 -p port:=8080
```

Dynamic scene topics (handled on the simulation physics timer thread):
- `/sim/objects` (`std_msgs/String`, transient-local depth 1): `{label: {shape, color_rgb, size, static}}`
- `/sim/spawn` (`std_msgs/String`): `{"shape": "cube"|"cylinder"|"ball", "color": "orange"|"purple"|"cyan"|"pink"|..., "position"?: [x, y]}` (one object per colour; `blue` is reserved for the platform)
- `/sim/remove` (`std_msgs/String`): `{"label": "<label>"}` (static objects cannot be removed)
- `/sim/reset` (`std_msgs/String`): resets to `DEFAULT_LAYOUT`
- `/sim/events` (`std_msgs/String`): `{"ok": bool, "message": str, "label"?: str}`

Scripted demo recorder (resets the scene, spawns an orange cylinder, purple cube, and cyan cube,
executes three commands via `/user_command`, and writes an MP4 with overlays):

```bash
ros2 run vla_demo demo_recorder --output /tmp/demo_session.mp4 --frames-dir /tmp/demo_frames
```

Components
----------
- Simulation: `vla_simulation` runs PyBullet. It publishes the RGB-D camera and joint states, accepts joint
  commands, and has the full-system launch file.
  It owns simulated time (`/clock`); the other nodes run with `use_sim_time`.
- Perception: `vla_perception` runs YOLOv8 plus BGR colour thresholds and publishes detections.
- Brain: `vla_brain` has
  - `vlm_planner_node` (default): sends the request, the visible objects and the camera image to a
    local VLM through Ollama, gets a JSON plan restricted to visible objects, checks it, and runs the
    steps one at a time. Replies and progress go to `/planner/response`.
  - `llm_node`: the old keyword parser (`planner:=keyword`), also used as a fallback when Ollama is down.
  - `planner_node`: pick-and-place state machine with IK; publishes `/task_status`.

Getting Started
---------------
Requires Ubuntu 24.04, ROS 2 Jazzy and Python 3.12 (the system Python).

The setup follows the ROS 2 guide "Using Python Packages with ROS 2": pip packages go into a venv that can
also see the ROS system packages. Build with the venv's Python so the node executables use the venv.

```bash
# From the repository root
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages venv
touch venv/COLCON_IGNORE
source venv/bin/activate
pip install -r requirements.txt

cd vla_ws
python -m colcon build
source install/setup.bash
```

Use `python -m colcon build`, not plain `colcon build`. Plain `colcon` writes `/usr/bin/python3` into the
node executables, and they cannot import the pip packages (pybullet, ultralytics).

In each new terminal: `source /opt/ros/jazzy/setup.bash`, `source venv/bin/activate`, then
`source vla_ws/install/setup.bash`.

Launch
------
```bash
ros2 launch vla_simulation vla_system.launch.py              # with the PyBullet GUI
ros2 launch vla_simulation vla_system.launch.py use_gui:=False  # headless
ros2 launch vla_simulation vla_system.launch.py planner:=keyword  # without the VLM
```

The VLM planner needs [Ollama](https://ollama.com) running with the model pulled:
`ollama pull qwen2.5vl:3b` (about 3 GB; pick another with `model:=<name>`). Install Ollama with its
official installer (`curl -fsSL https://ollama.com/install.sh | sh`), not the snap: the snap cannot
see the NVIDIA CUDA libraries and silently runs the model on CPU. Check with `ollama ps`: the
PROCESSOR column must say `100% GPU`. Measured on an RTX 3050 Laptop (6 GB): a plan or replan takes
about 0.7 s (text) and the first plan with the camera image about 17 s, versus 7-70 s on CPU; peak
VRAM with the whole stack running is about 4.2 GB.

Running a task
--------------
In a second terminal (with the environment sourced), send a command:

```bash
ros2 topic pub --once /user_command std_msgs/msg/String \
  "{data: 'pick the red cube and place it on the blue platform'}"
```

With the VLM planner, any phrasing works as long as it maps to pick-and-place steps on objects the
camera sees (`red_cube`, `green_cube`, `yellow_cylinder`, `cup`, target `blue_platform`). Requests
that need another skill, name an unseen object, or are ambiguous ("the cube") are answered with a
reply instead of a plan.

Watch the planner's replies and the step-level progress:

```bash
ros2 topic echo /planner/response   # {"status": "accepted" | "executing" | "done" | "rejected" | ..., "message": ...}
ros2 topic echo /task_status        # state of the current pick-and-place step
```

Each message is JSON, for example `{"state": "MOVING_TO_PICK", "task": "..."}`. The states are
`LOCATING` -> `MOVING_TO_PICK` -> `DESCENDING_PICK` -> `GRASPING` -> `LIFTING` -> `MOVING_TO_PLACE` ->
`DESCENDING_PLACE` -> `RELEASING` -> `RETREATING` -> `HOME` -> `VERIFYING`. The final message has `"result": "success"`
or `"result": "failure"`.

Utilities
---------
- `scripts/check_joints.py` lists the Panda joint indices in PyBullet.
- `scripts/eval_planner.py` scores the VLM planner on a fixed set of requests (needs Ollama):
  `python3 scripts/eval_planner.py -v`.

Tests
-----
Run each package's tests (unit tests plus the ament linters) from its directory:
`cd vla_ws/src/vla_brain && python -m pytest test`, or all of them with `colcon test`.
