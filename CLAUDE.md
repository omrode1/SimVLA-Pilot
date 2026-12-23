# CLAUDE.md — SimVLA-Pilot

Project memory for coding agents. Read it fully before doing anything. Keep it current: every PR
that changes behaviour, decisions or status must update the relevant section here (especially
**Status** and **Known issues**), so an agent on another machine can pick up where the last one stopped.

## Workflow rules (mandatory)

1. **Every change goes through issue → branch → PR.** No direct commits to `main`.
   - Open a GitHub issue first (`gh issue create`) describing the problem/goal.
   - Branch from up-to-date `main`: `<type>/<issue-number>-<short-slug>` (e.g. `fix/12-stacking-verify`).
   - Open a PR that references the issue (`Closes #N`).
2. **Never merge a PR yourself unless the owner explicitly says "approve merge"** for that PR.
   Approval for one PR does not carry over to another. Until then, keep pushing fixes to the branch.
3. **Identity: everything is authored and pushed as GitHub user `omrode1` only.**
   - No `Co-Authored-By`, `Claude-Session`, "Generated with" or any other attribution trailer in
     commits, PR bodies or issues. No other GitHub account may author, commit or push here.
   - Repo-local setup on a new machine (do not change the global git config):
     ```bash
     git config --local user.name "om rode"
     git config --local user.email "omrode.34@gmail.com"     # maps to omrode1 on GitHub
     git config --local credential.https://github.com.helper ""
     git config --local --add credential.https://github.com.helper '!gh auth git-credential'
     git remote set-url origin https://omrode1@github.com/omrode1/SimVLA-Pilot.git
     gh auth switch -u omrode1 && gh api user --jq .login    # must print omrode1
     ```
   - Check `git config user.email` and `gh api user --jq .login` before every commit/push.
4. Run the tests (below) before every commit that touches code; all must pass.
5. **Orchestration (how multi-part work is done).** The lead agent is the orchestrator ("captain"):
   it plans, writes briefs, reviews and merges; token-heavy implementation and long runs go to `agy`
   CLI workers (the owner prefers `agy` over built-in subagents). Nothing lands without the captain's review.
   - Split the issue into lanes with disjoint files and an interface agreed in the briefs up front.
     One git worktree + branch per lane: `../SimVLA-Pilot-wt/lane-<x>` on `lane/<issue><x>`, from the
     feature branch.
   - Run headless: `timeout 7200 agy -p "$(cat brief.md)" --add-dir <worktree> > agy-<x>.log 2>&1`.
     (`--mode auto` fails on the owner's laptop, AppArmor; default mode still runs shell commands.)
   - Every brief starts with the rules: work only in its worktree and listed files; no commits, pushes,
     merges or branch changes; no background processes, wrap long commands in `timeout`; run the tests
     and the harness; write a report (files changed, design notes, exact commands + results, anything
     suspicious) to a given path.
   - The captain reviews every diff (look for seed-/case-specific hacks and weakened tests), re-runs the
     acceptance numbers independently, then commits as omrode1 on the lane branch and merges it
     `--no-ff` into the feature branch. Only the feature branch gets a PR to `main` (rule 2 still applies).
   - Report the lanes' and the captain's own numbers in the PR.

## What this is

ROS 2 Jazzy + PyBullet sandbox: a Franka Panda on a tabletop that takes a natural-language request
("put the red cube on the platform, then stack the green one on it") and executes it.
**Goal:** a real "prompt in → robot does the task" system. Chosen architecture (decided 2026-12-18):
hierarchical — **local VLM planner** → skill executor (scripted pick-and-place now; a learned
ACT policy later, #22; SmolVLA was tried first, #12) → verifier. It is a modular pipeline today, not an end-to-end learned VLA.

## Layout

```
vla_ws/src/
  vla_simulation/  simulation_node.py   PyBullet physics, RGB-D camera, joint control, publishes /clock
                   scene.py             the one scene definition (DEFAULT_LAYOUT, random_layout(seed))
                   launch/vla_system.launch.py   whole stack (args: use_gui, planner, model, demo, sim_debug,
                                                 skill, checkpoint)
  vla_perception/  perception_node.py   YOLOv8 + colour blobs -> 3D top-surface positions (detect_objects)
                   camera_model.py      the one camera model (matrices, intrinsics, back-projection)
  vla_brain/       vlm_planner.py       ROS-free VLM planning + replanning logic (schema, prompts, validation)
                   place_spot.py        ROS-free choose_place_xy: free spot on a large target (#30)
                   plan_executor.py     ROS-free step bookkeeping: send/retry/replan/done/failed, bounded
                   vlm_planner_node.py  default planner: command -> plan -> runs steps, retries/replans on failure
                   llm_node.py          keyword parser (planner:=keyword; also the VLM fallback)
                   planner_node.py      pick-and-place state machine + IK (one step at a time)
  vla_demo/        demo_ui_node.py      interactive web demo (Flask, 127.0.0.1:8080): live camera with
                                        detection overlays, command box, spawn/remove/reset (#10)
                   demo_recorder.py     scripted demo -> MP4
  vla_skills/      act_skill.py         ROS-free ACT helpers: 12-D state, action -> joint command,
                                        ReleaseDetector (closed >= 5 steps, then open, then 15 retreat steps)
                   act_skill_node.py    ACT skill (#24): /skill/act/goal -> policy at 10 Hz on the policy
                                        cameras -> /joint_commands -> /skill/act/result. Runs under
                                        venv-lerobot (`python -m vla_skills.act_skill_node`); launched by skill:=act
                   placement.py         ROS-free PlacementCorrector (#26): when the policy opens the gripper on a
                                        held object, centre it over the target, lower, release, retreat
  vla_simulation/  gripper.py           couple_panda_fingers (ROS sim, harness, policy eval sim)
  vla_simulation/  policy_cameras.py    the one 224 px front + wrist rendering (demos, eval, ROS sim)
scripts/eval_planner.py   offline eval of the VLM planner (14 fixed requests)
scripts/sim_harness.py    ground-truth eval of pick-and-place/stacking: physics + perception + real
                          PlannerNode in one process on sim time, seeded layouts (see Evaluation)
scripts/e2e/inject_drop.py  ROS end-to-end failure injection (needs launch arg sim_debug:=True)
scripts/datagen/          demo generator for imitation learning (#11): generate_demos.py records scripted-
                          expert episodes (front + wrist camera 224 px, state/action 8-D, 10 Hz);
                          to_lerobot.py (run with venv-lerobot) writes a LeRobot v0.7 dataset
scripts/policy_eval/      learned skills (#12 SmolVLA, #22 ACT): eval_smolvla.py closed-loop eval of any
                          LeRobot checkpoint (type read from config.json) in the harness
                          physics with ground truth (ROS-free, venv-lerobot); diagnose.py replays expert
                          actions / scores open-loop on training frames; colab_train.* (Colab, unreliable)
scripts/check_joints.py   lists Panda joint indices
```

## Topics and message formats

| Topic | Type | Content |
|---|---|---|
| `/user_command` | String | free text request |
| `/planner/response` | String JSON | `{"status": planning\|accepted\|executing\|replanning\|done\|rejected\|failed\|error\|busy, "message", "command", "steps"?, "source"?, "history"?}` |
| `/task_plan` | String JSON | one step `{"action": "pick_and_place", "object": <label>, "target": <label> \| "table"}` |
| `/task_status` | String JSON | `{"state", "task", "skill": scripted\|act, "result"?: success\|failure, "reason"?, "reason_code"?, "placement_error_m"?}` (codes: `plan_executor.REASON_CODES`) |
| `/perception/detections` | String JSON | `{label: {"pixel": [u, v], "position": [x, y, top_z] \| null, "top_z", "extent": [dx, dy], "n_points"}}` |
| `/camera/image_raw`, `/camera/depth/image_raw`, `/camera/camera_info` | Image (rgb8 / 32FC1 metres, optical-axis depth), CameraInfo | 640x480, vertical FOV 60° |
| `/joint_commands`, `/joint_states` | Float64MultiArray | 7 arm joints + 2 finger joints |
| `/clock` | rosgraph_msgs/Clock | simulated time (240 Hz steps) |
| `/sim/spawn`, `/sim/remove`, `/sim/reset` | String JSON | `{"shape": cube\|cylinder\|ball, "color", "position"?: [x, y]}`, `{"label"}`, `{}` or `{"seed": N}` (random_layout(N), #24) |
| `/camera/policy/front`, `/camera/policy/wrist` | Image rgb8 224x224 | ACT inputs, same stamp, 10 Hz; only with sim param `policy_cameras` (skill:=act) |
| `/skill/act/goal`, `/skill/act/cancel`, `/skill/act/result` | String JSON | `{"id", "object", "target", "object_xy", "target_xy", "target_top_z", "object_bottom_z"?, "max_seconds"}`, `{"id"}`, `{"id", "result": released\|timeout\|error\|cancelled, "message", "policy_steps"}` |
| `/sim/objects`, `/sim/events` | String JSON | object registry (transient-local; perception builds its HSV ranges from it), spawn/remove events |
| `/sim/debug/set_pose` | String JSON | testing only (`sim_debug:=True`): `{"label", "position": [x, y, z]}` teleports an object upright |
| `/sim/debug/get_poses` -> `/sim/debug/poses` | String JSON | testing only: ground-truth `{label: {"position", "orientation" (quaternion), ...}}` |

Spawned objects are labelled `<color>_<shape>` (colours: red, orange, yellow, green, cyan, purple,
pink; blue is reserved for the platform; one object per colour). Default labels: `red_cube`, `green_cube`, `yellow_cylinder`, `cup`, `blue_platform` (static, never picked).

## Setup, build, test, run

Ubuntu 24.04, ROS 2 Jazzy, Python 3.12.
```bash
python3 -m venv --system-site-packages venv && touch venv/COLCON_IGNORE
source /opt/ros/jazzy/setup.bash && source venv/bin/activate
pip install -r requirements.txt
cd vla_ws && python -m colcon build && source install/setup.bash   # NOT plain `colcon build`:
# it writes #!/usr/bin/python3 shebangs and the nodes then miss the venv packages.

# tests (unit + ament flake8/pep257), per package:
for p in vla_brain vla_perception vla_simulation vla_skills; do (cd src/$p && python -m pytest test -q); done

ros2 launch vla_simulation vla_system.launch.py use_gui:=False            # VLM planner (default)
ros2 launch vla_simulation vla_system.launch.py planner:=keyword          # no VLM
ros2 launch vla_simulation vla_system.launch.py demo:=True    # + web demo at http://127.0.0.1:8080
ros2 launch vla_simulation vla_system.launch.py skill:=act \
  checkpoint:=<act run>/checkpoints/045000/pretrained_model   # learned skill for non-table steps (#24)
# The ACT node runs with <repo>/venv-lerobot/bin/python (found from the launch file's location; set
# VLA_REPO=<repo> if that fails). The owner's ~/.bashrc sets ROS_DOMAIN_ID=42: give test stacks their
# own ROS_DOMAIN_ID so they never drive a running demo.
ros2 topic pub --once /user_command std_msgs/msg/String "{data: 'put the red cube on the platform'}"
ros2 topic echo /planner/response
python3 scripts/eval_planner.py -v     # needs Ollama + `ollama pull qwen2.5vl:3b`
# Ollama: official installer (systemd service `ollama`), NOT the snap (snap = CPU only).
# `ollama ps` must show 100% GPU. The first call after a load is slow (warm-up), later ones ~75 tok/s.
```

## Evaluation (run before and after any planner/perception/sim change)
```bash
python scripts/sim_harness.py --scenario all --layout random --seeds 0-19   # ~15-20 min
python scripts/sim_harness.py --scenario all --layout random --seeds 0-19 --perception 2d  # pre-#3 baseline
```
Reports ground-truth success, the planner's verdict, false successes/failures and placement error.
**False successes must stay 0.** Report before/after tables in the PR.
Recovery (issue #5): inject one failure per episode and score the whole task (false "done" must stay 0):
```bash
python scripts/sim_harness.py --scenario recovery --inject all --layout random --seeds 0-19   # keyword replanner
python scripts/sim_harness.py --scenario recovery --inject all --seeds 0-4 --replanner vlm --max-retries 0
python scripts/sim_harness.py --scenario single --inject tip --layout random --seeds 0-19  # fallen check per yaw
python scripts/sim_harness.py --scenario restack --layout random --seeds 0-19  # pick from a stack (#9)
python scripts/sim_harness.py --scenario unstack --layout random --seeds 0-19  # 3-high -> table (#17), ~20 min
python3 scripts/eval_planner.py --model qwen2.5vl:3b-cpu   # CPU-only alias when the GPU is busy training
```
`--max-retries 0` sends every failure to the replanner; without it nearly everything recovers by a
plain retry and the VLM path is never exercised (that is how the VLM false-"done" bugs were found).
Demonstrations (#11; training seeds start at 1000, layouts 0-19 stay for evaluation):
```bash
python scripts/datagen/generate_demos.py --seeds 1000-1119 --out data/raw/w0   # one worker; run several
python scripts/datagen/generate_demos.py --scene occupied --seeds 3000-3049 --out <raw>/w0   # objects
#   already on the platform / stacked (#30, scripts/datagen/occupied_scenes.py)
venv-lerobot/bin/python scripts/datagen/to_lerobot.py --raw data/raw --root <dataset dir> --overwrite
# --task-code appends [object x, y, target x, y] (metres, from random_layout(seed)) to observation.state
# (8 -> 12-D) for policies without language input (ACT); scripts/datagen/task_code.py
# generate_demos.py --platform-prob 0.3 records ~70% stacks (default 0.6 = 40%)
```
ACT skill (#22; ~7 step/s at batch 8 on the 3050, 60k steps ~2.4 h; the evaluator detects the 12-D
state and appends the task code itself):
```bash
venv-lerobot/bin/lerobot-train --policy.type=act --policy.chunk_size=50 --policy.n_action_steps=50 \
  --policy.device=cuda --dataset.repo_id=local/simvla_pick_place_xy --dataset.root=<--task-code dataset> \
  --batch_size=8 --steps=60000 --save_freq=30000 --num_workers=4 --seed=1000 --output_dir=<run dir> \
  --policy.push_to_hub=false --trackio.enable=false
venv-lerobot/bin/python scripts/policy_eval/eval_smolvla.py --checkpoint <run dir>/checkpoints/030000/pretrained_model \
  --seeds 0-9 --tasks all --device cuda --out <out>/results.json      # ~12 s/episode
# --layout occupied: scenes with objects already on the platform or stacked (#30), one task per seed.
# --place-correction adds the scripted centring the ROS skill always uses (#26). Split the seeds over
# 5-6 parallel processes: 100 episodes take ~4 min.
```
`venv-lerobot` is a separate venv with `lerobot[smolvla,dataset,training]==0.7.1` (torch CUDA); `data/`
is gitignored. Never let LeRobot log or push to the Hub: pass `--trackio.enable=false` and
`--policy.push_to_hub=false` to `lerobot-train`.
SmolVLA fine-tune and eval (#12; local RTX 3050: 1.4 step/s at batch 8, 3.2 GB VRAM; `ollama stop
qwen2.5vl:3b` first). The free Colab T4 was 3x slower and its runtime was reclaimed unattended.
```bash
venv-lerobot/bin/lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=local/simvla_pick_place \
  --dataset.root=<dataset dir> --batch_size=8 --steps=20000 --save_freq=2500 --num_workers=4 --seed=1000 \
  --output_dir=<run dir> --policy.push_to_hub=false --trackio.enable=false \
  --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
venv-lerobot/bin/python scripts/policy_eval/eval_smolvla.py --checkpoint <run dir>/checkpoints/020000/pretrained_model \
  --seeds 0-9 --tasks all --device cuda --video-dir <out>/videos --out <out>/results.json   # ~40 s/episode
venv-lerobot/bin/python scripts/policy_eval/diagnose.py replay --raw <raw dir> --episodes 6  # evaluator sanity
venv-lerobot/bin/python scripts/policy_eval/test_eval_smolvla.py
# chunk-relative actions (each chunk action minus the state at chunk start; arm joints only):
venv-lerobot/bin/python scripts/policy_eval/train_smolvla.py --chunk-relative <lerobot-train args as above>
#   (wrapper; also unfreezes vision + connector, batch 4 fits 6 GB). Prints the first batch's mean
#   |relative action at k=0| and aborts if it is > 0.2 rad (i.e. the transform did not apply).
venv-lerobot/bin/python scripts/policy_eval/eval_smolvla.py --action-mode chunk --checkpoint ...
venv-lerobot/bin/python scripts/policy_eval/diagnose.py replay --raw <raw dir> --action-mode chunk --chunk 50
```
Code style: ament flake8 (single quotes, google import order, max line 99) and pep257 — the tests fail otherwise.

## Key design decisions (and why) — do not undo without evidence

- **Simulated time everywhere.** The headless sim runs ~1/6 real time (physics + rendering share one
  thread). Wall-clock timing made grasps fail. The sim publishes `/clock`; all other nodes run with
  `use_sim_time`; camera/joint states are emitted every N physics steps. Never time logic with `time.time()`.
- **Planner state machine** (`planner_node.STATES`): states advance when the goal is *reached*
  (arm within `REACHED_TOL` of the IK target; fingers stopped for GRASPING; fingers open for
  RELEASING), with min/max times and a logged timeout. IK is solved once per state, seeded from
  measured joints; arm commands are rate-limited (`MAX_JOINT_SPEED`) starting from measured joints.
- **`PICK_Z = 0.02`**: fingertips reach ~7 mm below the grasp target; at 5 mm they touched the floor,
  friction pinned them open and grasps only "worked" by luck during the lift.
- **Separate finger gains in the sim** (`FINGER_*`): arm gains are deliberately soft (anti-buzz);
  with the same gains the gripper took ~4 s to close and shoved objects.
- **Coupled fingers (#19)**: PyBullet ignores the URDF `<mimic>`, so the two Panda fingers were
  independent; both motors saturate at `FINGER_FORCE` on a held object, nothing centres it, and it
  slid up to 1.5 cm sideways in the grip (towards one stop), then the retreat clipped it: 4/20 third-level
  placements fell off. `couple_panda_fingers` adds a `JOINT_GEAR` constraint (q1 == q2, like the real
  rack-and-pinion) in the ROS sim, the harness and, since #26, the policy eval sim (`PolicyEvalSim`).
  The #11 demos (which the shipped ACT checkpoint was trained on) were recorded uncoupled.
- **RETREATING state** (straight up after release): going straight home dragged placed objects 7–8 cm.
- **Verification by EMA reset**: detections are re-collected fresh on entering VERIFYING.
- **3D perception (#3)**: object positions are the centre of the *top surface* (largest colour blob or
  YOLO box -> depth back-projection -> drop floor -> keep points within 5 mm of the top; xy = midpoint of
  5th-95th percentiles, which avoids perspective bias). The old pixel-centroid + depth point landed on
  the camera-facing side face (2-6 cm error) and made stacking fail.
- **Placement and verification in 3D (#3)**: grasp at object top - 3 cm; release with the held object's
  bottom 1 cm above the target top (objects assumed picked from the floor: height = top_z). The verifier
  uses the target pose stored at LOCATING (a stacked object hides its target), checks xy within the
  target's top face, height, and that the top-surface shape did not change (fallen object, ratio 1.35).
- **Collision-aware pick yaw (#3)**: depth points around the object (incl. unlabelled ones like the
  white cup) vs a z-tiered finger/hand footprint; yaw 0 unless blocked, then 90 deg, then a sweep.
- **Recovery (#5)**: `PlanExecutor` retries the same step once for `grasp_empty/dropped/off_target/
  timeout`, replans (VLM, max 2 per command) for scene changes (`not_found`, `fell_over`, ...) or a
  failed retry, and caps total steps. **A replan may fix or reorder the remaining steps but never drop
  or swap one**: `apply_replan` appends any requested step it left out (qwen2.5vl:3b redid only the
  failed step -> false "done"). `keyword_replan` (VLM fallback) is all-or-nothing for the same reason.
- **Fallen-object reference (#5)**: the verifier compares against the object's *first-seen* footprint
  (objects start upright); a retry after knocking an object over must not take the lying footprint as
  normal (that passed a cylinder placed on its side).
- **Free spot on a large target (#10)**: `choose_place_xy` releases on the part of a large target's top
  face furthest from objects already standing there (with finger clearance). Releasing everything at
  the platform centre shoved an earlier object off the platform, unnoticed (each step only verifies its
  own object). Empty or small targets still give the centre.
- **Unstack and the `table` target (#17)**: `table` is a pseudo-target (never pickable): a free floor
  spot in the reachable workspace (`choose_table_xy`, also avoids unlabelled depth points like the cup),
  verified at floor height within 2.5 cm. `order_for_clearance` simulates the plan on `on(A, B)` inferred
  from the 3D detections: never pick a covered object or place onto a covered one; reorder top-down when
  a later step moves the blocker *elsewhere*, insert "blocker -> table" for a covered pick to the table,
  otherwise reject. Unstack requests ("unstack", "off" without a new target) are planned in code
  (`unstack_steps`) from the detected stack: qwen2.5vl:3b rebuilt the tower in another order every time. Plan prompts get an `On:` line
  (`describe_support`); replan prompts do not (it made the model drop the last tower step).
- **Oriented footprint and real heights (#9)**: perception adds `oriented_extent` [long, short] and
  `yaw` (minAreaRect after an IQR fence on the top-surface points); the fallen check compares oriented
  footprints when both are present (the axis-aligned extent missed cylinders tipped at 30-60 deg yaw:
  15/20 false successes). The planner remembers each object's height when first seen (objects start on
  the floor) and uses it for place height and verification, so picking from a stack works.
- **VLM planner** (`vlm_planner.py`): Ollama `/api/chat` with a JSON-schema `format` whose enums are
  the *visible* labels. The `object` enum includes static labels on purpose — restricting it made
  the model silently substitute another object; `validate_plan` rejects static/unknown/self-placement.
  Feasibility is generated before steps. Few-shot examples use a *different* scene so the model
  learns the pattern, not the labels. `find_ambiguity` (deterministic) turns plans for under-specified
  references ("the cube" with two cubes visible) into a clarifying question — the 3B model guesses.
  Keyword parser is the fallback when Ollama is unreachable.
  `drop_completed_steps` (#7): a replan that repeats a completed step whose object is still on its
  target loses that step (seen after the GPU switch: greedy decoding changed and the model re-planned
  the whole tower, which would pick the red cube back off the platform).
- **Model choice**: target hardware is an RTX 3050 Laptop 6 GB VRAM / 16 GB RAM. `qwen2.5vl:3b`
  (~3 GB) fits alongside YOLO and the sim. pi0/pi0.5, OpenVLA, GR00T do not fit locally;
  SmolVLA (~450M) was the first learned-skill candidate (#12, 2%); ACT (~50M, trained from scratch on
  the scripted demos) replaced it (#22, 86%).
- **ACT task code = object/target xy, not a one-hot (#22)**: ACT has no language input. A one-hot
  (object, target) code in the state was ignored (all 5 codes gave the same trajectory from one frame,
  closing between the objects: 1-2/50). Positions work (43/50) and the ROS stack already has them from
  perception.

- **Scripted centring before release (#26)**: ACT lets go ~2 cm (median) off the target centre, on its own
  training layouts as much as on held-out ones, so more demos did not help. `PlacementCorrector` takes over
  when the policy opens the gripper on a held, lifted object within 10 cm of the target. It uses measured
  joints, the target xy/top height and the object's original bottom height, never ground truth. ACT still
  picks up and carries; the final placement is scripted.
- **The sim launches with open fingers (#26)**: they started closed, and ACT read that as "already holding"
  and skipped the pick on the first goal after a launch (2 of 3 launches).
- **Scripted retry after a failed ACT step (#28)**: when the verifier fails a step ACT attempted, the next
  attempt at the same object -> target uses the scripted skill, until it succeeds or a different step
  arrives (`PlannerNode.act_failed_step`). It covers `released` too, not only timeouts: ACT is
  deterministic, and with an unchanged scene it repeated the same miss up to 6 times. ACT is tried first on
  every new step. `ACT_MAX_SECONDS` is 20 (was 40): 66 verified ROS successes took at most ~11 s.

- **Task code uses the real place point (#30)**: with an occupied platform the planner releases at a free
  spot, not the platform centre. Occupied demos record `object_xy`/`place_xy` and `to_lerobot.py` puts
  them in the task code; the evaluator computes the same point with `place_spot.choose_place_xy`.

## Status (update with every PR)

As of 2026-12-23 (#30 PR: ACT trained on occupied scenes; #28 PR: scripted retry after a failed ACT step; #26 PR: ACT centring before release; #24 PR: ACT in ROS; #22 PR: ACT skill; #19 PR: coupled fingers; #17 PR: unstack / table target; #12 PR: SmolVLA fine-tune + eval; #11 demo dataset; #9 oriented footprint and real heights; #7 GPU; #5 recovery):
- #11 dataset: 596/600 episodes kept (99.3%), 50,547 frames, 156 MB LeRobot dataset; 5 workers,
  ~27 s wall per episode per worker, 55 min total; conversion 23 min (video encoding). Lives outside git
  (owner's laptop: `~/Om/simvla-data/simvla_pick_place`).
- #19 coupled fingers: unstack 20/20 incl. the 3-high build (was 16/20 builds), 0 false successes,
  nothing disturbed; third-level xy error mean 2.2 mm (was 9-13 cm misses). single 60/60, stack 20/20,
  restack 20/20, recovery seeds 0-9 0 false "done". Level-1 error dropped 1.3 -> 0.7 cm.
- #17 unstack (captain re-run): 16/16 unstacked when the 3-high stack built (100%, 0 false successes,
  nothing disturbed); building it failed 4/20 (cylinder onto the 2nd cube off by 9-13 cm). No regression:
  single 30/30, stack 10/10, recovery drop/nudge/move 20/20 each, tip 0 false "done". VLM eval on GPU
  26/26 (2 runs; table cases 5/5). Replan prompts carry no `On:` line: with it the 3B model dropped the
  last step of the tower replan (6/7). ROS demo E2E: red -> platform, cyan -> red, orange -> cyan, then
  "unstack orange cyan and red off the blue platform" -> done, all three on the table (ground truth), 80 s.
- #30 ACT retrained on occupied scenes: **use `train_act_occ` step 45k** (596 original + 391 new demos that
  start with objects on the platform or stacked; 82k frames, 45k steps, 1.5 h). Eval sim with centring,
  new vs `train_act_xy` 30k: occupied scenes 0-19 **18/20** vs 5/20, 20-39 **16/20** vs 4/20; normal stack
  0-19 38/40 vs 34/40, 20-39 35/40 vs 36/40; normal platform 0-19 58/60 vs 59/60. ROS, layouts 0-9:
  **49/50** by ground truth (platform 30/30, stack 19/20), 0 false successes, 2 false failures (stacks
  2.0 and 2.3 cm off centre). Typed two-step requests 12/12, **ACT did all 12 second steps** (0/12
  before), 66-79 s each; single-step 4/4 (2 floor stacks needed the scripted retry). Checkpoint chosen on
  0-19, confirmed on 20-39. Earlier checkpoints are far worse (normal scenes 63/100 at 15k, 67/100 at
  30k, 96/100 at 45k); longer training is untested. Outside git: `~/Om/simvla-data/{raw_occupied,
  simvla_pick_place_xy_occ,train_act_occ,eval/act_occ_*,eval/act_xy_occupied}`.
- #28 scripted retry: typed two-step requests through the VLM in ROS (layouts 4-9 x 2 requests, ground
  truth): **12/12** (0/2 in #26; 8/12 when only timeouts triggered it), 0 false "done", 82-135 s each;
  single-step 4/4. **ACT itself failed all 12 second steps** (8 timeouts, 4 closed on nothing); the
  scripted skill did them.
- #26 ACT + scripted centring, same checkpoint (`train_act_xy` 30k), coupled eval sim: **stack 34/40** (was
  24/40) on layouts 0-19, **36/40** (was 26/40) on fresh layouts 20-39, platform 59/60 (unchanged). ROS,
  layouts 0-9, ground truth incl. tilt: **47/50** (platform 29/30, stack 18/20), 0 false successes, 0 false
  failures; 45/50 before the open-finger fix. Typed requests through the VLM: single-step 4/4, **two-step
  0/2**: the first step works, then ACT times out without picking (fixed by #28).
  Retraining tried without gain (30k steps each, stack on 0-19): 599 new coupled demos, 416 stacks, 0.14 cm
  median error: 15/40; the same demos plus gripper-relative object/target offsets in the state: 22/40.
  Replanning every 10 or 25 steps instead of 50: 23/40 and 21/40 vs 25/40 (old uncoupled eval sim). Runs
  outside git: `~/Om/simvla-data/{raw_coupled,train_act_coupled,train_act_coupled_rel,eval/act_xy_centred*}`.
- #24 ACT in the ROS stack (skill:=act, keyword planner, steps sent on /task_plan, layouts 0-9 via
  `/sim/reset {"seed": N}`, ground truth from /sim/debug/poses): **42/50** (platform 30/30, stack 12/20)
  vs 43/50 in the eval sim; **0 false successes**, 3 false failures (2 stacks 2.2-2.8 cm off that ground
  truth accepts, 1 cylinder reported "fell over"; tilt was not recorded, so it may really have fallen: 41-42/50). Median 36 s wall per step. Policy cameras halve
  the sim speed (real-time factor 0.87 -> 0.45 headless), so they are on only with skill:=act.
- #22 ACT skill (task code = object/target xy in the state, 596 demos, 60k steps x batch 8, loss
  ~0.05): **step 30k 43/50 (86%)** on eval layouts 0-9 x 5 tasks: platform 30/30, stack 13/20 (reached
  50/50, lifted 49/50, median closest EE-object 7 mm); 60k 39/50 (platform 29/30, stack 10/20). Every
  stack failure ends on the floor 5-14 cm from the target cube (placed beside it / slid off). Earlier:
  single-task ACT red -> platform (111 demos) 18/20 at 30k, 15/20 at 50k; one-hot task code 1-2/50;
  ACT overfit on 10 demos 7/10 where SmolVLA got 2/10. Runs outside git: `~/Om/simvla-data/train_act_xy`,
  `eval/act_xy_*`, dataset `simvla_pick_place_xy`. Runs in ROS since #24 (skill:=act).
- #12 SmolVLA (smolvla_base, frozen vision, expert-only, 20k steps x batch 8 = 3.2 epochs, 4 h local):
  loss 2.37 -> 0.07. Closed loop, eval layouts, all 5 tasks: step 5k 1/20, 10k 0/20, **20k 1/50 (2%)**
  (reached object xy < 3 cm 23/50, lifted 1/50, median closest EE-object 7.7 cm). Behaviour: goes to the
  right object, then the right target, releases and goes home, but stops ~8 cm above the object and
  closes the gripper in the air. Evaluator checked: expert action replay succeeds 8/8; open-loop error on
  training frames is small (0.05-0.08 rad), so it fits the data but compounds error closed-loop.
  Checkpoints/evals outside git: `~/Om/simvla-data/train_run2`, `~/Om/simvla-data/eval/ckpt*`.
  Follow-ups, all 20k steps, eval layouts 0-9 x 5 tasks (50 episodes):
  run3 per-frame deltas (action - live state): 0/13, abandoned; the encoding is invalid (even expert
  delta replay fails 0/4, drift 0.2-0.44 rad). run4 vision + connector unfrozen (196.5M trainable,
  batch 4): 1/50, reached 20, median minEE 9.3 cm. run5 chunk-relative + unfrozen vision: 1/50, reached
  15, lifted 1, median minEE 11.4 cm (expert chunk-relative replay 9/10). None beats run2: the action
  encoding and the frozen encoder are not the bottleneck. Lesson: `LeRobotDataset` defines
  `__getitems__`, so the DataLoader never calls an overridden `__getitem__`; transform the collated batch
  (`train_smolvla.py` wraps `_preprocess_dataset_batch`) and check the first batch (run4 silently
  trained on absolute actions). Runs: `~/Om/simvla-data/train_run{3,4,5}`, `eval/run*`.
- #9: tipped cylinder caught at every yaw (0/30/45/60/90 deg: 20/20, was 5/20), 0 false successes;
  restack 20/20 (planned height 0.052 m vs true 0.050 m); recovery tip 0 false "done" (tipped
  cylinders end `failed`); recovery drop 40/40, nudge 40/40, move 39/40 (seeds 0-9), 0 false "done".
- Harness, random layouts 0-19, no injection: single 60/60, stack 20/20, 0 false successes/failures.
- Recovery, layouts 0-19, keyword replanner: drop 80/80, nudge 80/80, move 78/80, **0 false "done"**.
- Recovery with forced VLM replans (`--max-retries 0`, layouts 0-4): drop 19/20, nudge 20/20,
  move 14/20, 0 false "done" (8/60 false "done" before the completeness + footprint fixes).
- ROS end to end with two injected drops during "red on the platform, then green on top":
  dropped -> retry -> dropped -> replanning -> done; stack correct (camera-checked). On GPU (#7) the
  whole run takes 75 s (161 s on CPU): first plan with image 16.6 s, replan 2.8 s (was ~53 s).
- Ollama runs on the GPU (#7, official installer v0.40.24): peak VRAM 4.2 / 6 GB with the full stack.
- VLM eval: plan 14/14, replan 7/7, median 0.7 s per call on GPU (3.3 s / 7.4 s on CPU).
- Tests: 359 unit/lint tests pass (vla_brain 239, vla_perception 51, vla_simulation 51, vla_skills 18).

## Known issues / next steps (in priority order)

1. A knocked-over cylinder cannot be recovered (no skill to stand it up): those episodes end
   `failed` (correctly). In the harness's `move` injection the gripper sometimes flings the moved
   object out of reach (physics), which caps forced-replan recovery at ~70% for `move`.
2. Object heights assume every object starts on the floor (first-seen height); an object that starts
   stacked would get the wrong height. A cylinder lying on its side still cannot be stood up.
3. The first VLM plan with the camera image still takes ~17 s on GPU (image encoding; later calls
   ~1-3 s). If Ollama ever shows `CPU` in `ollama ps`, it was reinstalled as a snap (CPU only).
4. Perception: colour thresholds for the primitives (largest blob per colour, so only one object per
   colour); YOLO only finds COCO classes and the harness runs without YOLO (cup invisible there).
   Next: open-vocabulary detection (OWLv2 / Grounding-DINO).
5. Interfaces are JSON-in-String and `/joint_states` is Float64MultiArray (not sensor_msgs/JointState);
   no TF tree; camera parameters are duplicated in sim and planner. Phase 1: typed msgs/action, TF, YAML params.
6. Nodes take >10 s to exit on SIGINT (rclpy scripts may ignore SIGTERM; kill by PID).
7. `agy --mode auto` fails on the owner's laptop (AppArmor blocks unprivileged user namespaces);
   default mode works. agent-office clones fail with the snap `gh` (clone with system git instead).
8. `gh pr merge` fails with the snap gh (cannot read /etc/gitconfig): merge with
   `gh api -X PUT repos/omrode1/SimVLA-Pilot/pulls/N/merge -f sha=<head sha> -f merge_method=merge`.
9. Learned skill: ACT (#30) does 49/50 single steps in ROS and picks with objects already on the platform.
   Weak spots: stacking in occupied scenes (8/13 in the eval sim, vs 26/27 onto the platform), dropping
   beside the target; the verifier rejects stacks > ~2 cm off centre that do stand (2/50). The scripted
   retry (#28) covers failed steps. Next: longer training, more occupied stacking demos. Not covered:
   objects ACT never trained on (spawned colours/shapes). `table` steps stay scripted.
   SmolVLA skill (#12) does not grasp (2%). Tried without gain: unfrozen vision encoder, chunk-relative
   actions (per-frame deltas are invalid). Remaining candidates: DAgger-style relabelling with the
   scripted expert / perturbed starts (closed-loop error compounding is the suspected cause), more data
   near the grasp, longer training, the coupled-finger demos (#26). Re-evaluate with `eval_smolvla.py` (reached/lifted columns).

Roadmap after that: LeRobot data engine (randomised scenes, scripted
expert, wrist camera) → learned skill (ACT, #22) behind the same interface → compare against the
scripted baseline.
