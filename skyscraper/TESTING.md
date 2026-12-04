# Skyscraper bring-up and test runbook

Exact commands, in order, from a cold robot to the first real pick-and-place. Each step
says what "pass" looks like. Don't move on until it passes. The lab-specific commands
(`enable_comms`, `freedrive`, `/toggle_gripper`, `view_frames`) are the ones from the lab5 handout.

**Every terminal:** enter the distrobox as usual, then:

```bash
cd ~/ros_workspaces/skyscraper && source install/setup.bash
```

Keep a hand on the e-stop for every step that moves the arm.

---

## Phase 0: Get the code on the lab machine and build (no robot)

Put the `skyscraper/` folder (with `src/`) at `~/ros_workspaces/skyscraper`, e.g. commit it to
the team repo and `git pull`. Then:

```bash
cd ~/ros_workspaces/skyscraper
python3 -c "import numpy, scipy, cv2, yaml; print('deps ok')"     # lab5 already needed these
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

**SAM2 (once per machine).** Run the install, `wget` and checks in the README section
"SAM2 block segmentation". Pass: the `python3 -c "import torch, sam2, cv_bridge ..."` line
prints `ok`, and the real-model test passes. If this machine can't run SAM2, add
`segmenter:=hsv` to every `skyscraper_bringup.launch.py` command below.

**Package-name clash check.** Lab5 also has packages called `perception` and `planning`.
Both of these must print paths inside `.../skyscraper/install/`:

```bash
ros2 pkg prefix planning
ros2 pkg prefix perception
ros2 pkg executables planning      # expect: orchestrator, planning_scene_obstacles, tf, verify_calibration
ros2 pkg executables perception    # expect: block_detector, hsv_tuner, tape_detector, tower_state
```

If they point at lab5, your `~/.bashrc` sources lab5 after us. Open a new terminal and
source only the skyscraper `install/setup.bash`, or remove the lab5 line from `.bashrc`.

**Unit tests** (pure Python, no ROS nodes):

```bash
cd ~/ros_workspaces/skyscraper/src
PYTHONPATH=skyscraper_common:perception:planning python3 -m pytest -q \
  perception/test/test_block_geometry.py planning/test/test_tower_planner.py \
  perception/test/test_sam2_segmenter.py
```

Pass: no failures. The real-SAM2 test is skipped unless `SAM2_TEST_CHECKPOINT` is set.

## Phase 1: Before powering anything, measure and edit `config.py`

File: `src/skyscraper_common/skyscraper_common/config.py`. With `--symlink-install`, a node
restart picks up edits. No rebuild needed.

| Constant | Measure |
|---|---|
| `GRIPPER_LENGTH` | wrist flange to fingertips (lab5 Figure 4). **This keeps the fingers out of the table.** |
| `GRIPPER_OPEN_WIDTH` | gap between the fingers when open |
| `FINGER_THICKNESS` | one finger, along the closing direction |
| `BLOCK_LENGTH/WIDTH/HEIGHT` | calipers (defaults 0.15 / 0.05 / 0.03) |

## Phase 2: Robot comms, joint states, gripper

Terminal A:
```bash
ros2 run ur7e_utils enable_comms
```

Terminal B:
```bash
ros2 topic echo --once /joint_states            # pass: 6 UR joint names with positions
ros2 service list | grep toggle_gripper         # pass: /toggle_gripper listed
ros2 service call /toggle_gripper std_srvs/srv/Trigger {}   # watch it toggle
ros2 service call /toggle_gripper std_srvs/srv/Trigger {}   # toggle back
```

**Leave the gripper OPEN.** The code assumes it starts open (`ASSUME_GRIPPER_OPEN_AT_START`).

Free-drive to the **observe pose**: camera looking straight down, with the table, the
blocks and the purple tape all in view.

```bash
ros2 run ur7e_utils freedrive      # move the arm gently, then Ctrl+C
```

## Phase 3: Camera alone

Terminal C:
```bash
ros2 launch realsense2_camera rs_launch.py pointcloud.enable:=true rgb_camera.color_profile:=1920x1080x30
```

Terminal B:
```bash
ros2 topic hz /camera/camera/depth/color/points      # pass: steady rate (roughly 15-30 Hz)
rviz2    # Fixed Frame = camera_depth_optical_frame, Add > By topic > /camera/camera/depth/color/points
```

Pass: a colored cloud of the table and blocks. **Ctrl+C the camera afterwards.** The bringup
launch starts its own camera, and two camera nodes conflict (lab5 §4.5).

## Phase 4: TF chain (camera → robot)

Terminal C (comms still running in A):
```bash
ros2 run planning tf
```

Terminal B:
```bash
ros2 run tf2_tools view_frames        # pass: one connected tree, base_link ... wrist_3_link -> camera_depth_optical_frame
ros2 run tf2_ros tf2_echo base_link camera_depth_optical_frame   # pass: prints a transform, no "frame does not exist" errors
```

Ctrl+C `tf` when done.

## Phase 5: Full bringup in dry run (arm never moves)

Terminal C:
```bash
ros2 launch planning skyscraper_bringup.launch.py mode:=build dry_run:=true
```

This starts the camera, `block_detector`, `tape_detector`, `tower_state`, `tf`, MoveIt + RViz,
the planning-scene obstacles and the `orchestrator`.

**In RViz:** set Fixed Frame = `base_link`, then Add > By topic:
- the cloud
- `/block_markers` (MarkerArray)
- `/tape_points` (PointCloud2)
- `/tape_pose` (PointStamped)
- `/block_debug_image` (Image)

The image view also works standalone:
`ros2 run rqt_image_view rqt_image_view /block_debug_image`

### 5a. Geometry sanity: is the table where it should be?

```bash
ros2 topic echo --once /table_z
```

Pass:
- In RViz (frame `base_link`) the table looks flat and horizontal.
- `point.z` is the table height in base_link. Lab5 setups were about −0.18.
- A tilted table in RViz means the observe pose isn't looking straight down, or
  `WRIST_TO_CAMERA_RPY_DEG` is off.

### 5b. Block detection

Scatter red, green and blue blocks flat, not touching blocks of the same color.

```bash
ros2 topic echo --once /block_poses/red
ros2 topic echo --once /block_poses/green
ros2 topic echo --once /block_poses/blue
```

Pass:
- One pose per block of that color.
- `position.z` ≈ `table_z + 0.03`.
- In the debug image each block is boxed in its own color and labelled e.g. `G0:35`
  (35 = yaw in degrees).
- Rotating a block changes that number by the same amount.
- Blobs in a thin white box are rejected: wrong size, or two same-color blocks touching.

SAM2 masks (default segmenter), Terminal D:
```bash
ros2 run rqt_image_view rqt_image_view /block_sam_debug_image
```

Pass:
- Every block is outlined in its color around the **whole** top face, including any part
  the tape doesn't cover, with a filled dot on the tape.
- The `block_detector` log printed a `camera_color_optical_frame <- camera_depth_optical_frame: t = [...]`
  line once, with a few cm or less of offset.
- A hollow white dot means SAM2 found nothing block-sized there.
- A block with no dot means its tape is outside the HSV range: tune it below. With SAM2 the
  range only has to catch part of the tape, so err on the wide side, but don't let it catch
  the table.

If a color is missing or noisy, tune it (keep the bringup running). Terminal D:
```bash
ros2 run perception hsv_tuner --ros-args -p color:=green
ros2 run perception hsv_tuner --ros-args -p color:=blue
ros2 run perception hsv_tuner --ros-args -p color:=red                       # red range 1 (hue near 0)
ros2 run perception hsv_tuner --ros-args -p color:=red -p range_index:=1     # red range 2 (hue near 179)
```

Move the sliders until only that color is white, then press `p`. Paste the printed
`ros2 param set /block_detector ..._hsv "[...]"` line into a terminal (it takes effect
live), and copy the printed `config.py` line into `config.py` so it sticks.

### 5c. Tape detection

```bash
ros2 run perception hsv_tuner          # tunes TAPE_COLOR = purple; `p` prints `ros2 param set /tape_detector purple_hsv ...`
ros2 topic echo --once /tape_pose
```

Pass:
- `/tape_points` in RViz lies only on the purple tape, not on blue or red blocks.
- `/tape_pose` sits at the tape center.
- Purple is close in hue to blue and red. Check with blue and red blocks right next to
  the tape.

### 5d. Tower-state check (by hand, no arm)

Publish a fake tower center at the tape position (use the x, y from `/tape_pose`). Leave it running:
```bash
ros2 topic pub -r 1 --qos-durability transient_local /skyscraper/tower_center \
  geometry_msgs/msg/PointStamped "{header: {frame_id: base_link}, point: {x: 0.10, y: 0.55, z: 0.0}}"
```

Terminal B:
```bash
ros2 topic echo /tower_state      # data: [height_m, center_x, center_y, yaw_rad, layers, top_area_m2]
```

| Tower state | Expected `/tower_state` |
|---|---|
| Nothing on the tape | `height` ≈ 0, `layers` = 0 |
| 1 block on the tape | `height` ≈ 0.03, `layers` = 1, area ≈ 0.0075 |
| 2nd block across it (perpendicular) | `height` ≈ 0.06, `layers` = 2 |

Ctrl+C the `topic pub` afterwards. Clear the tape.

### 5e. Dry-run the whole build (plans every move with the real MoveIt, never moves)

Arm at the observe pose. At least one block of each color visible.

```bash
ros2 service call /skyscraper/start std_srvs/srv/Trigger {}
ros2 topic echo /skyscraper/state
```

Pass, in the orchestrator log:
- `Finger clearance: ... needed, BLOCK_GAP = 20.0 mm ...`. Read any warning under it.
- `Tower center (...)` matches `/tape_pose`.
- `Build plan: R G B | R G B | R G B`.
- For each of the 9 slots: `Chose <color> block at ...`, then `[dry_run] above pick / down
  pick / ... slow place / up place`.
- **No** `No IK` / `Planning ... failed` errors. Those mean a target is out of reach: move
  the tape or blocks closer to the robot.
- Ends in state `DONE`. VERIFY lines will say `missing` (nothing really moved): expected.
- A run folder exists: `ls ~/skyscraper_runs/` shows `*_build_dry` with `metrics.csv` and
  `detect_*.png`.

Also test the clean stop: remove all blue blocks and call start again. Pass: state `STOPPED`
with `No blue block visible for slot ...`.

Ctrl+C the launch.

## Phase 6: Calibration touch test (first real motion, slow, no gripper action)

Free-drive back to the observe pose (`ros2 run ur7e_utils freedrive`, then Ctrl+C).

Terminal C, real mode:
```bash
ros2 launch planning skyscraper_bringup.launch.py mode:=build dry_run:=false
```

Terminal B: dry first, then real, starting **5 cm** above the table:
```bash
ros2 run planning verify_calibration --ros-args -p use_tape:=true -p height_above_table:=0.05 -p dry_run:=true
ros2 run planning verify_calibration --ros-args -p use_tape:=true -p height_above_table:=0.05
```

Pass:
- The arm goes over the tape, descends, holds 5 s, comes back.
- Fingertips are 5 cm above the tape center. Measure the xy offset with a ruler.
- Then repeat with `height_above_table:=0.01`.

| What you see | Fix |
|---|---|
| Constant xy offset | `WRIST_TO_CAMERA_XYZ` in `config.py` |
| Wrong height | `GRIPPER_LENGTH`, or `TABLE_Z` |

**Grasp direction check.** Put one green block down and read `x`, `y` from
`ros2 topic echo --once /block_poses/green` and the yaw in degrees from the debug image label:
```bash
ros2 run planning verify_calibration --ros-args -p x:=<x> -p y:=<y> -p yaw_deg:=<yaw> -p height_above_table:=0.06
```

Pass: the fingers hover over the block, one on each long side, so they would close across
the 5 cm width. If they line up along the 15 cm length instead, set
`GRASP_YAW_OFFSET_RAD = 0.0` in `config.py` and repeat.

## Phase 7: First real pick-and-place (one block)

Bringup still running in real mode. Arm at observe, gripper open, one green block on the
table, tape clear:
```bash
ros2 param set /orchestrator num_layers 1
ros2 param set /orchestrator blocks_per_layer 1
ros2 param set /orchestrator place_order "[0]"
ros2 param set /orchestrator block_plan "['green']"
ros2 service call /skyscraper/start std_srvs/srv/Trigger {}
```

Pass:
- The block ends on the tape center.
- State goes `... VERIFY -> DONE`, with VERIFY `ok`.
- In the newest `~/skyscraper_runs/*_build/metrics.csv`, `xy_err_mm` is small.
- Put a repeatable offset into `PLACE_XY_OFFSET`.

Practice the abort once: call start, then
`ros2 service call /skyscraper/abort std_srvs/srv/Trigger {}`. State should go to `ABORTED`
before the next motion.

**Notes:**
- The observe pose is the arm pose at the **first** `/skyscraper/start` after the
  orchestrator launches. To change it, restart the launch, or set `OBSERVE_JOINTS`.
  Copy those values **by name**: the UR driver's `/joint_states` order is not the
  `JOINT_NAMES` order.
- If a pick misses with the gripper left closed, open it before retrying:
  `ros2 service call /toggle_gripper std_srvs/srv/Trigger {}`.

## Phase 8 onwards (after the basics pass)

1. **One layer:**
   ```bash
   ros2 param set /orchestrator blocks_per_layer 3
   ros2 param set /orchestrator place_order "[1,0,2]"
   ros2 param set /orchestrator block_plan "['red','green','blue']"
   ```
   Then start. Watch the side placements.
2. **Full tower:** restart the launch so all params are back to `config.py` defaults, then
   start. Expect 3 layers, R G B each.
3. **Demolition (push, default):**
   ```bash
   ros2 service call /skyscraper/demolish std_srvs/srv/Trigger {}
   ```
   Check `demolition_*` in `summary.json`.
