# Skyscraper: UR7e + RealSense Jenga tower builder and demolisher

EECS C106A final project. A wrist-mounted RealSense finds Jenga blocks on the table
(depth segmentation, no ML), and the UR7e stacks them into a tower of alternating
perpendicular layers on a colored-tape marker. It checks each placement from the
depth cloud, then takes the tower down so every block stays on the table.

```
src/
  skyscraper_common/   config.py (ALL tunables), geometry.py, metrics.py, ros_params.py
  perception/          block_detector, tape_detector, tower_state, hsv_tuner (+ block_geometry, cloud_utils)
  planning/            tower_planner.py (pure python), ik.py, motion.py, orchestrator,
                       tf (wrist->camera), planning_scene_obstacles, verify_calibration, launch/, config/
```

Data flow:

```
RealSense cloud ──► block_detector ──► /block_poses, /table_z, /block_debug_image
               ├──► tape_detector  ──► /tape_pose
               └──► tower_state    ──► /tower_state  (uses /skyscraper/tower_center)
orchestrator ── snapshot + median ──► tower_planner (slots, order) ──► motion (IK, RRT, straight lines,
            ── services /skyscraper/{start,demolish,abort}                 FollowJointTrajectory, /toggle_gripper)
            ── metrics ──► ~/skyscraper_runs/<timestamp>/
```

## Build

```bash
cd skyscraper
python3 -m venv --system-site-packages ~/skyscraper_venv   # system site packages: rclpy, cv_bridge
source ~/skyscraper_venv/bin/activate
pip install -r requirements.txt
source /opt/ros/humble/setup.bash          # or jazzy, whatever the lab machines use
colcon build --symlink-install
source install/setup.bash
```

Unit tests (no ROS or robot needed):

```bash
cd src && PYTHONPATH=skyscraper_common:perception:planning python3 -m pytest \
  perception/test/test_block_geometry.py planning/test/test_tower_planner.py
# or: colcon test --packages-select perception planning && colcon test-result --verbose
```

With `--symlink-install`, edits to `config.py` take effect on the next node restart without
rebuilding. Most values can also be changed live, e.g.
`ros2 param set /orchestrator place_speed_scale 0.05` (lowercase name). The orchestrator
re-reads params at the start of every run. Perception nodes re-read them on every frame.

## Configure (`src/skyscraper_common/skyscraper_common/config.py`)

Everything marked `TODO(team)` needs a value measured on our hardware:

| What | Constant(s) | How |
|---|---|---|
| Block size | `BLOCK_LENGTH/WIDTH/HEIGHT` | calipers, average of 5 blocks |
| Gripper | `GRIPPER_LENGTH`, `GRIPPER_MAX_OPENING`, `FINGER_THICKNESS` | ruler: wrist_3 flange to fingertip; opening when open |
| Observe pose | `OBSERVE_JOINTS` | free-drive so the camera looks straight down at the table, `ros2 topic echo /joint_states --once`, paste 6 values in `JOINT_NAMES` order. `None` = the pose at orchestrator startup (lab5 behaviour) |
| Camera mount | `WRIST_TO_CAMERA_XYZ/RPY` | lab5 values by default; fix with `verify_calibration` |
| Tape color | `TAPE_H_MIN..V_MIN` | `ros2 run perception hsv_tuner`, press `p` |
| Grasp direction | `GRASP_YAW_OFFSET_RAD` | `verify_calibration` with `yaw_deg` = a block's yaw: the fingers must close across the short side |
| Workspace | `WORKSPACE_X/Y` | check in rviz that the rectangle covers the table, not the robot base |

Tape: put a square **outline** of tape (~12 cm) where the tower should go. The tower is
centered on the tape centroid. An outline stays visible around the tower, so demolish-only
runs can still find it. Otherwise the last tower center is saved to
`~/skyscraper_runs/last_tower.json` and used as a fallback. To skip the tape, set
`TOWER_BASE_XY = (x, y)`.

## Run

The UR driver, free-drive and the `/toggle_gripper` service are started **separately, exactly
as in lab5** (staff instructions). Then:

```bash
ros2 launch planning skyscraper_bringup.launch.py mode:=both dry_run:=false   # launch_rviz:=true by default
ros2 service call /skyscraper/start    std_srvs/srv/Trigger   # build (and demolish if mode:=both)
ros2 service call /skyscraper/demolish std_srvs/srv/Trigger   # demolition only
ros2 service call /skyscraper/abort    std_srvs/srv/Trigger   # stop before the next motion
ros2 topic echo /skyscraper/state
```

`auto_start:=true` starts without the service call. `/skyscraper/abort` stops the
sequence between motions. It does **not** stop a motion already running and does not open the
gripper. For an immediate stop, use the teach pendant / e-stop. After an abort, call start again.
The arm returns to observe first, so runs can always be restarted.

Useful rviz displays: `/block_debug_image`, `/tower_debug_image`, `/block_markers`,
`/tape_points`, the point cloud, and the MoveIt planning scene.

## Test order (do these in order on the robot; each one builds on the previous)

1. **Perception only, `dry_run`.** `ros2 launch planning skyscraper_bringup.launch.py dry_run:=true`.
   Scatter blocks. Check `/block_debug_image` (green = accepted, red = rejected), the poses in
   rviz, `/tape_pose` and `/table_z`. Tune `hsv_tuner`, `BLOCK_Z_*`, `BLOCK_AREA_TOL`. Then call
   `/skyscraper/start`: the orchestrator prints every planned move (`[dry_run] ...`) without moving.
2. **Calibrate / observe pose.** Free-drive to the observe pose, record `OBSERVE_JOINTS`.
   `ros2 run planning verify_calibration --ros-args -p use_tape:=true` (fingertips should stop
   1 cm above the tape center), then a few `-p x:=.. -p y:=..` points read from blocks in rviz.
   A constant xy error means fixing `WRIST_TO_CAMERA_XYZ`; a z error means `GRIPPER_LENGTH` or `TABLE_Z`.
3. **Single pick-and-place.** `ros2 param set /orchestrator num_layers 1`,
   `ros2 param set /orchestrator blocks_per_layer 1`, `place_order [0]`, one block on the table, start.
   Read `xy_err_mm` in `metrics.csv`. Put any constant bias into `PLACE_XY_OFFSET`.
4. **One layer.** `num_layers 1`, `blocks_per_layer 3`, `place_order [1,0,2]`. Watch the side
   placements (see "finger clearance" below).
5. **Full tower.** Default config (3 layers × 3 blocks). Repeat N times. Use `summary.json`.
6. **Demolition.** `mode:=demolish` / `/skyscraper/demolish`, `demolition_mode unstack` first,
   then `push` (keep `push_speed_scale` low and the area clear).

## Metrics (for the website)

Each run writes `~/skyscraper_runs/<timestamp>_<build|demolish>/`:
- `metrics.csv`: one row per block: pick attempts, pick success, target xyz, verify status
  (`ok` / `misaligned` / `missing` / `failed`), top-layer xy error (mm), height error (mm), yaw
  error (deg), time per block.
- `summary.json`: placement success rate, mean/max xy error, layers completed, tower success
  (all blocks placed and within tolerances), build time, demolition blocks found / inside radius,
  demolition success, final state.
- `detect_*.png` (top-down detections) and `verify_*.png` (tower height map) for every cycle.

Note: `xy_err_mm` is the error of the **top layer's centroid** against the expected centroid of
the blocks placed so far in that layer. For the first block of a layer, that is exactly the
block's own error.

## How it works (for the report)

- **Calibration:** fixed hand-eye transform `wrist_3_link → camera_depth_optical_frame` (lab5),
  and the robot's forward kinematics through TF. The cloud is transformed into `base_link` at
  the cloud's timestamp. Taking every image from the same observe pose makes errors repeatable,
  so `PLACE_XY_OFFSET` can correct them.
- **Block detection:** the table height comes from the median z of the cloud. We keep points
  6–25 mm above the table, rasterize them top-down at 1 mm/px, close small holes, then use
  connected components. A component counts as a block if its area and minAreaRect sides are
  within ±40% of a block's footprint. Yaw is the long-edge direction, reduced to [-90°, 90°)
  because a block looks the same rotated 180°. `SNAPSHOT_FRAMES` (6) frames are clustered and median-filtered,
  so one bad frame can't move the arm.
- **Grasp:** tool orientation = down quaternion rotated about z by (block yaw + 90°). Of the
  two grasps 180° apart, we take the one with the smallest wrist_3 rotation that passes the
  joint limit.
- **Motion:** MoveIt IK + RRTConnect for big moves at travel height. Vertical approaches,
  retreats and the push are straight lines: IK every 1 cm, seeded with the previous solution,
  with a check that no joint jumps (catches wrist flips). The speed is set per segment, so the
  final placement runs at 8% speed and releases the block 4 mm above the surface.
- **Tower state:** inside a box around the tower, height = 98th-percentile z minus the local
  table height. The top layer is the points within 0.6 block heights of the top. Their
  minAreaRect gives center and yaw (yaw compared modulo 90°), and their area gives the number of
  blocks in the top layer. If a placed block isn't seen, the slot is retried.

## Finger clearance (read before step 4)

With a top-down grasp across the 25 mm side, placing a side block means the inner finger
must fit between it and the middle block, **and then open**. That needs a gap of about
`(GRIPPER_MAX_OPENING - BLOCK_WIDTH)/2 + FINGER_THICKNESS`. With the default 2 mm `BLOCK_GAP`,
the opening finger will nudge the middle block. The orchestrator prints a warning at startup
with the numbers. Options, simplest first:
1. Measure the real gripper. If the opening is barely more than 25 mm and the fingers are thin,
   just raise `BLOCK_GAP` to the printed value. The orchestrator also warns if the outer
   blocks would no longer be supported by the layer above.
2. Use 2 blocks per layer: `BLOCKS_PER_LAYER = 2`, `PLACE_ORDER = [0, 1]`, `BLOCK_GAP` ≈ 0.03–0.04,
   `NUM_LAYERS = 5` (10 blocks). The blocks sit under the ends of the layer above, so this is stable.
3. Keep 3 per layer and accept a small nudge (measure it: it shows up in `xy_err_mm`).

The same applies when unstacking side blocks.

## Common failures

| Symptom | Likely cause / fix |
|---|---|
| `No /joint_states received` | UR driver not running or not connected (lab5 setup) |
| `/compute_ik service not available` | MoveIt launch failed. Check `ur_type:=ur7e` and the driver |
| Trajectory goal rejected | Controller still in free-drive: the orchestrator switches to `scaled_joint_trajectory_controller` at startup. Also press play on the pendant / check the External Control program |
| IK fails only near the table | Gripper collision box in `obstacles.yaml` hits the table box. Keep the table box ~10 cm below the real table, or shrink the gripper box |
| `Straight-line ... joint jump` | Wrist flip near a singularity. Move the tower / observe pose closer to the robot center, or reduce `MAX_WRIST_ROT` |
| No blocks detected | `/block_debug_image` empty: wrong `WORKSPACE_X/Y`, `TABLE_Z` wrong (set it), TF missing (`tf` node), or the arm isn't at the observe pose |
| Blocks rejected (red) | Touching blocks merge: spread them out. Otherwise tune `BLOCK_AREA_TOL`, `MORPH_KERNEL_PX`, or measure block size |
| Blocks found at the wrong place by a constant offset | `WRIST_TO_CAMERA_XYZ`: use `verify_calibration` |
| Tape not found | Run `hsv_tuner`. Check lighting. Lower `TAPE_MIN_POINTS`. Or set `TOWER_BASE_XY` |
| Placed block knocked / tower bumped | Lower `PLACE_SPEED_SCALE`. Increase `PLACE_RELEASE_HEIGHT` a little. Check `GRIPPER_LENGTH`. Read "finger clearance" |
| Verify always `missing` | `HEIGHT_TOL` too tight, or `TOWER_BOX_HALF` too small. Look at `verify_*.png` |
| Gripper state inverted | Gripper was closed at startup: open it by hand first, or set `ASSUME_GRIPPER_OPEN_AT_START = False` |
| `TF base_link <- camera... unavailable` | `tf` node not running, or a frame-name mismatch with the RealSense launch |
| Perception slow / laggy | Raise `PROCESS_PERIOD_SEC`, or lower the RealSense depth resolution |
