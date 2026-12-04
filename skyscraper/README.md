# Skyscraper: UR7e + RealSense color-block tower builder and demolisher

EECS C106A final project. A wrist-mounted RealSense finds red, green and blue blocks
(0.15 × 0.05 × 0.03 m) lying on the table: the tape color says where a block is and which
one, and SAM2 segments the whole block so its center is exact (or HSV thresholds alone with
`segmenter:=hsv`). The UR7e
stacks them on a purple-tape marker into a 3-layer tower: each layer is red, green, blue
side by side, and each layer is rotated 90° from the one below. It checks each placement
from the depth cloud, then pushes the tower over so every block stays on the table.


**Quick start on the lab machine:** `./run.sh` (inside `skyscraper/`) pulls the latest code,
builds, enables robot comms, launches everything and starts the run. `./run.sh dry` plans
without moving; `./run.sh build` / `./run.sh demolish` run one phase. See the top of `run.sh`.

## Table setup

1. Scatter the red, green and blue blocks **flat** (0.15 × 0.05 face up) inside the
   workspace. At least 3 of each color, not touching a block of the same color, and not
   within `TOWER_EXCLUSION_RADIUS` (0.18 m) of the tower spot.
2. Put the **purple tape** where the tower goes. A square outline about 25 cm across, centered
   on the tower spot, works best: the tower is centered on the tape centroid, and an
   outline stays visible around the tower. Don't use red, green or blue tape: those are
   block colors.

```
src/
  skyscraper_common/   config.py (ALL tunables), geometry.py, metrics.py, ros_params.py
  perception/          block_detector, tape_detector, tower_state, hsv_tuner (+ block_geometry, cloud_utils)
  planning/            tower_planner.py (pure python), ik.py, motion.py, orchestrator,
                       tf (wrist->camera), planning_scene_obstacles, verify_calibration, launch/, config/
```

Data flow:

```
RealSense cloud ──► block_detector ──► /block_poses/{red,green,blue}, /table_z, /block_debug_image
  + color image ─┘  (SAM2)          └─► /block_sam_debug_image (SAM2 masks on the color image)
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

## SAM2 block segmentation

`block_detector` uses SAM2 by default (`SEGMENTER = 'sam2'` in `config.py`). Nothing is
trained or labelled: the HSV ranges only put one prompt point on each colored blob, SAM2
draws that block's outline in the color image, and the depth points inside the outline give
the center and yaw. So the HSV ranges only need to catch *part* of each block's tape.

One-time install on the lab machine, inside the distrobox (`--user`, so the `/usr/bin/python3`
that runs ROS nodes sees it; a venv would not be used by `ros2 run`):

```bash
cd ~/ros_workspaces/skyscraper
nvidia-smi        # works -> GPU: drop the --extra-index-url line below
SAM2_BUILD_CUDA=0 python3 -m pip install --user -r requirements-sam2.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
mkdir -p ~/sam2_checkpoints && wget -P ~/sam2_checkpoints \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
python3 -c "import torch, sam2, cv_bridge, cv2, scipy, numpy; print('ok', torch.__version__, 'cuda', torch.cuda.is_available(), 'numpy', numpy.__version__)"
cd src && SAM2_TEST_CHECKPOINT=~/sam2_checkpoints/sam2.1_hiera_tiny.pt PYTHONPATH=skyscraper_common:perception:planning \
  python3 -m pytest -q perception/test/test_sam2_segmenter.py     # real model on a synthetic scene
```

Then build and launch as usual. `ros2 launch planning skyscraper_bringup.launch.py segmenter:=hsv`
switches back to plain HSV without editing anything. The segmenter is picked when
`block_detector` starts. All `SAM2_*` values are in `config.py`. A bigger model is
`sam2.1_hiera_small.pt` with `SAM2_MODEL_CFG = 'configs/sam2.1/sam2.1_hiera_s.yaml'`.

See the masks: `ros2 run rqt_image_view rqt_image_view /block_sam_debug_image`. Each found block
is outlined in its color and labelled like `/block_debug_image` (`G0`, `R1`, ...), with a dot
on its prompt point. A hollow white dot is a colored blob where SAM2 found nothing
block-sized. A block with no dot at all got no prompt: widen its HSV range with `hsv_tuner`.
Speed: roughly 0.5–1 s per frame on a CPU (the log prints `SAM2: n prompts in x s`), much
faster on a GPU. `DETECT_TIMEOUT_SEC` is 15 s so the orchestrator still gets its
`SNAPSHOT_FRAMES` on a CPU. If snapshots are slow, set `SNAPSHOT_FRAMES = 3`.

With `--symlink-install`, edits to `config.py` take effect on the next node restart without
rebuilding. Most values can also be changed live, e.g.
`ros2 param set /orchestrator place_speed_scale 0.05` (lowercase name). The orchestrator
re-reads params at the start of every run. Perception nodes re-read them on every frame.

## Configure (`src/skyscraper_common/skyscraper_common/config.py`)

Everything marked `TODO(team)` needs a value measured on our hardware:

| What | Constant(s) | How |
|---|---|---|
| Block size | `BLOCK_LENGTH/WIDTH/HEIGHT` | 0.15 / 0.05 / 0.03 m. Check with calipers |
| Build plan | `BLOCK_PLAN`, `NUM_LAYERS`, `PLACE_ORDER` | `['red', 'green', 'blue']` = slot 0, 1, 2 of every layer. Placed middle-first (`[1, 0, 2]`) |
| Gripper | `GRIPPER_LENGTH`, `GRIPPER_OPEN_WIDTH`, `FINGER_THICKNESS` | ruler: wrist_3 flange to fingertip; finger gap when open; one finger's thickness |
| Observe pose | `OBSERVE_JOINTS` | free-drive so the camera looks straight down at the table, `ros2 topic echo /joint_states --once`, paste 6 values in `JOINT_NAMES` order. `None` = the pose at orchestrator startup (lab5 behaviour) |
| Camera mount | `WRIST_TO_CAMERA_XYZ/RPY_DEG` | lab5 values by default; fix with `verify_calibration` |
| Block colors | `RED_HSV`, `GREEN_HSV`, `BLUE_HSV` | `ros2 run perception hsv_tuner --ros-args -p color:=green`, press `p`. Red has two hue ranges (wraps around 0): tune the second with `-p range_index:=1` |
| Tape color | `TAPE_COLOR` (`'purple'`), `PURPLE_HSV` | `ros2 run perception hsv_tuner` (tunes `TAPE_COLOR`), press `p`. Keep its hue range clear of blue (≤ 130) and red (≥ 170) |
| Blob filter | `MIN_BLOB_AREA`, `BLOCK_AREA_TOL`, `MAX_BLOBS_PER_COLOR` | smaller blobs are ignored; a valid block has area and sides within ±40% of 0.15 × 0.05 |
| Grasp direction | `GRASP_YAW_OFFSET_RAD` | `verify_calibration` with `yaw_deg` = a block's yaw: the fingers must close across the short side |
| Workspace | `WORKSPACE_X/Y` | check in rviz that the rectangle covers the table, not the robot base |

Tape: if the tape is hidden in a demolish-only run, the last tower center is saved to
`~/skyscraper_runs/last_tower.json` and used as a fallback. To skip the tape entirely, set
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
   Scatter blocks. Check `/block_debug_image`: each accepted block is boxed in its own color
   and labelled `R0`/`G0`/`B0` with its yaw. Rejected blobs are boxed in thin white. Also check
   `/block_poses/<color>` in rviz, `/tape_pose` and `/table_z`. Tune `hsv_tuner` for every
   color and `BLOCK_AREA_TOL`. Then call
   `/skyscraper/start`: the orchestrator prints every planned move (`[dry_run] ...`) without moving.
2. **Calibrate / observe pose.** Free-drive to the observe pose, record `OBSERVE_JOINTS`.
   `ros2 run planning verify_calibration --ros-args -p use_tape:=true` (fingertips should stop
   1 cm above the tape center), then a few `-p x:=.. -p y:=..` points read from blocks in rviz.
   A constant xy error means fixing `WRIST_TO_CAMERA_XYZ`; a z error means `GRIPPER_LENGTH` or `TABLE_Z`.
3. **Single pick-and-place.** `ros2 param set /orchestrator num_layers 1`,
   `ros2 param set /orchestrator blocks_per_layer 1`, `place_order "[0]"`,
   `block_plan "['green']"`, one green block on the table, start.
   Read `xy_err_mm` in `metrics.csv`. Put any constant bias into `PLACE_XY_OFFSET`.
4. **One layer.** `num_layers 1`, `blocks_per_layer 3`, `place_order "[1,0,2]"`,
   `block_plan "['red','green','blue']"`. Watch the side placements (see "finger clearance" below).
5. **Full tower.** Default config: 3 layers × R G B = 9 blocks. Repeat N times. Use `summary.json`.
   If no block of the next required color is visible, the run logs it and stops cleanly in
   state `STOPPED`, with the arm at observe and the gripper open.
6. **Demolition.** `mode:=demolish` / `/skyscraper/demolish`. The default is `push`
   (`PUSH_HEIGHT_LAYER = 1`: the closed gripper sweeps through the middle layer). Keep
   `push_speed_scale` low and the area clear. `demolition_mode unstack` is still available.

## Metrics (for the website)

Each run writes `~/skyscraper_runs/<timestamp>_<build|demolish>/`:
- `metrics.csv`: one row per block: color, pick attempts, pick success, target xyz, verify status
  (`ok` / `misaligned` / `missing` / `failed`), top-layer xy error (mm), height error (mm), yaw
  error (deg), time per block.
- `summary.json`: placement success rate, mean/max xy error, layers completed, tower success
  (all blocks placed and within tolerances), build time, demolition blocks found / inside radius,
  demolition success, final state (and `stop_reason` if a color ran out).
- `detect_*.png` (top-down detections) and `verify_*.png` (tower height map) for every cycle.

Note: `xy_err_mm` is the error of the **top layer's centroid** against the expected centroid of
the blocks placed so far in that layer. For the first block of a layer, that is exactly the
block's own error.

## How it works (for the report)

- **Calibration:** fixed hand-eye transform `wrist_3_link → camera_depth_optical_frame` (lab5),
  and the robot's forward kinematics through TF. The cloud is transformed into `base_link` at
  the cloud's timestamp. Taking every image from the same observe pose makes errors repeatable,
  so `PLACE_XY_OFFSET` can correct them.
- **Block detection with SAM2 (default):** each point cloud is paired with the color image
  taken at the same time. In the color image, pixels in a color's HSV range *and* under a cloud
  point above the table form blobs, and each blob's most central interior pixel is a prompt
  point for SAM2 (`sam2.1_hiera_tiny`). For each prompt, SAM2 proposes 3 masks (e.g. the tape,
  the block, the block plus its neighbor). Every depth point is projected into the color image
  (RealSense depth→color extrinsic from the driver's TF, color intrinsics from `camera_info`).
  The points inside a mask are measured exactly as in the HSV path below: the mean of the
  top-face points, the PCA yaw, the top-face area. The mask whose size is closest to one block
  wins. Because the outline comes from SAM2 and not from per-pixel color, glare, shadows or
  tape that does not reach the block's edge no longer shift the center. Code:
  `perception/sam2_segmenter.py`.
- **Block detection (`segmenter:=hsv`, color only):** the colored point cloud is transformed into `base_link`
  with the camera TF and drawn from above as an RGB image at 1 mm/px. Where points overlap,
  the highest one is drawn. For each color we threshold HSV (red uses two hue ranges because
  hue wraps around 0), close holes and remove specks with morphology, and take the largest
  external contours. A contour counts as a block if it is bigger than `MIN_BLOB_AREA` and its
  area and minAreaRect sides are within ±40% of 0.15 × 0.05 m. Because the image is already in
  `base_link`, the minAreaRect center is the block's x, y. Yaw is the long-edge direction,
  reduced to [-90°, 90°) because a block looks the same rotated 180°. z (the block top) is the
  median depth-point height at the centroid. Each color is published on its own topic
  (`/block_poses/red`, ...). `SNAPSHOT_FRAMES` (6) frames are clustered and median-filtered,
  so one bad frame can't move the arm.
- **Block choice:** each tower slot has a color (`BLOCK_PLAN`). The robot picks the detected
  block of that color nearest the robot base, skipping anything within
  `TOWER_EXCLUSION_RADIUS` of the tower.
- **Pick retries:** after each pick the arm returns to the observe pose and looks at the pick
  spot. If a block of that color is still lying there (within `GRASP_CHECK_RADIUS`), the grasp
  missed: it opens the gripper, re-detects and re-plans, up to `MAX_PICK_RETRIES` times. If the
  needed color isn't visible, the camera climbs in `SEARCH_RAISE_STEP` steps (up to
  `SEARCH_MAX_RAISE` above the observe pose, or as high as the arm reaches), looking after
  each step. If it still sees nothing, it slides `SEARCH_SWEEP` along the table to one side
  and then the other (`SEARCH_SWEEP_DIR_DEG`) at that height, looking after each move. A
  failed RRT plan is retried `PLAN_ATTEMPTS`
  times. The number of missed grasps goes into `summary.json` as `grasp_misses`.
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

## Finger clearance and support (read before step 4)

Slots in a layer are `BLOCK_WIDTH + BLOCK_GAP` = 0.05 + 0.02 = 0.07 m apart. At startup the
orchestrator prints two checks with the numbers:

- **Finger clearance.** With a top-down grasp across the 50 mm side, placing a side block
  means the inner finger must fit between it and the middle block, **and then open**. That
  needs `BLOCK_GAP >= (GRIPPER_OPEN_WIDTH - BLOCK_WIDTH)/2 + FINGER_THICKNESS + 2 mm`.
  With the defaults that is (70 − 50)/2 + 8 + 2 = 20 mm, exactly the 20 mm `BLOCK_GAP`.
  **Measure `GRIPPER_OPEN_WIDTH` and `FINGER_THICKNESS`**: if they are larger, it prints a
  warning and the opening finger may nudge the middle block.
- **Support.** Each outer block's center must lie on the layer below. The layer below is
  perpendicular, so it spans ±`BLOCK_LENGTH`/2 = ±75 mm. The outer center is at
  `BLOCK_WIDTH + BLOCK_GAP` = 70 mm, which is OK. A `BLOCK_GAP` above 25 mm fails this
  check and prints a warning.

If the gripper needs more than 25 mm of gap, both checks can't pass at once. Then accept a
small nudge (it shows up in `xy_err_mm`), or use thinner fingers. The same applies when
unstacking side blocks.

## Common failures

| Symptom | Likely cause / fix |
|---|---|
| `No /joint_states received` | UR driver not running or not connected (lab5 setup) |
| `/compute_ik service not available` | MoveIt launch failed. Check `ur_type:=ur7e` and the driver |
| Trajectory goal rejected | Controller still in free-drive: the orchestrator switches to `scaled_joint_trajectory_controller` at startup. Also press play on the pendant / check the External Control program |
| IK fails only near the table | Gripper collision box in `obstacles.yaml` hits the table box. Keep the table box ~10 cm below the real table, or shrink the gripper box |
| `Straight-line ... joint jump` | Wrist flip near a singularity. Move the tower / observe pose closer to the robot center, or reduce `MAX_WRIST_ROT` |
| `block_detector` dies: `SAM2 is not importable` / `checkpoint ... not found` | Do the SAM2 install / `wget` above, or launch with `segmenter:=hsv` |
| `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x` | pip pulled numpy 2 into `~/.local`: `python3 -m pip install --user "numpy>=1.24.4,<1.25"` |
| `Waiting for /camera/camera/color/camera_info`, or a TF warning for `camera_depth_frame` | SAM2 needs the color image, its camera_info and the RealSense driver's TF. Check `ros2 topic hz /camera/camera/color/image_raw` and `ros2 run tf2_ros tf2_echo camera_color_optical_frame camera_depth_frame` |
| SAM2: block found but outline wrong / hollow white dots | Look at `/block_sam_debug_image`. If a block is outlined together with its neighbor, the size check rejects it: move the blocks apart. Try the bigger model |
| No blocks detected | `/block_debug_image` black: wrong `WORKSPACE_X/Y`, TF missing (`tf` node), or the arm isn't at the observe pose. Colors visible but not boxed: tune `<COLOR>_HSV` with `hsv_tuner` |
| `STOPPED: No <color> block visible` | No block of the next required color outside `TOWER_EXCLUSION_RADIUS`. Add one, or check that color's HSV range |
| Blocks rejected (thin white box) | Two blocks of the same color touching merge into one blob: spread them out. Otherwise tune `BLOCK_AREA_TOL`, `MORPH_KERNEL_PX`, `MIN_BLOB_AREA` |
| Red found only in some places | Red's hue wraps around 0: both ranges in `RED_HSV` must be tuned (`range_index:=0` and `1`) |
| Blocks found at the wrong place by a constant offset | `WRIST_TO_CAMERA_XYZ`: use `verify_calibration` |
| Tape not found | Run `hsv_tuner` (purple). Check lighting. Lower `TAPE_MIN_POINTS`. Or set `TOWER_BASE_XY` |
| Tape detected on a block | `TAPE_COLOR` overlaps a block color (the tape detector warns about this). Purple sits between blue and red in hue: narrow `PURPLE_HSV` so it doesn't overlap `BLUE_HSV` or the upper `RED_HSV` range |
| Placed block knocked / tower bumped | Lower `PLACE_SPEED_SCALE`. Increase `PLACE_RELEASE_HEIGHT` a little. Check `GRIPPER_LENGTH`. Read "finger clearance" |
| Verify always `missing` | `HEIGHT_TOL` too tight, or `TOWER_BOX_HALF` too small. Look at `verify_*.png` |
| Gripper state inverted | Gripper was closed at startup: open it by hand first, or set `ASSUME_GRIPPER_OPEN_AT_START = False` |
| `TF base_link <- camera... unavailable` | `tf` node not running, or a frame-name mismatch with the RealSense launch |
| Perception slow / laggy | Raise `PROCESS_PERIOD_SEC`, or lower the RealSense depth resolution |
