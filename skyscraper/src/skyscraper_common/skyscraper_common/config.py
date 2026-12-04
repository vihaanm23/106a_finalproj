"""Skyscraper: every tunable value in one place.

All lengths are meters, angles radians unless the name says _DEG.
Frames: everything is expressed in base_link unless noted.

Every UPPERCASE name here is also exposed as a lowercase ROS parameter on the
orchestrator (and the relevant ones on the perception nodes), so you can do
    ros2 param set /orchestrator place_speed_scale 0.05
during testing without rebuilding. Parameters are re-read at the start of every
run (each /skyscraper/start or /skyscraper/demolish call).

Tower frame convention:
    The tower frame sits on the table at the tower center, z up, rotated by
    TOWER_YAW_RAD about base_link z. With TOWER_YAW_RAD = 0 the tower x axis is
    base_link x. Even layers (0, 2, ...) have the block LONG axis along tower x;
    blocks in those layers sit side by side along tower y. Odd layers are rotated
    90 deg (long axis along tower y, side by side along tower x).
"""

import math

# ---- Blocks [m]: red, green and blue blocks lying flat (0.15 x 0.05 face up)
BLOCK_LENGTH = 0.075
BLOCK_WIDTH = 0.025
BLOCK_HEIGHT = 0.014
# Clearance between side-by-side blocks in a layer. The gripper fingers have to fit
# (and open) in this gap when placing side blocks; the orchestrator prints the
# finger-clearance numbers (GRIPPER_OPEN_WIDTH, FINGER_THICKNESS) at startup.
# 2x2 tower: the gap is about one block width, so a finger fits in it with room to
# spare (needs (GRIPPER_OPEN_WIDTH - BLOCK_WIDTH)/2 + FINGER_THICKNESS + 2 mm = 23.75 mm),
# and each upper block still rests on both blocks below (center 25 mm out, support 37.5 mm).
BLOCK_GAP = 0.025

# ---- Tower: 2 layers of 2 blocks, layers crossed at 90 deg
NUM_LAYERS = 8
BLOCKS_PER_LAYER = 2
TOWER_BASE_XY = None          # (x, y) in base_link, or None to use the tape centroid
TOWER_YAW_RAD = 0.0           # 0 = layer-0 blocks run along base_link x
PLACE_ORDER = [0, 1]          # slot order within a layer
# Color of each slot across a layer (slot 0, 1), same for every layer: needs 2 red + 2 blue.
# Slot 0 is on the -y side of even layers (tower frame) and the +x side of odd layers.
BLOCK_PLAN = ['red', 'blue']
# One color per LAYER (layer 0 = first entry), cycled if there are more layers. Replaces
# BLOCK_PLAN when not empty. Needs BLOCKS_PER_LAYER blocks of each layer's color. One color
# per layer keeps the tower re-detection simple: no two layers share a color, so blocks of
# different layers never merge into one blob seen from above.
LAYER_COLORS = ['red', 'green', 'red', 'green', 'red', 'green', 'red', 'green']

# ---- Colors: HSV ranges, OpenCV units (H 0..179, S/V 0..255)
# Each <COLOR>_HSV is a flat list of ranges, 4 numbers per range:
#   [h_min, h_max, s_min, v_min,  h_min2, h_max2, s_min2, v_min2, ...]
# Red wraps around hue 0, so it has two ranges.   TODO(team): run hsv_tuner
BLOCK_COLORS = ['red', 'green', 'blue']
RED_HSV = [170, 179, 100, 60]
GREEN_HSV = [40, 85, 80, 50]
BLUE_HSV = [100, 130, 120, 50]
# Purple sits between blue (H <= 130) and red's upper range (H >= 170): keep the gaps.
PURPLE_HSV = [109, 152, 23, 62]

# ---- Block segmentation (block_detector). Chosen at startup: launch arg segmenter:=sam2|hsv
# 'sam2': the HSV ranges above only place a prompt point on each colored blob; SAM2 segments
#         the whole block in the color image, and the block is the depth points inside that
#         mask. Needs torch + sam2 + a checkpoint: README "SAM2 block segmentation".
# 'hsv':  the original per-point HSV mask of the colored cloud (no ML).
SEGMENTER = 'sam2'
SAM2_CHECKPOINT = '~/sam2_checkpoints/sam2.1_hiera_tiny.pt'
SAM2_MODEL_CFG = 'configs/sam2.1/sam2.1_hiera_t.yaml'  # must match the checkpoint (t/s/b+/l)
SAM2_DEVICE = 'auto'          # 'auto' = cuda if available, else cpu
SAM2_IMAGE_WIDTH = 960        # color image scaled to this width for SAM2 (0 = full size)
SAM2_MIN_SEED_PX = 80         # colored blobs smaller than this (px, scaled image) get no prompt
SAM2_SYNC_SLOP_SEC = 0.05     # max stamp difference when pairing a cloud with a color image
COLOR_INFO_TOPIC = '/camera/camera/color/camera_info'
DEPTH_BODY_FRAME = 'camera_depth_frame'   # RealSense driver frame, for the depth->color TF

# ---- Colored tape (tower base marker)
# The tape uses <TAPE_COLOR>_HSV above; it must not be one of the block colors.
# Tip: lay the tape as a square OUTLINE slightly larger than the tower footprint
# (~25 cm) so the centroid is still visible once blocks sit on top.
TAPE_COLOR = 'purple'
TAPE_MIN_POINTS = 30
TAPE_MAX_Z_ABOVE_TABLE = 0.008  # tape points must be this close to the table

# ---- Workspace / table (base_link frame) [m]   TODO(team): check in rviz
TABLE_Z = None                # None = estimate from point cloud (median); else fixed
WORKSPACE_X = (-0.6, 0.6)
WORKSPACE_Y = (0.2, 0.8)      # lab5 used max_y = 0.79
BLOCK_Z_MIN_ABOVE_TABLE = 0.006  # tower_state: points this far above the table are tower
TOWER_EXCLUSION_RADIUS = 0.12  # (was 0.18) loose blocks closer than this to the tower are ignored
BLOCK_AREA_TOL = 0.6          # (was 0.4) accept +-60% of expected footprint area / side length
MIN_BLOB_AREA = 0.0001         # (was 0.0002) [m^2] color blobs smaller than this are ignored silently
MAX_BLOBS_PER_COLOR = 10      # keep at most this many (largest) valid blobs per color
TOPDOWN_PX_PER_M = 1000       # 1 px = 1 mm in the top-down image
MORPH_KERNEL_PX = 7           # closing kernel that fills holes between cloud points
# Block center = mean of the block's top-face points: those within this of its top z.
# Keeps the colored sides out of the mean. Raise if blocks are missed (noisy depth).
TOP_FACE_BAND = 0.008         # (was 0.005)
# Snapshot consolidation (lab8 style): median over several frames
SNAPSHOT_FRAMES = 10          # (was 6)
CLUSTER_RADIUS = 0.03         # (was 0.02) detections closer than this are the same block
MIN_CLUSTER_FRACTION = 0.3    # (was 0.5) keep blocks seen in >= this fraction of frames
DETECT_TIMEOUT_SEC = 15.0     # (was 8) SAM2 on a CPU gives ~1 frame/s; GPU or hsv: 8 s is plenty
PROCESS_PERIOD_SEC = 0.1      # perception nodes skip clouds that arrive faster

# ---- Tower state estimation
TOWER_BOX_HALF = 0.12         # half size of the box around the tower center
TOWER_TABLE_RING = (0.17, 0.30)  # ring (inner, outer radius) used for local table z
TOWER_MIN_POINTS = 50
VERIFY_FRAMES = 5

# ---- Camera / calibration
BASE_FRAME = 'base_link'
WRIST_FRAME = 'wrist_3_link'
CAMERA_FRAME = 'camera_depth_optical_frame'
# Camera mount = static TF wrist_3_link -> camera_depth_optical_frame. These are the
# camera-offset knobs. Change them live (no rebuild; perception uses them at once):
#   ros2 param set /tf_node xyz "[-0.025, 0.13, 0.0]"
#   ros2 param set /tf_node rpy_deg "[0.0, 0.0, 0.0]"
# then copy the values that work back here.
#   xyz: camera position in wrist_3_link [m] (lab5 values). A wrong xyz moves EVERY block
#        by the same amount, wherever it is in the image.
#   rpy_deg: camera tilt [deg], roll/pitch/yaw about wrist_3_link x/y/z. A wrong tilt gives
#        an error that GROWS the farther a block is from straight under the camera.
WRIST_TO_CAMERA_XYZ = (-0.025, 0.13, 0.0)
WRIST_TO_CAMERA_RPY_DEG = (0.0, 0.0, 0.0)
POINTCLOUD_TOPIC = '/camera/camera/depth/color/points'
COLOR_IMAGE_TOPIC = '/camera/camera/color/image_raw'
# USE_ARUCO_CHECK = False   # stub only: AR-tag calibration check is not implemented;
#                             use `ros2 run planning verify_calibration` instead.

# ---- Arm / gripper
JOINT_NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
               'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
# Six joint values of a pose where the camera looks straight down at the table.
# None = use the joint state at orchestrator startup (free-drive there first, as in lab5).
# TODO(team): free-drive, run `ros2 topic echo /joint_states --once`, paste here.
OBSERVE_JOINTS = None
# wrist_3_link to fingertips. Too SMALL = fingers go too low (hit the table). Measure it:
# free-drive until the fingertips just touch the table, then
#   GRIPPER_LENGTH = (z of `ros2 run tf2_ros tf2_echo base_link wrist_3_link`)
#                    - (z of `ros2 topic echo --once /table_z`)
GRIPPER_LENGTH = 0.163
GRIPPER_OPEN_WIDTH = 0.0325   # measured inside finger gap when open; must exceed BLOCK_WIDTH
FINGER_THICKNESS = 0.008      # one finger, measured along the closing direction, TODO(team)
TOOL_DOWN_QUAT = (0.0, 1.0, 0.0, 0.0)   # x, y, z, w; tool pointing down (lab5)
# Tool yaw = block yaw + this, so fingers close across the block's short side.
# TODO(team): check once with verify_calibration; set 0.0 if the fingers already
# close across the block when tool yaw equals block yaw.
GRASP_YAW_OFFSET_RAD = math.pi / 2
MAX_WRIST_ROT = math.radians(350)  # reject IK solutions with |wrist_3| above this
GRIPPER_SETTLE_SEC = 1.0
ASSUME_GRIPPER_OPEN_AT_START = True

# ---- Speeds / clearances
MOVE_SPEED_SCALE = 1.6   # MoveIt velocity/accel scaling for big moves
APPROACH_SPEED_SCALE = 1.5   # vertical approach / retreat
PLACE_SPEED_SCALE = 0.2     # final few cm of a placement
MAX_CART_SPEED = 1.2       # m/s at speed scale 1.0 for the straight-line moves
CART_STEP = 0.01              # IK waypoint spacing for straight-line moves
MAX_JOINT_STEP = 0.35         # max joint change between two straight-line waypoints [rad]
PRE_GRASP_CLEARANCE = 0.06    # fingertips above block top before descending
PRE_PLACE_CLEARANCE = 0.05    # fingertips above final place height before slow descent
TRAVEL_CLEARANCE = 0.05       # fingertips above (full tower + one block) for lateral moves
TABLE_CLEARANCE = 0.003       # fingertips never go lower than table + this
PLACE_RELEASE_HEIGHT = 0.004  # block bottom this far above the surface at release
GRASP_HEIGHT_FRACTION = 0.5   # fingertip height as fraction of block height (0.5 = halfway down)
PICK_XY_OFFSET = (0.0, 0.0)   # base_link x, y added to every pick: fixes a constant off-center grasp
# Shift every pick this far [m] horizontally TOWARD the camera (gripper frame, so it follows
# the wrist yaw). Positive = grasp closer to the camera side. Measured: grasps landed ~1 cm
# too far from the camera.
PICK_TOWARD_CAMERA = 0.005
PLACE_XY_OFFSET = (0.0, 0.0)  # systematic placement correction, from testing
SETTLE_SEC = 1.0              # wait after reaching observe before trusting perception
PLANNING_TIME = 5.0
EXEC_TIMEOUT_MARGIN = 60.0    # extra seconds over trajectory duration before giving up

# ---- Verification tolerances
HEIGHT_TOL = 0.006
XY_TOL = 0.01
YAW_TOL_DEG = 8.0

# ---- Demolition
DEMOLITION_MODE = 'push'      # 'push' (default) or 'unstack'
DROP_ZONE_XY = (0.30, 0.55)   # center of the drop grid
DROP_GRID_ROWS = 3
DROP_GRID_COLS = 4
DROP_SPACING = 0.20           # > BLOCK_LENGTH so dropped blocks don't touch
DROP_YAW_RAD = 0.0
DROP_ON_TAPE = False          # center the drop grid on the tape (needs TOWER_BASE_XY set)
PUSH_HEIGHT_LAYER = 1         # fingertips at the middle of this layer
PUSH_DIRECTION_RAD = 0.0      # push direction in base_link
PUSH_DISTANCE = 0.30
PUSH_START_OFFSET = 0.16      # start this far before the tower center (clears the tower)
PUSH_SPEED_SCALE = 0.1
DEMOLITION_RADIUS = 0.30

# ---- Orchestrator
# Pick retries: each retry goes back to observe, re-detects and re-plans from scratch.
# Close-up look: before each pick, move the camera straight over the block and re-measure it.
CLOSEUP_LOOK = True
CLOSEUP_CAMERA_HEIGHT = 0.33  # camera this far above the table (RealSense min range ~0.2 m)
CLOSEUP_MAX_SHIFT = 0.06      # (was 0.04) close-up result farther than this from the far look = other block
# Tower re-detection: after each pick (block in hand), put the camera over the tower, find
# the blocks already placed (by color and height) and correct the tower center / yaw, so
# each block goes where the tower really is, not where it was planned.
TOWER_RELOCATE = True
TOWER_RELOCATE_MAX_SHIFT = 0.03   # bigger correction than this = misdetection, ignored
TOWER_RELOCATE_MAX_YAW_DEG = 15.0  # bigger yaw correction = misdetection, yaw kept
TOWER_RELOCATE_XY_TOL = 0.03      # a detection this close to a placed block's spot = that block
GRASP_CHECK = False           # after a pick, look from observe: block still there -> missed, retry (off: unreliable)
GRASP_CHECK_RADIUS = 0.04     # a same-color block on the table this close to the pick point = missed
# Needed color not seen from observe: raise the camera SEARCH_RAISE_STEP at a time (looking
# after each step) up to SEARCH_MAX_RAISE, then, from up there, slide SEARCH_SWEEP one way
# along the table and look, then SEARCH_SWEEP the other way.
SEARCH_RAISE_STEP = 0.05      # 0 = don't raise
SEARCH_MAX_RAISE = 0.20       # [m] highest climb above the observe pose (was: one 5 cm step)
SEARCH_SWEEP = 0.25           # [m] each side of the observe pose (0 = no side-to-side search)
SEARCH_SWEEP_DIR_DEG = 90.0   # sweep direction in base_link: 90 = along +y first, 0 = along +x
PLAN_ATTEMPTS = 3             # retry a failed RRT plan this many times before giving up
MAX_PICK_RETRIES = 0          # 0 = never retry a slot; assume every pick + place works
MAX_DETECT_RETRIES = 5
ON_FAIL = 'continue'          # 'continue' or 'stop' after a failed verification
RUNS_DIR = '~/skyscraper_runs'
