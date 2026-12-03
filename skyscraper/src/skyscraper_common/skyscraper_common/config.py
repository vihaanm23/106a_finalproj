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

# ---- Block (Jenga) dimensions [m]  TODO(team): measure our set with calipers
BLOCK_LENGTH = 0.075
BLOCK_WIDTH = 0.025
BLOCK_HEIGHT = 0.015
# Clearance between side-by-side blocks in a layer. NOTE: the gripper fingers have
# to fit (and open) in this gap when placing side blocks; see FINGER_THICKNESS and
# the finger-clearance warning the orchestrator prints at startup.
BLOCK_GAP = 0.002

# ---- Tower
NUM_LAYERS = 3
BLOCKS_PER_LAYER = 3
TOWER_BASE_XY = None          # (x, y) in base_link, or None to use the tape centroid
TOWER_YAW_RAD = 0.0           # 0 = layer-0 blocks run along base_link x
PLACE_ORDER = [1, 0, 2]       # slot order within a layer (middle first)

# ---- Colored tape (tower base marker)   TODO(team): run hsv_tuner and copy values
# Tip: lay the tape as a square OUTLINE slightly larger than the tower footprint
# (~12 cm) so the centroid is still visible once blocks sit on top.
TAPE_COLOR_NAME = 'blue'
TAPE_H_MIN = 100              # OpenCV hue is 0..179
TAPE_H_MAX = 130
TAPE_S_MIN = 120
TAPE_V_MIN = 50
TAPE_MIN_POINTS = 30
TAPE_MAX_Z_ABOVE_TABLE = 0.008  # tape points must be this close to the table

# ---- Workspace / table (base_link frame) [m]   TODO(team): check in rviz
TABLE_Z = None                # None = estimate from point cloud (median); else fixed
WORKSPACE_X = (-0.6, 0.6)
WORKSPACE_Y = (0.2, 0.8)      # lab5 used max_y = 0.79
BLOCK_Z_MIN_ABOVE_TABLE = 0.006
BLOCK_Z_MAX_ABOVE_TABLE = 0.025
TOWER_EXCLUSION_RADIUS = 0.10  # loose blocks closer than this to the tower are ignored
BLOCK_AREA_TOL = 0.4          # accept +-40% of expected footprint area / side length
TOPDOWN_PX_PER_M = 1000       # 1 px = 1 mm in the top-down image
MORPH_KERNEL_PX = 7           # closing kernel that fills holes between cloud points
# Optional color gate for blocks (wood is hard to segment; off by default)
USE_BLOCK_COLOR_FILTER = False
BLOCK_H_MIN = 5
BLOCK_H_MAX = 35
BLOCK_S_MIN = 30
BLOCK_V_MIN = 80
# Snapshot consolidation (lab8 style): median over several frames
SNAPSHOT_FRAMES = 6
CLUSTER_RADIUS = 0.02         # detections closer than this are the same block
MIN_CLUSTER_FRACTION = 0.5    # keep blocks seen in >= this fraction of frames
DETECT_TIMEOUT_SEC = 8.0
PROCESS_PERIOD_SEC = 0.1      # perception nodes skip clouds that arrive faster

# ---- Tower state estimation
TOWER_BOX_HALF = 0.08         # half size of the box around the tower center
TOWER_TABLE_RING = (0.12, 0.25)  # ring (inner, outer radius) used for local table z
TOWER_MIN_POINTS = 50
VERIFY_FRAMES = 5

# ---- Camera / calibration
BASE_FRAME = 'base_link'
WRIST_FRAME = 'wrist_3_link'
CAMERA_FRAME = 'camera_depth_optical_frame'
WRIST_TO_CAMERA_XYZ = (-0.025, 0.13, 0.0)   # from lab5, TODO(team) re-measure
WRIST_TO_CAMERA_RPY = (0.0, 0.0, 0.0)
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
GRIPPER_LENGTH = 0.14         # wrist_3_link to fingertips, TODO(team) measure
GRIPPER_MAX_OPENING = 0.05    # must exceed BLOCK_WIDTH with margin, TODO(team) measure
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
MOVE_SPEED_SCALE = 0.3        # MoveIt velocity/accel scaling for big moves
APPROACH_SPEED_SCALE = 0.15   # vertical approach / retreat
PLACE_SPEED_SCALE = 0.08      # final few cm of a placement
MAX_CART_SPEED = 0.25         # m/s at speed scale 1.0 for the straight-line moves
CART_STEP = 0.01              # IK waypoint spacing for straight-line moves
MAX_JOINT_STEP = 0.35         # max joint change between two straight-line waypoints [rad]
PRE_GRASP_CLEARANCE = 0.06    # fingertips above block top before descending
PRE_PLACE_CLEARANCE = 0.05    # fingertips above final place height before slow descent
TRAVEL_CLEARANCE = 0.05       # fingertips above (full tower + one block) for lateral moves
TABLE_CLEARANCE = 0.003       # fingertips never go lower than table + this
PLACE_RELEASE_HEIGHT = 0.004  # block bottom this far above the surface at release
GRASP_HEIGHT_FRACTION = 0.5   # fingertip height as fraction of block height
PLACE_XY_OFFSET = (0.0, 0.0)  # systematic placement correction, from testing
SETTLE_SEC = 1.0              # wait after reaching observe before trusting perception
PLANNING_TIME = 5.0
EXEC_TIMEOUT_MARGIN = 10.0    # extra seconds over trajectory duration before giving up

# ---- Verification tolerances
HEIGHT_TOL = 0.006
XY_TOL = 0.01
YAW_TOL_DEG = 8.0

# ---- Demolition
DEMOLITION_MODE = 'unstack'   # 'unstack' (default, safe) or 'push'
DROP_ZONE_XY = (0.30, 0.55)   # center of the drop grid
DROP_GRID_ROWS = 3
DROP_GRID_COLS = 4
DROP_SPACING = 0.09
DROP_YAW_RAD = 0.0
DROP_ON_TAPE = False          # center the drop grid on the tape (needs TOWER_BASE_XY set)
PUSH_HEIGHT_LAYER = 1         # fingertips at the middle of this layer
PUSH_DIRECTION_RAD = 0.0      # push direction in base_link
PUSH_DISTANCE = 0.15
PUSH_START_OFFSET = 0.10      # start this far before the tower center
PUSH_SPEED_SCALE = 0.1
DEMOLITION_RADIUS = 0.30

# ---- Orchestrator
MAX_PICK_RETRIES = 2
MAX_DETECT_RETRIES = 5
ON_FAIL = 'continue'          # 'continue' or 'stop' after a failed verification
RUNS_DIR = '~/skyscraper_runs'
