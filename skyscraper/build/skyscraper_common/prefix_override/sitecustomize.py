import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/cc/ee106a/fa26/class/ee106a-afk/ros_workspaces/106a_finalproj/skyscraper/install/skyscraper_common'
