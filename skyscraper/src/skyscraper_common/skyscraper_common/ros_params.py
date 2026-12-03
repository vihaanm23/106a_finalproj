"""Expose config.py constants as ROS parameters (lowercase names).

Usage in a node:
    declare_config_params(self, ['BLOCK_LENGTH', 'WORKSPACE_X'])
    cfg = read_config(self, ['BLOCK_LENGTH', 'WORKSPACE_X'])   # cfg.BLOCK_LENGTH ...
Params use dynamic typing so `ros2 param set` accepts 3 or 3.0, and None
defaults (e.g. TABLE_Z) can later be set to a number.
"""

from types import SimpleNamespace

from rcl_interfaces.msg import ParameterDescriptor

from skyscraper_common import config


def all_config_names():
    return [n for n in dir(config) if n.isupper()]


def _to_param(value):
    if isinstance(value, tuple):
        return list(value)
    return value


def declare_config_params(node, names=None):
    names = names or all_config_names()
    desc = ParameterDescriptor(dynamic_typing=True)
    for n in names:
        node.declare_parameter(n.lower(), _to_param(getattr(config, n)), desc)


def read_config(node, names=None):
    names = names or all_config_names()
    cfg = SimpleNamespace()
    for n in names:
        v = node.get_parameter(n.lower()).value
        if v is not None and not isinstance(v, (str, bool, int, float)):
            v = list(v)       # array params come back as array.array
            if len(v) == 0:
                v = None      # an empty list means "unset" (e.g. tower_base_xy:=[])
        setattr(cfg, n, v)
    return cfg
