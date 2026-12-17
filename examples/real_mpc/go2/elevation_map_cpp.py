# The elevation map of elevation_map, with its pose history, sweep fusion and
# grid processing in C++ (cpp/elevation_map.cpp), for lidar_map.py. The C++
# map follows the Python one step by step and reads its constants from
# elevation_map, but changes to the Python map's logic have to be made to the
# C++ one as well. It needs ssqpy built with -DSSQP_BUILD_GO2_CONTROLLER=ON

import ssqpy

import elevation_map as em

_params = None


def _get_params():
    # Constants of elevation_map, read once
    global _params
    if _params is None:
        if not hasattr(ssqpy, "go2"):
            raise RuntimeError(
                "ssqpy was built without the go2 map, rebuild it with "
                "-DSSQP_BUILD_GO2_CONTROLLER=ON"
            )
        _params = ssqpy.go2.MapParams(em)
    return _params


def PoseHistory(capacity=2000):
    """elevation_map.PoseHistory in C++"""
    _get_params()
    return ssqpy.go2.PoseHistory(capacity)


def Mapper(history):
    """elevation_map.Mapper in C++, for a PoseHistory of this module"""
    return ssqpy.go2.Mapper(_get_params(), history)


def fill_holes(height, default=0.0):
    _get_params()
    return ssqpy.go2.fill_holes(height, default)


def despeckle(height):
    return ssqpy.go2.despeckle(_get_params(), height)


def smooth(height):
    return ssqpy.go2.smooth(_get_params(), height)


def pin_to_feet(height, bottoms, x0, y0):
    return ssqpy.go2.pin_to_feet(_get_params(), height, bottoms, x0, y0)


def unseen(height):
    _get_params()
    return ssqpy.go2.unseen(height)


def edge_distance(height, unseen_cells):
    return ssqpy.go2.edge_distance(_get_params(), height, unseen_cells)
