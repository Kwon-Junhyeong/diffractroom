"""Room acoustics on 2D floor plans with vertical walls, a floor and a ceiling."""
from .floorplan import random_floorplan
from .geometry import C_SOUND, Geometry
from .impedance import random_incidence_absorption, xi_from_absorption
from .maps import coarsen, load_ros_map, rasterize_segments
from .model import Model
from .paths import numba_available
from .presets import PARAMETERS, PRESETS
from .room import MicArray, PreparedPaths, Room
from .stream import Auralizer

__version__ = "0.3.0"

__all__ = ["Room", "MicArray", "PreparedPaths", "Auralizer", "PRESETS", "PARAMETERS", "Geometry", "Model",
           "C_SOUND", "load_ros_map", "coarsen",
           "rasterize_segments", "random_floorplan", "random_incidence_absorption", "xi_from_absorption",
           "numba_available", "__version__"]
