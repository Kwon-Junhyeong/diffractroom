"""Room acoustics by image sources and edge diffraction on 2D floor plans.

Walls are vertical and come from an occupancy grid; the floor and the ceiling are horizontal. Image sources give the
reflections, Kouyoumjian-Pathak UTD and second-order Biot-Tolstoy-Medwin (BTM) edge sources give the sound that
bends around the convex corners of the plan into regions without a line of sight, and a diffusion-equation envelope
gives an optional diffuse tail. See README.md and docs/method.md.
"""
from .floorplan import random_floorplan
from .geometry import C_SOUND, Geometry
from .impedance import random_incidence_absorption, xi_from_absorption
from .maps import coarsen, load_ros_map, rasterize_segments
from .model import Model
from .paths import numba_available
from .presets import PARAMETERS, PRESETS
from .room import MicArray, Room
from .stream import Auralizer

__version__ = "0.1.0"

__all__ = ["Room", "MicArray", "Auralizer", "PRESETS", "PARAMETERS", "Geometry", "Model", "C_SOUND", "load_ros_map",
           "coarsen",
           "rasterize_segments", "random_floorplan", "random_incidence_absorption", "xi_from_absorption",
           "numba_available", "__version__"]
