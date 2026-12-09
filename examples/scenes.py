"""Scenes shared by the examples and the benchmark.

Random sources and arrays come from Room.random_source and Room.random_points.
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
SRC_Z, MIC_Z = 1.4, 0.2         # source and microphone heights (m) of the validation scenes


def outdir():
    os.makedirs(OUT, exist_ok=True)
    return OUT


def corner_grid():
    """12 m x 12 m room (cell 0.2 m) whose quadrant x, y >= 6.2 m is solid: one convex corner at (6.2, 6.2)."""
    occ = np.ones((62, 62), np.uint8)
    occ[1:61, 1:61] = 0
    occ[31:61, 31:61] = 1
    return occ


def door_grid():
    """12 m x 12 m room split by a 0.2 m wall at y = 6.0 .. 6.2 m with a 1.0 m door at x = 5.6 .. 6.6 m."""
    occ = np.ones((62, 62), np.uint8)
    occ[1:61, 1:61] = 0
    occ[30, 1:28] = 1
    occ[30, 33:61] = 1
    return occ
