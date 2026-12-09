"""The part of the Isaac Sim bridge that runs without Isaac Sim.

The grid from the free cells of the occupancy-map generator (diffractroom.isaac.grid_from_cells). The bridge itself is
checked inside Isaac Sim by examples/isaac_door.py.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
from diffractroom.isaac import grid_from_cells  # noqa: E402
from scenes import door_grid  # noqa: E402


def centres_of(free, lo, cell):
    i, j = np.nonzero(free)
    return np.stack([lo[0] + (j + 0.5) * cell, lo[1] + (i + 0.5) * cell], 1)


def test_door_grid_from_cells():
    # the generator's view: door_grid inside a margin of two cells, free space outside the outer wall
    occ = door_grid()
    big = np.zeros((occ.shape[0] + 4, occ.shape[1] + 4), np.uint8)
    big[2:-2, 2:-2] = occ
    lo = np.array([-0.4, -0.4])
    pts = centres_of(big == 0, lo, 0.2) + 1e-6           # float32 noise of the positions
    got, origin = grid_from_cells(pts, lo, (big.shape[1], big.shape[0]), 0.2, seed=(3.1, 3.1))
    assert np.array_equal(got, occ)
    assert np.allclose(origin, (0.0, 0.0))


def test_corner_contact_is_closed():
    free = np.zeros((7, 7), bool)
    free[1:3, 1:3] = True            # room A
    free[3:6, 3:6] = True            # room B, touching A only at a corner
    got, origin = grid_from_cells(centres_of(free, (0.0, 0.0), 1.0), (0.0, 0.0), (7, 7), 1.0, seed=(1.5, 1.5))
    assert (got == 0).sum() == 4     # room A alone
    assert np.allclose(origin, (0.0, 0.0))


def test_errors():
    free = np.zeros((5, 5), bool)
    free[1:4, 1:4] = True
    pts = centres_of(free, (0.0, 0.0), 1.0)
    with pytest.raises(RuntimeError):
        grid_from_cells(pts + 0.3, (0.0, 0.0), (5, 5), 1.0, seed=(2.5, 2.5))
    with pytest.raises(ValueError):
        grid_from_cells(pts, (0.0, 0.0), (5, 5), 1.0, seed=(0.5, 0.5))
