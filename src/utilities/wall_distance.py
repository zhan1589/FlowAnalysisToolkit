"""
Distance from each voxel of a masked domain (e.g. a vessel lumen) to its wall, e.g. to build
pressure-gradient weights that trust the centre more than the near-wall voxels:

    d = wall_distance(grid, mask)
    P = solve_pressure_field(..., mask=mask, weights=d**2)
"""

import numpy as np
from scipy import ndimage

from utilities.grid import Grid, normalize_mask


def wall_distance(grid: Grid, mask, array_edge_is_wall=False):
    """
    For every voxel inside `mask`, the distance (in the units of the grid spacing) from its
    centre to the centre of the nearest voxel outside the mask; 0 outside the mask.

    The wall itself lies somewhere between the last voxel inside and the first outside, so a
    voxel next to the wall gets one spacing (along that axis), not 0, and every value inside the
    mask is > 0: the distances, or any positive power of them, can be passed as weights directly.
    Spacing is taken into account (dy, dx, dz from `grid`), so the distance is Euclidean in
    physical units on anisotropic grids.

    mask: grid.shape (a bare (ny, nx) is accepted on a 2D grid), or (nt,) + grid.shape for one
        mask per frame (each frame's distance uses only that frame's mask).
    array_edge_is_wall: whether the edge of the array counts as wall. False (default): only
        voxels outside the mask do, so where the mask runs into the array edge (a vessel cut by
        the field of view) the domain is open there. True: the array is treated as surrounded
        by voxels outside the mask.

    Returns float64 distances shaped like `mask` (grid-shaped for a static mask).
    Raises ValueError if a frame's mask has no wall at all (no voxel outside it and an open
    array edge), since the distance is then undefined.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 4:
        if mask.shape[1:] != grid.shape:
            raise ValueError(
                f"A per-frame mask must be (nt,) + {grid.shape}; got {mask.shape}."
            )
        return np.stack([_frame_wall_distance(grid, m, array_edge_is_wall) for m in mask])
    return _frame_wall_distance(grid, normalize_mask(grid, mask), array_edge_is_wall)


def _frame_wall_distance(grid, mask, array_edge_is_wall):
    # On a 2D grid (nz = 1) all voxels share k = 0, so the z sampling never enters a distance.
    sampling = (grid.dy, grid.dx, grid.dz if grid.is_3d else 1.0)
    if array_edge_is_wall:
        padded = np.pad(mask, 1, constant_values=False)
        if not grid.is_3d:
            padded = padded[:, :, 1:-1]  # no wall above/below a 2D slice
        distance = ndimage.distance_transform_edt(padded, sampling=sampling)
        distance = distance[1:-1, 1:-1, 1:-1] if grid.is_3d else distance[1:-1, 1:-1, :]
    else:
        if mask.all():
            raise ValueError(
                "The mask covers the whole array, so there is no wall; pass "
                "array_edge_is_wall=True to measure the distance to the array edge."
            )
        distance = ndimage.distance_transform_edt(mask, sampling=sampling)
    distance[~mask] = 0.0
    return distance
