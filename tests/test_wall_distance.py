import numpy as np
import pytest


def _brute_force(grid, mask, array_edge_is_wall):
    """Min Euclidean distance (physical units) from each inside voxel centre to an outside one."""
    spacing = np.array([grid.dy, grid.dx, grid.dz if grid.is_3d else 1.0])
    outside = ~mask
    if array_edge_is_wall:
        pad = ((1, 1), (1, 1), (1, 1) if grid.is_3d else (0, 0))
        outside = np.pad(outside, pad, constant_values=True)
        offset = np.array([1, 1, 1 if grid.is_3d else 0])
    else:
        offset = np.zeros(3, dtype=int)
    outside_points = (np.argwhere(outside) - offset) * spacing
    result = np.zeros(mask.shape)
    for point in np.argwhere(mask):
        result[tuple(point)] = np.sqrt(((outside_points - point * spacing) ** 2).sum(axis=1)).min()
    return result


@pytest.mark.parametrize("array_edge_is_wall", [False, True])
def test_wall_distance_matches_brute_force_on_anisotropic_grid(array_edge_is_wall):
    from utilities.grid import Grid
    from utilities.wall_distance import wall_distance

    grid = Grid(0.7, 9, 1.3, 8, 2.0, 6)
    rng = np.random.default_rng(0)
    mask = rng.random(grid.shape) < 0.8
    mask[0, :, :] = True  # some of the mask runs into the array edge
    result = wall_distance(grid, mask, array_edge_is_wall=array_edge_is_wall)
    assert result.shape == grid.shape
    assert np.allclose(result, _brute_force(grid, mask, array_edge_is_wall), rtol=1e-12)
    assert np.all(result[mask] > 0) and np.all(result[~mask] == 0.0)


def test_wall_distance_across_a_channel():
    # A channel 5 voxels across in y, open at the array edges in x and z.
    from utilities.grid import Grid
    from utilities.wall_distance import wall_distance

    grid = Grid(1.0, 6, 0.5, 9, 1.0, 4)
    mask = np.zeros(grid.shape, dtype=bool)
    mask[2:7] = True
    result = wall_distance(grid, mask)
    assert np.allclose(result[2:7], np.array([1, 2, 3, 2, 1])[:, None, None] * 0.5)


def test_wall_distance_2d_and_per_frame():
    from utilities.grid import Grid
    from utilities.wall_distance import wall_distance

    grid = Grid(1.0, 10, 2.0, 7)
    rng = np.random.default_rng(1)
    masks = rng.random((3,) + grid.shape) < 0.75
    result = wall_distance(grid, masks)
    assert result.shape == masks.shape
    for t in range(3):
        assert np.allclose(result[t], _brute_force(grid, masks[t], False), rtol=1e-12)
    bare = wall_distance(grid, masks[0, :, :, 0])  # a bare (ny, nx) mask on a 2D grid
    assert np.array_equal(bare, result[0])
    edged = wall_distance(grid, masks[0], array_edge_is_wall=True)
    assert np.allclose(edged, _brute_force(grid, masks[0], True), rtol=1e-12)


def test_wall_distance_needs_a_wall():
    from utilities.grid import Grid
    from utilities.wall_distance import wall_distance

    grid = Grid(1.0, 5, 1.0, 5, 1.0, 5)
    full = np.ones(grid.shape, dtype=bool)
    with pytest.raises(ValueError):
        wall_distance(grid, full)
    distance = wall_distance(grid, full, array_edge_is_wall=True)
    assert distance[2, 2, 2] == 3.0 and distance[0, 0, 0] == 1.0
    with pytest.raises(ValueError):
        wall_distance(grid, np.ones((2, 4, 5, 5), dtype=bool))  # wrong per-frame shape
