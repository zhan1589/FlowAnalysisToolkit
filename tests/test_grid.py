import numpy as np
import pytest


def test_grid_2d_geometry():
    from utilities.grid import Grid

    grid = Grid(0.5, 4, 0.25, 6)

    assert not grid.is_3d
    assert (grid.nx, grid.ny, grid.nz) == (4, 6, 1)
    assert (grid.dx, grid.dy, grid.dz) == (0.5, 0.25, 0.0)
    assert grid.invdx == pytest.approx(1.0 / 0.5)
    assert grid.invdy == pytest.approx(1.0 / 0.25)
    assert grid.invdz == 0.0
    assert grid.shape == (6, 4, 1)


def test_grid_3d_geometry():
    from utilities.grid import Grid

    grid = Grid(0.5, 4, 0.25, 6, dz=0.1, nz=3)

    assert grid.is_3d
    assert (grid.nx, grid.ny, grid.nz) == (4, 6, 3)
    assert (grid.dx, grid.dy, grid.dz) == (0.5, 0.25, 0.1)
    assert grid.invdx == pytest.approx(1.0 / 0.5)
    assert grid.invdy == pytest.approx(1.0 / 0.25)
    assert grid.invdz == pytest.approx(1.0 / 0.1)
    assert grid.shape == (6, 4, 3)


@pytest.mark.parametrize("kwargs, message", [
    (dict(dz=0.5), "got dz but not nz"),
    (dict(nz=3), "got nz but not dz"),
])
def test_grid_rejects_only_one_of_dz_and_nz(kwargs, message):
    # Either used to build a 2D grid silently (review item I3).
    from utilities.grid import Grid

    with pytest.raises(ValueError, match=message):
        Grid(0.5, 4, 0.25, 6, **kwargs)


def test_normalize_mask_default_is_all_true():
    from utilities.grid import Grid, normalize_mask

    grid = Grid(1.0, 4, 1.0, 5, dz=1.0, nz=3)
    mask = normalize_mask(grid, None)

    assert mask.shape == grid.shape
    assert mask.dtype == bool
    assert np.all(mask)


def test_normalize_mask_2d_accepts_bare_and_grid_shaped():
    from utilities.grid import Grid, normalize_mask

    grid = Grid(1.0, 4, 1.0, 5)

    # Bare (ny, nx) mask, embedded into the canonical (ny, nx, 1) shape.
    bare = np.zeros((5, 4), dtype=bool)
    bare[0, 0] = True
    normalized_bare = normalize_mask(grid, bare)
    assert normalized_bare.shape == (5, 4, 1)
    assert normalized_bare[0, 0, 0]

    # Already grid-shaped (ny, nx, 1) mask, passed through unchanged.
    grid_shaped = np.zeros((5, 4, 1), dtype=bool)
    grid_shaped[1, 2, 0] = True
    normalized_grid_shaped = normalize_mask(grid, grid_shaped)
    assert normalized_grid_shaped.shape == (5, 4, 1)
    assert normalized_grid_shaped[1, 2, 0]


def test_normalize_mask_3d_requires_grid_shape():
    from utilities.grid import Grid, normalize_mask

    grid = Grid(1.0, 4, 1.0, 5, dz=1.0, nz=3)
    mask = np.zeros((5, 4, 3), dtype=bool)
    mask[0, 0, 0] = True

    normalized = normalize_mask(grid, mask)
    assert normalized.shape == (5, 4, 3)
    assert normalized[0, 0, 0]


def test_normalize_mask_rejects_mismatched_shape_2d():
    from utilities.grid import Grid, normalize_mask

    grid = Grid(1.0, 4, 1.0, 5)
    with pytest.raises(ValueError):
        normalize_mask(grid, np.zeros((5, 5), dtype=bool))


def test_normalize_mask_rejects_mismatched_shape_3d():
    from utilities.grid import Grid, normalize_mask

    grid = Grid(1.0, 4, 1.0, 5, dz=1.0, nz=3)
    # A bare 2D (ny, nx) mask isn't accepted for a 3D grid -- only a 2D grid
    # gets that convenience, since a 3D grid's mask can vary along z too.
    with pytest.raises(ValueError):
        normalize_mask(grid, np.zeros((5, 4), dtype=bool))
