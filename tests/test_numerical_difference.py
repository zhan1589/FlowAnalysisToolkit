import numpy as np
import pytest

from tests.test_utils import create_linear_field, create_quadratic_field
from utilities.constants import SpatialDimension


def test_first_derivative():
    from utilities.grid import Grid, normalize_mask
    from utilities.numerical_difference import LinearOperatorDifference

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    nd = LinearOperatorDifference(grid, mask)

    coef = {
        SpatialDimension.X: 1.0,
        SpatialDimension.Y: 2.0,
        SpatialDimension.Z: 3.0,
    }
    field = create_linear_field(
        grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], coef[SpatialDimension.Z]
    )

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        result = nd.first_derivative(field, dimension)
        assert np.allclose(
            result[mask], coef[dimension]
        ), f"First derivative in {dimension} failed."
        assert np.all(
            result[~mask] == 0.0
        ), f"First derivative in {dimension} should be zero outside the mask."


def test_second_derivative():
    from utilities.grid import Grid, normalize_mask
    from utilities.numerical_difference import LinearOperatorDifference

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    nd = LinearOperatorDifference(grid, mask)

    # A quadratic field's second derivative is an exact constant, recovered
    # exactly by both the central-difference interior stencil and the
    # one-sided boundary stencil.
    coef = {
        SpatialDimension.X: 1.0,
        SpatialDimension.Y: 2.0,
        SpatialDimension.Z: 3.0,
    }
    field = create_quadratic_field(
        grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], coef[SpatialDimension.Z]
    )

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        result = nd.second_derivative(field, dimension)
        assert np.allclose(
            result[mask], 2.0 * coef[dimension]
        ), f"Second derivative in {dimension} failed."
        assert np.all(
            result[~mask] == 0.0
        ), f"Second derivative in {dimension} should be zero outside the mask."


def test_z_dimension_unavailable_on_2d_grid():
    from utilities.grid import Grid, normalize_mask
    from utilities.numerical_difference import LinearOperatorDifference

    dx, dy = 1.0, 2.0
    nx, ny = 7, 5
    grid = Grid(dx, nx, dy, ny)

    nd = LinearOperatorDifference(grid, normalize_mask(grid, None))
    field = np.zeros(grid.shape, dtype=np.float32)

    with pytest.raises(ValueError):
        nd.first_derivative(field, SpatialDimension.Z)
    with pytest.raises(ValueError):
        nd.second_derivative(field, SpatialDimension.Z)


# axis, matching this codebase's (ny, nx, nz) convention: 0 -> y, 1 -> x, 2 -> z
_AXIS_BY_DIMENSION = {
    SpatialDimension.X: 1,
    SpatialDimension.Y: 0,
    SpatialDimension.Z: 2,
}


def test_first_derivative_soc_linear_field():
    from utilities.grid import Grid, normalize_mask
    from utilities.numerical_difference import first_derivative_soc

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    coef = {
        SpatialDimension.X: 1.0,
        SpatialDimension.Y: 2.0,
        SpatialDimension.Z: 3.0,
    }
    field = create_linear_field(
        grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], coef[SpatialDimension.Z]
    )
    spacing = {SpatialDimension.X: dx, SpatialDimension.Y: dy, SpatialDimension.Z: dz}

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        axis = _AXIS_BY_DIMENSION[dimension]
        result = first_derivative_soc(field, mask, spacing[dimension], axis)
        assert np.allclose(
            result[mask], coef[dimension]
        ), f"first_derivative_soc along axis {axis} failed."
        assert np.all(
            result[~mask] == 0.0
        ), f"first_derivative_soc along axis {axis} should be zero outside the mask."


def test_first_derivative_soc_matches_sparse_operator_on_irregular_mask():
    from utilities.grid import Grid
    from utilities.numerical_difference import LinearOperatorDifference, first_derivative_soc

    dx, dy, dz = 0.1, 0.2, 0.3
    nx, ny, nz = 9, 7, 5

    mask = np.ones((ny, nx, nz), dtype=bool)
    mask[0, 0, 0] = False  # corner
    mask[3, 4, 2] = False  # interior hole

    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)
    nd = LinearOperatorDifference(grid, mask)

    field = create_linear_field(grid, 1.0, 2.0, 3.0)
    spacing = {SpatialDimension.X: dx, SpatialDimension.Y: dy, SpatialDimension.Z: dz}

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        axis = _AXIS_BY_DIMENSION[dimension]
        dense = first_derivative_soc(field, mask, spacing[dimension], axis)
        sparse = nd.first_derivative(field, dimension)
        assert np.allclose(
            dense, sparse
        ), f"first_derivative_soc should match LinearOperatorDifference.first_derivative along axis {axis}."


def test_first_derivative_soc_isolated_point_is_zero():
    from utilities.numerical_difference import first_derivative_soc

    # A masked-True point flanked by masked-False neighbors on both sides
    # along axis 1 has no valid neighbor to difference against.
    mask = np.ones((1, 5, 1), dtype=bool)
    mask[0, 1, 0] = False
    mask[0, 3, 0] = False
    data = np.arange(5, dtype=np.float64).reshape(1, 5, 1)

    result = first_derivative_soc(data, mask, 1.0, 1)
    assert result[0, 2, 0] == 0.0
    assert np.all(result[~mask] == 0.0)


def test_second_derivative_soc_quadratic_field():
    from utilities.grid import Grid, normalize_mask
    from utilities.numerical_difference import second_derivative_soc

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    # A quadratic field's second derivative is an exact constant, recovered
    # exactly by both the central-difference interior stencil and the
    # one-sided boundary stencil on a fully valid mask.
    coef = {
        SpatialDimension.X: 1.0,
        SpatialDimension.Y: 2.0,
        SpatialDimension.Z: 3.0,
    }
    field = create_quadratic_field(
        grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], coef[SpatialDimension.Z]
    )
    spacing = {SpatialDimension.X: dx, SpatialDimension.Y: dy, SpatialDimension.Z: dz}

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        axis = _AXIS_BY_DIMENSION[dimension]
        result = second_derivative_soc(field, mask, spacing[dimension], axis)
        assert np.allclose(
            result[mask], 2.0 * coef[dimension]
        ), f"second_derivative_soc along axis {axis} failed."
        assert np.all(
            result[~mask] == 0.0
        ), f"second_derivative_soc along axis {axis} should be zero outside the mask."


def test_second_derivative_soc_matches_sparse_operator_on_irregular_mask():
    from utilities.grid import Grid
    from utilities.numerical_difference import LinearOperatorDifference, second_derivative_soc

    dx, dy, dz = 0.1, 0.2, 0.3
    nx, ny, nz = 9, 7, 5

    mask = np.ones((ny, nx, nz), dtype=bool)
    mask[0, 0, 0] = False  # corner
    mask[3, 4, 2] = False  # interior hole, close to a z-boundary

    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)
    nd = LinearOperatorDifference(grid, mask)

    field = create_quadratic_field(grid, 1.0, 2.0, 3.0)
    spacing = {SpatialDimension.X: dx, SpatialDimension.Y: dy, SpatialDimension.Z: dz}

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        axis = _AXIS_BY_DIMENSION[dimension]
        dense = second_derivative_soc(field, mask, spacing[dimension], axis)
        sparse = nd.second_derivative(field, dimension)
        assert np.allclose(
            dense, sparse
        ), f"second_derivative_soc should match LinearOperatorDifference.second_derivative along axis {axis}."


def test_second_derivative_soc_isolated_point_is_zero():
    from utilities.numerical_difference import second_derivative_soc

    # A masked-True point flanked by masked-False neighbors on both sides
    # along axis 1 has no valid one-sided stencil to fall back on either.
    mask = np.ones((1, 5, 1), dtype=bool)
    mask[0, 1, 0] = False
    mask[0, 3, 0] = False
    data = (np.arange(5, dtype=np.float64) ** 2).reshape(1, 5, 1)

    result = second_derivative_soc(data, mask, 1.0, 1)
    assert result[0, 2, 0] == 0.0
    assert np.all(result[~mask] == 0.0)


def test_linear_operator_difference_checks_the_field_shape():
    # ValueError, not assert, so the check survives python -O (review item I3).
    from utilities.grid import Grid
    from utilities.numerical_difference import LinearOperatorDifference

    grid = Grid(1.0, 5, 1.0, 4, dz=1.0, nz=3)
    with pytest.raises(ValueError, match=r"field has shape \(4, 5\)"):
        LinearOperatorDifference(grid, None).first_derivative(np.zeros((4, 5)), SpatialDimension.X)
