import numpy as np
import pytest

from tests.test_utils import create_linear_field, create_quadratic_field
from utilities.constants import SpatialDimension


def test_first_order_linear_operator():
    from utilities.grid import Grid, normalize_mask
    from utilities.linear_operators import LinearOperatorFactory

    # Create a simple 3D grid
    dx = 1.0
    dy = 2.0
    dz = 3.0
    nx = 5
    ny = 5
    nz = 5
    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    # Create the linear operator factory
    lof = LinearOperatorFactory(grid, mask)

    # Test the operator on a linear field in x direction
    coef = {}
    coef[SpatialDimension.X] = 1.0
    coef[SpatialDimension.Y] = 2.0
    coef[SpatialDimension.Z] = 3.0
    field = create_linear_field(
        grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], coef[SpatialDimension.Z]
    )
    field_vector = field[
        mask
    ]  # Extract the interior points of the field as a vector

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:

        # Build the first derivative in the specified dimension
        dd = lof.build_first_derivative_soc(dimension)
        result = dd.dot(
            field_vector
        )  # Apply the operator to the interior points of the field
        expected = np.full_like(result, coef[dimension])
        assert np.allclose(
            result, expected
        ), f"First order central linear operator in {dimension} direction failed."


def test_second_order_linear_operator():
    from utilities.grid import Grid, normalize_mask
    from utilities.linear_operators import LinearOperatorFactory

    # Create a simple 3D grid
    dx = 1.0
    dy = 2.0
    dz = 3.0
    nx = 5
    ny = 5
    nz = 5
    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    lof = LinearOperatorFactory(grid, mask)

    # A quadratic field's second derivative is an exact constant, so both the
    # central-difference interior stencil and the one-sided boundary stencil
    # (which is only first-order accurate in general) should recover it exactly.
    coef = {}
    coef[SpatialDimension.X] = 1.0
    coef[SpatialDimension.Y] = 2.0
    coef[SpatialDimension.Z] = 3.0
    field = create_quadratic_field(
        grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], coef[SpatialDimension.Z]
    )
    field_vector = field[mask]

    for dimension in [SpatialDimension.X, SpatialDimension.Y, SpatialDimension.Z]:
        dd = lof.build_second_derivative_soc(dimension)
        result = dd.dot(field_vector)
        expected = np.full_like(result, 2.0 * coef[dimension])
        assert np.allclose(
            result, expected
        ), f"Second order linear operator in {dimension} direction failed."


def test_second_order_linear_operator_2d_nonsquare_grid():
    from utilities.grid import Grid, normalize_mask
    from utilities.linear_operators import LinearOperatorFactory

    # Regression test: a non-square 2D grid used to crash/misalign axes in
    # LinearOperatorFactory because a grid-shaped mask is always 3D-shaped
    # (ny, nx, 1).
    dx = 0.5
    dy = 0.25
    nx = 11
    ny = 6
    grid = Grid(dx, nx, dy, ny)
    mask = normalize_mask(grid, None)

    lof = LinearOperatorFactory(grid, mask)

    coef = {SpatialDimension.X: 2.0, SpatialDimension.Y: -1.5}
    field = create_quadratic_field(grid, coef[SpatialDimension.X], coef[SpatialDimension.Y], 0.0)
    field_vector = field[mask]

    for dimension in [SpatialDimension.X, SpatialDimension.Y]:
        dd = lof.build_second_derivative_soc(dimension)
        result = dd.dot(field_vector)
        expected = np.full_like(result, 2.0 * coef[dimension])
        assert np.allclose(
            result, expected
        ), f"Second order linear operator in {dimension} direction failed on a non-square 2D grid."

    with pytest.raises(ValueError):
        lof.build_second_derivative_soc(SpatialDimension.Z)
