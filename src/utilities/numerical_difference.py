import numpy as np

from utilities.constants import SpatialDimension
from utilities.grid import Grid, normalize_mask
from utilities.linear_operators import LinearOperatorFactory


def first_derivative_soc(data, mask, spacing, axis):
    """
    Computes the first derivative of `data` along `axis` directly from the
    dense `data`/`mask` arrays (no Grid or sparse operator involved).

    At each point where `mask` is True: if both neighbors along `axis` are
    within bounds and valid (True in `mask`), a second-order central
    difference is used; if only one side is valid, a first-order one-sided
    difference is used on that side; if neither is valid, the derivative is 0.
    Points where `mask` is False are also 0.

    Parameters:
    data: array shaped like mask, containing the field values.
    mask: boolean array, True where data is valid.
    spacing: grid spacing along `axis`.
    axis (int): the array axis along which to differentiate (e.g. 0 for y,
        1 for x, 2 for z, matching this codebase's (ny, nx, nz) convention).

    Returns:
    numpy.ndarray: derivative values, shaped like `data`/`mask`.
    """
    inv = 1.0 / spacing

    # Work along axis 0, so the neighbor shifts below are plain slices.
    data = np.asarray(data, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    data = np.moveaxis(data, axis, 0)
    mask = np.moveaxis(mask, axis, 0)
    n = data.shape[0]

    data_ex = np.zeros((n + 2,) + data.shape[1:], dtype=data.dtype)
    data_ex[1:-1] = data
    mask_ex = np.zeros((n + 2,) + mask.shape[1:], dtype=bool)
    mask_ex[1:-1] = mask

    forward_data = data_ex[2:]
    backward_data = data_ex[:-2]
    forward_valid = mask_ex[2:]
    backward_valid = mask_ex[:-2]

    result = np.zeros_like(data, dtype=np.float64)

    both_valid = mask & forward_valid & backward_valid
    result[both_valid] = (forward_data[both_valid] - backward_data[both_valid]) * 0.5 * inv

    forward_only = mask & forward_valid & ~backward_valid
    result[forward_only] = (forward_data[forward_only] - data[forward_only]) * inv

    backward_only = mask & backward_valid & ~forward_valid
    result[backward_only] = (data[backward_only] - backward_data[backward_only]) * inv

    return np.moveaxis(result, 0, axis)


def second_derivative_soc(data, mask, spacing, axis):
    """
    Computes the second derivative of `data` along `axis` directly from the
    dense `data`/`mask` arrays (no Grid or sparse operator involved).

    At each point where `mask` is True: if both neighbors along `axis` are
    within bounds and valid (True in `mask`), a second-order central
    difference is used; if only one side is valid but its next-nearest
    neighbor on that same side is also valid, a one-sided three-point
    difference is used (only first-order accurate, exact for constant/
    linear/quadratic fields); otherwise the derivative is 0. Points where
    `mask` is False are also 0.

    Parameters:
    data: array shaped like mask, containing the field values.
    mask: boolean array, True where data is valid.
    spacing: grid spacing along `axis`.
    axis (int): the array axis along which to differentiate (e.g. 0 for y,
        1 for x, 2 for z, matching this codebase's (ny, nx, nz) convention).

    Returns:
    numpy.ndarray: derivative values, shaped like `data`/`mask`.
    """
    inv2 = 1.0 / spacing**2

    # Work along axis 0, so the neighbor shifts below are plain slices.
    data = np.asarray(data, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    data = np.moveaxis(data, axis, 0)
    mask = np.moveaxis(mask, axis, 0)
    n = data.shape[0]

    data_ex = np.zeros((n + 4,) + data.shape[1:], dtype=data.dtype)
    data_ex[2:-2] = data
    mask_ex = np.zeros((n + 4,) + mask.shape[1:], dtype=bool)
    mask_ex[2:-2] = mask

    forward_data = data_ex[3:-1]
    backward_data = data_ex[1:-3]
    forward2_data = data_ex[4:]
    backward2_data = data_ex[:-4]
    forward_valid = mask_ex[3:-1]
    backward_valid = mask_ex[1:-3]
    forward2_valid = mask_ex[4:]
    backward2_valid = mask_ex[:-4]

    result = np.zeros_like(data, dtype=np.float64)

    both_valid = mask & forward_valid & backward_valid
    result[both_valid] = (
        forward_data[both_valid] - 2.0 * data[both_valid] + backward_data[both_valid]
    ) * inv2

    forward_only = mask & ~backward_valid & forward_valid & forward2_valid
    result[forward_only] = (
        data[forward_only] - 2.0 * forward_data[forward_only] + forward2_data[forward_only]
    ) * inv2

    backward_only = mask & ~forward_valid & backward_valid & backward2_valid
    result[backward_only] = (
        data[backward_only] - 2.0 * backward_data[backward_only] + backward2_data[backward_only]
    ) * inv2

    return np.moveaxis(result, 0, axis)


class LinearOperatorDifference:
    """
    Computes first- and second-derivative fields on a masked Grid using
    LinearOperatorFactory's sparse second-order-central-difference operators.

    Each dimension's operator is built lazily, on its first use, and cached
    for reuse — construct one instance per grid and call
    first_derivative()/second_derivative() as many times as needed (e.g. once
    per data snapshot).
    """

    def __init__(self, grid: Grid, mask):
        self.grid = grid
        self.mask = normalize_mask(grid, mask)
        self.operator_factory = LinearOperatorFactory(grid, self.mask)
        self._first_derivative_operators = {}
        self._second_derivative_operators = {}

    def first_derivative(self, field, dimension: SpatialDimension):
        """
        Computes the first derivative of `field` (an array shaped grid.shape)
        along `dimension`. Returns an array of the same shape, with exterior
        (masked-out) points set to 0.
        """
        if dimension not in self._first_derivative_operators:
            operator = self.operator_factory.build_first_derivative_soc(dimension)
            self._first_derivative_operators[dimension] = operator
        return self._apply(self._first_derivative_operators[dimension], field)

    def second_derivative(self, field, dimension: SpatialDimension):
        """
        Computes the second derivative of `field` (an array shaped grid.shape)
        along `dimension`. Returns an array of the same shape, with exterior
        (masked-out) points set to 0.
        """
        if dimension not in self._second_derivative_operators:
            operator = self.operator_factory.build_second_derivative_soc(dimension)
            self._second_derivative_operators[dimension] = operator
        return self._apply(self._second_derivative_operators[dimension], field)

    def _apply(self, operator, field):
        if field.shape != self.grid.shape:  # not assert: it would vanish under python -O (I3)
            raise ValueError(f"field has shape {field.shape}; expected {self.grid.shape}.")
        field_vector = field[self.mask]
        result_vector = operator.dot(field_vector)

        result = np.zeros(self.grid.shape, dtype=np.float64)
        result[self.mask] = result_vector
        return result
