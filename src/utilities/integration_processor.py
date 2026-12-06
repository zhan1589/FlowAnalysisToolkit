import warnings
from abc import ABC, abstractmethod

import numpy as np
from scipy import ndimage

from utilities.grid import Grid, normalize_mask


class MaskPiecesDroppedWarning(UserWarning):
    """Some separate pieces of the mask held no reference point and were left out."""


class IntegrationProcessor(ABC):
    """
    Reconstructs a scalar field on a masked Grid from its gradient components.

    Setup:
        - Build a `Grid` with the desired spacing and extent, and a `mask`
          (grid-shaped, or None for all-True) selecting the valid domain.
        - Provide `ref_points`, a list of (j, i, k) grid indices whose field
          values are known ((j, i) also works on a 2D grid; k = 0). At least one is required to pin down the
          integration constant (otherwise the reconstructed field is only
          defined up to an arbitrary additive constant); their mask value
          must be True.
        - A concrete subclass builds its sparse operators once at
          construction. Call `solve(gradient_x, gradient_y, gradient_z,
          ref_values)` as many times as needed (e.g. once per gradient
          snapshot/frame) to reconstruct the field for different inputs on
          the same grid.
        - `solve(..., weights=...)` optionally weights the gradient values,
          one weight per value (see `LeastSquaresIntegrationProcessor`).
          Only the least-squares formulation supports it; the others raise.

    Separate pieces: the gradient only links face neighbours, so each
    face-connected piece of the mask is its own integration problem, and a
    piece without a reference point has no defined level (it used to come
    out at an arbitrary offset, or make splu fail as exactly singular).
    Such pieces are left out of the domain with a `MaskPiecesDroppedWarning`:
    `self.mask` keeps only the pieces holding a reference point,
    `self.dropped_mask` holds the rest, and `solve()` returns 0 there, as
    outside the mask. Add a reference point in a piece to keep it.

    Several reference points in one piece: their values rarely agree
    exactly with the integrated gradient, and the formulations differ there
    (review item I2, documented rather than changed). Least squares adds each
    point as one more equation of weight 1, so it spreads the disagreement
    and matches none exactly. Poisson pins each point exactly and bends the
    field around it instead. E.g. a zero gradient on a 20x20 grid with two
    points at 0 and 1: least squares gives a flat 0.27 to 0.73, Poisson
    exactly 0 and 1. With a single point per piece both match it exactly.

    This class is abstract: it holds the setup/validation and the
    "scatter solved values back onto the grid" logic shared by every
    formulation. Subclasses (e.g. `LeastSquaresIntegrationProcessor` in
    `least_squares_integration_processor.py`) implement `_build_operators()`
    and `_solve_vector()` to define how the field is actually reconstructed.
    """

    METHODS = ("lsqr", "splu")

    def __init__(self, grid: Grid, mask, ref_points: list, method: str = "lsqr"):
        # How the formulation's linear system is solved; checked here for every subclass (review
        # item I4). Set before _build_operators, which may factorize for "splu".
        if method not in self.METHODS:
            raise ValueError(f"Invalid method {method!r}. Must be one of {self.METHODS}.")
        self.method = method
        self.grid = grid
        self.mask = normalize_mask(grid, mask)

        # The reference points are (j, i, k) grid indices; on a 2D grid a bare (j, i) gets k = 0,
        # as normalize_mask accepts a bare (ny, nx) mask (review item I3). Their mask value must
        # be True.
        self.ref_points = [self._normalize_ref_point(point) for point in ref_points]
        if len(self.ref_points) == 0:
            raise ValueError(
                "At least one reference point is required for integration."
            )
        for j_ref, i_ref, k_ref in self.ref_points:
            if not self.mask[j_ref, i_ref, k_ref]:
                raise ValueError(
                    f"Reference point ({j_ref}, {i_ref}, {k_ref}) must be within the valid mask."
                )

        self.mask, self.dropped_mask = self._keep_pinned_pieces(self.mask)

        # Indexing the field.
        self.index_map = np.full(self.grid.shape, -1, dtype=int)
        j, i, k = np.where(self.mask == True)
        self.index_tuple = (j, i, k)
        self.npts = len(j)
        self.index_c = np.arange(self.npts)
        self.index_map[j, i, k] = self.index_c

        self._build_operators()

    def _normalize_ref_point(self, point):
        """
        A reference point as a (j, i, k) tuple of ints inside the grid; (j, i)
        is accepted on a 2D grid. The checks match ReferencePoint's: whole
        indices, 0 <= index < size. A negative index used to be counted from
        the end by numpy, pinning a voxel the caller may not have meant, and
        one past the grid gave numpy's IndexError (review item I3).
        """
        original = tuple(point)
        point = original
        if len(point) == 2 and not self.grid.is_3d:
            point = point + (0,)
        if len(point) != 3:
            expected = "(j, i, k)" if self.grid.is_3d else "(j, i) or (j, i, k)"
            raise ValueError(f"Reference point {original} must be {expected} grid indices.")
        array = np.asarray(point)
        if not (np.issubdtype(array.dtype, np.integer)
                or (np.issubdtype(array.dtype, np.floating) and np.all(array == np.round(array)))):
            raise ValueError(f"Reference point {original} must be whole grid indices.")
        if np.any(array < 0) or np.any(array >= np.asarray(self.grid.shape)):
            raise ValueError(f"Reference point {original} is outside the grid {self.grid.shape}.")
        return tuple(int(c) for c in array)

    def _keep_pinned_pieces(self, mask):
        """
        Split ``mask`` into the face-connected pieces holding a reference point (kept) and the
        rest (dropped, with a warning). Face connectivity is ``ndimage.label``'s default, and the
        only coupling the difference operators have.
        """
        labels, count = ndimage.label(mask)
        dropped = np.zeros_like(mask)
        if count <= 1:
            return mask, dropped
        pinned = {int(labels[tuple(point)]) for point in self.ref_points}
        if len(pinned) == count:
            return mask, dropped
        keep = np.isin(labels, sorted(pinned))
        dropped = mask & ~keep
        n_dropped = count - len(pinned)
        warnings.warn(
            f"{n_dropped} of the mask's {count} separate pieces ({int(dropped.sum())} voxels) hold "
            f"no reference point, so their level can't be fixed. They are left out and come out as "
            f"0, like voxels outside the mask; add a reference point in a piece to keep it.",
            MaskPiecesDroppedWarning,
            stacklevel=4,
        )
        return keep, dropped

    @abstractmethod
    def _build_operators(self):
        """Build whatever sparse operator(s) this formulation needs."""

    @abstractmethod
    def _solve_vector(self, gradient_x, gradient_y, gradient_z, ref_values, weights=None):
        """Solve for and return the reconstructed field as a length-`npts` vector."""

    def solve(self, gradient_x, gradient_y, gradient_z=None, ref_values: list = None, weights=None):
        """
        Reconstruct the field from its gradient components (each grid.shape;
        a bare (ny, nx) also works on a 2D grid, and gradient_z is unused
        there) and `ref_values`, one value per reference point. Returns a
        grid.shape array, 0 outside the mask. Inputs are checked with
        ValueError, not assert, so the checks survive `python -O` (review
        item I3).
        """
        gradient_x = self._check_gradient("gradient_x", gradient_x)
        gradient_y = self._check_gradient("gradient_y", gradient_y)
        if self.grid.is_3d:
            if gradient_z is None:
                raise ValueError("gradient_z is required on a 3D grid.")
            gradient_z = self._check_gradient("gradient_z", gradient_z)
        if ref_values is None:
            raise ValueError(
                f"ref_values is required: one value per reference point ({len(self.ref_points)})."
            )
        if len(ref_values) != len(self.ref_points):
            raise ValueError(
                f"ref_values has {len(ref_values)} values for {len(self.ref_points)} reference "
                f"points."
            )

        integrated_vector = self._solve_vector(
            gradient_x, gradient_y, gradient_z, ref_values, weights=weights
        )

        # Map the integrated values back to the 3D grid. The exterior points will be set to 0.
        j, i, k = self.index_tuple
        integrated_field = np.zeros(self.grid.shape, dtype=np.float64)
        integrated_field[j, i, k] = integrated_vector
        return integrated_field

    def _check_gradient(self, name, gradient):
        """`gradient` as a grid.shape array; a bare (ny, nx) gets nz = 1 on a 2D grid."""
        gradient = np.asarray(gradient)
        if not self.grid.is_3d and gradient.shape == (self.grid.ny, self.grid.nx):
            return gradient[..., np.newaxis]
        if gradient.shape != self.grid.shape:
            accepted = f"{self.grid.shape}" + (
                "" if self.grid.is_3d else f" or {(self.grid.ny, self.grid.nx)}"
            )
            raise ValueError(f"{name} has shape {gradient.shape}; expected {accepted}.")
        return gradient
