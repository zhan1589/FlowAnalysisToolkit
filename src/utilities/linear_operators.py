import numpy as np
import scipy.sparse as sp

from utilities.constants import SpatialDimension, SpatialDirection
from utilities.grid import Grid, normalize_mask


class LinearOperatorFactory:
    """
    Factory class for creating sparse linear operators for finite difference calculations on a 3D grid.
    """

    def __init__(self, grid: Grid, mask):
        self.grid = grid
        self.mask = normalize_mask(grid, mask)
        # Create extended mask for handling boundary conditions. Padded by 2 cells
        # (rather than 1) on every side so that second-nearest-neighbor indices
        # (used by build_second_derivative_soc's one-sided stencil) can always be
        # looked up without going out of bounds.
        # The extended mask always has 3 dimensions, with the first dimension being 1 for 2D grids
        if self.grid.is_3d:
            self.mask_ex = np.zeros(
                (self.grid.ny + 4, self.grid.nx + 4, self.grid.nz + 4), dtype=bool
            )
            self.mask_ex[2:-2, 2:-2, 2:-2] = self.mask
        else:
            self.mask_ex = np.zeros((self.grid.ny + 4, self.grid.nx + 4, 1), dtype=bool)
            self.mask_ex[2:-2, 2:-2, 0] = self.mask[:, :, 0]

        # Create an index mapping from 3D grid points to 1D vector indices for the interior points
        # The exterior points have index of -1
        self.index_map = -np.ones(self.mask_ex.shape, dtype=int)
        j, i, k = np.where(self.mask_ex == True)
        self.npts = len(j)
        self.index_c = np.arange(self.npts)
        self.index_map[j, i, k] = self.index_c
        # Create the index arrays for the neighbors in each direction
        self.neighbor_indices = {}
        self.neighbor_indices[SpatialDirection.EAST] = self.index_map[j, i + 1, k]
        self.neighbor_indices[SpatialDirection.WEST] = self.index_map[j, i - 1, k]
        self.neighbor_indices[SpatialDirection.NORTH] = self.index_map[j + 1, i, k]
        self.neighbor_indices[SpatialDirection.SOUTH] = self.index_map[j - 1, i, k]
        if self.grid.is_3d:
            self.neighbor_indices[SpatialDirection.UPPER] = self.index_map[j, i, k + 1]
            self.neighbor_indices[SpatialDirection.LOWER] = self.index_map[j, i, k - 1]
        # Create the index arrays for the second-nearest neighbors in each direction,
        # used by build_second_derivative_soc's one-sided boundary stencil.
        self.second_neighbor_indices = {}
        self.second_neighbor_indices[SpatialDirection.EAST] = self.index_map[j, i + 2, k]
        self.second_neighbor_indices[SpatialDirection.WEST] = self.index_map[j, i - 2, k]
        self.second_neighbor_indices[SpatialDirection.NORTH] = self.index_map[j + 2, i, k]
        self.second_neighbor_indices[SpatialDirection.SOUTH] = self.index_map[j - 2, i, k]
        if self.grid.is_3d:
            self.second_neighbor_indices[SpatialDirection.UPPER] = self.index_map[j, i, k + 2]
            self.second_neighbor_indices[SpatialDirection.LOWER] = self.index_map[j, i, k - 2]

        # Per-dimension inverse spacing, keyed the same way as the direction lookups above.
        self.inv_spacing = {
            SpatialDimension.X: self.grid.invdx,
            SpatialDimension.Y: self.grid.invdy,
            SpatialDimension.Z: self.grid.invdz,
        }

    def build_first_derivative_soc(self, dimension: SpatialDimension):
        """
        Build a sparse matrix representing the second-order central difference first-derivative
        operator in the specified dimension (SpatialDimension.X, .Y, or .Z).
        The scheme uses central difference for interior points and forward/backward difference for boundary points.

        Parameters:
        dimension (SpatialDimension): The dimension in which to compute the first derivative.

        Returns:
        scipy.sparse.csr_matrix: The sparse first-derivative operator matrix.
        """
        if dimension == SpatialDimension.Z and not self.grid.is_3d:
            raise ValueError("Cannot build an operator in the z dimension for a 2D grid.")

        index_forward = self.neighbor_indices[dimension.get_forward()]
        index_backward = self.neighbor_indices[dimension.get_backward()]
        inv = self.inv_spacing[dimension]

        gradient = sp.lil_matrix((self.npts, self.npts), dtype=np.float64)
        # Use central difference for points where both forward and backward neighbors are valid
        valid = (index_forward != -1) & (index_backward != -1)
        gradient[self.index_c[valid], index_forward[valid]] = 0.5 * inv
        gradient[self.index_c[valid], index_backward[valid]] = -0.5 * inv
        # Use forward difference for points where only forward neighbor is valid (boundary points)
        valid = (index_forward != -1) & (index_backward == -1)
        gradient[self.index_c[valid], index_forward[valid]] = 1.0 * inv
        gradient[self.index_c[valid], self.index_c[valid]] = -1.0 * inv
        # Use backward difference for points where only backward neighbor is valid (boundary points)
        valid = (index_forward == -1) & (index_backward != -1)
        gradient[self.index_c[valid], self.index_c[valid]] = 1.0 * inv
        gradient[self.index_c[valid], index_backward[valid]] = -1.0 * inv
        return gradient.tocsr()

    def build_second_derivative_soc(self, dimension: SpatialDimension):
        """
        Build a sparse matrix representing the second-order central difference
        second-derivative operator in the specified dimension (SpatialDimension.X, .Y, or .Z).
        The scheme uses central difference for interior points and a one-sided
        three-point difference (using the next-nearest neighbor on the
        available side) for boundary points; this one-sided stencil is only
        first-order accurate (exact for constant/linear/quadratic fields).

        Parameters:
        dimension (SpatialDimension): The dimension in which to compute the second derivative.

        Returns:
        scipy.sparse.csr_matrix: The sparse second-derivative operator matrix.
        """
        if dimension == SpatialDimension.Z and not self.grid.is_3d:
            raise ValueError("Cannot build an operator in the z dimension for a 2D grid.")

        index_forward = self.neighbor_indices[dimension.get_forward()]
        index_backward = self.neighbor_indices[dimension.get_backward()]
        index_forward2 = self.second_neighbor_indices[dimension.get_forward()]
        index_backward2 = self.second_neighbor_indices[dimension.get_backward()]
        inv2 = self.inv_spacing[dimension] ** 2

        second_derivative = sp.lil_matrix((self.npts, self.npts), dtype=np.float64)
        # Use central difference for points where both neighbors are valid
        valid = (index_forward != -1) & (index_backward != -1)
        second_derivative[self.index_c[valid], index_forward[valid]] = 1.0 * inv2
        second_derivative[self.index_c[valid], self.index_c[valid]] = -2.0 * inv2
        second_derivative[self.index_c[valid], index_backward[valid]] = 1.0 * inv2
        # Use a forward one-sided difference where the backward neighbor is missing
        # but the next two forward neighbors are valid (boundary points)
        valid = (index_backward == -1) & (index_forward != -1) & (index_forward2 != -1)
        second_derivative[self.index_c[valid], self.index_c[valid]] = 1.0 * inv2
        second_derivative[self.index_c[valid], index_forward[valid]] = -2.0 * inv2
        second_derivative[self.index_c[valid], index_forward2[valid]] = 1.0 * inv2
        # Use a backward one-sided difference where the forward neighbor is missing
        # but the next two backward neighbors are valid (boundary points)
        valid = (index_forward == -1) & (index_backward != -1) & (index_backward2 != -1)
        second_derivative[self.index_c[valid], self.index_c[valid]] = 1.0 * inv2
        second_derivative[self.index_c[valid], index_backward[valid]] = -2.0 * inv2
        second_derivative[self.index_c[valid], index_backward2[valid]] = 1.0 * inv2
        return second_derivative.tocsr()
