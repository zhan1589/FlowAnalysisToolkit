import numpy as np
import scipy.sparse as sp

from utilities.integration_processor import IntegrationProcessor
from utilities.sparse_solvers import lsqr_solve, splu_symmetric


class LeastSquaresIntegrationProcessor(IntegrationProcessor):
    """
    Reconstructs the field by solving the overdetermined sparse system built
    from finite differences between neighboring grid points, in a
    least-squares sense.

    Choosing `method`:
        - "lsqr" (default): iterative least-squares solve, redone from scratch
          on every `solve()` call. No factorization is cached, so it scales
          well in memory even on large 3D grids. Prefer this if `solve()` is
          called rarely, or the grid is large enough that the "splu" factors
          would consume excessive memory.
        - "splu": factorizes the normal equations once (on the first
          unweighted `solve()`, so weighted-only use never builds it), and
          each `solve()` call after that is just a fast triangular solve. Much
          cheaper for repeated calls on the same grid, but the one-time
          factorization can suffer significant fill-in (and be slow/memory
          heavy) on large 3D grids, and squaring the system via normal
          equations makes it slightly less numerically robust than "lsqr".

    Weights (`solve(..., weights=...)`):
        Optional, one weight per gradient value, larger = more trusted. Give
        either a single `grid.shape` array used for every component, or a
        tuple `(weights_x, weights_y[, weights_z])` of `grid.shape` arrays (a
        bare `(ny, nx)` array is accepted on a 2D grid). Only values inside
        the mask are used; they must be finite and > 0 (exclude voxels with
        the mask instead). Each face equation uses its component's gradient
        at two voxels, so its weight is the harmonic mean of those two
        voxels' weights: for inverse-variance weights (1/sigma^2) of
        independent errors, that is the inverse variance of their average,
        up to a constant. Face weights are then divided by their mean, so
        only relative weights matter (`c * w` gives the same result as `w`)
        and the reference-point rows keep weight 1. All-ones weights give
        the unweighted result. With "splu" the weighted system is factorized
        on the first solve with new weights and reused while the weights stay
        the same. With "lsqr" it is solved to tighter tolerances than the
        unweighted system, since a wide weight range worsens conditioning.

    Everything is float64: the normal equations square the condition number,
    and in float32 that cost about 1e-3 of the pressure range on a RACLETTE
    aorta.
    """

    def _build_operators(self):
        """
        Build the sparse linear operators for integration.
        The operators include the difference operator that connects the points to their neighbors,
        and the corresponding mapping operator to map the gradient to the difference between the point and its neighbor.
        The operators for mapping the reference points are also built to set the integration constant.
        """

        def _build_axis(axis, spacing):
            """
            Helper function to build the operators for a specific axis.
            The axis is specified as 0 for y (north), 1 for x (east), and 2 for z (upper).
            """
            # axis: 0 -> y (north), 1 -> x (east), 2 -> z (upper)
            slic_curr = [slice(None), slice(None), slice(None)]
            slic_next = [slice(None), slice(None), slice(None)]
            slic_curr[axis] = slice(None, -1)
            slic_next[axis] = slice(1, None)

            mask_axis = (
                self.mask[tuple(slic_curr)] & self.mask[tuple(slic_next)]
            )
            j_a, i_a, k_a = np.where(mask_axis == True)
            npts_a = len(j_a)
            row_index = np.arange(npts_a)

            point_index = self.index_map[j_a, i_a, k_a]
            neigh_coords = [j_a.copy(), i_a.copy(), k_a.copy()]
            neigh_coords[axis] = neigh_coords[axis] + 1
            neigh_index = self.index_map[tuple(neigh_coords)]

            diff = sp.lil_matrix((npts_a, self.npts), dtype=np.float64)
            diff[row_index, neigh_index] = 1.0
            diff[row_index, point_index] = -1.0

            mapping = sp.lil_matrix((npts_a, self.npts), dtype=np.float64)
            mapping[row_index, neigh_index] = 0.5 * spacing
            mapping[row_index, point_index] = 0.5 * spacing

            return diff.tocsr(), mapping.tocsr(), mask_axis, (point_index, neigh_index)

        # The (point, neighbour) vector indices of each axis's faces, in row order, for weighting.
        self._face_index_pairs = []
        # x (east, axis=1)
        self.diff_x, self.mapping_x, self.mask_x, pairs = _build_axis(1, self.grid.dx)
        self._face_index_pairs.append(pairs)
        # y (north, axis=0)
        self.diff_y, self.mapping_y, self.mask_y, pairs = _build_axis(0, self.grid.dy)
        self._face_index_pairs.append(pairs)
        # z (upper, axis=2) only for 3D grids
        if self.grid.is_3d:
            self.diff_z, self.mapping_z, self.mask_z, pairs = _build_axis(2, self.grid.dz)
            self._face_index_pairs.append(pairs)
        self._weighted_lu = None
        self._weighted_lu_weights = None

        # Build the operators for the reference points. Essentially identity mapping to enforce the integration constant.
        npts_ref = len(self.ref_points)
        mapping_ref = sp.lil_matrix((npts_ref, self.npts), dtype=np.float64)
        for idx, (j_ref, i_ref, k_ref) in enumerate(self.ref_points):
            mapping_ref[idx, self.index_map[j_ref, i_ref, k_ref]] = 1.0
        self.mapping_ref = mapping_ref.tocsr()

        # Build the final operators for integration. The difference operators are stacked together, and the mapping operators are stacked together.
        operator_blocks = [self.diff_x, self.diff_y]
        if self.grid.is_3d:
            operator_blocks.append(self.diff_z)
        operator_blocks.append(self.mapping_ref)
        self.diff_operator = sp.vstack(operator_blocks)
        # "splu": the unweighted normal equations are factorized on the first unweighted solve.
        self._lu = None

    def _face_weights(self, weights):
        """
        Turn per-gradient-value `weights` (see the class docstring) into one
        weight per face row of `diff_operator`, normalised to mean 1.
        """
        n_components = 3 if self.grid.is_3d else 2
        if isinstance(weights, (list, tuple)):
            if len(weights) != n_components:
                raise ValueError(
                    f"weights has {len(weights)} components; this grid needs {n_components}."
                )
            components = list(weights)
        else:
            components = [weights] * n_components

        blocks = []
        for name, component, (point_index, neigh_index) in zip(
            "xyz", components, self._face_index_pairs
        ):
            component = np.asarray(component, dtype=np.float64)
            if not self.grid.is_3d and component.shape == self.grid.shape[:2]:
                component = component[..., np.newaxis]
            if component.shape != self.grid.shape:
                raise ValueError(
                    f"weights_{name} has shape {component.shape}; expected {self.grid.shape}."
                )
            values = component[self.index_tuple]
            if not (np.all(np.isfinite(values)) and np.all(values > 0)):
                raise ValueError(
                    f"weights_{name} must be finite and > 0 inside the mask; "
                    "exclude voxels with the mask instead of a zero weight."
                )
            w_point = values[point_index]
            w_neigh = values[neigh_index]
            blocks.append(2.0 * w_point * w_neigh / (w_point + w_neigh))

        face_weights = np.concatenate(blocks)
        if face_weights.size:
            face_weights /= face_weights.mean()
        return face_weights

    def _rhs(self, gradient_x, gradient_y, gradient_z, ref_values):
        """The right-hand side: one block per row block of diff_operator, in the same order."""
        j, i, k = self.index_tuple
        as_vector = lambda g: np.asarray(g, dtype=np.float64)[j, i, k]
        rhs_blocks = [self.mapping_x @ as_vector(gradient_x), self.mapping_y @ as_vector(gradient_y)]
        if self.grid.is_3d:
            rhs_blocks.append(self.mapping_z @ as_vector(gradient_z))
        rhs_blocks.append(np.asarray(ref_values, dtype=np.float64))
        return np.concatenate(rhs_blocks)

    def _solve_weighted(self, gradient_x, gradient_y, gradient_z, ref_values, weights):
        face_weights = self._face_weights(weights)
        row_weights = np.concatenate([face_weights, np.ones(len(self.ref_points))])
        rhs = self._rhs(gradient_x, gradient_y, gradient_z, ref_values)
        operator = self.diff_operator

        if self.method == "lsqr":
            # Tighter than the unweighted solve: a wide weight range worsens the conditioning,
            # and lsqr stops early at loose tolerances. The same conditioning can need more than
            # scipy's default 2n iterations (a 16x16 test case with 1e-3 weights needs 534 > 512).
            row_scale = np.sqrt(row_weights)
            scaled_operator = sp.diags(row_scale) @ operator
            return lsqr_solve(scaled_operator, row_scale * rhs, atol=1e-10, btol=1e-10,
                              iter_lim=10 * operator.shape[1],
                              label="LeastSquaresIntegrationProcessor (weighted)")

        if self._weighted_lu is None or not np.array_equal(face_weights, self._weighted_lu_weights):
            normal_matrix = (operator.T @ sp.diags(row_weights) @ operator).tocsc()
            self._weighted_lu = splu_symmetric(normal_matrix)
            self._weighted_lu_weights = face_weights
        return self._weighted_lu.solve(operator.T @ (row_weights * rhs))

    def _solve_vector(self, gradient_x, gradient_y, gradient_z, ref_values, weights=None):
        if weights is not None:
            return self._solve_weighted(gradient_x, gradient_y, gradient_z, ref_values, weights)
        rhs = self._rhs(gradient_x, gradient_y, gradient_z, ref_values)

        # Solve the overdetermined sparse system in a least-squares sense.
        if self.method == "lsqr":
            return lsqr_solve(self.diff_operator, rhs, atol=1e-6, btol=1e-6,
                              label="LeastSquaresIntegrationProcessor")
        else:
            if self._lu is None:
                # Factorize once so repeated solves only need a cheap triangular solve.
                normal_matrix = (self.diff_operator.T @ self.diff_operator).tocsc()
                self._lu = splu_symmetric(normal_matrix)
            return self._lu.solve(self.diff_operator.T @ rhs)
