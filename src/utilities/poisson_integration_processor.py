import numpy as np
import scipy.sparse as sp

from utilities.integration_processor import IntegrationProcessor
from utilities.sparse_solvers import lsqr_solve, splu_symmetric


class PoissonIntegrationProcessor(IntegrationProcessor):
    """
    Reconstructs the field by solving the discrete pressure Poisson equation
    (PPE): a Laplacian operator over the masked grid, with the RHS built as
    the discrete divergence of the supplied gradient field and Dirichlet rows
    substituted at `ref_points`.

    `method` ("lsqr" or "splu", checked by IntegrationProcessor): "lsqr"
    solves the Laplacian system iteratively on every solve(); "splu"
    factorizes it once at construction and reuses the factorization.
    """

    def _build_axis(self, axis, spacing, j, i, k, index_c):
        """
        Build this axis's contribution to the Laplacian operator and this
        axis's gradient-mapping operator. axis: 0 -> y (north), 1 -> x (east),
        2 -> z (upper). The grid spacing scaling is included in the mapping,
        so the laplacian operator is essentially unscaled by spacing^2.

        The three `valid` masks below partition all points disjointly (every
        point falls into exactly one case for this axis), so every row is
        only ever written once here — plain assignment is used throughout
        rather than +=, since scipy sparse doesn't support adding a scalar to
        a fancy-indexed sparse selection.
        """
        forward_coords = [j, i, k]
        forward_coords[axis] = forward_coords[axis] + 1
        backward_coords = [j, i, k]
        backward_coords[axis] = backward_coords[axis] - 1
        index_forward = self.extended_index_map[tuple(forward_coords)]
        index_backward = self.extended_index_map[tuple(backward_coords)]

        laplacian = sp.lil_matrix((self.npts, self.npts), dtype=np.float64)
        map_grad = sp.lil_matrix((self.npts, self.npts), dtype=np.float64)

        # Find the mask where both neighbors along this axis are valid
        valid = (index_forward >= 0) & (index_backward >= 0)
        laplacian[index_c[valid], index_c[valid]] = -2.0
        laplacian[index_c[valid], index_forward[valid]] = 1.0
        laplacian[index_c[valid], index_backward[valid]] = 1.0
        map_grad[index_c[valid], index_forward[valid]] = 0.5 * spacing
        map_grad[index_c[valid], index_backward[valid]] = -0.5 * spacing
        # Find the point where the backward neighbor is invalid (boundary point)
        # The formula is changed to enforce the gradient instead of computing laplacian at the neighboring point.
        valid = (index_forward >= 0) & (index_backward < 0)
        laplacian[index_c[valid], index_c[valid]] = -1.0
        laplacian[index_c[valid], index_forward[valid]] = 1.0
        map_grad[index_c[valid], index_forward[valid]] = 0.5 * spacing
        map_grad[index_c[valid], index_c[valid]] = 0.5 * spacing
        # Find the point where the forward neighbor is invalid (boundary point)
        valid = (index_forward < 0) & (index_backward >= 0)
        laplacian[index_c[valid], index_c[valid]] = -1.0
        laplacian[index_c[valid], index_backward[valid]] = 1.0
        map_grad[index_c[valid], index_c[valid]] = -0.5 * spacing
        map_grad[index_c[valid], index_backward[valid]] = -0.5 * spacing

        return laplacian, map_grad

    def _build_operators(self):

        # Create extended index map for the grid for building the operators.
        self.extended_index_map = np.pad(
            self.index_map, pad_width=1, mode="constant", constant_values=-1
        )

        j, i, k = np.where(self.extended_index_map >= 0)
        index_c = self.extended_index_map[j, i, k]

        # x (east, axis=1)
        laplacian_x, self.map_grad_x = self._build_axis(1, self.grid.dx, j, i, k, index_c)
        # y (north, axis=0)
        laplacian_y, self.map_grad_y = self._build_axis(0, self.grid.dy, j, i, k, index_c)
        # Each axis's Laplacian contribution is summed (real sparse matrix
        # addition, not the unsupported scalar-add above) into the shared
        # operator, since a fully interior point's Laplacian is the sum of
        # its per-axis second-derivative contributions.
        self.laplacian_operator = (laplacian_x + laplacian_y).tolil()
        # z (upper, axis=2) only for 3D grids
        if self.grid.is_3d:
            laplacian_z, self.map_grad_z = self._build_axis(2, self.grid.dz, j, i, k, index_c)
            self.laplacian_operator = (self.laplacian_operator + laplacian_z).tolil()

        # Change the laplacian operator rows for the referenc points to enforce the integration constant.
        self.index_refs = []
        for j_ref, i_ref, k_ref in self.ref_points:
            idx_ref = self.index_map[j_ref, i_ref, k_ref]
            self.index_refs.append(idx_ref)
            self.laplacian_operator[idx_ref, :] = 0.0
            self.laplacian_operator[idx_ref, idx_ref] = 1.0
            self.map_grad_x[idx_ref, :] = 0.0
            self.map_grad_y[idx_ref, :] = 0.0
            if self.grid.is_3d:
                self.map_grad_z[idx_ref, :] = 0.0

        # Convert to csr format.
        self.laplacian_operator = self.laplacian_operator.tocsr()
        self.map_grad_x = self.map_grad_x.tocsr()
        self.map_grad_y = self.map_grad_y.tocsr()
        if self.grid.is_3d:
            self.map_grad_z = self.map_grad_z.tocsr()

        if self.method == "splu":
            # Pre-factor the laplacian operator for direct solve. It is symmetric apart from the
            # one-sided boundary rows and identity reference rows, so allow pivoting.
            self.lu = splu_symmetric(self.laplacian_operator, diag_pivot_thresh=0.01)

    def _solve_vector(self, gradient_x, gradient_y, gradient_z, ref_values, weights=None):
        if weights is not None:
            raise ValueError(
                "PoissonIntegrationProcessor doesn't support weights; "
                "use LeastSquaresIntegrationProcessor."
            )
        rhs = self.map_grad_x @ gradient_x[self.index_tuple]
        rhs += self.map_grad_y @ gradient_y[self.index_tuple]
        if self.grid.is_3d:
            rhs += self.map_grad_z @ gradient_z[self.index_tuple]
        for idx_ref, ref_value in zip(self.index_refs, ref_values):
            rhs[idx_ref] = ref_value

        if self.method == "lsqr":
            # Tight tolerances: the one-sided boundary rows make the Laplacian unsymmetric, and
            # lsqr works with its squared condition number. At scipy's default 1e-6 it reported
            # success on a 40^3 duct with errors of half the pressure range; at 1e-10 they are
            # ~1e-6 of it.
            solution = lsqr_solve(self.laplacian_operator, rhs, atol=1e-10, btol=1e-10,
                                  iter_lim=10 * self.npts, label="PoissonIntegrationProcessor")
        else:  # "splu"; IntegrationProcessor checked the method
            solution = self.lu.solve(rhs.astype(self.laplacian_operator.dtype))

        return solution
