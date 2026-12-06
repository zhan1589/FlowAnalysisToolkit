"""
Shared wrappers around the scipy sparse solvers.

- ``lsqr_solve`` warns when ``lsqr`` stops without converging. ``lsqr`` reports why it stopped
  only through its ``istop`` return value, so callers that keep just the solution
  (``lsqr(...)[0]``) silently use a result that may be far from converged.
- ``splu_symmetric`` factorizes a symmetric or nearly symmetric matrix with an ordering suited
  to it.
"""

import warnings

import numpy as np
import scipy.sparse.linalg

# lsqr's istop codes for "stopped without meeting the tolerances": 3 and 6 mean the condition-number
# estimate exceeded conlim (6: at machine precision), 7 means the iteration limit was reached.
_NOT_CONVERGED = {
    3: "the condition-number estimate exceeded conlim",
    6: "the condition-number estimate exceeded conlim (at machine precision)",
    7: "the iteration limit was reached",
}


class LsqrConvergenceWarning(RuntimeWarning):
    """``lsqr`` stopped before meeting its tolerances; the solution may be inaccurate."""


def lsqr_solve(operator, rhs, *, atol, btol, iter_lim=None, label="lsqr"):
    """
    Solve ``operator @ x ≈ rhs`` with ``lsqr`` and return ``x``.

    Warns with ``LsqrConvergenceWarning`` (naming ``label``, the iterations and the relative
    residual) when lsqr stops without meeting ``atol``/``btol``.
    """
    result = scipy.sparse.linalg.lsqr(operator, rhs, atol=atol, btol=btol, iter_lim=iter_lim)
    solution, istop, iterations, residual_norm = result[0], result[1], result[2], result[3]
    if istop in _NOT_CONVERGED:
        rhs_norm = float(np.linalg.norm(rhs))
        relative = residual_norm / rhs_norm if rhs_norm > 0 else residual_norm
        warnings.warn(
            f"{label}: lsqr stopped without converging after {iterations} iterations "
            f"({_NOT_CONVERGED[istop]}); relative residual {relative:.1e}. The result may be "
            f"inaccurate; method='splu' solves the system directly.",
            LsqrConvergenceWarning,
            stacklevel=3,
        )
    return solution


def splu_symmetric(matrix, diag_pivot_thresh=0.0):
    """
    ``splu`` for a symmetric or nearly symmetric matrix: the toolkit's normal matrices and
    ``D D^T`` (symmetric positive definite), and the Poisson Laplacian (symmetric apart from its
    one-sided boundary rows and identity reference rows).

    SuperLU's default COLAMD ordering is meant for unsymmetric matrices. A minimum-degree ordering
    on ``A^T + A`` with SuperLU's symmetric mode (pivots taken from the diagonal) halves the L+U
    nonzeros and is ~1.8-2.6x faster on these matrices (review item P1; n001 at 1 mm: 49 -> 25 M
    nonzeros for the normal matrix, 143 -> 74 M for ``D D^T``), with solutions equal to ~1e-11.

    ``diag_pivot_thresh=0.0`` never pivots off the diagonal, which suits SPD matrices. Pass a
    small positive value (e.g. 0.01) for one that isn't SPD, to allow pivoting off a diagonal
    entry that becomes small.
    """
    return scipy.sparse.linalg.splu(
        scipy.sparse.csc_matrix(matrix),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=diag_pivot_thresh,
        options=dict(SymmetricMode=True),
    )
