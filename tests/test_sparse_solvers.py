import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from utilities.sparse_solvers import LsqrConvergenceWarning, lsqr_solve, splu_symmetric


def _system(n=50):
    # A 1D Laplacian-like tridiagonal system with a known solution.
    operator = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)).tocsr()
    solution = np.sin(np.linspace(0.0, 3.0, n))
    return operator, operator @ solution, solution


def test_converged_solve_returns_the_solution_without_warning():
    operator, rhs, solution = _system()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = lsqr_solve(operator, rhs, atol=1e-12, btol=1e-12, iter_lim=10 * len(rhs))
    assert np.allclose(result, solution, atol=1e-8)


def test_hitting_the_iteration_limit_warns_with_the_label():
    operator, rhs, _ = _system()
    with pytest.warns(LsqrConvergenceWarning, match="my solver: .*iteration limit"):
        lsqr_solve(operator, rhs, atol=1e-12, btol=1e-12, iter_lim=3, label="my solver")


def test_processor_lsqr_warns_when_it_cannot_converge(monkeypatch):
    # The processors route lsqr through lsqr_solve: forcing a tiny iteration limit must warn.
    import utilities.sparse_solvers as solvers
    from utilities.grid import Grid
    from utilities.poisson_integration_processor import PoissonIntegrationProcessor

    original = solvers.scipy.sparse.linalg.lsqr

    def capped(*args, **kwargs):
        kwargs["iter_lim"] = 2
        return original(*args, **kwargs)

    monkeypatch.setattr(solvers.scipy.sparse.linalg, "lsqr", capped)
    grid = Grid(1.0, 8, 1.0, 8)
    x = np.broadcast_to(np.arange(8.0)[None, :, None], grid.shape)
    processor = PoissonIntegrationProcessor(grid, None, [(0, 0, 0)], method="lsqr")
    with pytest.warns(LsqrConvergenceWarning, match="PoissonIntegrationProcessor"):
        processor.solve(2 * x, np.zeros(grid.shape), None, ref_values=[0.0])


def _duct_processors():
    # A masked 3D duct, so the systems have boundary rows like the real ones.
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.poisson_integration_processor import PoissonIntegrationProcessor

    grid = Grid(1.0, 14, 1.0, 12, 1.0, 10)
    y, x = np.meshgrid(np.arange(12.0) - 5.5, np.arange(14.0) - 6.5, indexing="ij")
    mask = np.repeat(((x / 6.0) ** 2 + (y / 5.0) ** 2 <= 1.0)[..., None], 10, axis=2)
    ref = [(6, 7, 0)]
    least_squares = LeastSquaresIntegrationProcessor(grid, mask, ref, method="lsqr")
    poisson = PoissonIntegrationProcessor(grid, mask, ref, method="lsqr")
    return least_squares, poisson


@pytest.mark.parametrize("system", ["normal", "weighted normal", "poisson"])
def test_splu_symmetric_matches_the_default_ordering_with_fewer_nonzeros(system):
    # Review item P1: same solution as splu's default COLAMD ordering, with smaller factors.
    least_squares, poisson = _duct_processors()
    A = least_squares.diff_operator
    if system == "normal":
        matrix, thresh = A.T @ A, 0.0
    elif system == "weighted normal":
        weights = np.random.default_rng(1).uniform(0.01, 10.0, A.shape[0])
        matrix, thresh = A.T @ sp.diags(weights) @ A, 0.0
    else:
        matrix, thresh = poisson.laplacian_operator, 0.01
    matrix = sp.csc_matrix(matrix)
    rhs = np.random.default_rng(0).standard_normal(matrix.shape[0])

    default = sp.linalg.splu(matrix)
    symmetric = splu_symmetric(matrix, diag_pivot_thresh=thresh)
    expected = default.solve(rhs)
    assert np.allclose(symmetric.solve(rhs), expected, rtol=0.0, atol=1e-9 * np.abs(expected).max())
    assert symmetric.L.nnz + symmetric.U.nnz < default.L.nnz + default.U.nnz


def test_splu_symmetric_is_used_by_the_splu_methods(monkeypatch):
    # Every splu factorization in the toolkit goes through splu_symmetric.
    import utilities.divergence_error as divergence_error
    import utilities.least_squares_integration_processor as lsq
    import utilities.poisson_integration_processor as poisson_module
    from utilities.grid import Grid

    calls = []
    original = sp.linalg.splu

    def recording(matrix, **kwargs):
        calls.append(kwargs)
        return original(sp.csc_matrix(matrix))

    for module in (lsq, poisson_module, divergence_error):
        monkeypatch.setattr(module, "splu_symmetric", recording)
    monkeypatch.setattr(sp.linalg, "splu", None)  # any direct call would fail

    grid = Grid(1.0, 6, 1.0, 5, 1.0, 4)
    zeros = np.zeros(grid.shape)
    lsq.LeastSquaresIntegrationProcessor(grid, None, [(0, 0, 0)], method="splu").solve(
        zeros, zeros, zeros, ref_values=[0.0])
    lsq.LeastSquaresIntegrationProcessor(grid, None, [(0, 0, 0)], method="splu").solve(
        zeros, zeros, zeros, ref_values=[0.0], weights=np.ones(grid.shape))
    poisson_module.PoissonIntegrationProcessor(grid, None, [(0, 0, 0)], method="splu")
    divergence_error.DivergenceErrorEstimator(grid, None, method="splu").estimate(zeros, zeros, zeros)
    assert calls == [{}, {}, {"diag_pivot_thresh": 0.01}, {}]
