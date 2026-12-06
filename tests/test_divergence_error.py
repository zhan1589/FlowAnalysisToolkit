import numpy as np
import pytest
import scipy.linalg


def _ball_mask(grid, radius_squared):
    j, i, k = np.indices(grid.shape)
    centre = [(n - 1) / 2 for n in grid.shape]
    return (j - centre[0]) ** 2 + (i - centre[1]) ** 2 + (k - centre[2]) ** 2 <= radius_squared


def _moving_tube(grid, nt):
    """A per-frame mask covering only part of the grid, shifting by one voxel per frame."""
    masks = np.zeros((nt,) + grid.shape, dtype=bool)
    for t in range(nt):
        masks[t, 2 + t % 2 : 7 + t % 2, 3:9, 1:5] = True
    return masks


def _coordinates(grid):
    x = np.arange(grid.nx) * grid.dx
    y = np.arange(grid.ny) * grid.dy
    z = np.arange(grid.nz) * grid.dz
    return np.meshgrid(x, y, z, indexing="xy")


def _brute_force_weighted_rms(values, masks, sigma_space, sigma_time):
    """A loop port of the original weighted_standard_deviation_3D, with per-frame masks."""
    masks = np.broadcast_to(masks, values.shape)
    nt, ny, nx, nz = values.shape
    hs, ht = int(np.ceil(2 * sigma_space)), int(np.ceil(sigma_time))
    result = np.zeros_like(values)
    for t, j, i, k in zip(*np.nonzero(masks)):
        numerator = denominator = 0.0
        for tt in range(max(t - ht, 0), min(t + ht + 1, nt)):
            for jj in range(max(j - hs, 0), min(j + hs + 1, ny)):
                for ii in range(max(i - hs, 0), min(i + hs + 1, nx)):
                    for kk in range(max(k - hs, 0), min(k + hs + 1, nz)):
                        if not masks[tt, jj, ii, kk]:
                            continue
                        r2 = (jj - j) ** 2 + (ii - i) ** 2 + (kk - k) ** 2
                        w = np.exp(-0.5 * r2 / sigma_space**2)
                        if sigma_time > 0:
                            w *= np.exp(-0.5 * (tt - t) ** 2 / sigma_time**2)
                        numerator += w * values[tt, jj, ii, kk] ** 2
                        denominator += w
        result[t, j, i, k] = np.sqrt(numerator / denominator)
    return result


@pytest.mark.parametrize("method", ["splu", "lsqr"])
@pytest.mark.parametrize("case", ["box_3d", "ball_3d", "box_2d"])
def test_velocity_error_is_the_minimum_norm_solution(case, method):
    # eps must equal pinv(D) @ div exactly, including the full box, where D D^T is singular.
    from utilities.divergence_error import DivergenceErrorEstimator
    from utilities.grid import Grid

    if case == "box_3d":
        grid, mask = Grid(1.0, 5, 2.0, 4, 1.5, 3), None
    elif case == "ball_3d":
        grid = Grid(1.0, 7, 1.0, 7, 1.0, 6)
        mask = _ball_mask(grid, 8.0)
    else:
        grid, mask = Grid(1.0, 6, 0.5, 5), None

    rng = np.random.default_rng(0)
    components = [rng.standard_normal(grid.shape) for _ in range(3 if grid.is_3d else 2)]
    estimator = DivergenceErrorEstimator(grid, mask, method=method)
    errors, divergence = estimator.estimate(*components)
    assert len(errors) == len(components)

    D = estimator.divergence_operator.toarray()
    inside = estimator.index_tuple
    velocity = np.concatenate([c[inside] for c in components])
    assert np.allclose(divergence[inside], D @ velocity, atol=1e-12)
    # scipy's pinv cuts singular values below max(M, N)·eps·s_max. numpy's legacy rcond=1e-15
    # kept the full box's zero singular value on numpy 2.5 (~7e-15 there) and inverted it
    # (review item B10).
    expected = scipy.linalg.pinv(D) @ (D @ velocity)
    error = np.concatenate([e[inside] for e in errors])
    assert np.allclose(error, expected, atol=1e-9)
    assert np.allclose(D @ error, D @ velocity, atol=1e-9)
    for e in errors:
        assert np.all(e[~estimator.mask] == 0.0)


def test_velocity_error_of_divergence_free_linear_field_is_zero():
    from utilities.divergence_error import DivergenceErrorEstimator
    from utilities.grid import Grid

    grid = Grid(1.0, 7, 2.0, 7, 1.5, 6)
    mask = _ball_mask(grid, 9.0)
    X, Y, Z = _coordinates(grid)
    estimator = DivergenceErrorEstimator(grid, mask)
    errors, divergence = estimator.estimate(1.5 * X, -0.5 * Y, -1.0 * Z)
    assert np.allclose(divergence, 0.0, atol=1e-12)
    for e in errors:
        assert np.allclose(e, 0.0, atol=1e-12)


def test_estimator_rejects_bad_method():
    from utilities.divergence_error import DivergenceErrorEstimator
    from utilities.grid import Grid

    with pytest.raises(ValueError):
        DivergenceErrorEstimator(Grid(1.0, 4, 1.0, 4, 1.0, 4), None, method="cg")


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("sigmas", [(2.0, 1.0), (1.0, 0.0), (1.3, 1.7)])
def test_gaussian_weighted_rms_matches_brute_force(dynamic, sigmas):
    from utilities.divergence_error import gaussian_weighted_rms

    rng = np.random.default_rng(1)
    nt, shape = 4, (7, 8, 5)
    values = rng.standard_normal((nt,) + shape)
    if dynamic:
        masks = rng.random((nt,) + shape) < 0.6
    else:
        masks = rng.random(shape) < 0.6
    result = gaussian_weighted_rms(values, masks, *sigmas)
    expected = _brute_force_weighted_rms(values, masks, *sigmas)
    assert np.allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_gaussian_weighted_rms_2d():
    from utilities.divergence_error import gaussian_weighted_rms

    rng = np.random.default_rng(2)
    values = rng.standard_normal((3, 9, 6, 1))
    masks = rng.random(values.shape) < 0.7
    expected = _brute_force_weighted_rms(values, masks, 2.0, 1.0)
    assert np.allclose(gaussian_weighted_rms(values, masks), expected, rtol=1e-12, atol=1e-12)


def test_inverse_variance_weights_floor():
    from utilities.divergence_error import _inverse_variance_weights

    rng = np.random.default_rng(3)
    nt, shape = 3, (4, 5, 3)
    masks = rng.random((nt,) + shape) < 0.7
    sigmas = [rng.uniform(0.5, 2.0, (nt,) + shape) for _ in range(3)]
    sigmas[0][0][masks[0]] = 0.0  # frame 0: all of x has no error
    for s in sigmas:  # frame 2: no error at all
        s[2] = 0.0
    original = [s.copy() for s in sigmas]
    floor = 1e-2
    _inverse_variance_weights(sigmas, masks, True, floor)

    for t in range(nt):
        inside = masks[t]
        mean_variance = np.mean(np.concatenate([o[t][inside] ** 2 for o in original]))
        for w, o in zip(sigmas, original):
            assert np.all(w[t][~inside] == 0.0)
            if mean_variance == 0:
                assert np.all(w[t][inside] == 1.0)
            else:
                expected = 1.0 / np.maximum(o[t][inside] ** 2, floor * mean_variance)
                assert np.allclose(w[t][inside], expected)
                assert w[t][inside].max() <= 1.0 / (floor * mean_variance) * (1 + 1e-12)
    assert np.allclose(sigmas[0][0][masks[0]], sigmas[0][0][masks[0]].max())  # all capped


def test_uniform_flow_gives_uniform_weights():
    # No divergence at all: zero velocity and gradient error, all-ones weights.
    from utilities.divergence_error import divergence_error_weights
    from utilities.grid import Grid

    grid = Grid(1.0, 6, 1.0, 6, 1.0, 5)
    nt = 3
    mask = _ball_mask(grid, 6.0)
    U, V, W = (np.full((nt,) + grid.shape, value) for value in (0.3, -0.2, 0.5))
    estimate = divergence_error_weights(grid, U, V, 1e-3, 1.0, 0.1, W=W, mask=mask)
    for component in estimate.velocity_error + estimate.gradient_error + estimate.sigma:
        assert np.all(component == 0.0)
    for w in estimate.weights:
        assert np.all(w[:, mask] == 1.0)
        assert np.all(w[:, ~mask] == 0.0)


@pytest.mark.parametrize("solver_method", ["splu", "lsqr"])
def test_builder_matches_manual_full_grid_pipeline(solver_method):
    # The builder works on the mask's bounding box and evaluates the gradient error on 3-frame
    # windows; it must match the plain pipeline on the full grid and the whole series.
    from utilities.divergence_error import (
        DivergenceErrorEstimator,
        DivergenceWeightingSpecs,
        _inverse_variance_weights,
        divergence_error_weights,
        gaussian_weighted_rms,
    )
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(1.0, 12, 2.0, 11, 3.0, 7)
    nt, dt, nu, rho = 4, 0.05, 1e-3, 1.0
    rng = np.random.default_rng(4)
    U, V, W = (rng.standard_normal((nt,) + grid.shape) for _ in range(3))
    masks = _moving_tube(grid, nt)
    specs = DivergenceWeightingSpecs(sigma_space=1.5, sigma_time=1.0, variance_floor=1e-3)

    estimate = divergence_error_weights(
        grid, U, V, nu, rho, dt, W=W, mask=masks, solver_method=solver_method, specs=specs
    )

    velocity_error = [np.zeros_like(U) for _ in range(3)]
    divergence = np.zeros_like(U)
    for t in range(nt):
        estimator = DivergenceErrorEstimator(grid, masks[t], method=solver_method)
        errors, divergence[t] = estimator.estimate(U[t], V[t], W[t])
        for store, e in zip(velocity_error, errors):
            store[t] = e
    evaluator = PressureGradientEvaluator(grid, None, nu, rho, dt)
    measured = evaluator.evaluate(U, V, W, masks=masks)
    corrected = evaluator.evaluate(
        U - velocity_error[0], V - velocity_error[1], W - velocity_error[2], masks=masks
    )
    gradient_error = [np.where(masks, a - b, 0.0) for a, b in zip(measured, corrected)]
    sigma = [gaussian_weighted_rms(g, masks, 1.5, 1.0) for g in gradient_error]
    weights = [s.copy() for s in sigma]
    _inverse_variance_weights(weights, masks, True, 1e-3)

    tolerance = dict(rtol=1e-8, atol=1e-10)
    assert np.allclose(estimate.divergence, divergence, **tolerance)
    for name, expected in [
        ("velocity_error", velocity_error),
        ("gradient_error", gradient_error),
        ("sigma", sigma),
        ("weights", weights),
    ]:
        got = getattr(estimate, name)
        assert len(got) == 3
        for g, e in zip(got, expected):
            assert g.shape == U.shape
            assert np.allclose(g, e, **tolerance), name
    for w in estimate.weights:
        assert np.all(np.isfinite(w[masks])) and np.all(w[masks] > 0)


def test_builder_2d_static_mask():
    from utilities.divergence_error import divergence_error_weights
    from utilities.grid import Grid

    grid = Grid(1.0, 10, 1.0, 9)
    nt = 3
    rng = np.random.default_rng(5)
    U, V = (rng.standard_normal((nt,) + grid.shape) for _ in range(2))
    mask = np.zeros(grid.shape, dtype=bool)
    mask[1:8, 2:9] = True
    estimate = divergence_error_weights(grid, U, V, 1e-3, 1.0, 0.1, mask=mask)
    assert len(estimate.weights) == 2
    for w in estimate.weights:
        assert w.shape == U.shape
        assert np.all(w[:, mask] > 0) and np.all(w[:, ~mask] == 0.0)


def test_builder_2d_accepts_bare_shapes():
    # Bare (nt, ny, nx) velocity and per-frame mask on a 2D grid; results keep nz = 1 (review I3).
    from utilities.divergence_error import divergence_error_weights
    from utilities.grid import Grid

    grid = Grid(1.0, 10, 1.0, 9)
    nt = 3
    rng = np.random.default_rng(6)
    U, V = (rng.standard_normal((nt,) + grid.shape) for _ in range(2))
    mask = np.zeros((nt,) + grid.shape, dtype=bool)
    for t in range(nt):
        mask[t, 1:8, 2 + t:8 + t] = True
    expected = divergence_error_weights(grid, U, V, 1e-3, 1.0, 0.1, mask=mask)
    got = divergence_error_weights(grid, U[..., 0], V[..., 0], 1e-3, 1.0, 0.1, mask=mask[..., 0])
    for a, b in zip(got.weights + got.sigma + (got.divergence,), expected.weights + expected.sigma + (expected.divergence,)):
        assert a.shape == U.shape
        assert np.array_equal(a, b)


@pytest.mark.parametrize("solver_method", ["lsqr", "splu"])
def test_solve_with_divergence_weights_matches_builder_weights(solver_method):
    from utilities.divergence_error import DivergenceWeightingSpecs, divergence_error_weights
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 12, 2.0, 11, 3.0, 7)
    nt, dt, nu, rho = 4, 0.05, 1e-3, 1.0
    rng = np.random.default_rng(6)
    U, V, W = (rng.standard_normal((nt,) + grid.shape) for _ in range(3))
    masks = _moving_tube(grid, nt)
    from utilities.reference_point import ReferencePoint

    args = (grid, U, V, nu, rho, dt, ReferencePoint((4, 5, 2), 0.0))
    kwargs = dict(W=W, mask=masks, solver_method=solver_method)

    for weights, specs in [
        ("divergence", None),
        (DivergenceWeightingSpecs(sigma_space=1.0), DivergenceWeightingSpecs(sigma_space=1.0)),
    ]:
        built = divergence_error_weights(
            grid, U, V, nu, rho, dt, W=W, mask=masks, solver_method=solver_method, specs=specs
        )
        P = solve_pressure_field(*args, weights=weights, **kwargs)
        P_built = solve_pressure_field(*args, weights=built.weights, **kwargs)
        assert np.allclose(P, P_built, rtol=1e-8, atol=1e-8)
        assert np.all(P[~masks] == 0.0)
    unweighted = solve_pressure_field(*args, **kwargs)
    assert not np.allclose(P, unweighted)


def test_divergence_weights_help_where_noise_is_uneven():
    # A steady divergence-free flow with closed-form pressure, plus velocity noise 10x larger in
    # the x < middle half. Weighting by the divergence error should protect the clean half.
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 16, 1.0, 16, 1.0, 12)
    nt, dt, nu, rho = 5, 0.1, 1e-3, 1.0
    cx, cy = 1.0, 2.0
    cz = -(cx + cy)
    X, Y, Z = _coordinates(grid)
    P_true = -0.5 * rho * (cx**2 * X**2 + cy**2 * Y**2 + cz**2 * Z**2)
    clean = X >= X.mean()
    level = np.where(clean, 1.0, 10.0) * 0.02 * abs(cz) * Z.max()
    rng = np.random.default_rng(1)
    U, V, W = (
        np.stack([field] * nt) + level * rng.standard_normal((nt,) + grid.shape)
        for field in (cx * X, cy * Y, cz * Z)
    )
    from utilities.reference_point import ReferencePoint

    ref = (8, 14, 6)  # in the clean half

    def clean_rmse(weights):
        P = solve_pressure_field(
            grid, U, V, nu, rho, dt, ReferencePoint(ref, P_true[ref]), W=W, solver_method="splu",
            weights=weights,
        )
        return np.mean([np.sqrt(np.mean((P[t] - P_true)[clean] ** 2)) for t in range(nt)])

    # Measured: 18.9 unweighted vs 12.5 weighted (ratio 1.51); assert with margin.
    assert clean_rmse(None) > 1.25 * clean_rmse("divergence")


def test_divergence_weights_validation():
    from utilities.divergence_error import DivergenceWeightingSpecs, divergence_error_weights
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 5, 1.0, 5, dz=1.0, nz=5)
    nt = 3
    field = np.zeros((nt,) + grid.shape)
    from utilities.reference_point import ReferencePoint

    args = (grid, field, field, 1e-3, 1.0, 0.05, ReferencePoint((2, 2, 2), 0.0))
    with pytest.raises(ValueError):
        solve_pressure_field(*args, W=field, weights="wall_distance")
    with pytest.raises(ValueError):
        solve_pressure_field(*args, W=field, integration_method="poisson", weights="divergence")
    for bad in [dict(sigma_space=0.0), dict(sigma_time=-1.0), dict(variance_floor=0.0)]:
        with pytest.raises(ValueError):
            DivergenceWeightingSpecs(**bad)
    with pytest.raises(ValueError):
        divergence_error_weights(grid, field, field, 1e-3, 1.0, 0.05)  # no W on a 3D grid
    for V, W, name in [(field[:2], field, "V"), (field, field[..., :2], "W")]:  # review I5
        with pytest.raises(ValueError, match=f"{name} has shape"):
            divergence_error_weights(grid, field, V, 1e-3, 1.0, 0.05, W=W)
    with pytest.raises(ValueError):
        divergence_error_weights(grid, field, field, 1e-3, 1.0, 0.05, W=field,
                                 mask=np.zeros(grid.shape, dtype=bool))
