import numpy as np
import pytest

from utilities.reference_point import ReferencePoint


def _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz):
    """
    A steady (time-invariant) velocity field linear in its own axis only
    (U = cx*x, V = cy*y, W = cz*z) has an exactly known pressure field via the
    momentum equation: since dU/dt = 0, d^2U/dx^2 = 0 (and cross-terms are 0
    since each component only depends on its own axis), the only surviving
    term is the advection term, giving dP/dx = -rho*cx^2*x (and analogously
    for y, z) -- so P = -0.5*rho*(cx^2*x^2 + cy^2*y^2 + cz^2*z^2) + const.
    """
    x = np.arange(grid.nx) * grid.dx
    y = np.arange(grid.ny) * grid.dy
    z = np.arange(grid.nz) * grid.dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="xy")

    U = np.stack([cx * X] * nt)
    V = np.stack([cy * Y] * nt)
    W = np.stack([cz * Z] * nt) if grid.is_3d else None
    return X, Y, Z, U, V, W


@pytest.mark.parametrize("integration_method", ["least_squares", "poisson"])
@pytest.mark.parametrize("solver_method", ["lsqr", "splu"])
def test_solve_pressure_field_exact_closed_form_3d(integration_method, solver_method):
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy, cz = 1.0, 2.0, 3.0

    grid = Grid(dx, nx, dy, ny, dz, nz)
    X, Y, Z, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz)

    P_true = -0.5 * rho * (cx**2 * X**2 + cy**2 * Y**2 + cz**2 * Z**2)
    reference = ReferencePoint((0, 0, 0), P_true[0, 0, 0])

    P = solve_pressure_field(
        grid,
        U,
        V,
        nu,
        rho,
        dt,
        reference,
        W=W,
        integration_method=integration_method,
        solver_method=solver_method,
    )

    assert P.shape == U.shape
    for t in range(nt):
        assert np.allclose(P[t], P_true, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("integration_method", ["least_squares", "poisson"])
@pytest.mark.parametrize("solver_method", ["lsqr", "splu"])
def test_solve_pressure_field_exact_closed_form_2d(integration_method, solver_method):
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    dx, dy = 1.0, 2.0
    nx, ny = 5, 4
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy = 1.0, 2.0

    grid = Grid(dx, nx, dy, ny)
    X, Y, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, 0.0)

    P_true = -0.5 * rho * (cx**2 * X**2 + cy**2 * Y**2)
    reference = ReferencePoint((0, 1, 0), P_true[0, 1, 0])

    P = solve_pressure_field(
        grid,
        U,
        V,
        nu,
        rho,
        dt,
        reference,
        integration_method=integration_method,
        solver_method=solver_method,
    )

    assert P.shape == U.shape == (nt,) + grid.shape
    for t in range(nt):
        assert np.allclose(P[t], P_true, atol=1e-2, rtol=1e-2)


def test_solve_pressure_field_rejects_invalid_integration_method():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 5, 1.0, 5, dz=1.0, nz=5)
    field = np.zeros((2,) + grid.shape)

    with pytest.raises(ValueError):
        solve_pressure_field(
            grid, field, field, 1e-3, 1.0, 0.05, ReferencePoint((0, 0, 0)), W=field, integration_method="not_a_method"
        )


def test_solve_pressure_field_scalar_and_per_frame_values_match():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy, cz = 1.0, 2.0, 3.0

    grid = Grid(dx, nx, dy, ny, dz, nz)
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz)

    scalar = ReferencePoint((0, 0, 0), 0.0)
    per_frame = ReferencePoint((0, 0, 0), np.zeros(nt))  # the same value, given per frame

    P_flat = solve_pressure_field(grid, U, V, nu, rho, dt, scalar, W=W)
    P_per_frame = solve_pressure_field(grid, U, V, nu, rho, dt, per_frame, W=W)

    assert np.allclose(P_flat, P_per_frame)


def test_solve_pressure_field_static_mask_override_with_linear_operator():
    from utilities.grid import Grid, normalize_mask
    from utilities.pressure_solver import solve_pressure_field

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy, cz = 1.0, 2.0, 3.0

    grid = Grid(dx, nx, dy, ny, dz, nz)
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz)

    mask_override = normalize_mask(grid, None).copy()
    mask_override[0, 0, 0] = False
    reference = ReferencePoint((1, 1, 1), 0.0)

    P_dense = solve_pressure_field(
        grid, U, V, nu, rho, dt, reference, W=W, mask=mask_override, gradient_method="dense"
    )
    P_linear_operator = solve_pressure_field(
        grid, U, V, nu, rho, dt, reference, W=W, mask=mask_override, gradient_method="linear_operator"
    )

    assert np.allclose(P_dense, P_linear_operator)
    assert np.all(P_dense[:, 0, 0, 0] == 0.0)  # masked-out point stays zero


def test_solve_pressure_field_dynamic_mask():
    from utilities.grid import Grid, normalize_mask
    from utilities.pressure_solver import solve_pressure_field

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy, cz = 1.0, 2.0, 3.0

    grid = Grid(dx, nx, dy, ny, dz, nz)
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz)

    reference = ReferencePoint((1, 1, 1), 0.0)

    masks = np.broadcast_to(normalize_mask(grid, None), U.shape).copy()
    masks[-1, 0, 0, 0] = False

    P_static = solve_pressure_field(grid, U, V, nu, rho, dt, reference, W=W)
    P_dynamic = solve_pressure_field(grid, U, V, nu, rho, dt, reference, W=W, mask=masks)

    # Frames unaffected by the mask change match the static-mask result.
    assert np.allclose(P_dynamic[:-1], P_static[:-1])
    # The masked-out point on the last frame is zero.
    assert P_dynamic[-1, 0, 0, 0] == 0.0


def test_solve_pressure_field_dynamic_mask_requires_dense_gradient_method():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    from utilities.grid import normalize_mask

    grid = Grid(1.0, 5, 1.0, 5, dz=1.0, nz=5)
    field = np.zeros((2,) + grid.shape)
    masks = np.broadcast_to(normalize_mask(grid, None), field.shape).copy()

    with pytest.raises(ValueError):
        solve_pressure_field(
            grid,
            field,
            field,
            1e-3,
            1.0,
            0.05,
            ReferencePoint((0, 0, 0)),
            W=field,
            mask=masks,
            gradient_method="linear_operator",
        )


def test_solve_pressure_field_dynamic_ref_points_matches_manual_per_frame_pipeline():
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.pressure_gradient import PressureGradientEvaluator
    from utilities.pressure_solver import solve_pressure_field

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy, cz = 1.0, 2.0, 3.0

    grid = Grid(dx, nx, dy, ny, dz, nz)
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz)

    ref_points_per_frame = [[(0, 0, 0)], [(1, 1, 1)], [(2, 2, 2)]]
    ref_values_per_frame = [[0.0], [1.0], [2.0]]
    # One point that moves, with one value per frame.
    reference = ReferencePoint(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]), np.array([0.0, 1.0, 2.0]))

    evaluator = PressureGradientEvaluator(grid, None, nu, rho, dt, method="dense")
    dP_dx, dP_dy, dP_dz = evaluator.evaluate(U, V, W)
    P_expected = np.zeros_like(U)
    for t in range(nt):
        ip = LeastSquaresIntegrationProcessor(grid, None, ref_points_per_frame[t], method="lsqr")
        P_expected[t] = ip.solve(dP_dx[t], dP_dy[t], dP_dz[t], ref_values=ref_values_per_frame[t])

    P = solve_pressure_field(grid, U, V, nu, rho, dt, reference, W=W)

    assert np.allclose(P, P_expected)


def test_solve_pressure_field_several_reference_points_one_moving():
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.pressure_gradient import PressureGradientEvaluator
    from utilities.pressure_solver import solve_pressure_field

    dx, dy, dz = 1.0, 2.0, 3.0
    nx, ny, nz = 5, 5, 5
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1.0
    cx, cy, cz = 1.0, 2.0, 3.0

    grid = Grid(dx, nx, dy, ny, dz, nz)
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, cx, cy, cz)

    # A list means "these points in every frame"; each carries its own time behaviour.
    reference = [
        ReferencePoint((1, 1, 1), np.array([0.0, 1.0, 2.0])),
        ReferencePoint(np.array([[3, 3, 3], [2, 2, 2], [3, 3, 3]]), 1.5),
    ]
    ref_points_ragged = [[(1, 1, 1), (3, 3, 3)], [(1, 1, 1), (2, 2, 2)], [(1, 1, 1), (3, 3, 3)]]
    ref_values_ragged = [[0.0, 1.5], [1.0, 1.5], [2.0, 1.5]]

    evaluator = PressureGradientEvaluator(grid, None, nu, rho, dt, method="dense")
    dP_dx, dP_dy, dP_dz = evaluator.evaluate(U, V, W)
    P_expected = np.zeros_like(U)
    for t in range(nt):
        ip = LeastSquaresIntegrationProcessor(grid, None, ref_points_ragged[t], method="lsqr")
        P_expected[t] = ip.solve(dP_dx[t], dP_dy[t], dP_dz[t], ref_values=ref_values_ragged[t])

    P = solve_pressure_field(grid, U, V, nu, rho, dt, reference, W=W)

    assert np.allclose(P, P_expected)


def test_solve_pressure_field_weights_match_manual_per_frame_pipeline():
    from utilities.grid import Grid, normalize_mask
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.pressure_gradient import PressureGradientEvaluator
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 6, 2.0, 6, 3.0, 5)
    nt, dt, nu, rho = 3, 0.05, 1e-3, 1.0
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, 1.0, 2.0, 3.0)
    rng = np.random.default_rng(0)
    U = U + 0.3 * rng.standard_normal(U.shape)  # so the weights change the answer

    masks = np.broadcast_to(normalize_mask(grid, None), U.shape).copy()
    masks[-1, 0, 0, 0] = False
    ref_points, ref_values = [(2, 2, 2)], [0.0]
    reference = ReferencePoint((2, 2, 2), 0.0)
    weights = rng.uniform(0.1, 10.0, U.shape)
    weights[-1, 0, 0, 0] = np.nan  # outside that frame's mask: ignored

    evaluator = PressureGradientEvaluator(grid, None, nu, rho, dt, method="dense")
    dP_dx, dP_dy, dP_dz = evaluator.evaluate(U, V, W, masks=masks)
    expected = np.zeros_like(U)
    expected_static = np.zeros_like(U)
    for t in range(nt):
        ip = LeastSquaresIntegrationProcessor(grid, masks[t], ref_points, method="splu")
        expected[t] = ip.solve(dP_dx[t], dP_dy[t], dP_dz[t], ref_values=ref_values, weights=weights[t])
        expected_static[t] = ip.solve(
            dP_dx[t], dP_dy[t], dP_dz[t], ref_values=ref_values, weights=(weights[0],) * 3
        )

    kwargs = dict(W=W, mask=masks, solver_method="splu")
    per_frame = solve_pressure_field(grid, U, V, nu, rho, dt, reference, weights=weights, **kwargs)
    assert np.allclose(per_frame, expected)
    per_frame_tuple = solve_pressure_field(
        grid, U, V, nu, rho, dt, reference, weights=(weights,) * 3, **kwargs
    )
    assert np.allclose(per_frame_tuple, expected)
    static = solve_pressure_field(
        grid, U, V, nu, rho, dt, reference, weights=(weights[0],) * 3, **kwargs
    )
    assert np.allclose(static, expected_static)
    unweighted = solve_pressure_field(grid, U, V, nu, rho, dt, reference, **kwargs)
    assert not np.allclose(per_frame, unweighted)


@pytest.mark.parametrize("setup", ["static", "moving reference", "dynamic mask"])
def test_solve_pressure_field_one_processor_if_static_else_one_per_frame(monkeypatch, setup):
    # A static setup builds one processor for the series. A moving reference or a dynamic mask
    # builds one per frame, even when frames share a mask (review item P2), and only one is alive
    # at a time.
    import gc
    import weakref

    from utilities import pressure_solver
    from utilities.grid import Grid, normalize_mask
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.pressure_gradient import PressureGradientEvaluator

    built = []
    max_alive = [0]

    class CountingProcessor(LeastSquaresIntegrationProcessor):
        def __init__(self, *args, **kwargs):
            gc.collect()
            max_alive[0] = max(max_alive[0], sum(ref() is not None for ref in built) + 1)
            super().__init__(*args, **kwargs)
            built.append(weakref.ref(self))

    monkeypatch.setitem(pressure_solver._INTEGRATION_PROCESSOR_CLASSES, "least_squares", CountingProcessor)

    grid = Grid(1.0, 5, 2.0, 5, 3.0, 5)
    nt, dt, nu, rho = 5, 0.05, 1e-3, 1.0
    _, _, _, U, V, W = _linear_axis_velocity_and_pressure(grid, nt, 1.0, 2.0, 3.0)
    mask_a = normalize_mask(grid, None)
    mask_b = mask_a.copy()
    mask_b[0, 0, 0] = False
    points = np.array([(2, 2, 2)] * nt)
    if setup == "static":
        masks = mask_a
    elif setup == "moving reference":
        masks = mask_a
        points[1::2] = (2, 3, 2)
    else:
        masks = np.stack([mask_a, mask_b, mask_a, mask_b, mask_a])  # two masks, interleaved
    frame_masks = np.broadcast_to(masks, (nt,) + grid.shape)

    P = pressure_solver.solve_pressure_field(
        grid, U, V, nu, rho, dt, ReferencePoint(points if setup == "moving reference" else points[0]),
        W=W, mask=masks, solver_method="splu",
    )
    assert len(built) == (1 if setup == "static" else nt)
    assert max_alive[0] == 1

    evaluator = PressureGradientEvaluator(grid, None, nu, rho, dt, method="dense")
    dP_dx, dP_dy, dP_dz = evaluator.evaluate(U, V, W, masks=frame_masks)
    for t in range(nt):
        ip = LeastSquaresIntegrationProcessor(grid, frame_masks[t], [tuple(points[t])], method="splu")
        assert np.allclose(P[t], ip.solve(dP_dx[t], dP_dy[t], dP_dz[t], ref_values=[0.0]))


def _moving_tube(grid, nt):
    """A per-frame mask covering only part of the grid, shifting by one voxel per frame."""
    masks = np.zeros((nt,) + grid.shape, dtype=bool)
    for t in range(nt):
        masks[t, 2 + t % 2 : 7 + t % 2, 3:9, 1:5] = True
    return masks


@pytest.mark.parametrize("solver_method", ["lsqr", "splu"])
def test_solve_pressure_field_crop_matches_full_grid_pipeline(solver_method):
    # solve_pressure_field works on the mask's bounding box; the result must match solving on the
    # full grid, frame by frame, and be zero outside the masks.
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.pressure_gradient import PressureGradientEvaluator
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 12, 2.0, 11, 3.0, 7)
    nt, dt, nu, rho = 4, 0.05, 1e-3, 1.0
    rng = np.random.default_rng(0)
    U, V, W = (rng.standard_normal((nt,) + grid.shape) for _ in range(3))
    masks = _moving_tube(grid, nt)
    ref_points = [(4, 5, 2)]  # inside every frame
    ref_values = [[float(t)] for t in range(nt)]
    reference = ReferencePoint((4, 5, 2), np.arange(nt, dtype=float))
    weights = rng.uniform(0.1, 10.0, U.shape)

    evaluator = PressureGradientEvaluator(grid, None, nu, rho, dt)
    dP_dx, dP_dy, dP_dz = evaluator.evaluate(U, V, W, masks=masks)
    expected = np.zeros_like(U)
    expected_weighted = np.zeros_like(U)
    for t in range(nt):
        ip = LeastSquaresIntegrationProcessor(grid, masks[t], ref_points, method=solver_method)
        expected[t] = ip.solve(dP_dx[t], dP_dy[t], dP_dz[t], ref_values=ref_values[t])
        expected_weighted[t] = ip.solve(
            dP_dx[t], dP_dy[t], dP_dz[t], ref_values=ref_values[t], weights=weights[t]
        )

    kwargs = dict(W=W, mask=masks, solver_method=solver_method)
    P = solve_pressure_field(grid, U, V, nu, rho, dt, reference, **kwargs)
    assert P.shape == U.shape
    assert np.allclose(P, expected, atol=1e-10, rtol=1e-12)
    assert np.all(P[~masks] == 0.0)
    P_weighted = solve_pressure_field(
        grid, U, V, nu, rho, dt, reference, weights=weights, **kwargs
    )
    assert np.allclose(P_weighted, expected_weighted, atol=1e-10, rtol=1e-12)

    # float32 velocity is cast frame by frame: same answer as casting it all first.
    U32, V32, W32 = (a.astype(np.float32) for a in (U, V, W))
    P32 = solve_pressure_field(grid, U32, V32, nu, rho, dt, reference, W=W32,
                               mask=masks, solver_method=solver_method)
    P64 = solve_pressure_field(grid, U32.astype(np.float64), V32.astype(np.float64), nu, rho, dt,
                               reference, W=W32.astype(np.float64), mask=masks,
                               solver_method=solver_method)
    assert np.array_equal(P32, P64)


def test_solve_pressure_field_rejects_ref_point_outside_the_mask():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 12, 2.0, 11, 3.0, 7)
    nt = 3
    field = np.zeros((nt,) + grid.shape)
    with pytest.raises(ValueError, match="outside the mask in frame"):
        solve_pressure_field(grid, field, field, 1e-3, 1.0, 0.05, ReferencePoint((0, 0, 0)), W=field,
                             mask=_moving_tube(grid, nt))


def test_solve_pressure_field_rejects_bad_weights():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 5, 1.0, 5, dz=1.0, nz=5)
    nt = 3
    field = np.zeros((nt,) + grid.shape)
    args = (grid, field, field, 1e-3, 1.0, 0.05, ReferencePoint((0, 0, 0)))

    with pytest.raises(ValueError):
        solve_pressure_field(*args, W=field, weights=np.ones((nt + 1,) + grid.shape))
    with pytest.raises(ValueError):  # mixed static and per-frame components
        solve_pressure_field(*args, W=field, weights=(np.ones(grid.shape), field + 1, field + 1))
    with pytest.raises(ValueError):
        solve_pressure_field(
            *args, W=field, integration_method="poisson", weights=np.ones(grid.shape)
        )


def test_solve_pressure_field_rejects_invalid_mask_shape():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 5, 1.0, 5, dz=1.0, nz=5)
    nt = 3
    field = np.zeros((nt,) + grid.shape)
    bad_mask = np.ones((nt + 1,) + grid.shape, dtype=bool)  # neither static nor dynamic shape

    with pytest.raises(ValueError):
        solve_pressure_field(grid, field, field, 1e-3, 1.0, 0.05, ReferencePoint((0, 0, 0)), W=field, mask=bad_mask)

@pytest.mark.parametrize("mask_kind", ["static", "dynamic"])
@pytest.mark.parametrize("weights_kind", [None, "static", "per frame", "tuple per frame"])
def test_solve_pressure_field_2d_accepts_bare_shapes(mask_kind, weights_kind):
    # On a 2D grid, velocity, mask and weights may leave out the trailing nz = 1 axis, as
    # normalize_mask and the processors allow; P keeps it (review item I3).
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 10, 1.5, 9)
    nt = 4
    rng = np.random.default_rng(3)
    U, V = (rng.standard_normal((nt,) + grid.shape) for _ in range(2))
    y, x = np.mgrid[:grid.ny, :grid.nx]
    disk = lambda xc: (y - 4) ** 2 + (x - xc) ** 2 <= 12
    mask = (disk(5) if mask_kind == "static" else np.stack([disk(4 + 0.5 * t) for t in range(nt)]))
    mask = mask[..., np.newaxis]
    weights = {
        None: None,
        "static": rng.uniform(0.5, 2.0, grid.shape),
        "per frame": rng.uniform(0.5, 2.0, (nt,) + grid.shape),
        "tuple per frame": tuple(rng.uniform(0.5, 2.0, (nt,) + grid.shape) for _ in range(2)),
    }[weights_kind]
    bare = lambda a: None if a is None else tuple(c[..., 0] for c in a) if isinstance(a, tuple) else a[..., 0]

    expected = solve_pressure_field(grid, U, V, 1e-3, 1.0, 0.05, ReferencePoint((4, 5, 0), 0.0),
                                    mask=mask, weights=weights, solver_method="splu")
    got = solve_pressure_field(  # the reference point bare too: (j, i)
        grid, U[..., 0], V[..., 0], 1e-3, 1.0, 0.05, ReferencePoint((4, 5), 0.0),
        mask=mask[..., 0], weights=bare(weights), solver_method="splu",
    )
    assert got.shape == expected.shape == (nt,) + grid.shape
    assert np.array_equal(got, expected)
    assert np.any(expected != 0)


def test_solve_pressure_field_rejects_bad_velocity_shapes():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 5, 1.0, 4)
    nt = 3
    field = np.zeros((nt,) + grid.shape)
    ref = ReferencePoint((0, 0, 0))
    with pytest.raises(ValueError, match=r"U has shape \(3, 4, 6\).*\(3, 4, 5, 1\) or \(3, 4, 5\)"):
        solve_pressure_field(grid, np.zeros((nt, 4, 6)), field, 1e-3, 1.0, 0.05, ref)
    with pytest.raises(ValueError, match="V has shape"):
        solve_pressure_field(grid, field, field[:2], 1e-3, 1.0, 0.05, ref)
    with pytest.raises(ValueError, match="through-plane derivatives.*pass W=None"):
        solve_pressure_field(grid, field, field, 1e-3, 1.0, 0.05, ref, W=field)
    grid_3d = Grid(1.0, 5, 1.0, 4, dz=1.0, nz=3)
    field_3d = np.zeros((nt,) + grid_3d.shape)
    with pytest.raises(ValueError, match="mask shape"):  # bare 2D shapes are for 2D grids only
        solve_pressure_field(grid_3d, field_3d, field_3d, 1e-3, 1.0, 0.05, ref, W=field_3d,
                             mask=np.ones((4, 5), dtype=bool))
