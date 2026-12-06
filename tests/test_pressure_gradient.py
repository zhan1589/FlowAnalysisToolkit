import numpy as np
import pytest


def _linear_axis_velocity_field(grid, nt, cx, cy, cz, dcx_dt, dcy_dt, dcz_dt):
    """
    Builds a velocity field time series where each component is linear in
    its own coordinate only (U depends only on x, V only on y, W only on z),
    with a linearly time-varying coefficient. This keeps every term in the
    Navier-Stokes momentum equation exactly representable by finite
    differences (no discretization error), so the resulting pressure
    gradient can be checked against a closed-form expected value:

      dU/dx = cx + dcx_dt*t (a constant in space, so d^2U/dx^2 == 0 and
        dU/dy == dU/dz == 0), and likewise for V, W. So:
      advection_x = U * dU/dx = X * (cx + dcx_dt*t)^2
      viscous_x = 0
      dU/dt = dcx_dt * X
      dP/dx = -rho * X * (cx + dcx_dt*t)^2 - rho * dcx_dt * X + rho * g_x
      (and analogously for y, z)
    """
    x = np.arange(grid.nx) * grid.dx
    y = np.arange(grid.ny) * grid.dy
    z = np.arange(grid.nz) * grid.dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="xy")

    U = np.stack([(cx + dcx_dt * t) * X for t in range(nt)])
    V = np.stack([(cy + dcy_dt * t) * Y for t in range(nt)])
    W = np.stack([(cz + dcz_dt * t) * Z for t in range(nt)])
    return X, Y, Z, U, V, W


def test_pressure_gradient_exact_linear_field_3d():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    nx, ny, nz = 9, 7, 5
    dx, dy, dz = 0.1, 0.2, 0.3
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1000.0
    cx, cy, cz = 2.0, 3.0, -1.5

    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)
    X, Y, Z, U, V, W = _linear_axis_velocity_field(grid, nt, cx, cy, cz, 0.0, 0.0, 0.0)

    gravity_direction = (0.0, 0.0, -1.0)
    pg = PressureGradientEvaluator(grid, None, nu, rho, dt, method="dense", gravity_direction=gravity_direction)
    dP_dx, dP_dy, dP_dz = pg.evaluate(U, V, W)

    g_z = -9.8  # gravity_direction (0, 0, -1) normalized, times the 9.8 constant
    expected_dP_dx = -rho * cx**2 * X
    expected_dP_dy = -rho * cy**2 * Y
    expected_dP_dz = -rho * cz**2 * Z + rho * g_z

    for t in range(nt):
        assert np.allclose(dP_dx[t], expected_dP_dx)
        assert np.allclose(dP_dy[t], expected_dP_dy)
        assert np.allclose(dP_dz[t], expected_dP_dz)


def test_gravity_direction_is_x_y_z_on_the_grid_axes_and_zero_means_none():
    # (x, y, z) follows the grid's axes and the gradient components, not the (j, i, k) index
    # order; a zero vector is no gravity, like None (it used to divide by zero; review I3).
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(0.1, 9, 0.2, 7, dz=0.3, nz=5)
    rho = 1000.0
    _, _, _, U, V, W = _linear_axis_velocity_field(grid, 3, 2.0, 3.0, -1.5, 0.1, 0.2, 0.3)

    def gradient(gravity_direction):
        evaluator = PressureGradientEvaluator(
            grid, None, 1e-3, rho, 0.05, gravity_direction=gravity_direction
        )
        return evaluator.evaluate(U, V, W)

    without = gradient(None)
    for zero in [(0, 0, 0), (0.0, 0.0, 0.0), np.zeros(3)]:
        for got, expected in zip(gradient(zero), without):
            assert np.array_equal(got, expected)

    for axis, direction in enumerate([(2.0, 0, 0), (0, 2.0, 0), (0, 0, 2.0)]):
        for component, (got, expected) in enumerate(zip(gradient(direction), without)):
            shift = rho * 9.8 if component == axis else 0.0
            assert np.allclose(got - expected, shift)


def test_pressure_gradient_dense_matches_linear_operator():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    nx, ny, nz = 9, 7, 5
    dx, dy, dz = 0.1, 0.2, 0.3
    nt, dt = 4, 0.05
    nu, rho = 1e-3, 1000.0

    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)
    _, _, _, U, V, W = _linear_axis_velocity_field(grid, nt, 2.0, 3.0, -1.5, 0.1, 0.2, 0.05)

    dense = PressureGradientEvaluator(grid, None, nu, rho, dt, method="dense")
    linear_operator = PressureGradientEvaluator(grid, None, nu, rho, dt, method="linear_operator")

    dP_dx_dense, dP_dy_dense, dP_dz_dense = dense.evaluate(U, V, W)
    dP_dx_lo, dP_dy_lo, dP_dz_lo = linear_operator.evaluate(U, V, W)

    assert np.allclose(dP_dx_dense, dP_dx_lo)
    assert np.allclose(dP_dy_dense, dP_dy_lo)
    assert np.allclose(dP_dz_dense, dP_dz_lo)


def test_pressure_gradient_2d_grid():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    nx, ny = 9, 7
    dx, dy = 0.1, 0.2
    nt, dt = 3, 0.05
    nu, rho = 1e-3, 1000.0
    cx, cy = 2.0, 3.0

    grid = Grid(dx, nx, dy, ny)
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    X, Y, _ = np.meshgrid(x, y, [0.0], indexing="xy")
    U = np.stack([cx * X for _ in range(nt)])
    V = np.stack([cy * Y for _ in range(nt)])

    pg = PressureGradientEvaluator(grid, None, nu, rho, dt)
    dP_dx, dP_dy, dP_dz = pg.evaluate(U, V)

    assert dP_dz is None
    assert grid.shape == (ny, nx, 1)
    assert dP_dx.shape == (nt,) + grid.shape
    for t in range(nt):
        assert np.allclose(dP_dx[t], -rho * cx**2 * X)
        assert np.allclose(dP_dy[t], -rho * cy**2 * Y)


def test_pressure_gradient_dynamic_mask_zeros_masked_out_point():
    from utilities.grid import Grid, normalize_mask
    from utilities.pressure_gradient import PressureGradientEvaluator

    nx, ny, nz = 9, 7, 5
    dx, dy, dz = 0.1, 0.2, 0.3
    nt, dt = 4, 0.05
    nu, rho = 1e-3, 1000.0

    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)
    mask = normalize_mask(grid, None)
    _, _, _, U, V, W = _linear_axis_velocity_field(grid, nt, 2.0, 3.0, -1.5, 0.1, 0.2, 0.05)

    pg = PressureGradientEvaluator(grid, mask, nu, rho, dt, method="dense")
    dP_dx_static, dP_dy_static, dP_dz_static = pg.evaluate(U, V, W)

    # Away from the coordinate origin, so the analytic value isn't trivially 0.
    point = (3, 4, 2)
    assert dP_dx_static[(0,) + point] != 0.0

    masks = np.broadcast_to(mask, U.shape).copy()
    masks[(-1,) + point] = False
    dP_dx, dP_dy, dP_dz = pg.evaluate(U, V, W, masks=masks)

    # Frame 0 is unaffected -- matches the static-mask result.
    assert np.allclose(dP_dx[0], dP_dx_static[0])
    # Last frame: the masked-out point is 0, everything else unaffected.
    assert dP_dx[(-1,) + point] == 0.0
    assert dP_dy[(-1,) + point] == 0.0
    assert dP_dz[(-1,) + point] == 0.0
    assert np.allclose(dP_dx[-1][masks[-1]], dP_dx_static[-1][masks[-1]])


def test_pressure_gradient_requires_w_for_3d_grid():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(0.1, 5, 0.1, 5, dz=0.1, nz=5)
    pg = PressureGradientEvaluator(grid, None, 1e-3, 1000.0, 0.05)
    field = np.zeros((2,) + grid.shape)

    with pytest.raises(ValueError):
        pg.evaluate(field, field)


def test_pressure_gradient_rejects_w_for_2d_grid():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(0.1, 5, 0.1, 5)
    pg = PressureGradientEvaluator(grid, None, 1e-3, 1000.0, 0.05)
    field = np.zeros((2,) + grid.shape)

    with pytest.raises(ValueError, match="through-plane derivatives.*pass W=None"):
        pg.evaluate(field, field, field)


def test_pressure_gradient_rejects_masks_with_linear_operator_method():
    from utilities.grid import Grid, normalize_mask
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(0.1, 5, 0.1, 5, dz=0.1, nz=5)
    mask = normalize_mask(grid, None)
    pg = PressureGradientEvaluator(grid, mask, 1e-3, 1000.0, 0.05, method="linear_operator")
    field = np.zeros((2,) + grid.shape)
    masks = np.broadcast_to(mask, field.shape).copy()

    with pytest.raises(ValueError):
        pg.evaluate(field, field, field, masks=masks)


def test_pressure_gradient_rejects_invalid_method():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(0.1, 5, 0.1, 5, dz=0.1, nz=5)
    with pytest.raises(ValueError):
        PressureGradientEvaluator(grid, None, 1e-3, 1000.0, 0.05, method="not_a_method")


@pytest.mark.parametrize("dynamic", [True, False])
def test_per_frame_temporal_derivative_matches_whole_series(dynamic):
    # The gradient is evaluated one frame at a time, with d/dt from frames t-1..t+1 only. It must
    # be bit-identical to differentiating the whole series at once, including where the mask turns
    # on/off between frames and at the first/last frame.
    from utilities.grid import Grid
    from utilities.numerical_difference import first_derivative_soc
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(1.0, 6, 2.0, 5, 3.0, 4)
    nt, dt = 6, 0.04
    rng = np.random.default_rng(0)
    U = rng.standard_normal((nt,) + grid.shape).astype(np.float32)
    masks = rng.random((nt,) + grid.shape) > 0.2 if dynamic else None
    static_mask = rng.random(grid.shape) > 0.2
    evaluator = PressureGradientEvaluator(grid, None if dynamic else static_mask, 1e-3, 1.0, dt)

    whole = first_derivative_soc(
        U, masks if dynamic else np.broadcast_to(static_mask, U.shape), dt, axis=0
    )
    for t in range(nt):
        assert np.array_equal(evaluator._temporal_derivative(U, masks, t), whole[t])


def test_evaluate_frame_matches_evaluate():
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(1.0, 6, 2.0, 5, 3.0, 4)
    nt = 4
    rng = np.random.default_rng(1)
    U, V, W = (rng.standard_normal((nt,) + grid.shape) for _ in range(3))
    masks = rng.random((nt,) + grid.shape) > 0.2
    evaluator = PressureGradientEvaluator(grid, None, 1e-3, 1.0, 0.04)
    dP = evaluator.evaluate(U, V, W, masks=masks)
    for t in range(nt):
        for whole, frame in zip(dP, evaluator.evaluate_frame(U, V, W, t, masks=masks)):
            assert np.array_equal(whole[t], frame)


def test_evaluate_checks_shapes_with_value_errors():
    # ValueError, not assert, so the checks survive python -O (review item I3).
    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator

    grid = Grid(0.1, 5, 0.1, 4, dz=0.1, nz=3)
    evaluator = PressureGradientEvaluator(grid, None, 1e-3, 1.0, 0.05)
    field = np.zeros((3,) + grid.shape)
    for args, kwargs, match in [
        ((field[:, :, :4], field, field), {}, "U has shape"),
        ((field, field[:2], field), {}, "V has shape"),
        ((field, field, field[..., :2]), {}, "W has shape"),
        ((field, field, field), dict(masks=np.ones((2,) + grid.shape, bool)), "masks has shape"),
    ]:
        with pytest.raises(ValueError, match=match):
            evaluator.evaluate(*args, **kwargs)


def test_one_frame_warns_that_du_dt_is_taken_as_zero():
    # A one-frame series used to get du/dt = 0 silently (review item I3).
    import warnings

    from utilities.grid import Grid
    from utilities.pressure_gradient import PressureGradientEvaluator, SingleFrameWarning
    from utilities.pressure_solver import ReferencePoint, solve_pressure_field

    grid = Grid(0.1, 6, 0.1, 5)
    _, _, _, U, V, _ = _linear_axis_velocity_field(grid, 2, 2.0, 3.0, 0.0, 0.5, 0.5, 0.0)
    evaluator = PressureGradientEvaluator(grid, None, 1e-3, 1.0, 0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evaluator.evaluate(U, V)  # two frames: no warning
    with pytest.warns(SingleFrameWarning, match="one frame"):
        dP_dx, _, _ = evaluator.evaluate(U[:1], V[:1])
    steady = PressureGradientEvaluator(grid, None, 1e-3, 1.0, 0.05).evaluate(
        np.repeat(U[:1], 3, axis=0), np.repeat(V[:1], 3, axis=0)
    )[0]
    assert np.allclose(dP_dx[0], steady[1])  # the same as a steady series
    with pytest.warns(SingleFrameWarning):
        solve_pressure_field(grid, U[:1], V[:1], 1e-3, 1.0, 0.05, ReferencePoint((2, 2)))
