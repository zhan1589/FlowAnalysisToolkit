import numpy as np
import pytest

from utilities.synthetic_flow_field import (
    build_womersley_pipe_grid,
    grid_coordinates,
    womersley_pipe_flow_3d,
)

R, L = 0.01, 0.04
RHO, MU = 1e3, 1e-3
T = 10.0


def _radius(grid):
    X, Y, _ = grid_coordinates(grid, center=(R, R, 0.0))
    return np.sqrt(X ** 2 + Y ** 2)


def test_womersley_pipe_grid_is_a_duct_along_z():
    grid, mask = build_womersley_pipe_grid(nx=21, ny=17, nz=5, R=R, L=L)
    assert grid.shape == (17, 21, 5)
    assert (grid.dx, grid.dy, grid.dz) == pytest.approx((2 * R / 20, 2 * R / 16, L / 4))
    assert np.array_equal(mask, _radius(grid) <= R)
    # The duct is the same at every z, and its axis (the grid's middle) is inside it.
    assert all(np.array_equal(mask[:, :, k], mask[:, :, 0]) for k in range(grid.nz))
    assert mask[8, 10, 0] and not mask[0, 0, 0]


def test_constant_pressure_gradient_gives_poiseuille_flow():
    grid, mask = build_womersley_pipe_grid(nx=21, ny=21, nz=5, R=R, L=L)
    pgrad = -40.0
    pgrad_vect = np.full(16, pgrad)
    U, V, W, P, pgrad_t = womersley_pipe_flow_3d(grid, 3.0, R, T, RHO, MU, pgrad_vect)

    r = _radius(grid)
    _, _, Z = grid_coordinates(grid)
    poiseuille = -pgrad / (4 * MU) * (R ** 2 - r ** 2)
    assert pgrad_t == pytest.approx(pgrad)
    assert np.allclose(W[mask], poiseuille[mask])
    assert np.allclose(P[mask], pgrad * Z[mask])
    assert np.all(U == 0) and np.all(V == 0)
    assert np.all(W[~mask] == 0) and np.all(P[~mask] == 0)


def test_pulsatile_flow_follows_the_sampled_pressure_gradient():
    grid, mask = build_womersley_pipe_grid(nx=21, ny=21, nz=5, R=R, L=L)
    sample_t = np.linspace(0.0, T, 16, endpoint=False)
    pgrad_vect = -40.0 + 400.0 * np.cos(2 * np.pi * sample_t / T)
    _, _, Z = grid_coordinates(grid)

    for index in (0, 5, 11):
        _, _, W, P, pgrad_t = womersley_pipe_flow_3d(
            grid, sample_t[index], R, T, RHO, MU, pgrad_vect
        )
        # A single harmonic is reproduced exactly at the sample times.
        assert pgrad_t == pytest.approx(pgrad_vect[index])
        assert np.allclose(P[mask], pgrad_t * Z[mask])
        # Fully developed: the velocity doesn't change along the duct.
        assert all(np.array_equal(W[:, :, k], W[:, :, 0]) for k in range(grid.nz))
        assert np.all(W[~mask] == 0)
        assert np.abs(W[mask]).max() > 0


def test_lamb_oseen_core_growth_keeps_the_circulation():
    # Review item S4: the core spreads by diffusion (r_c^2 = r_c0^2 + 4 nu t) with the circulation
    # fixed, so the peak speed falls as r_c0 / r_c. Holding the peak speed fixed instead made the
    # circulation grow with r_c (x1.87 at these settings).
    from utilities.synthetic_flow_field import _lamb_oseen_vortex_ring_2d_raw

    r_c0, r_0, v_max, nu = 0.004, 0.05, 0.5, 1e-5
    t_late = 1.0
    r_c_late = np.sqrt(r_c0**2 + 4 * nu * t_late)

    def circulation(t, radius=0.03, n=4000):
        # Line integral of u . dl on a circle around the vortex at (0, +r_0), far outside its core
        # and away from the other vortex at (0, -r_0).
        angle = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        x, y = radius * np.cos(angle), r_0 + radius * np.sin(angle)
        u, v, _ = _lamb_oseen_vortex_ring_2d_raw(x, y, t, r_c0, r_0, v_max, nu)
        tangent_x, tangent_y = -np.sin(angle), np.cos(angle)
        return np.sum(u * tangent_x + v * tangent_y) * radius * (2 * np.pi / n)

    assert circulation(t_late) == pytest.approx(circulation(0.0), rel=1e-6)

    def peak_speed(t, far=100.0):
        # Along the line through one vortex centre. The vortices are put far apart so the other
        # one's induced velocity (fixed circulation, so not scaling as r_c0 / r_c) is negligible.
        y = far + np.linspace(1e-5, 0.02, 20001)
        u, v, _ = _lamb_oseen_vortex_ring_2d_raw(np.zeros_like(y), y, t, r_c0, far, v_max, nu)
        return np.max(np.hypot(u, v))

    assert peak_speed(t_late) / peak_speed(0.0) == pytest.approx(r_c0 / r_c_late, rel=1e-3)


@pytest.mark.parametrize("n", [21, 20])
def test_decaying_vortex_is_finite_and_only_zero_at_the_centre(n):
    # Review item S6: the middle index was zeroed whatever the grid size. For an even size that is
    # a regular point half a cell from the centre, with a real, non-zero velocity.
    from utilities.synthetic_flow_field import build_decaying_vortex_grid, decaying_vortex_2d

    H, nu = 1e-6, 1e-6
    grid = build_decaying_vortex_grid(n, n, H=H)
    t = 0.05 * H / nu
    U, V, P = decaying_vortex_2d(grid, t, nu=nu, H=H)
    assert np.isfinite(U).all() and np.isfinite(V).all() and np.isfinite(P).all()

    # The closed-form speed at each point's radius; it is 0 only at R = 0.
    L = 3.0 * H**0.5
    x = np.arange(grid.nx) * grid.dx - L
    y = np.arange(grid.ny) * grid.dy - L
    X, Y = np.meshgrid(x, y)
    R = np.hypot(X, Y)
    expected = H / (8 * np.pi) * R / (nu * t**2) * np.exp(-R**2 / (4 * nu * t))
    speed = np.hypot(U[..., 0], V[..., 0])
    assert np.allclose(speed, expected, rtol=1e-12, atol=1e-15)
    middle = (grid.ny // 2, grid.nx // 2)
    if n % 2 == 0:
        assert speed[middle] > 0.0  # not the centre: keeps its velocity
    else:
        assert speed[middle] == 0.0  # the centre itself


@pytest.mark.parametrize("n_samples", [24, 25])
def test_womersley_waveforms_are_reproduced_at_their_sample_times(n_samples):
    # The Fourier series is exact at the input's own sample times. For an even length the Nyquist
    # term appears once in the spectrum and must not be doubled (review item S8); doubling it
    # broke this for even n_samples only.
    from utilities.synthetic_flow_field import womersley_pipe_flow, womersley_pipe_flow_pgrad

    rng = np.random.default_rng(0)
    T, R, rho, mu = 0.8, 0.01, 1060.0, 3.5e-3
    waveform = rng.normal(size=n_samples)  # rich in every harmonic, including the Nyquist one
    t = np.arange(n_samples) * T / n_samples
    r = np.zeros_like(t)

    _, pgrad, _, _ = womersley_pipe_flow_pgrad(r, t, R, T, rho, mu, waveform)
    assert np.allclose(pgrad, waveform, rtol=0.0, atol=1e-12)

    _, _, Q = womersley_pipe_flow(r, t, R, T, rho, mu, waveform)
    assert np.isrealobj(Q)  # review item S8: Q used to come back with a complex dtype
    assert np.allclose(Q, waveform, rtol=0.0, atol=1e-12)
