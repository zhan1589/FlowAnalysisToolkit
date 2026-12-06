"""
Analytic/synthetic velocity (and, where available, pressure) fields, ported
from the Flow_Reconstruction-main repo's SyntheticFlowField.py and adapted to
this toolkit's Grid class and (ny, nx, nz) array convention. Used as ground
truth for testing gradient/integration operators.

Each field is evaluated on a caller-supplied `Grid` at a single time `t`
(steady fields omit `t`) and returns arrays shaped `grid.shape` — callers
loop externally over time to build a snapshot series, matching how
`IntegrationProcessor.solve()` is called once per snapshot. For flows whose
reference domain has a fixed physical extent (e.g. a specific pipe radius),
a paired `build_*_grid(...)` constructs a `Grid` with that domain; the field
function assumes it was built that way.

A `Grid` has no origin: its coordinates start at 0 on every axis. The field
functions shift them (`grid_coordinates(grid, center=...)`) so the flow's
centre, e.g. a vortex or a channel's midline, sits where they expect. The
ranges in the `build_*_grid` docstrings are in those shifted coordinates
unless they say otherwise.
"""

import numpy as np
from scipy.special import jv

from utilities.grid import Grid


def grid_coordinates(grid: Grid, center=(0.0, 0.0, 0.0)):
    """
    Builds the (ny, nx, nz)-shaped X, Y, Z coordinate meshgrid for `grid`,
    following the same convention as `tests.test_utils.create_linear_field`
    (coordinates start at the origin and increase by dx/dy/dz per grid step),
    shifted so that `center` maps to (0, 0, 0).
    """
    x0, y0, z0 = center
    x = np.arange(grid.nx) * grid.dx - x0
    y = np.arange(grid.ny) * grid.dy - y0
    z = np.arange(grid.nz) * grid.dz - z0
    return np.meshgrid(x, y, z, indexing="xy")


# --- Poiseuille flow in a circular duct (3D, steady) -------------------------


def poiseuille_pipe_flow_3d(nx=21, ny=21, nz=41):
    """
    Builds a Grid for a circular duct (radius R=0.01m, length L=0.04m,
    matching the reference implementation) and evaluates the steady
    Poiseuille velocity and pressure fields on it.
    Returns grid, mask, u, v, w, p, rho, mu.
    """
    R = 0.01
    L = 0.04
    u_max = 1.0
    mu = 1e-3
    rho = 1e3

    dx = (2 * R) / (nx - 1)
    dy = (2 * R) / (ny - 1)
    dz = L / (nz - 1)
    # The duct axis is z; x and y are centred on it.
    x = np.arange(nx) * dx - R
    y = np.arange(ny) * dy - R
    z = np.arange(nz) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="xy")
    r = (X ** 2 + Y ** 2) ** 0.5
    mask = r <= R
    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)

    dp_dz = -4.0 * mu * u_max / R ** 2
    W = u_max / R ** 2 * (R ** 2 - r ** 2)
    P = dp_dz * Z
    W[~mask] = 0.0
    P[~mask] = 0.0
    U = np.zeros_like(W)
    V = np.zeros_like(W)

    return grid, mask, U, V, W, P, rho, mu


# --- Ideal (frozen-core) vortex advected by a mean flow (2D) -----------------


def build_advecting_vortex_grid(nx=101, ny=101, H=1e-6):
    """
    Builds the domain used for `advecting_vortex_flow_2d`: 2*L0 by 2*L0, L0 = sqrt(H), grid
    coordinates x, y in [0, 2*L0]. The vortex starts at the domain's centre (L0, L0) and moves along
    +x at U0, so x, y in [-L0, L0] around it holds only at t = 0.
    """
    L0 = H ** 0.5
    dx = (2 * L0) / (nx - 1)
    dy = (2 * L0) / (ny - 1)
    return Grid(dx, nx, dy, ny)


def advecting_vortex_flow_2d(grid: Grid, t, nu=1e-6, H=1e-6, rho=1e3, U0=None):
    """
    Evaluates one snapshot, at time `t`, of an ideal vortex carried by a
    uniform mean flow `U0` (default nu/L0, L0 = sqrt(H)) along x, on a grid
    built by `build_advecting_vortex_grid`. The vortex core shape is frozen
    at diffusion time t_frozen = 0.1*T0 (T0 = L0/U0) — only its center
    advects with time.
    Returns u, v, p.

    This is an inviscid (Euler) solution: `p` balances the momentum equation
    only without the viscous term. Evaluate its pressure gradient with
    nu = 0 (e.g. `PressureGradientEvaluator(..., nu=0.0, ...)`), whatever
    `nu` was passed here. `nu` doesn't set a fluid viscosity: it only shapes
    the frozen core (radius ~ sqrt(4 * nu * t_frozen)) and the default U0.
    A viscous vortex would spread (that is `decaying_vortex_2d`); this one
    doesn't, so nu * laplacian(u), which points around the vortex, is left
    unbalanced, and no pressure (which pushes radially) could balance it. At
    the defaults (Reynolds number U0 * L0 / nu = 1) the mismatch is ~6x
    |grad p|; with nu = 0 the residual is discretization error (~3e-4).
    """
    L0 = H ** 0.5
    if U0 is None:
        U0 = nu / L0
    T0 = L0 / U0
    t_frozen = 0.1 * T0

    xc = U0 * t
    X, Y, _ = grid_coordinates(grid, center=(L0 + xc, L0, 0.0))
    R = np.maximum((X ** 2 + Y ** 2) ** 0.5, 1e-12)

    u_theta_scale = H / (8.0 * np.pi) * R / (nu * t_frozen ** 2)
    u_theta = u_theta_scale * np.exp(-R ** 2 / (4.0 * nu * t_frozen))
    U = -Y / R * u_theta + U0
    V = X / R * u_theta

    pressure_scale = rho * H ** 2 / (64 * np.pi ** 2 * nu * t_frozen ** 3)
    P = -pressure_scale * np.exp(-R ** 2 / (2.0 * nu * t_frozen))

    return U, V, P


# --- Lamb-Oseen vortex ring (2D cross-section and axisymmetric 3D) ----------


def _lamb_oseen_vortex_ring_2d_raw(X, Y, t, r_c0, r_0, V_theta_max, nu):
    alpha = 1.25643  # Davenport et al., 1996, "The structure and development of a wing-tip vortex"
    r_c = (r_c0 ** 2 + 4 * nu * t) ** 0.5
    r_max = alpha ** 0.5 * r_c
    # The core spreads by diffusion with the circulation fixed, so the peak speed falls as
    # r_c0 / r_c: V_theta_max is the peak speed at t = 0. Holding it fixed instead made the
    # circulation (~ 2*pi * V_theta_max * r_max far out) grow with r_c (review item S4).
    peak_speed = V_theta_max * r_c0 / r_c

    def tangential_velocity(R):
        amplitude = peak_speed * (1 + 0.5 / alpha)
        core_factor = 1 - np.exp(-alpha * (R ** 2) / (r_max ** 2))
        return amplitude * (r_max / R) * core_factor

    X1, Y1 = X, Y - r_0
    X2, Y2 = X, Y + r_0
    R1 = (X1 ** 2 + Y1 ** 2) ** 0.5
    R2 = (X2 ** 2 + Y2 ** 2) ** 0.5
    theta1 = np.arctan2(Y1, X1)
    theta2 = np.arctan2(Y2, X2)

    with np.errstate(divide="ignore", invalid="ignore"):
        V_theta1 = tangential_velocity(R1)
        V_theta2 = tangential_velocity(R2)

    # Self-induced ring velocity: each vortex's tangential velocity at the other's centre, 2*r_0 away.
    u_0 = tangential_velocity(2 * r_0)

    U1 = -V_theta1 * np.sin(theta1)
    V1 = V_theta1 * np.cos(theta1)
    U2 = V_theta2 * np.sin(theta2)
    V2 = -V_theta2 * np.cos(theta2)
    for arr in (U1, V1, U2, V2):
        arr[np.isnan(arr)] = 0.0

    return U1 + U2, V1 + V2, u_0


def lamb_oseen_vortex_ring_2d(grid: Grid, t, r_c0, r_0, V_theta_max=0.5, nu=1e-5, center=(0.0, 0.0)):
    """
    Evaluates the 2D cross-section of a Lamb-Oseen vortex ring (a pair of
    counter-rotating Lamb-Oseen vortices at (center_x, center_y +/- r_0)) at
    time `t` on `grid`. The ring's axial/propagation direction is x; `nu` may
    be zero to ignore viscous core growth.
    Each core grows as r_c^2 = r_c0^2 + 4 nu t with its circulation fixed, so
    `V_theta_max`, the peak swirl speed at t = 0, falls as r_c0 / r_c.
    Returns u, v, u_0 (the ring's self-induced axial velocity).
    """
    x0, y0 = center
    X, Y, _ = grid_coordinates(grid, center=(x0, y0, 0.0))
    return _lamb_oseen_vortex_ring_2d_raw(X, Y, t, r_c0, r_0, V_theta_max, nu)


def lamb_oseen_vortex_ring_3d(grid: Grid, t, r_c0, r_0, V_theta_max=0.5, nu=1e-5, center=(0.0, 0.0, 0.0)):
    """
    Evaluates a 3D Lamb-Oseen vortex ring at time `t` on `grid`: a plain
    extension of `lamb_oseen_vortex_ring_2d` to 3D, made by sweeping the 2D
    vortex pair around the z axis (any axial plane through the centerline
    reproduces the 2D field). The ring's axial/propagation direction is z.
    Returns u, v, w, u_0.

    It is not divergence-free: the 2D pair is divergence-free in (z, r), but
    the axisymmetric divergence also has a u_r / r term that the sweep
    doesn't account for (|div u| ~0.6 of |grad u|, not shrinking with grid
    refinement). So it isn't a solution of the incompressible equations; in
    particular, divergence-error weights (utilities.divergence_error) would
    read that divergence as measurement error. Use the 2D version where that
    matters.
    """
    if not grid.is_3d:
        raise ValueError("lamb_oseen_vortex_ring_3d requires a 3D grid.")
    X, Y, Z = grid_coordinates(grid, center=center)
    r = (X ** 2 + Y ** 2) ** 0.5
    phi = np.arctan2(Y, X)

    u_z, u_r, u_0 = _lamb_oseen_vortex_ring_2d_raw(Z, r, t, r_c0, r_0, V_theta_max, nu)
    U = u_r * np.cos(phi)
    V = u_r * np.sin(phi)
    return U, V, u_z, u_0


def build_lamb_oseen_vortex_ring_2d_grid(nx=101, ny=101):
    """Builds the domain used for `lamb_oseen_vortex_ring_2d_advecting`: x in [0, 0.2], y in [-0.05, 0.05]."""
    x_dim = 0.2
    y_dim = 0.1
    dx = x_dim / (nx - 1)
    dy = y_dim / (ny - 1)
    return Grid(dx, nx, dy, ny)


def lamb_oseen_vortex_ring_2d_advecting(grid: Grid, t, U0=1.0, V_theta_max=0.5, nu=1e-5):
    """
    Evaluates one snapshot, at time `t`, of a pair of counter-rotating
    Lamb-Oseen vortices (as in `lamb_oseen_vortex_ring_2d`) advecting along x
    at speed `U0`, on a grid built by `build_lamb_oseen_vortex_ring_2d_grid`.
    The vortex core radius and ring separation are fixed fractions of the
    grid's y-extent, matching the reference geometry.
    Returns u, v.
    """
    x_dim = (grid.nx - 1) * grid.dx
    y_dim = (grid.ny - 1) * grid.dy
    r_c0 = y_dim / 10
    vortex_radius = y_dim / 4
    xc = x_dim * 0.25 + U0 * t

    X, Y, _ = grid_coordinates(grid, center=(xc, y_dim / 2, 0.0))
    U, V, _ = _lamb_oseen_vortex_ring_2d_raw(X, Y, t, r_c0, vortex_radius, V_theta_max, nu)
    return U, V


# --- Periodic 3D flow fields (sin/cos combinations) --------------------------


def build_periodic_flow_grid(nx, ny, nz, dx, dy, dz):
    """Builds an unmasked 3D grid spanning [0, (n-1)*d] per axis, for the periodic 3D flows below."""
    return Grid(dx, nx, dy, ny, dz=dz, nz=nz)


def decaying_advection_3d_flow(grid: Grid, t, nu=1e-6, rho=1e3, U0=0.0, V0=0.0, W0=0.0):
    """
    Evaluates one snapshot, at time `t`, of a synthetic 3D/3C flow field with
    viscous diffusion (uniform decay rate `nu`) and mean driving velocity
    (U0, V0, W0), on a grid built by `build_periodic_flow_grid`.
    Returns u, v, w, p.
    """
    if not grid.is_3d:
        raise ValueError("decaying_advection_3d_flow requires a 3D grid.")
    X, Y, Z = grid_coordinates(grid, center=(U0 * t, V0 * t, W0 * t))
    decay = np.exp(-t * nu)

    U = (np.sin(Z) + np.cos(Y)) * decay + U0
    V = (np.sin(X) + np.cos(Z)) * decay + V0
    W = (np.sin(Y) + np.cos(X)) * decay + W0
    pressure_shape = np.cos(X) * np.sin(Y) + np.sin(X) * np.cos(Z) + np.sin(Z) * np.cos(Y)
    P = -pressure_shape * np.exp(-2.0 * t * nu) * rho

    return U, V, W, P


def advection_taylor_green_vortex_3d(grid: Grid, t, U0=0.0, V0=0.0, W0=0.0):
    """
    Evaluates one snapshot, at time `t`, of a 3D Taylor-Green vortex carried
    by a mean driving velocity (U0, V0, W0), on a grid built by
    `build_periodic_flow_grid`.
    Returns u, v, w.
    """
    if not grid.is_3d:
        raise ValueError("advection_taylor_green_vortex_3d requires a 3D grid.")
    A, B, C = 1.0, 1.0, 1.0
    a, b, c = 1.0, 1.0, -2.0
    X, Y, Z = grid_coordinates(grid, center=(U0 * t, V0 * t, W0 * t))

    U = A * np.cos(a * X) * np.sin(b * Y) * np.sin(c * Z) + U0
    V = B * np.sin(a * X) * np.cos(b * Y) * np.sin(c * Z) + V0
    W = C * np.sin(a * X) * np.sin(b * Y) * np.cos(c * Z) + W0
    return U, V, W


def taylor_green_velocity_3d(grid: Grid):
    """
    Evaluates a divergence-free 3D Taylor-Green-type velocity field (A=B=C=1,
    wavenumbers a=b=1, c=-2, satisfying the incompressibility constraint
    Aa+Bb+Cc=0) on `grid`.
    Returns u, v, w.

    It is only a velocity field: not a steady (or unsteady) Navier-Stokes
    solution, and no pressure goes with it. Use it to test derivative and
    divergence operators, not pressure reconstruction. (It was named
    `taylor_green_vortex_3d_steady`, which suggested otherwise.)
    """
    if not grid.is_3d:
        raise ValueError("taylor_green_velocity_3d requires a 3D grid.")
    A, B, C = 1.0, 1.0, 1.0
    a, b, c = 1.0, 1.0, -2.0
    X, Y, Z = grid_coordinates(grid)

    U = A * np.cos(a * X) * np.sin(b * Y) * np.sin(c * Z)
    V = B * np.sin(a * X) * np.cos(b * Y) * np.sin(c * Z)
    W = C * np.sin(a * X) * np.sin(b * Y) * np.cos(c * Z)
    return U, V, W


# --- Decaying point vortex (2D, Charonko et al. 2010) -----------------------


def build_decaying_vortex_grid(nx=101, ny=101, H=1e-6):
    """Builds the domain used for `decaying_vortex_2d`: x, y in [-3*sqrt(H), 3*sqrt(H)]."""
    L = 3.0 * H ** 0.5
    dx = (2 * L) / (nx - 1)
    dy = (2 * L) / (ny - 1)
    return Grid(dx, nx, dy, ny)


def decaying_vortex_2d(grid: Grid, t, nu=1e-6, H=1e-6, rho=1e3):
    """
    Evaluates one snapshot, at time `t`, of the 2D decaying point vortex used
    in Charonko et al. (2010), centered on a grid built by
    `build_decaying_vortex_grid`. `t` should be > 0 (e.g. starting around
    0.05*T0, T0 = sqrt(H)/(nu/sqrt(H))) to avoid the t -> 0 core singularity.
    Any grid size works: with odd `nx`/`ny` (e.g. the default 101x101) the
    centre is a grid point, where the velocity is set to its limit, 0.
    Returns u, v, p.
    """
    L = 3.0 * H ** 0.5
    X, Y, _ = grid_coordinates(grid, center=(L, L, 0.0))
    R = (X ** 2 + Y ** 2) ** 0.5

    with np.errstate(divide="ignore", invalid="ignore"):
        u_theta_scale = H / (8.0 * np.pi) * R / (nu * t ** 2)
        u_theta = u_theta_scale * np.exp(-R ** 2 / (4.0 * nu * t))
        # At the centre (R = 0) these are 0/0; the true velocity there is 0. Keyed on R rather than
        # on the middle index, which for an even grid size is a regular, non-zero point.
        U = np.where(R == 0, 0.0, -Y / R * u_theta)
        V = np.where(R == 0, 0.0, X / R * u_theta)

    pressure_scale = rho * H ** 2 / (64 * np.pi ** 2 * nu * t ** 3)
    P = -pressure_scale * np.exp(-R ** 2 / (2.0 * nu * t))

    return U, V, P


# --- Oscillating-pressure-gradient channel flow (2D, Charonko et al. 2010) --


def build_womersley_channel_grid(nx=101, ny=101, h=0.004):
    """Builds the domain used for `womersley_channel_flow_2d`: x in [0, 5h], y in [-h, h]."""
    dx = (5 * h) / (nx - 1)
    dy = (2 * h) / (ny - 1)
    return Grid(dx, nx, dy, ny)


def womersley_channel_flow_2d(grid: Grid, t, period=1.0, rho=1000.0, nu=1e-6, h=0.004):
    """
    Evaluates one snapshot, at time `t`, of a 2D channel flow driven by an
    oscillating pressure gradient dP/dx = rho*K + gamma*rho*K*cos(omega*t)
    (Charonko et al., 2010 parameterization), on a grid built by
    `build_womersley_channel_grid`. `period` is the oscillation period (s), so
    omega = 2*pi / period.
    Returns u, v, p, dp_dx_scale (the steady-component pressure-gradient
    scale, for non-dimensionalizing p).
    """
    u_max = 1.0
    K = 2 * nu * u_max / h ** 2
    omega = 2 * np.pi / period
    Lambda = h / np.sqrt(nu / omega)
    gamma = 0.5 * omega * h ** 2 / (2.0 * nu)

    X, Y, _ = grid_coordinates(grid, center=(0.0, h, 0.0))
    dp_dx = rho * K + gamma * rho * K * np.cos(omega * t)

    u_steady = u_max * (1 - Y ** 2 / h ** 2)
    sqrt_i = np.sqrt(1j)
    oscillation_profile = -1j + 1j * np.cosh(sqrt_i * Lambda * (Y / h)) / np.cosh(sqrt_i * Lambda)
    u_oscillation = (K * gamma / omega) * oscillation_profile * np.exp(1j * t * omega)
    U = (u_steady + u_oscillation).real
    V = np.zeros_like(U)
    P = -dp_dx * X

    dp_dx_scale = rho * u_max ** 2
    return U, V, P, dp_dx_scale


# --- Taylor-Green vortex (2D, decaying) --------------------------------------


def build_taylor_green_vortex_2d_grid(nx=101, ny=101, k=1.0):
    """Builds the domain used for `taylor_green_vortex_2d`: x, y in [-pi/k, pi/k]."""
    L = np.pi / k
    dx = (2 * L) / (nx - 1)
    dy = (2 * L) / (ny - 1)
    return Grid(dx, nx, dy, ny)


def taylor_green_vortex_2d(grid: Grid, t, nu=1e-6, rho=1e3, k=1.0, U0=1.0):
    """
    Evaluates one snapshot, at time `t`, of the classic decaying 2D
    Taylor-Green vortex on a grid built by `build_taylor_green_vortex_2d_grid`.
    Returns u, v, p.
    """
    L = np.pi / k
    X, Y, _ = grid_coordinates(grid, center=(L, L, 0.0))
    decay = np.exp(-2.0 * nu * t * k ** 2)

    U = U0 * np.sin(k * X) * np.cos(k * Y) * decay
    V = -U0 * np.cos(k * X) * np.sin(k * Y) * decay
    pressure_shape = np.cos(2.0 * k * X) + np.cos(2.0 * k * Y)
    pressure_decay = np.exp(-4.0 * nu * t * k ** 2)
    P = 0.25 * rho * U0 ** 2 * pressure_shape * pressure_decay

    return U, V, P


# --- Womersley pulsatile pipe flow (1D radial profile, generic) -------------


def womersley_pipe_flow(r, t, R, T, rho, mu, Q_vect):
    """
    Evaluates the physiological Womersley pipe-flow velocity profile at
    radial locations `r` and time `t` (broadcastable arrays) inside a
    circular pipe of radius `R`, driven by the periodic flow-rate waveform
    `Q_vect` (uniformly sampled over one period `T`).
    Reference: Das, Gottliebson, Karve & Banerjee, "Comparison of Hemodynamic
    Endpoints ... Using Womersley Velocity Profile", Mol Cell Biomech 8(1), 2011.
    Returns u, alpha_n_vect (Womersley number per harmonic), Q (flow rate at t).
    """
    Q_vect_fft = np.fft.rfft(Q_vect)
    Mn_vect = 2 * np.abs(Q_vect_fft) / len(Q_vect)
    phin_vect = np.angle(Q_vect_fft)

    r_R = r / R
    omega_0 = 2 * np.pi / T
    Qn_vect = 0.5 * Mn_vect * np.exp(phin_vect * 1j)
    if len(Q_vect) % 2 == 0:
        # The Nyquist term of an even-length real signal appears once in the spectrum, unlike the
        # other harmonics, so it isn't doubled (review item S8).
        Qn_vect[-1] = Qn_vect[-1] * 0.5
    ns = np.arange(len(Mn_vect)).astype(float)
    alpha_n_vect = R * np.sqrt(2 * np.pi * ns * rho / (T * mu))

    u = np.real(2 * Qn_vect[0] * (1.0 - r_R ** 2) / (np.pi * R ** 2))
    # Real from the start: the mean coefficient of a real waveform is real, and every harmonic
    # below adds a real part. (It used to start as Qn_vect[0] + 0j and came back complex.)
    Q = np.real(Qn_vect[0])
    for ct in range(1, len(Mn_vect)):
        jv_base = alpha_n_vect[ct] * 1j ** 1.5
        harmonic = np.exp(1j * ns[ct] * omega_0 * t)

        jv_profile = 1.0 - jv(0, jv_base * r_R) / jv(0, jv_base)
        jv_normalization = 1.0 - 2 * jv(1, jv_base) / (jv_base * jv(0, jv_base))
        jv_term = jv_profile / jv_normalization
        u = u + np.real(2 * Qn_vect[ct] / (np.pi * R ** 2) * jv_term * harmonic)
        Q = Q + np.real(2 * Qn_vect[ct] * harmonic)

    return u, alpha_n_vect, Q


def womersley_pipe_flow_pgrad(r, t, R, T, rho, mu, pgrad_vect):
    """
    Evaluates the velocity profile of pulsatile pipe flow driven by an
    oscillating pressure-gradient waveform `pgrad_vect` (uniformly sampled
    over one period `T`), at radial locations `r` and time `t`.
    Returns u, pgrad (pressure gradient at t), Q (flow rate at t), tau (wall
    shear stress at t).
    """
    pgrad_vect_fft = np.fft.rfft(pgrad_vect)
    Mn_vect = 2 * np.abs(pgrad_vect_fft) / len(pgrad_vect)
    phin_vect = np.angle(pgrad_vect_fft)

    r_R = r / R
    omega_0 = 2 * np.pi / T
    Pn_vect = Mn_vect * np.exp(phin_vect * 1j)
    Pn_vect[0] = Pn_vect[0] * 0.5
    if len(pgrad_vect) % 2 == 0:
        # The Nyquist term of an even-length real signal appears once in the spectrum, unlike the
        # other harmonics, so it isn't doubled either (review item S8).
        Pn_vect[-1] = Pn_vect[-1] * 0.5
    ns = np.arange(len(Mn_vect)).astype(float)
    alpha_n_vect = R * np.sqrt(2 * np.pi * ns * rho / (T * mu))

    u = -np.real(Pn_vect[0] / (4 * mu) * (R ** 2 - r ** 2))
    pgrad = np.real(Pn_vect[0])
    Q = -np.real(Pn_vect[0] * np.pi * R ** 4 / (8 * mu))
    tau = -np.real(Pn_vect[0] * R / 2.0)

    for ct in range(1, len(Mn_vect)):
        jv_base = alpha_n_vect[ct] * 1j ** 1.5
        harmonic = np.exp(1j * ns[ct] * omega_0 * t)
        velocity_scale = 1j * Pn_vect[ct] / (rho * ns[ct] * omega_0)

        jv_term_u = 1 - jv(0, jv_base * r_R) / jv(0, jv_base)
        u = u + np.real(velocity_scale * jv_term_u * harmonic)

        pgrad = pgrad + np.real(Pn_vect[ct] * harmonic)

        jv_term_q = 1.0 - 2 / jv_base * jv(1, jv_base) / jv(0, jv_base)
        Q = Q + np.real(np.pi * R ** 2 * velocity_scale * jv_term_q * harmonic)

        jv_term_tau = jv(1, jv_base) / jv(0, jv_base)
        tau = tau + np.real(-Pn_vect[ct] * R / jv_base * jv_term_tau * harmonic)

    return u, pgrad, Q, tau


# --- Womersley pulsatile pipe flow on a Grid (3D, pressure-gradient-driven) --


def build_womersley_pipe_grid(nx=41, ny=41, nz=11, R=0.01, L=0.04):
    """
    Builds the circular duct used for `womersley_pipe_flow_3d`: the same layout as
    `poiseuille_pipe_flow_3d`, with the duct axis along z, x and y spanning [-R, R] around
    it, and z in [0, L].
    Returns grid, mask (True inside the duct, r <= R).
    """
    dx = (2 * R) / (nx - 1)
    dy = (2 * R) / (ny - 1)
    dz = L / (nz - 1)
    grid = Grid(dx, nx, dy, ny, dz=dz, nz=nz)
    X, Y, _ = grid_coordinates(grid, center=(R, R, 0.0))
    r = np.sqrt(X ** 2 + Y ** 2)
    mask = r <= R
    return grid, mask


def womersley_pipe_flow_3d(grid: Grid, t, R, T, rho, mu, pgrad_vect):
    """
    Evaluates one snapshot, at time `t`, of fully developed pulsatile pipe flow driven by
    the pressure-gradient waveform `pgrad_vect` (uniformly sampled over one period `T`; see
    `womersley_pipe_flow_pgrad`), on a grid built by `build_womersley_pipe_grid` with the
    same `R`.

    The velocity is axial (W) and depends on r only, so the radial profile is evaluated on
    one cross-section and repeated along z. The pressure is P = pgrad(t) * z, 0 at the inlet.
    Velocity and pressure are 0 outside the duct.
    Returns U, V, W, P, pgrad_t (the driving pressure gradient dP/dz at `t`).
    """
    X, Y, Z = grid_coordinates(grid, center=(R, R, 0.0))
    r = np.sqrt(X ** 2 + Y ** 2)
    inside = r <= R

    cross_section_r = r[:, :, 0]
    cross_section_inside = inside[:, :, 0]
    profile = np.zeros_like(cross_section_r)
    u_inside, pgrad_t, _, _ = womersley_pipe_flow_pgrad(
        cross_section_r[cross_section_inside], t, R, T, rho, mu, pgrad_vect
    )
    profile[cross_section_inside] = u_inside

    W = np.broadcast_to(profile[:, :, np.newaxis], grid.shape).copy()
    U = np.zeros_like(W)
    V = np.zeros_like(W)
    P = pgrad_t * Z
    P[~inside] = 0.0
    return U, V, W, P, pgrad_t
