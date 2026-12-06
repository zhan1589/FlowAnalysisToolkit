import warnings

import numpy as np

from utilities.constants import SpatialDimension
from utilities.grid import Grid, normalize_mask, validate_velocity_components
from utilities.numerical_difference import (
    LinearOperatorDifference,
    first_derivative_soc,
    second_derivative_soc,
)

_AXIS_BY_DIMENSION = {
    SpatialDimension.X: 1,
    SpatialDimension.Y: 0,
    SpatialDimension.Z: 2,
}
_SPACING_ATTR_BY_DIMENSION = {
    SpatialDimension.X: "dx",
    SpatialDimension.Y: "dy",
    SpatialDimension.Z: "dz",
}

_GRAVITY_CONSTANT = 9.8


class SingleFrameWarning(UserWarning):
    """A one-frame series: du/dt can't be estimated and is taken as 0."""


def _series_evaluator(grid, mask, mask_is_dynamic, nu, rho, dt, gradient_method, gravity_direction):
    """
    The PressureGradientEvaluator for a series whose mask is static or per
    frame (see normalize_mask_series), and the `masks` to pass to
    evaluate/evaluate_frame (None for a static mask). A per-frame mask
    needs gradient_method="dense".
    """
    if mask_is_dynamic:
        if gradient_method != "dense":
            raise ValueError(
                "A dynamic (per-frame) mask requires gradient_method='dense'; "
                "'linear_operator' caches a single sparse operator and can't track "
                "a changing mask."
            )
        evaluator = PressureGradientEvaluator(
            grid, None, nu, rho, dt, method="dense", gravity_direction=gravity_direction
        )
        return evaluator, mask
    evaluator = PressureGradientEvaluator(
        grid, mask, nu, rho, dt, method=gradient_method, gravity_direction=gravity_direction
    )
    return evaluator, None


class PressureGradientEvaluator:
    """
    Evaluates the pressure gradient from a velocity field's time series via
    the (non-conservative form of the) Navier-Stokes momentum equation:

        grad(P) = mu * laplacian(u) - rho * du/dt - rho * (u . grad(u)) + rho * g

    Reference: FlowReconstruction3D/EvaluatePressureGradient.py in the
    Flow_Reconstruction-main repo.

    `gravity_direction`: the direction of g as (x, y, z) in grid coordinates,
    i.e. along the grid's axes (x = columns/i, y = rows/j, z = layers/k), the
    same order as the gradient components. It is normalised and scaled to
    9.8 m/s^2. None (default) or a zero vector means no gravity term. For a
    grid tilted in world space (e.g. RACLETTE), rotate a world direction into
    grid axes first, e.g. `series.rotation.T @ g_world`.

    Choosing `method`:
        - "dense" (default): spatial derivatives are computed via
          first_derivative_soc/second_derivative_soc directly on the dense
          arrays, redone from scratch every call. No operator to build, so
          it's cheaper for few snapshots, and it supports a time-varying mask
          (`masks`), since each frame's derivative is evaluated against that
          frame's own mask.
        - "linear_operator": spatial derivatives are computed via
          LinearOperatorDifference, which caches one sparse operator per
          dimension and reuses it (a fast matrix-vector multiply) across
          every time snapshot. Requires a single, time-invariant mask (the
          one passed to __init__); `evaluate()` raises if per-frame `masks`
          are supplied. Best for many snapshots on the same static domain.

    The temporal derivative (d/dt) always uses first_derivative_soc over the
    time axis (axis 0) regardless of `method`, since Grid/LinearOperatorFactory
    have no notion of a time axis; central difference is used for interior
    time steps and a one-sided difference at the first/last time step (or
    wherever a point's mask turns on/off between adjacent frames).
    """

    METHODS = ("dense", "linear_operator")

    def __init__(self, grid: Grid, mask, nu, rho, dt, method="dense", gravity_direction=None):
        if method not in self.METHODS:
            raise ValueError(f"Invalid method {method!r}. Must be one of {self.METHODS}.")
        self.grid = grid
        self.mask = normalize_mask(grid, mask)
        self.nu = nu
        self.rho = rho
        self.dt = dt
        self.method = method
        self.gravity = self._resolve_gravity(gravity_direction)
        if method == "linear_operator":
            self.difference = LinearOperatorDifference(grid, self.mask)
        else:
            self.difference = None

    @staticmethod
    def _resolve_gravity(gravity_direction):
        # gravity_direction is (x, y, z) along the grid's own axes: x along columns (i), y along
        # rows (j), z along layers (k). That is the order of the gradient components, not the
        # (j, i, k) index order, and not world/scanner axes (on an oblique grid, rotate a world
        # direction into grid axes first). None or a zero vector means no gravity (review I3).
        if gravity_direction is None:
            return (0.0, 0.0, 0.0)
        g_x, g_y, g_z = (float(g) for g in gravity_direction)
        norm = (g_x**2 + g_y**2 + g_z**2) ** 0.5
        if norm == 0.0:
            return (0.0, 0.0, 0.0)
        return (
            _GRAVITY_CONSTANT * g_x / norm,
            _GRAVITY_CONSTANT * g_y / norm,
            _GRAVITY_CONSTANT * g_z / norm,
        )

    def _first_derivative(self, data, dimension: SpatialDimension, mask):
        if self.method == "linear_operator":
            return self.difference.first_derivative(data, dimension)
        spacing = getattr(self.grid, _SPACING_ATTR_BY_DIMENSION[dimension])
        return first_derivative_soc(data, mask, spacing, _AXIS_BY_DIMENSION[dimension])

    def _second_derivative(self, data, dimension: SpatialDimension, mask):
        if self.method == "linear_operator":
            return self.difference.second_derivative(data, dimension)
        spacing = getattr(self.grid, _SPACING_ATTR_BY_DIMENSION[dimension])
        return second_derivative_soc(data, mask, spacing, _AXIS_BY_DIMENSION[dimension])

    def evaluate(self, U, V, W=None, masks=None):
        """
        Evaluates the pressure gradient from a velocity field's time series.

        Parameters:
        U, V: 4D arrays (nt, ny, nx, nz) of the x/y velocity components.
        W: 4D array (nt, ny, nx, nz) of the z velocity component; required
           for a 3D grid, must be None for a 2D grid.
        masks: optional 4D boolean array (nt, ny, nx, nz) giving each time
           frame's own mask, for a time-varying domain. Only valid with
           method="dense"; if None, the mask passed to __init__ is used for
           every frame.

        Returns:
        dP_dx, dP_dy, dP_dz: 4D arrays (nt, ny, nx, nz) of the pressure
        gradient components. dP_dz is None for a 2D grid.

        To keep only one frame's gradient in memory at a time, call
        `evaluate_frame` per frame instead; this is a loop over it.
        """
        self._check_inputs(U, V, W, masks)
        dP_dx = np.zeros(U.shape, dtype=np.float64)
        dP_dy = np.zeros(U.shape, dtype=np.float64)
        dP_dz = np.zeros(U.shape, dtype=np.float64) if self.grid.is_3d else None
        for t in range(U.shape[0]):
            gx, gy, gz = self.evaluate_frame(U, V, W, t, masks=masks)
            dP_dx[t] = gx
            dP_dy[t] = gy
            if self.grid.is_3d:
                dP_dz[t] = gz
        return dP_dx, dP_dy, dP_dz

    def _check_inputs(self, U, V, W, masks):
        if masks is not None and self.method != "dense":
            raise ValueError(
                "Per-frame masks are only supported with method='dense'; "
                "method='linear_operator' always uses the grid's static mask."
            )
        validate_velocity_components(self.grid, W)

        # ValueError, not assert, so the checks survive `python -O` (review item I3).
        U_shape = np.shape(U)
        if U_shape[1:] != self.grid.shape:
            raise ValueError(f"U has shape {U_shape}; expected (nt,) + {self.grid.shape}.")
        for name, array in (("V", V), ("W", W), ("masks", masks)):
            if array is not None and np.shape(array) != U_shape:
                raise ValueError(f"{name} has shape {np.shape(array)}; expected U's {U_shape}.")
        if U_shape[0] == 1:
            warnings.warn(
                "The series has one frame, so du/dt can't be estimated and is taken as 0: the "
                "pressure gradient is that of a steady flow. Pass several frames for unsteady "
                "flow.",
                SingleFrameWarning,
                stacklevel=3,
            )

    def _temporal_derivative(self, data, masks, t):
        """
        d(data)/dt at frame t, from frames t-1..t+1 only. Identical to frame t
        of first_derivative_soc over the whole series along axis 0: central
        where both neighbouring frames are valid, one-sided where only one is.
        """
        lo, hi = max(t - 1, 0), min(t + 2, data.shape[0])
        if masks is None:
            window_mask = np.broadcast_to(self.mask, (hi - lo,) + self.grid.shape)
        else:
            window_mask = masks[lo:hi]
        return first_derivative_soc(data[lo:hi], window_mask, self.dt, axis=0)[t - lo]

    def evaluate_frame(self, U, V, W, t, masks=None):
        """
        The pressure gradient at frame `t` only; same inputs as `evaluate`
        (whole series, since d/dt needs frames t-1 and t+1). Returns dP_dx,
        dP_dy, dP_dz shaped grid.shape (dP_dz None on a 2D grid), equal to
        frame t of `evaluate`'s output.
        """
        self._check_inputs(U, V, W, masks)
        g_x, g_y, g_z = self.gravity
        mask_t = self.mask if masks is None else masks[t]
        dU_dt = self._temporal_derivative(U, masks, t)
        dV_dt = self._temporal_derivative(V, masks, t)
        dW_dt = self._temporal_derivative(W, masks, t) if self.grid.is_3d else None

        U_t = np.asarray(U[t], dtype=np.float64)
        V_t = np.asarray(V[t], dtype=np.float64)

        dU_dx = self._first_derivative(U_t, SpatialDimension.X, mask_t)
        dU_dy = self._first_derivative(U_t, SpatialDimension.Y, mask_t)
        dV_dx = self._first_derivative(V_t, SpatialDimension.X, mask_t)
        dV_dy = self._first_derivative(V_t, SpatialDimension.Y, mask_t)

        d2U_dx2 = self._second_derivative(U_t, SpatialDimension.X, mask_t)
        d2U_dy2 = self._second_derivative(U_t, SpatialDimension.Y, mask_t)
        d2V_dx2 = self._second_derivative(V_t, SpatialDimension.X, mask_t)
        d2V_dy2 = self._second_derivative(V_t, SpatialDimension.Y, mask_t)

        advection_x = U_t * dU_dx + V_t * dU_dy
        advection_y = U_t * dV_dx + V_t * dV_dy
        viscous_x = d2U_dx2 + d2U_dy2
        viscous_y = d2V_dx2 + d2V_dy2

        if self.grid.is_3d:
            W_t = np.asarray(W[t], dtype=np.float64)
            dU_dz = self._first_derivative(U_t, SpatialDimension.Z, mask_t)
            dV_dz = self._first_derivative(V_t, SpatialDimension.Z, mask_t)
            dW_dx = self._first_derivative(W_t, SpatialDimension.X, mask_t)
            dW_dy = self._first_derivative(W_t, SpatialDimension.Y, mask_t)
            dW_dz = self._first_derivative(W_t, SpatialDimension.Z, mask_t)

            d2U_dz2 = self._second_derivative(U_t, SpatialDimension.Z, mask_t)
            d2V_dz2 = self._second_derivative(V_t, SpatialDimension.Z, mask_t)
            d2W_dx2 = self._second_derivative(W_t, SpatialDimension.X, mask_t)
            d2W_dy2 = self._second_derivative(W_t, SpatialDimension.Y, mask_t)
            d2W_dz2 = self._second_derivative(W_t, SpatialDimension.Z, mask_t)

            advection_x = advection_x + W_t * dU_dz
            advection_y = advection_y + W_t * dV_dz
            advection_z = U_t * dW_dx + V_t * dW_dy + W_t * dW_dz
            viscous_x = viscous_x + d2U_dz2
            viscous_y = viscous_y + d2V_dz2
            viscous_z = d2W_dx2 + d2W_dy2 + d2W_dz2

        dP_dx = self._momentum_balance(viscous_x, dU_dt, advection_x, g_x)
        dP_dy = self._momentum_balance(viscous_y, dV_dt, advection_y, g_y)
        dP_dz = None
        if self.grid.is_3d:
            dP_dz = self._momentum_balance(viscous_z, dW_dt, advection_z, g_z)

        return dP_dx, dP_dy, dP_dz

    def _momentum_balance(self, laplacian, du_dt, advection, gravity):
        """One component of grad(P) = mu * laplacian(u) - rho * du/dt - rho * (u . grad(u)) + rho * g."""
        mu = self.nu * self.rho
        viscous_term = mu * laplacian
        temporal_term = self.rho * du_dt
        advection_term = self.rho * advection
        gravity_term = self.rho * gravity
        return viscous_term - temporal_term - advection_term + gravity_term
