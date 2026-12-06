"""
Pressure-gradient weights from the velocity field's spurious divergence: the
weighting of the WLS pressure method in

    Zhang, J., Brindise, M. C., Rothenberger, S., Schnell, S., Markl, M.,
    Saloner, D., Rayz, V. L., Vlachos, P. P. 4D Flow MRI Pressure Estimation
    Using Velocity Measurement-Error-Based Weighted Least-Squares. IEEE Trans.
    Med. Imaging 39(5):1668-1680, 2020. doi:10.1109/TMI.2019.2954697

Ported from Processing4DFlow/HemodynamicEvaluation/ErrorEstimationFunctions.py
and utility_functions.WLS_pressure_evaluation in the Flow_Reconstruction-main
repo. For an incompressible flow any divergence of the measured velocity is
error. Per frame:

1. Velocity error: the smallest error field with that divergence,
   eps = D^T (D D^T)^-1 D u (D: the discrete divergence on the mask).
2. Pressure-gradient error: eps_g = f(u) - f(u - eps), f being the momentum
   equation (PressureGradientEvaluator; d/dt uses the neighbouring frames'
   eps too).
3. sigma: a Gaussian-weighted RMS of eps_g over neighbouring voxels and frames
   (gaussian_weighted_rms), per component.
4. Weights 1/sigma^2, with sigma^2 floored relative to the frame's mean.

The weights go to LeastSquaresIntegrationProcessor.solve(weights=...), which
gives each face the harmonic mean of its two voxels' weights. The original
code instead averaged eps_g to the faces before step 3; the two agree, up to a
constant, when neighbouring errors are uncorrelated.

`solve_pressure_field(..., weights="divergence")` runs all of this on the
mask's bounding box, inside the solve. `divergence_error_weights` returns
every intermediate field on the full grid, for inspection.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy import ndimage

from utilities.constants import SpatialDimension
from utilities.grid import (
    Grid,
    crop_grid,
    mask_bounding_box,
    normalize_mask,
    normalize_mask_series,
    normalize_velocity_series,
)
from utilities.linear_operators import LinearOperatorFactory
from utilities.pressure_gradient import _series_evaluator
from utilities.sparse_solvers import lsqr_solve, splu_symmetric


@dataclass(frozen=True)
class DivergenceWeightingSpecs:
    """
    Settings of the divergence-error weights.

    sigma_space: Gaussian sigma of the weighted RMS, in voxels along every
        axis (spacing is ignored, as in the original). The window is a cube
        reaching ceil(2 * sigma_space) voxels each way.
    sigma_time: the same in frames; the window reaches ceil(sigma_time)
        frames each way (0: each frame on its own).
    variance_floor: each frame's sigma^2 is raised to at least
        variance_floor times its mean over the mask (all components), so no
        weight exceeds 1 / (variance_floor * mean sigma^2). A frame with no
        divergence at all gets uniform weights. Conditioning (review item I8):
        at the default 1e-6, weights within one frame can differ by up to
        ~1e6. "splu" solves the normal equations, whose condition number is
        the square of the system's, so such a spread costs digits of
        accuracy. If results look noisy or splu and lsqr disagree, raise the
        floor (e.g. 1e-4) or compare with solver_method="lsqr".

    The defaults (2 voxels, 1 frame) are the paper's correlation lengths for
    the second-order central differences, and the window is the original
    code's.
    """

    sigma_space: float = 2.0
    sigma_time: float = 1.0
    variance_floor: float = 1e-6

    def __post_init__(self):
        if not self.sigma_space > 0:
            raise ValueError(f"sigma_space must be > 0, got {self.sigma_space}.")
        if not self.sigma_time >= 0:
            raise ValueError(f"sigma_time must be >= 0, got {self.sigma_time}.")
        if not self.variance_floor > 0:
            raise ValueError(f"variance_floor must be > 0, got {self.variance_floor}.")


class DivergenceErrorEstimate(NamedTuple):
    """
    All fields are (nt,) + grid.shape and 0 outside each frame's mask. Each
    vector field is a tuple of its components, (x, y[, z]).
    """

    velocity_error: tuple
    divergence: np.ndarray
    gradient_error: tuple
    sigma: tuple
    weights: tuple


class DivergenceErrorEstimator:
    """
    The minimum-norm velocity error explaining a velocity field's discrete
    divergence, on one static mask (reused across frames).

    The divergence D = [Dx Dy (Dz)] uses LinearOperatorFactory's first
    derivatives: the same central/one-sided scheme as the pressure gradient.
    D u = D eps has many solutions; eps = D^T (D D^T)^-1 D u is the smallest.

    Choosing `method`:
        - "splu" (default): factorizes D D^T on the first estimate and reuses
          it. D D^T is singular on some masks (a full box, for one), so a
          shift of 1e-12 times its mean diagonal is added. The divergence is
          in the range of D, and D^T removes anything in the null space, so
          the shift doesn't change eps.
        - "lsqr": solves D eps = D u iteratively from zero, which converges
          to the minimum-norm solution. No factorization is held.
    """

    METHODS = ("splu", "lsqr")

    def __init__(self, grid: Grid, mask, method="splu"):
        if method not in self.METHODS:
            raise ValueError(f"Invalid method {method!r}. Must be one of {self.METHODS}.")
        self.grid = grid
        self.method = method
        self.mask = normalize_mask(grid, mask)
        self.index_tuple = np.nonzero(self.mask)
        self.npts = len(self.index_tuple[0])
        factory = LinearOperatorFactory(grid, self.mask)
        dimensions = [SpatialDimension.X, SpatialDimension.Y]
        if grid.is_3d:
            dimensions.append(SpatialDimension.Z)
        self.divergence_operator = sp.hstack(
            [factory.build_first_derivative_soc(d) for d in dimensions], format="csr"
        )
        self._lu = None

    def estimate(self, U_t, V_t, W_t=None):
        """
        One frame's velocity error. U_t, V_t (, W_t) are grid-shaped. Returns
        (velocity_error, divergence): a tuple of grid-shaped error
        components (x, y[, z]), and the divergence of the input, both 0
        outside the mask.
        """
        components = [U_t, V_t] + ([W_t] if self.grid.is_3d else [])
        if self.grid.is_3d and W_t is None:
            raise ValueError("W_t is required for a 3D grid.")
        velocity = np.concatenate(
            [np.asarray(c, dtype=np.float64)[self.index_tuple] for c in components]
        )
        divergence = self.divergence_operator @ velocity
        error = self._minimum_norm(divergence)

        fields = []
        for c in range(len(components)):
            field = np.zeros(self.grid.shape, dtype=np.float64)
            field[self.index_tuple] = error[c * self.npts : (c + 1) * self.npts]
            fields.append(field)
        divergence_field = np.zeros(self.grid.shape, dtype=np.float64)
        divergence_field[self.index_tuple] = divergence
        return tuple(fields), divergence_field

    def _minimum_norm(self, divergence):
        operator = self.divergence_operator
        if self.npts == 0:
            return np.zeros(operator.shape[1])
        if self.method == "lsqr":
            return lsqr_solve(operator, divergence, atol=1e-12, btol=1e-12,
                              iter_lim=10 * operator.shape[1], label="DivergenceErrorEstimator")
        if self._lu is None:
            gram = (operator @ operator.T).tocsc()
            mean_diagonal = gram.diagonal().mean()
            shift = 1e-12 * mean_diagonal if mean_diagonal > 0 else 1.0
            gram = gram + shift * sp.identity(gram.shape[0], format="csc")
            self._lu = splu_symmetric(gram)
        return operator.T @ self._lu.solve(divergence)


def gaussian_weighted_rms(values, masks, sigma_space=2.0, sigma_time=1.0):
    """
    The Gaussian-weighted RMS of `values` around every voxel, over the
    voxels inside the mask:

        sqrt( sum_i w_i v_i^2 / sum_i w_i ),  w_i = exp(-r_s^2 / (2 sigma_space^2)
                                                         - r_t^2 / (2 sigma_time^2))

    r_s in voxels (spacing ignored) and r_t in frames, over a window
    reaching ceil(2 * sigma_space) voxels along each axis and
    ceil(sigma_time) frames each way. The window is a cube, as in the
    original code, so the sums are separable correlations.

    values: (nt, ny, nx, nz). masks: (ny, nx, nz) static or (nt, ny, nx, nz)
    per frame. Returns an array shaped like `values`, 0 outside the mask.
    """
    values = np.asarray(values, dtype=np.float64)
    weight = np.broadcast_to(np.asarray(masks, dtype=bool), values.shape).astype(np.float64)
    numerator = weight * values**2
    denominator = weight.copy()

    space_half = int(np.ceil(2.0 * sigma_space))
    offsets = np.arange(-space_half, space_half + 1)
    space_kernel = np.exp(-0.5 * (offsets / sigma_space) ** 2)
    axes = [(1, space_kernel), (2, space_kernel)]
    if values.shape[3] > 1:
        axes.append((3, space_kernel))
    if sigma_time > 0:
        time_half = int(np.ceil(sigma_time))
        offsets = np.arange(-time_half, time_half + 1)
        axes.append((0, np.exp(-0.5 * (offsets / sigma_time) ** 2)))

    for axis, kernel in axes:
        numerator = ndimage.correlate1d(numerator, kernel, axis=axis, mode="constant", cval=0.0)
        denominator = ndimage.correlate1d(denominator, kernel, axis=axis, mode="constant", cval=0.0)

    rms = np.zeros_like(values)
    inside = weight > 0
    rms[inside] = np.sqrt(numerator[inside] / denominator[inside])
    return rms


def divergence_error_weights(
    grid: Grid,
    U,
    V,
    nu,
    rho,
    dt,
    W=None,
    mask=None,
    gravity_direction=None,
    gradient_method="dense",
    solver_method="splu",
    specs=None,
):
    """
    The divergence-error weights of a velocity series, with every
    intermediate field (see the module docstring), for inspection.

    Inputs follow solve_pressure_field: U, V(, W) shaped (nt,) + grid.shape;
    `mask` None, static (grid.shape) or per frame ((nt,) + grid.shape); on a
    2D grid both may also be bare, without the nz = 1 axis (the results
    keep it);
    `solver_method` ("splu"/"lsqr") picks DivergenceErrorEstimator's method;
    `specs` is a DivergenceWeightingSpecs (None: the defaults).

    Returns a DivergenceErrorEstimate on the full grid. `weights` is what
    solve_pressure_field(weights=...) takes, and gives the same result as
    solve_pressure_field(weights="divergence").

    Memory: this holds about 4 vector fields plus the divergence for the
    whole series on the full grid (13 float64 arrays shaped like U in 3D,
    ~5 GB on a RACLETTE 1 mm grid). To only solve with these weights, pass
    weights="divergence" to solve_pressure_field instead: it works on the
    mask's bounding box and keeps about two vector fields there.
    """
    specs = DivergenceWeightingSpecs() if specs is None else specs
    U, V, W = normalize_velocity_series(grid, U, V, W)
    nt = U.shape[0]
    mask, mask_is_dynamic = normalize_mask_series(grid, mask, nt)
    box = mask_bounding_box(mask)
    if box is None:
        raise ValueError("The mask has no True voxel.")

    frame_box = (slice(None),) + box
    box_grid = crop_grid(grid, box)
    box_mask = mask[frame_box] if mask_is_dynamic else mask[box]
    evaluator, gradient_masks = _series_evaluator(
        box_grid, box_mask, mask_is_dynamic, nu, rho, dt, gradient_method, gravity_direction
    )
    parts = _divergence_weights(
        box_grid,
        U[frame_box],
        V[frame_box],
        W[frame_box] if W is not None else None,
        box_mask,
        mask_is_dynamic,
        evaluator,
        gradient_masks,
        solver_method,
        specs,
        keep_intermediates=True,
    )

    def on_full_grid(array):
        full = np.zeros((nt,) + grid.shape, dtype=np.float64)
        full[frame_box] = array
        return full

    def components_on_full_grid(arrays):
        return tuple(on_full_grid(a) for a in arrays)

    return DivergenceErrorEstimate(
        velocity_error=components_on_full_grid(parts.velocity_error),
        divergence=on_full_grid(parts.divergence),
        gradient_error=components_on_full_grid(parts.gradient_error),
        sigma=components_on_full_grid(parts.sigma),
        weights=components_on_full_grid(parts.weights),
    )


def _divergence_weights(
    grid,
    U,
    V,
    W,
    mask,
    mask_is_dynamic,
    evaluator,
    gradient_masks,
    solver_method,
    specs,
    keep_intermediates=False,
):
    """
    The weights (a tuple of (nt,) + grid.shape arrays, one per component) on
    a grid the caller has already cropped. `evaluator`/`gradient_masks` come
    from _series_evaluator. With keep_intermediates, returns a
    DivergenceErrorEstimate instead; otherwise each stage's arrays are
    reused or dropped as soon as the next stage has them.
    """
    nt = U.shape[0]
    shape = (nt,) + grid.shape
    velocity = [U, V] + ([W] if grid.is_3d else [])
    frame_mask = (lambda t: mask[t]) if mask_is_dynamic else (lambda t: mask)

    # 1. Velocity error, one estimator (and factorization) alive at a time.
    velocity_error = [np.zeros(shape) for _ in velocity]
    divergence = np.zeros(shape) if keep_intermediates else None
    # One estimator for a static mask, else one per frame (a dynamic mask is taken to change
    # every frame; review item P2).
    for frames in ([list(range(nt))] if not mask_is_dynamic else [[t] for t in range(nt)]):
        estimator = DivergenceErrorEstimator(grid, frame_mask(frames[0]), method=solver_method)
        for t in frames:
            errors, frame_divergence = estimator.estimate(*(c[t] for c in velocity))
            for store, error in zip(velocity_error, errors):
                store[t] = error
            if keep_intermediates:
                divergence[t] = frame_divergence
        del estimator

    # 2. Pressure-gradient error. d/dt at frame t uses frames t-1..t+1, so f is evaluated on that
    # window only (evaluate_frame gives the same result as on the whole series).
    gradient_error = [np.zeros(shape) for _ in velocity]
    for t in range(nt):
        lo, hi = max(t - 1, 0), min(t + 2, nt)
        measured = [np.asarray(c[lo:hi], dtype=np.float64) for c in velocity]
        corrected = [m - e[lo:hi] for m, e in zip(measured, velocity_error)]
        window_masks = gradient_masks[lo:hi] if gradient_masks is not None else None
        f_measured = evaluator.evaluate_frame(*_uvw(measured), t - lo, masks=window_masks)
        f_corrected = evaluator.evaluate_frame(*_uvw(corrected), t - lo, masks=window_masks)
        inside = frame_mask(t)
        for store, a, b in zip(gradient_error, f_measured, f_corrected):
            store[t] = np.where(inside, a - b, 0.0)
    if not keep_intermediates:
        del velocity_error

    # 3. sigma per component.
    sigma = []
    for c in range(len(gradient_error)):
        sigma.append(gaussian_weighted_rms(gradient_error[c], mask, specs.sigma_space, specs.sigma_time))
        if not keep_intermediates:
            gradient_error[c] = None

    # 4. Weights 1/sigma^2, in place unless the sigmas are kept.
    weights = [s.copy() for s in sigma] if keep_intermediates else sigma
    _inverse_variance_weights(weights, mask, mask_is_dynamic, specs.variance_floor)

    if not keep_intermediates:
        return tuple(weights)
    return DivergenceErrorEstimate(
        velocity_error=tuple(velocity_error),
        divergence=divergence,
        gradient_error=tuple(gradient_error),
        sigma=tuple(sigma),
        weights=tuple(weights),
    )


def _uvw(components):
    """(U, V, W) for evaluate_frame from a list of 2 or 3 components."""
    return components[0], components[1], components[2] if len(components) == 3 else None


def _inverse_variance_weights(sigmas, mask, mask_is_dynamic, variance_floor):
    """
    Turn the per-component sigma arrays into weights, in place: per frame,
    1 / max(sigma^2, variance_floor * mean sigma^2), the mean taken over the
    frame's mask and all components; 1 everywhere inside if that mean is 0;
    0 outside the mask.
    """
    for t in range(sigmas[0].shape[0]):
        inside = mask[t] if mask_is_dynamic else mask
        variances = [s[t][inside] ** 2 for s in sigmas]
        total = sum(v.size for v in variances)
        mean_variance = sum(v.sum() for v in variances) / total if total else 0.0
        for s, variance in zip(sigmas, variances):
            frame = s[t]
            frame[...] = 0.0
            if mean_variance > 0:
                frame[inside] = 1.0 / np.maximum(variance, variance_floor * mean_variance)
            else:
                frame[inside] = 1.0
