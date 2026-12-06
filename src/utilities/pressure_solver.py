import numpy as np

from utilities.divergence_error import DivergenceWeightingSpecs, _divergence_weights
from utilities.grid import (
    Grid,
    crop_grid,
    mask_bounding_box,
    normalize_mask_series,
    normalize_velocity_series,
    series_array,
    series_shapes_text,
)
from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
from utilities.poisson_integration_processor import PoissonIntegrationProcessor
from utilities.pressure_gradient import _series_evaluator
from utilities.reference_point import ReferencePoint, reference_by_frame

_INTEGRATION_PROCESSOR_CLASSES = {
    "least_squares": LeastSquaresIntegrationProcessor,
    "poisson": PoissonIntegrationProcessor,
}


def _divergence_specs(weights):
    """The DivergenceWeightingSpecs that `weights` names, or None for array weights / None."""
    if isinstance(weights, DivergenceWeightingSpecs):
        return weights
    if isinstance(weights, str):
        if weights == "divergence":
            return DivergenceWeightingSpecs()
        raise ValueError(
            f"Unknown weights {weights!r}; the only named weighting is 'divergence'."
        )
    return None


def _weights_by_frame(weights, nt, grid):
    """
    Return a function mapping a frame index to that frame's weights, as
    `LeastSquaresIntegrationProcessor.solve` takes them. Static or per-frame
    is told from the shape, as for `mask` (bare 2D shapes included).
    """
    if weights is None:
        return lambda t: None
    is_tuple = isinstance(weights, (list, tuple))
    raw = [np.asarray(w) for w in (weights if is_tuple else [weights])]
    matched = [series_array(grid, w, nt) for w in raw]
    layouts = {None if m is None else m[1] for m in matched}
    if layouts == {False} or layouts == {True}:
        components = [m[0] for m in matched]
        if layouts == {False}:
            static = tuple(components) if is_tuple else components[0]
            return lambda t: static
        return lambda t: tuple(c[t] for c in components) if is_tuple else components[0][t]
    static, per_frame = series_shapes_text(grid, nt)
    raise ValueError(
        f"weights shape(s) {sorted({w.shape for w in raw})} must all be either the static shape "
        f"{static} or the per-frame shape {per_frame}."
    )


def solve_pressure_field(
    grid: Grid,
    U,
    V,
    nu,
    rho,
    dt,
    reference,
    W=None,
    mask=None,
    gravity_direction=None,
    gradient_method="dense",
    integration_method="least_squares",
    solver_method="lsqr",
    weights=None,
):
    """
    Computes the pressure field from a velocity field's time series, end to
    end: evaluates the pressure gradient via the Navier-Stokes momentum
    equation (PressureGradientEvaluator), then reconstructs pressure from
    that gradient (LeastSquaresIntegrationProcessor or
    PoissonIntegrationProcessor).

    On a 2D grid, the in-plane pressure estimate assumes that through-plane
    advection and viscous terms are negligible.

    Parameters:
    U, V, W: (nt,) + grid.shape velocity components (W required iff
        grid.is_3d, matching PressureGradientEvaluator.evaluate's convention).
        On a 2D grid, every grid-shaped input (velocity, mask, weights) may
        also be given bare, without the trailing nz = 1 axis: (nt, ny, nx),
        (ny, nx). P is still returned with that axis.
    mask: None -> an all-True mask, static (same domain every frame).
        Array shaped grid.shape -> static.
        Array shaped (nt,) + grid.shape -> dynamic, one mask per frame.
    reference: where pressure is known, fixing the otherwise free constant:
        a ReferencePoint((j, i, k), value), or a list of them (all used in
        every frame, e.g. one per separate piece of the mask). Each point's
        index may be (nt, 3) to move with the frames, and its value (nt,)
        for one value per frame; see utilities.reference_point. Everything
        is checked before solving, including that each point is inside its
        frame's mask. With several points in one piece, "poisson" meets
        every value exactly, while "least_squares" treats them as soft
        constraints (weight 1), so inconsistent values are each missed a
        little.
    gravity_direction: passed to PressureGradientEvaluator: (x, y, z) along
        the grid's axes (not (j, i, k)); None or a zero vector for no gravity.
    gradient_method: "dense" or "linear_operator", passed to
        PressureGradientEvaluator. A dynamic mask requires "dense".
    integration_method: "least_squares" or "poisson" -- which
        IntegrationProcessor subclass reconstructs pressure from the
        gradient each frame.
    solver_method: "lsqr" or "splu" -- passed as the chosen
        IntegrationProcessor subclass's own `method`, i.e. how its linear
        system gets solved. Distinct from `integration_method`, which picks
        the formulation itself; both formulations happen to support the
        same two solver methods.
    weights: optional weights on the pressure-gradient values, one per value
        (see LeastSquaresIntegrationProcessor; least_squares only). None ->
        unweighted. An array shaped grid.shape -> static, all components;
        shaped (nt,) + grid.shape -> per frame. Or a tuple (weights_x,
        weights_y[, weights_z]) of arrays, all static or all per frame. Values
        outside each frame's mask are ignored.
        Or "divergence" (or a DivergenceWeightingSpecs, for other settings):
        weights estimated from the velocity's own spurious divergence, the
        WLS of Zhang et al., IEEE TMI 2020 (see utilities.divergence_error).
        They are built inside the solve on the mask's bounding box; the
        divergence step uses `solver_method` too.

    Returns:
    P: pressure field, shaped like U (nt, ny, nx, nz), 0 outside each
    frame's mask.

    Memory: the work is done on the bounding box of the mask over all
    frames, one frame at a time (gradient, then solve), and only one
    IntegrationProcessor exists at a time. Apart from the inputs and P, what
    is held is about one frame's worth of arrays on that box plus one
    factorization. weights="divergence" adds two vector fields for the
    whole series on the box (velocity error, then gradient error / weights),
    plus one divergence factorization at a time while they are built.
    """
    if integration_method not in _INTEGRATION_PROCESSOR_CLASSES:
        raise ValueError(
            f"Invalid integration_method {integration_method!r}. "
            f"Must be one of {tuple(_INTEGRATION_PROCESSOR_CLASSES)}."
        )
    integration_processor_class = _INTEGRATION_PROCESSOR_CLASSES[integration_method]
    if weights is not None and integration_method != "least_squares":
        raise ValueError("weights are only supported with integration_method='least_squares'.")
    divergence_specs = _divergence_specs(weights)

    U, V, W = normalize_velocity_series(grid, U, V, W)
    nt = U.shape[0]
    mask, mask_is_dynamic = normalize_mask_series(grid, mask, nt)
    if divergence_specs is None:
        frame_weights = _weights_by_frame(weights, nt, grid)

    ref_points, ref_values = reference_by_frame(reference, nt, mask, mask_is_dynamic)

    # Work on the bounding box of the lumen over all frames (views, no copies). Nothing outside
    # it is ever read: the stencils treat the array edge like a masked-out voxel, so the result is
    # identical, just cheaper. P is put back into the full grid at the end.
    box = mask_bounding_box(mask)
    full_shape = grid.shape
    if box is not None:
        offset = tuple(s.start for s in box)
        grid = crop_grid(grid, box)
        frame_box = (slice(None),) + box
        U, V = U[frame_box], V[frame_box]
        W = W[frame_box] if W is not None else None
        mask = mask[frame_box] if mask_is_dynamic else mask[box]
        # Every point is inside its frame's mask (checked above), so inside the box.
        ref_points = [
            [tuple(c - o for c, o in zip(point, offset)) for point in points]
            for points in ref_points
        ]
        if divergence_specs is None:
            uncropped_weights = frame_weights
            frame_weights = lambda t: _crop_weights(uncropped_weights(t), box)

    pressure_gradient_evaluator, gradient_masks = _series_evaluator(
        grid, mask, mask_is_dynamic, nu, rho, dt, gradient_method, gravity_direction
    )

    if divergence_specs is not None:
        divergence_weights = _divergence_weights(
            grid, U, V, W, mask, mask_is_dynamic, pressure_gradient_evaluator, gradient_masks,
            solver_method, divergence_specs,
        )
        frame_weights = lambda t: tuple(w[t] for w in divergence_weights)

    frame_mask = lambda t: mask[t] if mask_is_dynamic else mask

    # One IntegrationProcessor (and factorization) for the whole series when the setup is static
    # (static mask, same reference points every frame), else a new one per frame, dropped before
    # the next is built: holding them all would keep every frame's factorization. A dynamic mask
    # is taken to change every frame, so frames that happen to share one aren't grouped (review
    # item P2: grouping kept a copy of every frame's mask as a dict key for no real gain).
    static_setup = not mask_is_dynamic and all(points == ref_points[0] for points in ref_points)
    batches = [list(range(nt))] if static_setup else [[t] for t in range(nt)]

    # Each frame's gradient is computed just before its solve, so only one frame's is held.
    P = np.zeros((nt,) + full_shape, dtype=np.float64)
    P_work = P[(slice(None),) + box] if box is not None else P
    for frames in batches:
        first = frames[0]
        processor = integration_processor_class(
            grid, frame_mask(first), ref_points[first], method=solver_method
        )
        for t in frames:
            dP_dx, dP_dy, dP_dz = pressure_gradient_evaluator.evaluate_frame(
                U, V, W, t, masks=gradient_masks
            )
            P_work[t] = processor.solve(
                dP_dx, dP_dy, dP_dz, ref_values=ref_values[t],
                weights=frame_weights(t),
            )
        del processor

    return P


def _crop_weights(weights, box):
    if weights is None:
        return None
    if isinstance(weights, tuple):
        return tuple(w[box] for w in weights)
    return weights[box]
