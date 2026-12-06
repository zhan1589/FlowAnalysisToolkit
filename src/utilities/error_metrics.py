"""
Per-frame error metrics for comparing a time series of fields (e.g. a reconstructed pressure)
against a reference (e.g. an analytic or ground-truth pressure).

Arrays have a leading time axis: ``(nt,) + frame_shape``, with ``frame_shape`` usually a grid's
``(ny, nx, nz)``. Errors are taken over the voxels inside ``mask`` in each frame:

- ``mask=None``: every voxel.
- a ``frame_shape`` mask: the same voxels in every frame (a static domain).
- an ``(nt,) + frame_shape`` mask: its own voxels per frame (a domain that moves over time).
"""

import numpy as np


def rmse_per_frame(estimate, reference, mask=None):
    """
    Root-mean-square of ``estimate - reference`` over the voxels inside ``mask``, per frame.

    ``reference`` only has to broadcast to ``estimate``'s shape, e.g. one value per frame
    shaped ``(nt, 1, 1, 1)``. Returns an ``(nt,)`` array; a frame with no voxel inside the
    mask gets NaN.
    """
    rmse = []
    for frame_error in _frame_errors(estimate, reference, mask):
        if frame_error.size == 0:
            rmse.append(np.nan)
            continue
        mean_squared_error = np.mean(frame_error ** 2)
        rmse.append(np.sqrt(mean_squared_error))
    return np.array(rmse)


def _frame_errors(estimate, reference, mask):
    """``estimate - reference`` at the voxels inside each frame's mask, one 1D array per frame."""
    estimate = np.asarray(estimate, dtype=float)
    if estimate.ndim < 1:
        raise ValueError("estimate needs a leading time axis.")
    error = estimate - np.asarray(reference, dtype=float)
    if error.shape != estimate.shape:
        raise ValueError(
            f"reference must broadcast to estimate's shape {estimate.shape}, "
            f"but the difference has shape {error.shape}."
        )

    frame_shape = estimate.shape[1:]
    if mask is None:
        masks = np.ones(estimate.shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape == frame_shape:
            masks = np.broadcast_to(mask, estimate.shape)
        elif mask.shape == estimate.shape:
            masks = mask
        else:
            raise ValueError(
                f"mask must have the frame shape {frame_shape} or the full shape "
                f"{estimate.shape}, got {mask.shape}."
            )

    return [error[t][masks[t]] for t in range(estimate.shape[0])]
