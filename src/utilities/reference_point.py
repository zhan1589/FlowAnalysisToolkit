"""
``ReferencePoint``: where pressure is known, and its value there, for ``solve_pressure_field``.

Pressure is only defined up to a constant per frame (per separate piece of the mask), so the
solve needs at least one point with a known value. Whether the location or the value varies
over time is told by their own shapes, never by how many points are passed::

    ReferencePoint((40, 52, 10), 0.0)                      # fixed point, 0 Pa in every frame
    ReferencePoint((40, 52, 10), p_known)                  # fixed point, p_known of shape (nt,)
    ReferencePoint(path, 0.0)                              # path (nt, 3): the point moves
    [ReferencePoint(a, 0.0), ReferencePoint(b, 0.0)]       # two points, used in every frame

A list always means "these points together, in every frame", whatever its length.

Several points in one piece of the mask are met exactly only by the Poisson formulation; least
squares treats them as soft equations and matches none exactly when they disagree with the
gradient (see ``IntegrationProcessor``).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class ReferencePoint:
    """
    A grid point with a known pressure.

    index: ``(j, i, k)`` grid indices (the toolkit's order), the same in every frame. Or an
        ``(nt, 3)`` integer array: one point per frame, for a point that moves. On a 2D grid,
        ``(j, i)`` / ``(nt, 2)`` work too (``k = 0``).
    value: the pressure there (Pa): a scalar for every frame, or an ``(nt,)`` array, one value
        per frame (e.g. a ground truth sampled at ``index``).
    """

    index: tuple
    value: float = 0.0


def reference_by_frame(reference, nt, mask, mask_is_dynamic):
    """
    Check ``reference`` (a ``ReferencePoint`` or a non-empty list/tuple of them) against the
    series and return ``(points, values)``: per frame, a list of ``(j, i, k)`` tuples and the
    matching list of floats.

    Everything is checked up front, before any solving: the types and shapes, integer indices
    inside the grid, finite values, every point inside its frame's ``mask`` (``grid.shape``, or
    ``(nt,) + grid.shape`` when ``mask_is_dynamic``), and no two points on one voxel in a frame.
    """
    if isinstance(reference, ReferencePoint):
        references = [reference]
    elif isinstance(reference, (list, tuple)) and all(
        isinstance(r, ReferencePoint) for r in reference
    ):
        references = list(reference)
    else:
        raise TypeError(
            "reference must be a ReferencePoint or a list of them, e.g. "
            "ReferencePoint((j, i, k), value); got "
            f"{type(reference).__name__}. (The old ref_points/ref_values arguments were replaced "
            "by reference.)"
        )
    if not references:
        raise ValueError("At least one ReferencePoint is required to fix the pressure level.")

    grid_shape = mask.shape[1:] if mask_is_dynamic else mask.shape
    indices = [_index_by_frame(r.index, nt, grid_shape) for r in references]
    values = [_value_by_frame(r.value, nt, r.index) for r in references]

    for reference_index, index in zip(references, indices):
        frame_masks = mask if mask_is_dynamic else np.broadcast_to(mask, (nt,) + mask.shape)
        inside = frame_masks[(np.arange(nt),) + tuple(index.T)]
        if not inside.all():
            frames = np.flatnonzero(~inside)
            shown = ", ".join(str(t) for t in frames[:5]) + (", ..." if len(frames) > 5 else "")
            raise ValueError(
                f"ReferencePoint at {_describe(reference_index.index)} is outside the mask in "
                f"frame(s) {shown}."
            )

    points = [[tuple(int(c) for c in index[t]) for index in indices] for t in range(nt)]
    for t, frame_points in enumerate(points):
        if len(set(frame_points)) < len(frame_points):
            raise ValueError(f"Two ReferencePoints share a voxel in frame {t}: {frame_points}.")
    frame_values = [[float(value[t]) for value in values] for t in range(nt)]
    return points, frame_values


def _index_by_frame(index, nt, grid_shape):
    """``index`` as an ``(nt, 3)`` int array inside ``grid_shape``."""
    array = np.asarray(index)
    flat = grid_shape[2] == 1
    if flat and array.shape in ((2,), (nt, 2)):
        # A bare (j, i) on a 2D grid gets k = 0, as a bare (ny, nx) mask does (review item I3).
        array = np.concatenate([array, np.zeros(array.shape[:-1] + (1,), dtype=array.dtype)], axis=-1)
    if array.shape == (3,):
        array = np.broadcast_to(array, (nt, 3))
    elif array.shape != (nt, 3):
        bare = f", or (j, i) / an ({nt}, 2) array on this 2D grid" if flat else ""
        raise ValueError(
            f"ReferencePoint index must be (j, i, k) or an ({nt}, 3) array (one per frame){bare}, "
            f"got shape {array.shape}."
        )
    if not (np.issubdtype(array.dtype, np.integer)
            or (np.issubdtype(array.dtype, np.floating) and np.all(array == np.round(array)))):
        raise ValueError(f"ReferencePoint index must be whole grid indices, got {_describe(index)}.")
    array = array.astype(int)
    if np.any(array < 0) or np.any(array >= np.asarray(grid_shape)):
        raise ValueError(
            f"ReferencePoint index {_describe(index)} is outside the grid {tuple(grid_shape)}."
        )
    return array


def _value_by_frame(value, nt, index):
    """``value`` as an ``(nt,)`` float array."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape == ():
        array = np.broadcast_to(array, (nt,))
    elif array.shape != (nt,):
        raise ValueError(
            f"ReferencePoint value must be a scalar or an ({nt},) array (one per frame), got "
            f"shape {array.shape} at {_describe(index)}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"ReferencePoint value at {_describe(index)} must be finite.")
    return array


def _describe(index):
    array = np.asarray(index)
    return str(tuple(array.tolist())) if array.ndim == 1 else f"an array of shape {array.shape}"
