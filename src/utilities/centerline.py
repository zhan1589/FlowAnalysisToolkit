"""
Centrelines of tubular masks (e.g. a vessel lumen), from scikit-image's skeletonization.

scikit-image is imported only when a centreline is computed, so the rest of ``utilities`` keeps
needing only NumPy and SciPy.
"""

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph


def vessel_centerline(mask, spacing=(1.0, 1.0, 1.0)):
    """
    The centreline of a tube-shaped ``mask``, as an ``(n, 3)`` int array of ``(j, i, k)`` grid
    points running from one end of the tube to the other, each a face, edge or corner neighbour
    of the next.

    ``skimage.morphology.skeletonize`` thins the mask to a one-voxel-wide skeleton (Lee's method
    in 3D). The centreline is the longest path through that skeleton, measured in the units of
    ``spacing`` (``(dx, dy, dz)``), which drops any short side spurs the thinning leaves. Its ends
    stop about one tube radius short of a blunt end of the mask, as thinning does. The thinning
    itself works in voxels, so it ignores ``spacing``; only the choice of the longest path uses it.

    A per-frame ``(nt, ny, nx, nz)`` mask is first reduced to the points inside every frame. A
    ``(ny, nx, 1)`` mask is skeletonized in 2D. Which end comes first is arbitrary: orient the
    result with other information, e.g. the flow direction (``datahandler.aorta_centerline``).

    A mask that thins away to nothing (small or compact, e.g. an even-sized cube) raises
    ``ValueError``. A closed loop (a ring) has no ends; the longest path then runs about half
    way round it.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 4:
        mask = mask.all(axis=0)
    if mask.ndim != 3:
        raise ValueError(f"mask must be (ny, nx, nz) or (nt, ny, nx, nz), got {mask.shape}")
    if not mask.any():
        raise ValueError("mask has no point (inside every frame) to build a centreline from.")

    skeleton = _skeletonize(mask)
    points = np.argwhere(skeleton)
    if len(points) == 0:
        # E.g. an even-sized compact block (a 2³ or 4³ cube) thins away completely (review I6).
        raise ValueError(
            f"Skeletonizing the mask ({int(mask.sum())} voxels) left no point, so it has no "
            "centreline. This happens for small or compact masks, such as an even-sized cube; a "
            "centreline needs a tube-shaped mask."
        )
    if len(points) == 1:
        return points

    graph = _neighbour_graph(skeleton, points, spacing)

    # Keep the largest connected piece of the skeleton.
    _, piece = csgraph.connected_components(graph, directed=False)
    largest_piece = np.argmax(np.bincount(piece))
    start = int(np.flatnonzero(piece == largest_piece)[0])

    # The farthest point from any point of a tree is one end of its longest path, and the
    # farthest point from that end is the other end (a "double sweep").
    distance = csgraph.dijkstra(graph, directed=False, indices=start)
    first_end = _farthest(distance)
    distance, previous = csgraph.dijkstra(
        graph, directed=False, indices=first_end, return_predecessors=True
    )
    second_end = _farthest(distance)

    path = [second_end]
    while path[-1] != first_end:
        path.append(int(previous[path[-1]]))
    return points[path[::-1]]


def _skeletonize(mask):
    try:
        from skimage.morphology import skeletonize
    except ImportError as exc:
        raise ImportError(
            "vessel_centerline requires scikit-image (pip install scikit-image)."
        ) from exc
    if mask.shape[2] == 1:
        return skeletonize(mask[:, :, 0])[:, :, np.newaxis].astype(bool)
    return skeletonize(mask).astype(bool)


def _neighbour_graph(skeleton, points, spacing):
    """Sparse graph linking every skeleton point to its 26 neighbours, weighted by distance."""
    index = np.full(skeleton.shape, -1)
    index[tuple(points.T)] = np.arange(len(points))
    padded = np.pad(index, 1, constant_values=-1)

    dx, dy, dz = spacing
    step_lengths = np.array([dy, dx, dz], dtype=float)
    rows, cols, weights = [], [], []
    for offset in np.ndindex(3, 3, 3):
        offset = np.array(offset) - 1
        # Each pair once: only offsets that come after (0, 0, 0) in lexicographic order.
        if tuple(offset) <= (0, 0, 0):
            continue
        neighbour = padded[tuple((points + 1 + offset).T)]
        linked = neighbour >= 0
        rows.append(np.flatnonzero(linked))
        cols.append(neighbour[linked])
        length = float(np.linalg.norm(offset * step_lengths))
        weights.append(np.full(np.count_nonzero(linked), length))

    n = len(points)
    return sparse.coo_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()


def _farthest(distance):
    reachable = np.isfinite(distance)
    return int(np.flatnonzero(reachable)[np.argmax(distance[reachable])])
