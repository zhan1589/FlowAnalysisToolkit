import numpy as np
import pytest

pytest.importorskip("skimage")

from utilities.centerline import vessel_centerline


def _u_tube(radius=2):
    """
    A tube of square cross-section bent into a U in the j-i plane: down along i = 4, across
    along j = 30, back up along i = 24. The tube's axis runs from (4, 4) to (4, 24).
    """
    mask = np.zeros((36, 30, 2 * radius + 3), dtype=bool)
    k = slice(1, 2 * radius + 2)
    r = radius
    mask[4 - r:30 + r + 1, 4 - r:4 + r + 1, k] = True    # first arm
    mask[30 - r:30 + r + 1, 4 - r:24 + r + 1, k] = True  # bottom
    mask[4 - r:30 + r + 1, 24 - r:24 + r + 1, k] = True  # second arm
    return mask


def _assert_is_a_path_inside(path, mask):
    assert path.ndim == 2 and path.shape[1] == 3
    assert mask[tuple(path.T)].all()
    steps = np.abs(np.diff(path, axis=0))
    assert steps.max() <= 1 and steps.sum(axis=1).min() >= 1  # neighbours, no repeats
    assert len({tuple(p) for p in path}) == len(path)


def test_centerline_runs_from_one_end_of_a_bent_tube_to_the_other():
    mask = _u_tube()
    path = vessel_centerline(mask)
    _assert_is_a_path_inside(path, mask)

    ends = sorted([tuple(path[0][:2]), tuple(path[-1][:2])], key=lambda p: p[1])
    # Each end is near the top of its arm (thinning stops about a radius short of a blunt end)...
    for (j, i), arm_i in zip(ends, (4, 24)):
        assert abs(i - arm_i) <= 1 and j <= 4 + 3
    # ...and the path goes around the bend, not across the gap between the arms.
    assert path[:, 0].max() >= 29


def test_short_side_spurs_are_dropped():
    mask = _u_tube()
    # A short stub sticking out sideways from the middle of the first arm.
    mask[16:19, 6:12, 2:5] = True
    path = vessel_centerline(mask)
    _assert_is_a_path_inside(path, mask)
    j, i = path[:, 0], path[:, 1]
    in_stub = (j >= 15) & (j <= 19) & (i >= 7) & (i <= 12)
    assert not in_stub.any()
    assert path[:, 0].max() >= 29  # still around the bend


def test_spacing_picks_the_physically_longer_branch():
    # A plus sign in the j-i plane: arms along j and along i, each 21 voxels long, crossing in
    # the middle. In voxels they tie; stretching i makes the i arm the longest path.
    mask = np.zeros((21, 21, 1), dtype=bool)
    mask[10, :, 0] = True
    mask[:, 10, 0] = True
    path = vessel_centerline(mask, spacing=(3.0, 1.0, 0.0))
    assert set(path[:, 0]) == {10}
    path = vessel_centerline(mask, spacing=(1.0, 3.0, 0.0))
    assert set(path[:, 1]) == {10}


def test_per_frame_mask_uses_the_points_inside_every_frame():
    mask = _u_tube()
    frames = np.stack([mask, mask])
    frames[1, :, 20:, :] = False  # the second arm is missing in one frame
    path = vessel_centerline(frames)
    assert path[:, 1].max() < 20
    assert np.array_equal(path, vessel_centerline(frames.all(axis=0)))


def test_single_point_and_empty_masks():
    mask = np.zeros((3, 3, 3), dtype=bool)
    with pytest.raises(ValueError, match="no point"):
        vessel_centerline(mask)
    mask[1, 1, 1] = True
    assert np.array_equal(vessel_centerline(mask), [[1, 1, 1]])


@pytest.mark.parametrize("n", [2, 4])
def test_mask_that_thins_to_nothing_raises_a_clear_error(n):
    # An even-sized cube skeletonizes to no point; this used to end in "attempt to get argmax of
    # an empty sequence" (review item I6).
    with pytest.raises(ValueError, match="left no point, so it has no centreline"):
        vessel_centerline(np.ones((n, n, n), dtype=bool))


def test_ring_gives_about_half_the_loop():
    y, x = np.mgrid[:41, :41]
    radius = np.hypot(y - 20, x - 20)
    ring = ((radius >= 12) & (radius <= 16))[..., np.newaxis]
    path = vessel_centerline(ring)
    angles = np.unwrap(np.arctan2(path[:, 0] - 20, path[:, 1] - 20))
    assert abs(abs(angles[-1] - angles[0]) - np.pi) < 0.3
