import numpy as np
import pytest

from utilities.reference_point import ReferencePoint, reference_by_frame

NT = 3
SHAPE = (4, 5, 2)


def _static_mask():
    return np.ones(SHAPE, dtype=bool)


def test_single_point_is_used_in_every_frame():
    points, values = reference_by_frame(ReferencePoint((1, 2, 0), 7.0), NT, _static_mask(), False)
    assert points == [[(1, 2, 0)]] * NT
    assert values == [[7.0]] * NT


def test_time_behaviour_comes_from_each_points_own_shapes():
    reference = [
        ReferencePoint((1, 2, 0), np.array([0.0, 1.0, 2.0])),           # fixed, per-frame value
        ReferencePoint(np.array([[3, 4, 1], [2, 4, 1], [3, 3, 1]]), 5),   # moving, one value
    ]
    points, values = reference_by_frame(reference, NT, _static_mask(), False)
    assert points == [[(1, 2, 0), (3, 4, 1)], [(1, 2, 0), (2, 4, 1)], [(1, 2, 0), (3, 3, 1)]]
    assert values == [[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]]
    # A list of NT points is still NT points in every frame, not one point per frame.
    three = [ReferencePoint((0, 0, 0)), ReferencePoint((1, 1, 1)), ReferencePoint((2, 2, 0))]
    points, _ = reference_by_frame(three, NT, _static_mask(), False)
    assert all(len(frame) == 3 for frame in points)


def test_whole_float_indices_and_numpy_integers_are_accepted():
    points, _ = reference_by_frame(ReferencePoint(np.array([1.0, 2.0, 0.0])), NT, _static_mask(),
                                   False)
    assert points[0] == [(1, 2, 0)] and isinstance(points[0][0][0], int)


def test_bare_j_i_is_accepted_on_a_2d_grid():
    # On a 2D grid (nz = 1), (j, i) and (nt, 2) mean k = 0, as a bare (ny, nx) mask does (I3).
    mask = np.ones((4, 5, 1), dtype=bool)
    moving = np.array([[1, 2], [2, 3], [3, 4]])
    for bare, full in [((1, 2), (1, 2, 0)), (np.array([1.0, 2.0]), (1, 2, 0)),
                       (moving, np.column_stack([moving, np.zeros(NT, dtype=int)]))]:
        assert (reference_by_frame(ReferencePoint(bare, 1.0), NT, mask, False)
                == reference_by_frame(ReferencePoint(full, 1.0), NT, mask, False))
    with pytest.raises(ValueError, match=r"or \(j, i\) / an \(3, 2\) array on this 2D grid"):
        reference_by_frame(ReferencePoint((1,)), NT, mask, False)

@pytest.mark.parametrize("reference, error, match", [
    ([(1, 2, 0)], TypeError, "ReferencePoint or a list"),            # the old ref_points form
    ((1, 2, 0), TypeError, "ReferencePoint or a list"),
    ([], ValueError, "At least one"),
    (ReferencePoint((1, 2)), ValueError, r"must be \(j, i, k\)"),      # (j, i) on a 3D grid
    (ReferencePoint(np.zeros((NT + 1, 3), dtype=int)), ValueError, r"\(3, 3\) array"),
    (ReferencePoint((1.5, 2, 0)), ValueError, "whole grid indices"),
    (ReferencePoint((4, 0, 0)), ValueError, "outside the grid"),
    (ReferencePoint((-1, 0, 0)), ValueError, "outside the grid"),
    (ReferencePoint((1, 2, 0), np.zeros(NT + 1)), ValueError, r"scalar or an \(3,\) array"),
    (ReferencePoint((1, 2, 0), np.nan), ValueError, "finite"),
    ([ReferencePoint((1, 2, 0)), ReferencePoint((1, 2, 0), 3.0)], ValueError, "share a voxel"),
])
def test_invalid_references_are_rejected_up_front(reference, error, match):
    with pytest.raises(error, match=match):
        reference_by_frame(reference, NT, _static_mask(), False)


def test_every_frame_is_checked_against_its_own_mask():
    masks = np.ones((NT,) + SHAPE, dtype=bool)
    masks[2, 1, 2, 0] = False
    with pytest.raises(ValueError, match=r"\(1, 2, 0\) is outside the mask in frame\(s\) 2\."):
        reference_by_frame(ReferencePoint((1, 2, 0)), NT, masks, True)


def test_old_style_solver_call_explains_the_new_argument():
    from utilities.grid import Grid
    from utilities.pressure_solver import solve_pressure_field

    grid = Grid(1.0, 5, 1.0, 4, dz=1.0, nz=2)
    field = np.zeros((NT,) + grid.shape)
    with pytest.raises(TypeError, match="replaced by reference"):
        solve_pressure_field(grid, field, field, 1e-3, 1.0, 0.05, [(0, 0, 0)], W=field)
