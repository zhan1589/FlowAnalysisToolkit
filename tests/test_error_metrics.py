import numpy as np
import pytest

from utilities.error_metrics import rmse_per_frame


def _series():
    """Two frames of 2 x 2 x 1, with a known error at each voxel."""
    reference = np.zeros((2, 2, 2, 1))
    estimate = reference.copy()
    estimate[0, :, :, 0] = [[3.0, -4.0], [0.0, 0.0]]
    estimate[1, :, :, 0] = [[1.0, 1.0], [-1.0, 7.0]]
    return estimate, reference


def test_without_a_mask_every_voxel_counts():
    estimate, reference = _series()
    assert rmse_per_frame(estimate, reference) == pytest.approx([np.sqrt(25 / 4), np.sqrt(52 / 4)])


def test_static_mask_selects_the_same_voxels_in_every_frame():
    estimate, reference = _series()
    mask = np.array([[True, True], [False, False]])[:, :, np.newaxis]
    assert rmse_per_frame(estimate, reference, mask) == pytest.approx([np.sqrt(25 / 2), 1.0])


def test_per_frame_mask_selects_each_frames_own_voxels():
    estimate, reference = _series()
    mask = np.zeros(estimate.shape, dtype=bool)
    mask[0, 0, 0, 0] = True  # error 3
    mask[1, 1, :, 0] = True  # errors -1 and 7
    assert rmse_per_frame(estimate, reference, mask) == pytest.approx([3.0, np.sqrt(50 / 2)])


def test_reference_broadcasts_and_empty_frames_give_nan():
    estimate = np.ones((3, 2, 2, 1))
    per_frame_reference = np.array([1.0, 0.0, 3.0])[:, None, None, None]
    assert rmse_per_frame(estimate, per_frame_reference) == pytest.approx([0.0, 1.0, 2.0])

    mask = np.ones(estimate.shape, dtype=bool)
    mask[1] = False
    rmse = rmse_per_frame(estimate, per_frame_reference, mask)
    assert np.isnan(rmse[1]) and rmse[2] == pytest.approx(2.0)


def test_shape_validation():
    estimate = np.ones((2, 3, 4, 1))
    with pytest.raises(ValueError, match="reference must broadcast"):
        rmse_per_frame(estimate, np.ones((2, 3, 4, 2)))
    with pytest.raises(ValueError, match="mask must have"):
        rmse_per_frame(estimate, 0.0, np.ones((3, 4), dtype=bool))
