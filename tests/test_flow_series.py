import numpy as np
import pytest

from datahandler.flow_series import FlowSeries
from utilities.grid import Grid

NT, NY, NX, NZ = 3, 4, 5, 2


def _grid():
    return Grid(1e-3, NX, 2e-3, NY, dz=3e-3, nz=NZ)


def test_defaults_fill_mask_origin_and_rotation():
    series = FlowSeries(_grid(), times=[0.0, 0.1, 0.2])
    assert series.mask.shape == (NT, NY, NX, NZ) and series.mask.dtype == bool
    assert series.mask.all()
    assert np.array_equal(series.origin, np.zeros(3))
    assert np.array_equal(series.rotation, np.eye(3))
    assert series.metadata == {} and series.extra == {}
    assert series.nt == NT
    assert np.allclose(series.spacing, [1e-3, 2e-3, 3e-3])
    assert series.dt == pytest.approx(0.1)


def test_mask_shape_is_checked():
    with pytest.raises(ValueError, match="mask has shape"):
        FlowSeries(_grid(), times=[0.0, 0.1], mask=np.ones((NY, NX, NZ), dtype=bool))


def test_metadata_is_kept_and_not_shared_between_series():
    a = FlowSeries(_grid(), times=[0.0], metadata={"source": "piv", "camera": 2})
    b = FlowSeries(_grid(), times=[0.0])
    assert a.metadata == {"source": "piv", "camera": 2}
    b.metadata["x"] = 1
    assert "x" not in FlowSeries(_grid(), times=[0.0]).metadata


def test_dt_needs_uniform_times():
    with pytest.raises(ValueError, match="fewer than two"):
        _ = FlowSeries(_grid(), times=[0.0]).dt
    with pytest.raises(ValueError, match="not uniformly spaced"):
        _ = FlowSeries(_grid(), times=[0.0, 0.1, 0.3]).dt


def test_to_xyz_components_applies_the_rotation():
    angle = 0.3
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    shape = (NT, NY, NX, NZ)
    U = np.full(shape, 1.0, dtype=np.float32)
    zero = np.zeros(shape, dtype=np.float32)
    series = FlowSeries(_grid(), times=[0.0, 0.1, 0.2], rotation=rotation, U=U, V=zero, W=zero)
    xyz = series.to_xyz_components()
    assert xyz.shape == shape + (3,)
    assert np.allclose(xyz[0, 0, 0, 0], rotation[:, 0])  # the grid x axis, in world XYZ
    with pytest.raises(ValueError, match="no velocity"):
        FlowSeries(_grid(), times=[0.0]).to_xyz_components()


def test_is_aligned_with_compares_geometry_and_times():
    series = FlowSeries(_grid(), times=[0.0, 0.1])
    assert series.is_aligned_with(FlowSeries(_grid(), times=[0.0, 0.1], metadata={"a": 1}))
    assert not series.is_aligned_with(FlowSeries(_grid(), times=[0.0, 0.2]))
    assert not series.is_aligned_with(FlowSeries(_grid(), times=[0.0, 0.1], origin=[1e-3, 0, 0]))
    shifted = Grid(1e-3, NX, 2e-3, NY, dz=3e-3, nz=NZ + 1)
    assert not series.is_aligned_with(FlowSeries(shifted, times=[0.0, 0.1]))


def test_raclette_module_reexports_the_same_class():
    from datahandler import FlowSeries as from_package
    from datahandler.raclette import FlowSeries as from_raclette

    assert from_raclette is FlowSeries and from_package is FlowSeries


def test_an_integer_mask_is_stored_as_bool():
    # Review item B8: a uint8 mask indexed by position (data[mask] picks elements 0 and 1) and
    # ~mask gave 254/255, both silently wrong downstream.
    rng = np.random.default_rng(0)
    mask = rng.uniform(size=(NT, NY, NX, NZ)) > 0.5
    series = FlowSeries(_grid(), times=[0.0, 0.1, 0.2], mask=mask.astype(np.uint8))
    assert series.mask.dtype == bool
    assert np.array_equal(series.mask, mask)
    assert np.array_equal(~series.mask, ~mask)


def test_fields_keep_their_dtype_and_aren_t_copied():
    shape = (NT, NY, NX, NZ)
    U = np.ones(shape, dtype=np.float32)
    series = FlowSeries(_grid(), times=[0.0, 0.1, 0.2], U=U, V=U.copy(), W=U.copy())
    assert series.U is U and series.U.dtype == np.float32


@pytest.mark.parametrize("kwargs, match", [
    (dict(U="bad"), "U has shape"),
    (dict(p=np.zeros((NT, NY, NX))), "p has shape"),
    (dict(magnitude=np.zeros((NT + 1, NY, NX, NZ))), "magnitude has shape"),
    (dict(U=np.zeros((NT, NY, NX, NZ))), "U and V must be given together"),
    (dict(U=np.zeros((NT, NY, NX, NZ)), V=np.zeros((NT, NY, NX, NZ))), "W is required"),
    (dict(origin=[0.0, 0.0]), "origin must be three values"),
    (dict(rotation=np.eye(2)), r"rotation must be \(3, 3\)"),
])
def test_wrong_shapes_and_incomplete_velocity_are_rejected(kwargs, match):
    if isinstance(kwargs.get("U"), str):  # a placeholder: wrong-shaped velocity
        kwargs = dict(U=np.zeros((NT, NY, NX + 1, NZ)), V=np.zeros((NT, NY, NX + 1, NZ)),
                      W=np.zeros((NT, NY, NX + 1, NZ)))
    with pytest.raises(ValueError, match=match):
        FlowSeries(_grid(), times=[0.0, 0.1, 0.2], **kwargs)


def test_magnitude_may_have_a_channel_axis_and_a_2d_grid_needs_no_w():
    series = FlowSeries(_grid(), times=[0.0, 0.1, 0.2], magnitude=np.zeros((NT, NY, NX, NZ, 7)))
    assert series.magnitude.shape[-1] == 7
    grid_2d = Grid(1e-3, NX, 2e-3, NY)
    U = np.zeros((NT,) + grid_2d.shape)
    FlowSeries(grid_2d, times=[0.0, 0.1, 0.2], U=U, V=U)  # no W needed in 2D
