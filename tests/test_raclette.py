import dataclasses

import numpy as np
import pytest

from utilities.reference_point import ReferencePoint

pyvista = pytest.importorskip("pyvista")
pyvista_zstd = pytest.importorskip("pyvista_zstd")

# A tiny fake RACLETTE 7p_2Venc subject. The MRI grid is oblique to scanner XYZ (a scaled rotation
# in ijk_to_xyz), the velocity is linear in space and time and large enough to alias the 1.0 m/s
# Venc, and the GT grid is the MRI grid refined by GT_FACTOR -- the same structure as real data.
MRI_DIMS = (5, 4, 3)  # (nx, ny, nz), VTK order
MRI_SPACING = np.array([2.0e-3, 2.5e-3, 3.0e-3])
ORIGIN = np.array([0.01, -0.02, 0.03])
AFFINE_SCALE = 0.9
GT_FACTOR = 2
MRI_TIMES = 0.015 + 0.04 * np.arange(3)
GT_TIMES = 0.01 * np.arange(12)  # 0.00 .. 0.11 s, brackets every MRI time
VENCS = np.array([0.0, 1.0, 2.5, 1.0, 2.5, 1.0, 2.5])
ENC_DIRS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=float
)


def _rotation(a=0.3, b=-0.5, c=0.8):
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


ROTATION = _rotation()


def _coords(dims, spacing):
    """Point coordinates along the grid axes, each shaped (nx, ny, nz) (VTK ijk order)."""
    i, j, k = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
    return i * spacing[0], j * spacing[1], k * spacing[2]


def _velocity_grid(x, y, z, t):
    """Velocity components along the grid axes: linear in space and time, |v| up to ~2.2 m/s."""
    f = 1.0 - 2.0 * t
    return np.stack([(1.5 + 50 * x) * f, (-1.2 + 40 * y) * f, (0.3 + 20 * z) * f], axis=-1)


def _velocity_xyz(x, y, z, t):
    return _velocity_grid(x, y, z, t) @ ROTATION.T


def _pressure(x, y, z, t):
    return 1000.0 * t + 100.0 * x - 50.0 * y + 20.0 * z


def _mri_mask(n, dims):
    i = np.arange(dims[0])[:, None, None]
    return np.broadcast_to(i >= n % 2, dims).copy()


def _gt_mask(n, dims):
    i = np.arange(dims[0])[:, None, None]
    return np.broadcast_to(i >= n % 3, dims).copy()


def _magnitude(dims):
    i, j, k = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")
    return 1.0 + 0.1 * i + 0.05 * j + 0.02 * k


def _sensitivity(dims):
    rng = np.random.default_rng(0)
    return rng.normal(size=dims + (8,)) + 1j * rng.normal(size=dims + (8,))


def _to_grid(a):
    """(nx, ny, nz[, c]) -> the toolkit's (ny, nx, nz[, c])."""
    return np.swapaxes(a, 0, 1)


def _flat(a):
    """(nx, ny, nz[, c]) -> VTK point array (x fastest)."""
    n = int(np.prod(a.shape[:3]))
    return a.reshape((n,) + a.shape[3:], order="F")


def _write(path, dims, spacing, origin, point_data, field_data):
    image = pyvista.ImageData(dimensions=dims, spacing=spacing, origin=origin)
    for name, value in point_data.items():
        image.point_data[name] = _flat(value)
    for name, value in field_data.items():
        image.field_data[name] = np.asarray(value)
    pyvista_zstd.write(image, str(path))


def _ijk_to_xyz():
    affine = np.eye(4)
    affine[:3, :3] = AFFINE_SCALE * ROTATION
    affine[:3, 3] = ORIGIN
    return affine


def write_subject(root, name="VirtualSubject_n001", with_gt=True, gt_dims=None, gt_spacing=None,
                  gt_origin=None):
    subject_dir = root / name
    data_dir = subject_dir / "Data"
    data_dir.mkdir(parents=True)

    x, y, z = _coords(MRI_DIMS, MRI_SPACING)
    magnitude = _magnitude(MRI_DIMS)
    background_phase = 0.7 + 30 * x - 20 * y
    kvs = np.where(VENCS > 0, np.pi / np.where(VENCS > 0, VENCS, 1.0), 0.0)
    for n, t in enumerate(MRI_TIMES):
        u_xyz = _velocity_xyz(x, y, z, t)
        signal = np.empty(MRI_DIMS + (len(VENCS),), dtype=np.complex64)
        signal[..., 0] = magnitude * np.exp(1j * background_phase)
        for e in range(1, len(VENCS)):
            phase = background_phase + kvs[e] * (u_xyz @ ENC_DIRS[e])
            signal[..., e] = magnitude * (1 - 0.05 * e) * np.exp(1j * phase)
        _write(
            data_dir / f"7p_4DFlow_{n:02d}.pv", MRI_DIMS, MRI_SPACING, ORIGIN,
            {
                "mask": _mri_mask(n, MRI_DIMS),
                "real": signal.real.astype(np.float32),
                "imag": signal.imag.astype(np.float32),
            },
            {"vencs": VENCS, "kvs": kvs, "enc_dirs": ENC_DIRS, "dtime": [t],
             "ijk_to_xyz": _ijk_to_xyz()},
        )
    sensitivity = _sensitivity(MRI_DIMS)
    _write(
        data_dir / "sensitivity.pv", MRI_DIMS, MRI_SPACING, ORIGIN,
        {"real": sensitivity.real.astype(np.float32), "imag": sensitivity.imag.astype(np.float32)},
        {"ijk_to_xyz": _ijk_to_xyz()},
    )

    if with_gt:
        gt_dir = subject_dir / "GroundTruth"
        gt_dir.mkdir()
        dims = gt_dims or tuple(GT_FACTOR * (n - 1) + 1 for n in MRI_DIMS)
        spacing = MRI_SPACING / GT_FACTOR if gt_spacing is None else gt_spacing
        origin = ORIGIN if gt_origin is None else gt_origin
        gx, gy, gz = _coords(dims, spacing)
        for n, t in enumerate(GT_TIMES):
            _write(
                gt_dir / f"aorta_{n:02d}.pv", dims, spacing, origin,
                {
                    "U": _velocity_xyz(gx, gy, gz, t).astype(np.float32),
                    "p": _pressure(gx, gy, gz, t).astype(np.float32),
                    "mask": _gt_mask(n, dims).astype(np.int8),
                    "diag(RST)": np.stack([gx, gy, gz], axis=-1).astype(np.float32) * t,
                },
                {"dtime": [t]},
            )
    return subject_dir


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("7p_2Venc")
    write_subject(root, "VirtualSubject_n001")
    write_subject(root, "VirtualSubject_n002", with_gt=False)
    return root


@pytest.fixture(scope="module")
def subject(root):
    from datahandler.raclette import RacletteSubject

    return RacletteSubject.from_root(root, 1)


def test_fixture_velocity_aliases_the_low_venc():
    x, y, z = _coords(MRI_DIMS, MRI_SPACING)
    u_xyz = _velocity_xyz(x, y, z, MRI_TIMES[0])
    assert 1.0 < np.abs(u_xyz).max() < 2.5


def test_mri_grid_axis_order_times_and_mask(subject):
    mri = subject.load_mri()

    assert mri.grid.shape == (MRI_DIMS[1], MRI_DIMS[0], MRI_DIMS[2])
    assert mri.U.shape == (len(MRI_TIMES),) + mri.grid.shape
    assert np.allclose(mri.spacing, MRI_SPACING)
    assert np.allclose(mri.origin, ORIGIN)
    assert np.allclose(mri.times, MRI_TIMES)
    assert mri.dt == pytest.approx(0.04)
    assert mri.metadata["source"] == "mri"
    assert np.allclose(mri.metadata["ijk_to_xyz"], _ijk_to_xyz())
    assert mri.metadata["length_scale"] == 1.0
    assert mri.metadata["subsampling"] == (1, 1, 1)
    for n in range(len(MRI_TIMES)):
        assert np.array_equal(mri.mask[n], _to_grid(_mri_mask(n, MRI_DIMS)))


def test_mri_length_scale_scales_spacing_only(subject):
    mri = subject.load_mri(frames=0, velocity=False, magnitude=None, length_scale=AFFINE_SCALE)

    assert np.allclose(mri.spacing, MRI_SPACING * AFFINE_SCALE)
    assert np.allclose(mri.origin, ORIGIN)
    assert mri.metadata["length_scale"] == AFFINE_SCALE
    with pytest.raises(ValueError):
        subject.load_mri(length_scale=0.0)


@pytest.mark.parametrize("venc", ["dual", "high"])
def test_mri_velocity_matches_truth_in_grid_frame(subject, venc):
    mri = subject.load_mri(venc=venc)

    x, y, z = _coords(MRI_DIMS, MRI_SPACING)
    for n, t in enumerate(MRI_TIMES):
        expected = _to_grid(_velocity_grid(x, y, z, t))
        assert np.allclose(mri.U[n], expected[..., 0], atol=1e-4)
        assert np.allclose(mri.V[n], expected[..., 1], atol=1e-4)
        assert np.allclose(mri.W[n], expected[..., 2], atol=1e-4)


def test_mri_low_venc_aliases(subject):
    low = subject.load_mri(venc="low")
    dual = subject.load_mri(venc="dual")

    assert not np.allclose(low.to_xyz_components(), dual.to_xyz_components(), atol=1e-2)
    assert np.abs(low.to_xyz_components()).max() <= 1.0 + 1e-5


def test_to_xyz_components_round_trip(subject):
    mri = subject.load_mri()

    x, y, z = _coords(MRI_DIMS, MRI_SPACING)
    for n, t in enumerate(MRI_TIMES):
        assert np.allclose(mri.to_xyz_components()[n], _to_grid(_velocity_xyz(x, y, z, t)), atol=1e-4)


def test_mri_magnitude_and_signal_options(subject):
    expected = _to_grid(_magnitude(MRI_DIMS))

    reference = subject.load_mri(magnitude="reference")
    assert reference.magnitude.shape == reference.U.shape
    assert np.allclose(reference.magnitude[0], expected, atol=1e-5)

    everything = subject.load_mri(magnitude="all", signal=True)
    assert everything.magnitude.shape == reference.U.shape + (len(VENCS),)
    for e in range(len(VENCS)):
        assert np.allclose(everything.magnitude[0, ..., e], expected * (1 - 0.05 * e), atol=1e-5)
    assert everything.extra["signal"].shape == reference.U.shape + (len(VENCS),)
    assert np.allclose(np.abs(everything.extra["signal"]), everything.magnitude, atol=1e-5)

    assert subject.load_mri(magnitude=None).magnitude is None

    magnitude_only = subject.load_mri(velocity=False)
    assert magnitude_only.U is None and magnitude_only.V is None and magnitude_only.W is None
    assert np.allclose(magnitude_only.magnitude, reference.magnitude)

    with pytest.raises(ValueError):
        subject.load_mri(venc="medium")
    with pytest.raises(ValueError):
        subject.load_mri(magnitude="phase")


def test_load_sensitivity(subject):
    sensitivity = subject.load_sensitivity()

    assert sensitivity.shape == (MRI_DIMS[1], MRI_DIMS[0], MRI_DIMS[2], 8)
    assert np.allclose(sensitivity, _to_grid(_sensitivity(MRI_DIMS)), atol=1e-5)


def test_ground_truth_native_frames(subject):
    gt = subject.load_ground_truth(frames=[0, 5])

    dims = tuple(GT_FACTOR * (n - 1) + 1 for n in MRI_DIMS)
    spacing = MRI_SPACING / GT_FACTOR
    gx, gy, gz = _coords(dims, spacing)
    assert gt.grid.shape == (dims[1], dims[0], dims[2])
    assert np.allclose(gt.spacing, spacing)
    assert np.array_equal(gt.metadata["frames"], [0, 5])
    assert np.allclose(gt.times, GT_TIMES[[0, 5]])
    assert gt.metadata["subsampling"] == (1, 1, 1)
    assert gt.metadata["source"] == "ground_truth"
    for n, frame in enumerate([0, 5]):
        t = GT_TIMES[frame]
        velocity = _to_grid(_velocity_grid(gx, gy, gz, t))
        assert np.allclose(gt.U[n], velocity[..., 0], atol=1e-5)
        assert np.allclose(gt.V[n], velocity[..., 1], atol=1e-5)
        assert np.allclose(gt.W[n], velocity[..., 2], atol=1e-5)
        assert np.allclose(gt.p[n], _to_grid(_pressure(gx, gy, gz, t)), atol=1e-4)
        assert np.array_equal(gt.mask[n], _to_grid(_gt_mask(frame, dims)))
    # Rotated frame by frame straight into float32 arrays (review item B9: rotating the whole
    # series at the end promoted it to float64 and held ~4x the memory needed).
    for component in (gt.U, gt.V, gt.W):
        assert component.dtype == np.float32 and component.flags["C_CONTIGUOUS"]


def test_ground_truth_stride_subsamples_native_points(subject):
    native = subject.load_ground_truth(frames=[3])
    strided = subject.load_ground_truth(frames=[3], stride=2)

    assert strided.metadata["subsampling"] == (2, 2, 2)
    assert np.allclose(strided.spacing, 2 * native.spacing)
    assert np.array_equal(strided.p, native.p[:, ::2, ::2, ::2])
    assert np.array_equal(strided.U, native.U[:, ::2, ::2, ::2])
    assert np.array_equal(strided.mask, native.mask[:, ::2, ::2, ::2])


def test_ground_truth_on_mri_grid_at_mri_times_aligns_with_mri(subject):
    mri = subject.load_mri()
    gt = subject.load_ground_truth(on_mri_grid=True, times="mri")

    assert mri.is_aligned_with(gt)
    assert gt.metadata["subsampling"] == (GT_FACTOR,) * 3
    assert gt.metadata["frames"] is None
    m = gt.mask
    assert np.allclose(gt.U[m], mri.U[m], atol=1e-4)
    assert np.allclose(gt.V[m], mri.V[m], atol=1e-4)
    assert np.allclose(gt.W[m], mri.W[m], atol=1e-4)

    x, y, z = _coords(MRI_DIMS, MRI_SPACING)
    gt_dims = tuple(GT_FACTOR * (n - 1) + 1 for n in MRI_DIMS)
    frames_with_partial_voxels = 0
    for n, t in enumerate(MRI_TIMES):
        # Only voxels inside both bracketing frames' masks have data to interpolate.
        lo = int(np.floor(t / 0.01))
        mask_lo = _to_grid(_gt_mask(lo, gt_dims)[::2, ::2, ::2])
        mask_hi = _to_grid(_gt_mask(lo + 1, gt_dims)[::2, ::2, ::2])
        expected_mask = mask_lo & mask_hi
        assert np.array_equal(gt.mask[n], expected_mask)
        if (mask_lo ^ mask_hi).any():
            frames_with_partial_voxels += 1

        # Pressure is linear in time, so interpolating the bracketing frames is exact.
        expected_p = _to_grid(_pressure(x, y, z, t))
        assert np.allclose(gt.p[n][expected_mask], expected_p[expected_mask], atol=1e-3)
        # Partial blends outside the mask are cleared.
        outside = ~expected_mask
        assert not gt.p[n][outside].any()
        assert not gt.U[n][outside].any()
    # The fixture's masks move, so some voxels are inside only one bracketing frame's mask.
    assert frames_with_partial_voxels > 0

    same_as_stride = subject.load_ground_truth(stride=GT_FACTOR, times="mri")
    assert np.array_equal(same_as_stride.p, gt.p)


@pytest.mark.parametrize(
    "gt_kwargs",
    [
        {"gt_dims": (11, 9, 6), "gt_spacing": MRI_SPACING / 2.5},
        {"gt_origin": ORIGIN + np.array([1e-4, 0.0, 0.0])},
    ],
    ids=["non-integer-ratio", "origin-mismatch"],
)
def test_on_mri_grid_rejects_grids_that_do_not_nest(tmp_path, gt_kwargs):
    from datahandler.raclette import RacletteSubject

    subject = RacletteSubject(write_subject(tmp_path, **gt_kwargs))
    with pytest.raises(ValueError, match="not the MRI grid refined"):
        subject.load_ground_truth(on_mri_grid=True, frames=[0])
    # stride never needs the grids to nest.
    assert subject.load_ground_truth(stride=2, frames=[0]).metadata["subsampling"] == (2, 2, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stride": 0},
        {"stride": 1.5},
        {"stride": True},
        {"stride": 2, "on_mri_grid": True},
        {"frames": [0], "times": "mri"},
        {"times": [0.5]},
        {"times": "all"},
    ],
)
def test_ground_truth_argument_validation(subject, kwargs):
    with pytest.raises(ValueError):
        subject.load_ground_truth(**kwargs)


def test_ground_truth_field_selection(subject):
    pressure_only = subject.load_ground_truth(frames=[1], fields=("p",))
    assert pressure_only.U is None and pressure_only.p is not None
    assert pressure_only.extra == {}

    with_rst = subject.load_ground_truth(frames=[1], fields=("U", "diag(RST)"))
    assert with_rst.p is None
    assert with_rst.extra["diag(RST)"].shape == with_rst.U.shape + (3,)

    with pytest.raises(KeyError):
        subject.load_ground_truth(frames=[1], fields=("vorticity",))


def test_subject_selection(root, tmp_path):
    from datahandler.raclette import RacletteSubject, list_subjects

    assert list_subjects(root) == ["VirtualSubject_n001", "VirtualSubject_n002"]
    assert RacletteSubject.from_root(root, 2).name == "VirtualSubject_n002"
    assert RacletteSubject.from_root(root, "VirtualSubject_n001").name == "VirtualSubject_n001"
    with pytest.raises(FileNotFoundError):
        RacletteSubject.from_root(root, 7)

    breathing = tmp_path / "VirtualSubject_n004"
    (breathing / "Data" / "bin_00").mkdir(parents=True)
    with pytest.raises(ValueError, match="Breathing"):
        RacletteSubject(breathing)


def test_subject_without_ground_truth(root):
    from datahandler.raclette import RacletteSubject

    subject = RacletteSubject.from_root(root, 2)
    assert subject.load_mri(frames=0).nt == 1
    with pytest.raises(FileNotFoundError):
        subject.load_ground_truth()


def test_solve_pressure_field_accepts_a_loaded_series(subject):
    from utilities.pressure_solver import solve_pressure_field

    gt = subject.load_ground_truth(on_mri_grid=True, times="mri")
    ref_point = (0, MRI_DIMS[0] - 1, 0)  # (j, i, k): inside every frame's mask
    assert gt.mask[(slice(None),) + ref_point].all()

    P = solve_pressure_field(
        gt.grid, gt.U, gt.V, 3.3e-6, 1060.0, gt.dt, ReferencePoint(ref_point, 0.0),
        W=gt.W, mask=gt.mask, integration_method="poisson", solver_method="splu",
    )

    assert P.shape == gt.U.shape
    assert np.isfinite(P).all()


def _straight_tube_series(flow_along_x):
    """A FlowSeries with a straight tube along x and a uniform flow of ``flow_along_x`` m/s."""
    from datahandler.raclette import FlowSeries
    from utilities.grid import Grid

    nt, ny, nx, nz = 2, 7, 20, 7
    mask = np.zeros((nt, ny, nx, nz), dtype=bool)
    mask[:, 1:6, 1:19, 1:6] = True
    velocity = np.zeros(mask.shape, dtype=np.float32)
    return FlowSeries(
        grid=Grid(1e-3, nx, 1e-3, ny, dz=1e-3, nz=nz), times=np.array([0.0, 0.04]), mask=mask,
        origin=np.zeros(3), rotation=np.eye(3),
        U=np.where(mask, flow_along_x, 0.0).astype(np.float32), V=velocity, W=velocity.copy(),
    )


@pytest.mark.parametrize("flow_along_x", [0.5, -0.5])
def test_aorta_centerline_starts_at_the_upstream_end(flow_along_x):
    from datahandler.raclette import aorta_centerline

    series = _straight_tube_series(flow_along_x)
    path = aorta_centerline(series)
    assert series.mask.all(axis=0)[tuple(path.T)].all()
    i = path[:, 1]
    upstream_first = i[0] < i[-1] if flow_along_x > 0 else i[0] > i[-1]
    assert upstream_first
    assert abs(i[-1] - i[0]) >= 10  # it spans the tube, not a short piece of it

    # A narrower mask moves the centreline into it.
    narrower = series.mask.copy()
    narrower[:, :, 10:, :] = False
    assert aorta_centerline(series, mask=narrower)[:, 1].max() < 10

    with pytest.raises(ValueError, match="needs velocity"):
        aorta_centerline(dataclasses.replace(series, U=None, V=None, W=None))


def test_solve_series_pressure_recovers_the_closed_form_pressure(subject):
    from datahandler.raclette import BLOOD_DENSITY, aorta_centerline, solve_series_pressure

    gt = subject.load_ground_truth(on_mri_grid=True, times="mri")

    # Each grid-axis velocity component is (a + b*s) * f(t) in only its own coordinate s, with
    # f = 1 - 2t (see _velocity_grid). The viscous term vanishes and the temporal and advective
    # terms are exact under finite differences, so integrating
    #     dP/ds = -rho * (a + b*s) * (f'(t) + b*f(t)^2)
    # gives the pressure in closed form, up to a per-frame constant.
    x, y, z = (_to_grid(c) for c in _coords(MRI_DIMS, MRI_SPACING))
    axes = ((x, 1.5, 50.0), (y, -1.2, 40.0), (z, 0.3, 20.0))
    expected = np.stack([
        -BLOOD_DENSITY * sum((-2.0 + b * (1.0 - 2.0 * t) ** 2) * (a * s + 0.5 * b * s**2)
                             for s, a, b in axes)
        for t in MRI_TIMES
    ])

    ref = (1, MRI_DIMS[0] - 1, 1)
    for integration_method in ("least_squares", "poisson"):
        P = solve_series_pressure(gt, ReferencePoint(ref, expected[(slice(None),) + ref]),
                                  integration_method=integration_method)
        assert P.shape == gt.U.shape
        assert np.allclose(P[gt.mask], expected[gt.mask], rtol=0.0, atol=1e-2)
        assert not P[~gt.mask].any()

    # The default reference is the centreline's proximal end at 0 Pa, inside every frame.
    P = solve_series_pressure(gt)
    proximal_end = tuple(int(c) for c in aorta_centerline(gt)[0])
    default_ref = (slice(None),) + proximal_end
    assert gt.mask[default_ref].all()
    assert np.allclose(P[default_ref], 0.0, rtol=0.0, atol=1e-2)  # least squares pins it softly
    P = solve_series_pressure(gt, ReferencePoint(proximal_end, 5.0))
    assert np.allclose(P[default_ref], 5.0, rtol=0.0, atol=1e-2)
    outside = (0, 0, 0)  # i = 0 is outside the first frame's mask
    assert not gt.mask[(0,) + outside]
    with pytest.raises(ValueError, match="outside the mask in frame"):
        solve_series_pressure(gt, ReferencePoint(outside))
