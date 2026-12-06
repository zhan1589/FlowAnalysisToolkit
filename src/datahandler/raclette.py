"""
Loader for RACLETTE synthetic aortic 4D Flow MRI subjects (``7p_2Venc`` layout).

RACLETTE (https://doi.org/10.3929/ethz-c-000799752) pairs synthetic 4D Flow MRI with the CFD
simulation it was generated from. Each subject folder looks like::

    <root>/VirtualSubject_nNNN/
    ├── Data/
    │   ├── 7p_4DFlow_00.pv .. 7p_4DFlow_24.pv   complex MRI signal, one file per cardiac frame
    │   └── sensitivity.pv                       8-coil complex sensitivity map
    └── GroundTruth/
        └── aorta_00.pv .. aorta_99.pv           CFD frames: U, p, diag(RST), mask

Every ``.pv`` file is a zstd-compressed ``pyvista.ImageData``, read with ``pyvista-zstd``.
Only the flat 7-point/2-Venc layout is supported (not the Breathing/Super/ICOSA variants).

What the loaders do to reach this toolkit's conventions
-------------------------------------------------------
- Array order: VTK flattens points x-fastest, so arrays are reshaped Fortran-order to
  ``(nx, ny, nz)`` and transposed to the toolkit's ``(ny, nx, nz)``. Time is the leading axis:
  ``(nt, ny, nx, nz)``.
- Velocity frame: RACLETTE stores velocity (CFD ``U``, and the MRI encoding directions) in the
  physical scanner XYZ frame, but the image grid is oblique to it (``ijk_to_xyz`` is a scaled
  rotation). The toolkit's finite differences assume U/V/W lie along the grid's x/y/z axes, so
  velocity is projected onto the unit grid-axis directions: ``u_grid = u_xyz @ R``, with ``R`` the
  column-normalized ``ijk_to_xyz[:3, :3]``. ``FlowSeries.to_xyz_components()`` undoes this.
- Spacing: ``Grid`` spacing is the image spacing times ``length_scale`` (default 1). ``ijk_to_xyz``
  also carries a per-subject isotropic scale (0.8115 for 7p_2Venc/n001) whose meaning RACLETTE
  doesn't document; ``length_scale`` is the hook to apply it if it turns out to be needed.
  A likely origin (an inference, not documented): the paper (see "Fluid properties") aligns each
  simulated aorta to the in-vivo scan by rigid Coherent Point Drift (pycpd), which also fits a
  scale. The scale would then map the CFD geometry into scanner space, and the image spacing is the
  CFD's own length. The data agrees: for n001, the pressure drop reconstructed from 10 ms GT
  velocity matches the GT systolic peak (~3.7 kPa) with the image spacing. There the temporal term,
  which scales with length, is almost all of the drop. With the 0.8115 scale, the peak falls to
  ~3.2 kPa.
- Mask: the lumen mask moves with the wall, so it is returned per frame. Pass it to
  ``solve_pressure_field`` as a dynamic mask (which requires ``gradient_method="dense"``).
- Frame: ``FlowSeries.origin`` is the position of grid point ``(0, 0, 0)`` in scanner XYZ (m): the
  file's VTK origin, equal to the ``ijk_to_xyz`` translation, and not scaled by ``length_scale``.
  ``rotation`` is the unit grid-axis directions in scanner XYZ, equal to the file's VTK direction
  matrix (both checked on n001), so a grid point sits at
  ``origin + rotation @ (index * spacing)``.
- ``FlowSeries.metadata`` holds the RACLETTE-only values:

  - ``"ijk_to_xyz"``: the subject's ``(4, 4)`` image-to-scanner affine (from the MRI files);
  - ``"source"``: ``"mri"`` or ``"ground_truth"``;
  - ``"frames"``: source frame indices, or ``None`` when frames were interpolated to requested
    times;
  - ``"subsampling"``: per-axis ``(x, y, z)`` factor from the source file's native grid;
  - ``"length_scale"``: the factor applied to the image spacing to build ``grid``.

Resolution (VirtualSubject_n001, before any ``length_scale``)
------------------------------------------------------------
======================================================  ===========  ======================  ============================
Load                                                    nx*ny*nz     spacing                 frames
======================================================  ===========  ======================  ============================
``load_mri()``                                          115*100*21   2.022*2.004*2.333 mm    25, 40 ms, t = 0.015..0.975 s
``load_ground_truth()``                                 457*397*81   0.506*0.501*0.583 mm    100, 10 ms, t = 0.00..0.99 s
``load_ground_truth(stride=s)``                         ~457/s*...   s * native              as selected
``load_ground_truth(on_mri_grid=True, times="mri")``    115*100*21   = MRI                   25, = MRI times
======================================================  ===========  ======================  ============================

The ground-truth grid is the MRI grid refined by an integer factor (4 for n001: same origin,
exactly 4x finer on every axis), so ``on_mri_grid=True`` picks GT points that sit exactly on the MRI
voxel centres, with no spatial interpolation. MRI frame times fall midway between two GT frames, so
``times="mri"`` linearly interpolates between the two bracketing GT frames.

One-to-one MRI vs. ground-truth comparison
------------------------------------------
::

    subject = RacletteSubject.from_root(root, 1)
    mri = subject.load_mri()
    gt = subject.load_ground_truth(on_mri_grid=True, times="mri")
    assert mri.is_aligned_with(gt)
    m = mri.mask & gt.mask
    velocity_error = mri.U[m] - gt.U[m]           # likewise V, W

Compare MRI voxel values against GT point values at the voxel centres and frame times. The MRI
signal itself averages over each voxel and over a short time window per frame, so neither match is
exact. Pressure is only defined up to a constant: compare ``p - mean(p[m])`` per frame, or pin the
reconstruction's reference point to ``gt.p`` there::

    ref = tuple(aorta_centerline(mri, mask=m)[0])  # proximal end of the centreline
    pressure = solve_series_pressure(mri, ReferencePoint(ref, gt.p[(slice(None),) + ref]))
    pressure_error = pressure[m] - gt.p[m]

Fluid properties
----------------
None are stored in the files. The RACLETTE paper (Dirix et al., SASHIMI 2024, LNCS 15187,
pp. 157-166, https://doi.org/10.1007/978-3-031-73281-2_15, section 2.2) models blood as Newtonian
and incompressible, with density ``rho = 1060 kg/m^3`` and dynamic viscosity
``mu = 3.5e-3 Pa s`` (the paper labels it "kinematic", but the unit is Pa s), i.e.
``nu = mu / rho ~= 3.3e-6 m^2/s``. Its predecessor (Dirix et al., Sci. Rep. 2022,
https://doi.org/10.1038/s41598-022-20121-x) uses the same values.

The paper's CFD setup: OpenFOAM v1806 large eddy simulation (WALE subgrid model) in an arbitrary
Lagrangian-Eulerian (moving-mesh) framework for the compliant wall; 2.2 M hexahedral cells;
second-order central differences in space, backward Euler in time, adaptive time steps; 10
cardiac cycles; inflow from a 2D Navier-Stokes valve-jet model, 3-element Windkessel outlets
(mean pressure 100 mmHg). Related points:

- GT ``p`` is in Pa (already multiplied by rho, not OpenFOAM's kinematic pressure): for n001 its
  peak-frame range (~4.6 kPa) is on the order of ``0.5 * rho * |U|max^2`` (~2.3 kPa).
- The paper calls the GT "mean and turbulent flow fields", with the Reynolds stress tensor
  alongside: ``U`` is a mean flow. The paper doesn't say how many cycles are averaged.
  ``diag(RST)`` is kinematic (m^2/s^2, per RACLETTE's dataset README). The momentum balance the
  toolkit uses has no Reynolds-stress term. How much that term matters here hasn't been
  measured: only the diagonal is stored.
- The paper's MRI synthesis time-averages the CFD (to 50 ms frames there; n001 has 40 ms) and
  low-pass filters it in Fourier space down to MRI resolution. So the MRI is not a point sample
  of the GT, unlike ``on_mri_grid=True``.

Memory: a native GT frame is ~14.7 M points; U + p + mask is ~0.25 GB per frame in float32, so all
100 native frames need ~25 GB (more with ``diag(RST)``). Use ``frames``, ``stride`` or
``on_mri_grid`` to reduce that. Frames are reduced as they're read, so peak extra memory is one
native frame per worker thread.
"""

import concurrent.futures
import numbers
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from datahandler.flow_series import FlowSeries
from utilities.centerline import vessel_centerline
from utilities.grid import Grid
from utilities.pressure_solver import solve_pressure_field
from utilities.reference_point import ReferencePoint

# Newtonian blood, per the "Fluid properties" section above.
BLOOD_DENSITY = 1060.0  # kg/m^3
BLOOD_VISCOSITY = 3.5e-3  # Pa s (dynamic)

_MRI_PATTERN = "7p_4DFlow_*.pv"
_GT_PATTERN = "aorta_*.pv"
_SENSITIVITY_FILE = "sensitivity.pv"
_FRAME_INDEX_RE = re.compile(r"_(\d+)\.pv$")

_VENC_MODES = ("low", "high", "dual")
_MAGNITUDE_MODES = (None, "reference", "all")


def _pyvista_zstd():
    try:
        import pyvista_zstd
    except ImportError as exc:
        raise ImportError(
            "Reading RACLETTE .pv files requires pyvista and pyvista-zstd "
            "(pip install pyvista pyvista-zstd)."
        ) from exc
    return pyvista_zstd


@dataclass(frozen=True)
class _ImageGeometry:
    dims: tuple  # (nx, ny, nz), VTK order
    spacing: np.ndarray  # (dx, dy, dz) in m
    origin: np.ndarray  # (x0, y0, z0) in m


def aorta_centerline(series, mask=None):
    """
    The centreline of the lumen inside every frame, as an ``(n, 3)`` int array of ``(j, i, k)``
    grid points ordered from the proximal end (aortic root side) to the distal end.

    The centreline comes from ``utilities.centerline.vessel_centerline`` (scikit-image's
    skeletonization). Its ends lie about one lumen radius inside the lumen's ends, and inside the
    lumen in every frame. It is oriented by the flow: blood flows from the proximal end to the
    distal one, so the velocity along the centreline, summed over its points and every frame,
    must point from the first point to the last.

    mask: the lumen, per frame or static; None uses ``series.mask``. Pass e.g.
        ``mri.mask & gt.mask`` to stay inside the region where both are defined.
    """
    if series.U is None:
        raise ValueError("aorta_centerline needs velocity, to tell which end is proximal.")
    if mask is None:
        mask = series.mask
    path = vessel_centerline(mask, series.spacing)
    if len(path) < 2:
        return path

    # Unit tangent along the path, in grid-axis (y, x, z) components to match (j, i, k).
    dx, dy, dz = series.spacing
    tangent = np.gradient(path.astype(float), axis=0) * np.array([dy, dx, dz])
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)

    # Velocity at the path's points in every frame, in the same (y, x, z) order.
    at_path = (slice(None),) + tuple(path.T)
    velocity = np.stack([series.V[at_path], series.U[at_path], series.W[at_path]], axis=-1)
    flow_along_path = np.sum(velocity * tangent)
    if flow_along_path < 0:
        path = path[::-1]
    return path


def solve_series_pressure(
    series,
    reference=None,
    rho=BLOOD_DENSITY,
    mu=BLOOD_VISCOSITY,
    integration_method="least_squares",
    solver_method="splu",
    **kwargs,
):
    """
    Reconstruct pressure (Pa) from a ``FlowSeries``' velocity with ``solve_pressure_field``, using
    its per-frame mask. Returns an ``(nt, ny, nx, nz)`` array, zero outside each frame's mask.

    Pressure is only defined up to a per-frame constant, fixed by ``reference``:
    reference: a ``ReferencePoint((j, i, k), value)`` inside every frame's mask (or a list of
        them, see ``solve_pressure_field``). ``value`` is a scalar for every frame or one value per
        frame, e.g. ``ReferencePoint(ref, gt.p[(slice(None),) + ref])`` to compare against an
        aligned ground truth. ``None`` pins the proximal end of ``aorta_centerline(series)`` to
        0 Pa.
    rho, mu: density (kg/m^3) and dynamic viscosity (Pa s); default to the blood properties in the
        module docstring.
    integration_method, solver_method, **kwargs: passed to ``solve_pressure_field``. The default
        ``"least_squares"`` + ``"splu"`` is the fastest accurate pair on 7p_2Venc/n001 MRI (~9 s for
        25 frames); ``"poisson"`` + ``"lsqr"`` is much slower there. ``weights=`` (least
        squares only) weights the pressure-gradient values; since the mask moves, give them per
        frame, ``(nt, ny, nx, nz)``, or a tuple of three such arrays. ``weights="divergence"``
        estimates them from the velocity's spurious divergence (the WLS of Zhang et al., IEEE TMI
        2020; see ``utilities.divergence_error``).
    """
    if series.U is None:
        raise ValueError("This series has no velocity loaded.")
    if reference is None:
        reference = ReferencePoint(tuple(int(c) for c in aorta_centerline(series)[0]), 0.0)

    # The velocity is passed as stored (float32); the gradient step casts one frame at a time,
    # instead of holding float64 copies of the whole series.
    nu = mu / rho
    return solve_pressure_field(
        series.grid, series.U, series.V, nu, rho, series.dt, reference,
        W=series.W, mask=series.mask,
        integration_method=integration_method, solver_method=solver_method, **kwargs,
    )


def list_subjects(root):
    """Sorted names of the subject folders under a ``7p_2Venc`` root."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")
    names = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        if any((d / "Data").glob(_MRI_PATTERN)):
            names.append(d.name)
    return sorted(names)


class RacletteSubject:
    """
    One RACLETTE ``7p_2Venc`` subject folder.

    Construct from the subject folder itself, or with ``RacletteSubject.from_root(root, subject)``
    to pick one of several subjects under a common root.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.data_dir = self.path / "Data"
        self.ground_truth_dir = self.path / "GroundTruth"

        self.mri_files = _sorted_frame_files(self.data_dir, _MRI_PATTERN)
        if not self.mri_files:
            hint = ""
            has_breathing_bins = (self.data_dir / "bin_00").is_dir()
            has_resolution_levels = any(
                (self.data_dir / level).is_dir() for level in ("Low", "Mid", "High")
            )
            if has_breathing_bins or has_resolution_levels:
                hint = " This looks like a 7p_2Venc_Breathing/_Super subject, which isn't supported."
            elif any(self.data_dir.glob("13p_4DFlow_*.pv")):
                hint = " This looks like a 13p_2Venc_ICOSA subject, which isn't supported."
            raise ValueError(
                f"{self.path} is not a 7p_2Venc subject: no {_MRI_PATTERN} files in "
                f"{self.data_dir}.{hint}"
            )
        self.gt_files = _sorted_frame_files(self.ground_truth_dir, _GT_PATTERN)

        self._mri_times = None
        self._gt_times = None
        self._mri_header = None
        self._gt_geometry = None

    @classmethod
    def from_root(cls, root, subject):
        """
        Select one subject under ``root`` by folder name, or by number (``1`` ->
        ``"VirtualSubject_n001"``).
        """
        root = Path(root)
        if isinstance(subject, numbers.Integral) and not isinstance(subject, bool):
            name = f"VirtualSubject_n{subject:03d}"
        else:
            name = str(subject)
        path = root / name
        if not path.is_dir():
            available = list_subjects(root) if root.is_dir() else []
            raise FileNotFoundError(
                f"No subject {name!r} under {root}. Available: {available or 'none'}"
            )
        return cls(path)

    @property
    def name(self):
        return self.path.name

    def __repr__(self):
        return (
            f"RacletteSubject({str(self.path)!r}: {len(self.mri_files)} MRI frames, "
            f"{len(self.gt_files)} ground-truth frames)"
        )

    @property
    def mri_times(self):
        """``(n_mri_frames,)`` MRI frame times (s), read from each file's ``dtime`` field."""
        if self._mri_times is None:
            self._mri_times = _read_times(self.mri_files)
        return self._mri_times

    @property
    def gt_times(self):
        """``(n_gt_frames,)`` ground-truth frame times (s), read from each file's ``dtime`` field."""
        self._require_ground_truth()
        if self._gt_times is None:
            self._gt_times = _read_times(self.gt_files)
        return self._gt_times

    def load_mri(
        self,
        frames=None,
        venc="dual",
        velocity=True,
        magnitude="reference",
        signal=False,
        length_scale=1.0,
        max_workers=4,
        progress=True,
    ):
        """
        Load the synthetic MRI as a ``FlowSeries``.

        Velocity comes from the phase difference of each encoding against the reference
        (``angle(s_e * conj(s_0)) / kv_e``), per encoding direction at the chosen Venc, combined
        into an XYZ vector through the pseudo-inverse of the encoding directions, then rotated into
        the grid frame.

        Parameters:
        frames: None (all), an int, a slice, or a sequence of frame indices.
        venc: "dual" (default) unwraps the low-Venc velocity with the high-Venc one:
            ``v_low + 2*venc_low*round((v_high - v_low) / (2*venc_low))``, giving low-Venc values
            without aliasing. "low" is the raw low-Venc channel (aliased where
            ``|v| > venc_low``). "high" is the raw high-Venc channel.
        velocity: False skips velocity (U/V/W are None), e.g. for a magnitude-only load.
        magnitude: "reference" (default) is ``|s_0|``, the non-encoded image. "all" is ``|s_e|``
            for every encoding, as a trailing axis. None skips it.
        signal: True also keeps the raw complex signal in ``extra["signal"]``.
        length_scale: factor applied to the image spacing to build ``grid``.
        max_workers: threads reading frames in parallel.
        progress: show a per-frame progress bar on stderr (needs tqdm; silently off without it).
        """
        if venc not in _VENC_MODES:
            raise ValueError(f"venc must be one of {_VENC_MODES}, got {venc!r}")
        if magnitude not in _MAGNITUDE_MODES:
            raise ValueError(f"magnitude must be one of {_MAGNITUDE_MODES}, got {magnitude!r}")
        _check_length_scale(length_scale)

        header = self._mri_header_info()
        geometry = header["geometry"]
        frame_indices = _select_frames(frames, len(self.mri_files))
        slices = _sampling_slices(geometry.dims, (1, 1, 1))
        grid_slices = _grid_order_slices(slices)
        counts = _slice_counts(slices, geometry.dims)
        grid = _make_grid(geometry.spacing, counts, length_scale)
        shape = (len(frame_indices),) + grid.shape

        kvs, vencs, enc_dirs = header["kvs"], header["vencs"], header["enc_dirs"]
        n_enc = len(kvs)
        needs_signal = velocity or magnitude is not None or signal
        point_arrays = {"mask", "real", "imag"} if needs_signal else {"mask"}

        mask = np.empty(shape, dtype=bool)
        U = V = W = None
        if velocity:
            U, V, W = (np.empty(shape, dtype=np.float32) for _ in range(3))
            directions, pick = _encoding_plan(enc_dirs, vencs, venc)
            xyz_from_directions = np.linalg.pinv(directions).T
        magnitude_out = None
        if magnitude == "reference":
            magnitude_out = np.empty(shape, dtype=np.float32)
        elif magnitude == "all":
            magnitude_out = np.empty(shape + (n_enc,), dtype=np.float32)
        signal_out = None
        if signal:
            signal_out = np.empty(shape + (n_enc,), dtype=np.complex64)

        def load(t):
            path = self.mri_files[frame_indices[t]]
            image = _read_image(path, point_arrays)
            _check_dims(image, geometry, path)
            mask[t] = _point_array(image, "mask", geometry.dims, grid_slices)
            if not needs_signal:
                return
            s = _complex_signal(image, geometry.dims, grid_slices)
            if velocity:
                encoding_velocities = _phase_velocities(s, kvs)
                direction_velocities = pick(encoding_velocities)
                u_xyz = direction_velocities @ xyz_from_directions
                u_grid = u_xyz @ header["rotation"]
                U[t], V[t], W[t] = u_grid[..., 0], u_grid[..., 1], u_grid[..., 2]
            if magnitude == "reference":
                magnitude_out[t] = np.abs(s[..., 0])
            elif magnitude == "all":
                magnitude_out[t] = np.abs(s)
            if signal:
                signal_out[t] = s

        progress_label = f"{self.name} MRI" if progress else None
        _run_parallel(load, len(frame_indices), max_workers, desc=progress_label)

        return FlowSeries(
            grid=grid,
            times=self.mri_times[frame_indices],
            mask=mask,
            origin=geometry.origin,
            rotation=header["rotation"],
            metadata={
                "ijk_to_xyz": header["ijk_to_xyz"],
                "source": "mri",
                "frames": frame_indices,
                "subsampling": (1, 1, 1),
                "length_scale": length_scale,
            },
            U=U,
            V=V,
            W=W,
            magnitude=magnitude_out,
            extra={"signal": signal_out} if signal else {},
        )

    def load_sensitivity(self):
        """The 8-coil complex sensitivity map, ``(ny, nx, nz, n_coils)`` complex64."""
        path = self.data_dir / _SENSITIVITY_FILE
        if not path.is_file():
            raise FileNotFoundError(f"No {_SENSITIVITY_FILE} in {self.data_dir}")
        image = _read_image(path, {"real", "imag"})
        dims = tuple(image.dimensions)
        grid_slices = _grid_order_slices(_sampling_slices(dims, (1, 1, 1)))
        return _complex_signal(image, dims, grid_slices)

    def load_ground_truth(
        self,
        frames=None,
        times=None,
        stride=1,
        on_mri_grid=False,
        fields=("U", "p", "mask"),
        length_scale=1.0,
        max_workers=4,
        progress=True,
    ):
        """
        Load the CFD ground truth as a ``FlowSeries``.

        Parameters:
        frames: None (all), an int, a slice, or a sequence of GT frame indices. Mutually exclusive
            with ``times``.
        times: "mri" for this subject's MRI frame times, or a sequence of times (s). Each output
            frame linearly interpolates the two GT frames bracketing its time (a GT frame is used
            as-is on an exact match). The mask is the AND of the two: the CFD stores 0 outside its
            lumen, so a voxel inside only one frame's mask would blend with that fill and come out
            at a fraction of its true value. Blended values outside the mask are set to 0, the
            CFD's own fill value. Times outside the GT time range raise.
        stride: positive integer, relative to the native CFD grid: keeps every ``stride``-th native
            point along each axis, so the spacing becomes ``stride`` * native. Never interpolates;
            the result generally doesn't line up with the MRI grid.
        on_mri_grid: True samples the GT exactly at this subject's MRI voxel centres, for voxel-wise
            comparison with ``load_mri()``. Requires the GT grid to be the MRI grid refined by an
            integer factor per axis (same origin, ``gt_dims == factor*(mri_dims - 1) + 1``) and
            raises otherwise; there is no interpolation fallback. Mutually exclusive with
            ``stride != 1``.
        fields: which stored point arrays to load, from "U", "p", "mask", "diag(RST)" (or "RST",
            depending on the subject). The mask is always loaded. "U" is rotated into the grid
            frame (U/V/W); "p" goes to ``p``; anything else goes to ``extra`` unrotated.
        length_scale: factor applied to the image spacing to build ``grid``.
        max_workers: threads reading frames in parallel.
        progress: show a per-frame progress bar on stderr (needs tqdm; silently off without it).
        """
        self._require_ground_truth()
        if frames is not None and times is not None:
            raise ValueError("Pass either frames or times, not both.")
        is_integer = isinstance(stride, numbers.Integral) and not isinstance(stride, bool)
        if not is_integer or stride < 1:
            raise ValueError(f"stride must be a positive integer, got {stride!r}")
        if on_mri_grid and stride != 1:
            raise ValueError(
                "on_mri_grid=True picks its own subsampling factor from the MRI grid; don't also "
                "pass stride."
            )
        _check_length_scale(length_scale)

        header = self._mri_header_info()
        geometry = self._ground_truth_geometry()
        if on_mri_grid:
            steps = self._mri_grid_factor(geometry)
        else:
            steps = (stride, stride, stride)
        slices = _sampling_slices(geometry.dims, steps)
        grid_slices = _grid_order_slices(slices)
        # On the MRI grid, use the MRI spacing itself rather than factor * GT spacing, so the two
        # grids compare exactly equal instead of to round-off.
        if on_mri_grid:
            spacing = header["geometry"].spacing
        else:
            spacing = geometry.spacing * np.asarray(steps)
        counts = _slice_counts(slices, geometry.dims)
        grid = _make_grid(spacing, counts, length_scale)

        plan, out_times, frame_indices = self._ground_truth_time_plan(frames, times)
        shape = (len(plan),) + grid.shape

        requested = [name for name in dict.fromkeys(fields) if name != "mask"]
        point_arrays = set(requested) | {"mask"}

        mask = np.empty(shape, dtype=bool)
        outputs = {}
        # Velocity is rotated into the grid axes frame by frame, straight into these float32
        # arrays: rotating the whole series at the end promoted it to float64 and held that plus
        # the float32 input and output (~4x the memory needed; review item B9).
        rotation = header["rotation"]
        velocity = None
        if "U" in requested:
            velocity = tuple(np.empty(shape, dtype=np.float32) for _ in range(3))

        def load(t):
            combined = None
            frame_mask = None
            for gt_index, weight in plan[t]:
                path = self.gt_files[gt_index]
                image = _read_image(path, point_arrays)
                _check_dims(image, geometry, path)
                m = _point_array(image, "mask", geometry.dims, grid_slices) > 0
                # Only voxels inside every blended frame's lumen have a value in each of them.
                if frame_mask is None:
                    frame_mask = m
                else:
                    frame_mask = frame_mask & m
                values = {}
                for name in requested:
                    v = _point_array(image, name, geometry.dims, grid_slices)
                    values[name] = np.asarray(v, dtype=np.float32)
                if combined is None:
                    combined = {name: weight * v for name, v in values.items()}
                else:
                    for name, v in values.items():
                        combined[name] += weight * v
            if len(plan[t]) > 1:
                # Clear the partial blends at voxels inside only one frame's lumen.
                for v in combined.values():
                    v[~frame_mask] = 0.0
            mask[t] = frame_mask
            for name, v in combined.items():
                if name == "U":
                    # One frame in float64 at a time, rounded to float32 as before. Per frame,
                    # ~1% of values (n001) land one float32 step (<= 1.2e-7 m/s) from the old
                    # whole-series product.
                    u_grid = v @ rotation
                    for component, array in enumerate(velocity):
                        array[t] = u_grid[..., component]
                    continue
                if name not in outputs:
                    # Allocated on first use so the channel count comes from the data.
                    outputs[name] = np.empty(shape + v.shape[3:], dtype=np.float32)
                outputs[name][t] = v

        # Frame 0 runs first so the lazily-allocated outputs exist before the threads race on them.
        progress_label = f"{self.name} ground truth" if progress else None
        _run_parallel(load, len(plan), max_workers, first_serial=True, desc=progress_label)

        U, V, W = velocity if velocity is not None else (None, None, None)
        p = outputs.pop("p", None)

        return FlowSeries(
            grid=grid,
            times=out_times,
            mask=mask,
            origin=geometry.origin,
            rotation=header["rotation"],
            metadata={
                "ijk_to_xyz": header["ijk_to_xyz"],
                "source": "ground_truth",
                "frames": frame_indices,
                "subsampling": tuple(int(s) for s in steps),
                "length_scale": length_scale,
            },
            U=U,
            V=V,
            W=W,
            p=p,
            extra=outputs,
        )

    def _require_ground_truth(self):
        if not self.gt_files:
            raise FileNotFoundError(f"No {_GT_PATTERN} files in {self.ground_truth_dir}")

    def _mri_header_info(self):
        if self._mri_header is None:
            path = self.mri_files[0]
            image = _read_image(path, {"mask"})
            fd = image.field_data
            ijk_to_xyz = np.asarray(fd["ijk_to_xyz"], dtype=np.float64)
            self._mri_header = {
                "geometry": _geometry_of(image),
                "ijk_to_xyz": ijk_to_xyz,
                "rotation": _grid_rotation(ijk_to_xyz),
                "kvs": np.asarray(fd["kvs"], dtype=np.float64),
                "vencs": np.asarray(fd["vencs"], dtype=np.float64),
                "enc_dirs": np.asarray(fd["enc_dirs"], dtype=np.float64),
            }
        return self._mri_header

    def _ground_truth_geometry(self):
        if self._gt_geometry is None:
            self._gt_geometry = _geometry_of(_read_image(self.gt_files[0], {"mask"}))
        return self._gt_geometry

    def _mri_grid_factor(self, gt):
        mri = self._mri_header_info()["geometry"]
        ratio = mri.spacing / gt.spacing
        factor = np.rint(ratio).astype(int)
        ratio_is_integer = np.allclose(ratio, factor, rtol=1e-6, atol=0.0)
        is_integer_refinement = np.all(factor >= 1) and ratio_is_integer
        origin_tolerance = 1e-6 * float(np.min(gt.spacing))
        same_origin = np.allclose(mri.origin, gt.origin, rtol=0.0, atol=origin_tolerance)
        dims_match = all(gt.dims[a] == factor[a] * (mri.dims[a] - 1) + 1 for a in range(3))
        if not (is_integer_refinement and same_origin and dims_match):
            raise ValueError(
                "The ground-truth grid is not the MRI grid refined by an integer factor, so it "
                "can't be sampled exactly at the MRI voxel centres.\n"
                f"  MRI: dims {mri.dims}, spacing {mri.spacing}, origin {mri.origin}\n"
                f"  GT:  dims {gt.dims}, spacing {gt.spacing}, origin {gt.origin}\n"
                f"  spacing ratio MRI/GT: {ratio}"
            )
        return tuple(int(f) for f in factor)

    def _ground_truth_time_plan(self, frames, times):
        """
        Per output frame, the ``(gt_index, weight)`` pairs to blend. Also returns the output times
        and the source frame indices (None when interpolating to requested times).
        """
        if times is None:
            frame_indices = _select_frames(frames, len(self.gt_files))
            plan = [[(int(i), 1.0)] for i in frame_indices]
            return plan, self.gt_times[frame_indices], frame_indices

        if isinstance(times, str):
            if times != "mri":
                raise ValueError(f"times must be 'mri' or a sequence of times, got {times!r}")
            target = self.mri_times
        else:
            target = times
        target = np.asarray(target, dtype=np.float64)
        target = np.atleast_1d(target)

        gt_times = self.gt_times
        if np.any(np.diff(gt_times) <= 0):
            raise ValueError("Ground-truth frame times are not strictly increasing.")
        plan = []
        for t in target:
            matches_t = np.isclose(gt_times, t, rtol=0.0, atol=1e-9)
            exact = np.flatnonzero(matches_t)
            if exact.size:
                plan.append([(int(exact[0]), 1.0)])
                continue
            hi = int(np.searchsorted(gt_times, t))
            if hi == 0 or hi == len(gt_times):
                raise ValueError(
                    f"Time {t} s is outside the ground-truth range "
                    f"[{gt_times[0]}, {gt_times[-1]}] s."
                )
            lo = hi - 1
            w = (t - gt_times[lo]) / (gt_times[hi] - gt_times[lo])
            plan.append([(lo, 1.0 - w), (hi, w)])
        return plan, target, None


def _sorted_frame_files(directory, pattern):
    return sorted(directory.glob(pattern), key=_frame_index)


def _frame_index(path):
    """The frame number in a file name like ``aorta_07.pv`` (7)."""
    match = _FRAME_INDEX_RE.search(path.name)
    return int(match.group(1))


def _read_image(path, point_arrays):
    """Read a .pv file, decompressing only the named point arrays (all field data is kept)."""
    with _pyvista_zstd().Reader(str(path)) as reader:
        missing = set(point_arrays) - reader.available_point_arrays
        if missing:
            raise KeyError(
                f"{path} has no point array(s) {sorted(missing)}; "
                f"available: {sorted(reader.available_point_arrays)}"
            )
        reader.selected_point_arrays = set(point_arrays)
        return reader.read()


def _read_times(paths):
    pvz = _pyvista_zstd()
    times = []
    for p in paths:
        dtime = pvz.read_array(str(p), "dtime")
        times.append(float(np.ravel(dtime)[0]))
    return np.array(times)


def _geometry_of(image):
    return _ImageGeometry(
        dims=tuple(int(d) for d in image.dimensions),
        spacing=np.asarray(image.spacing, dtype=np.float64),
        origin=np.asarray(image.origin, dtype=np.float64),
    )


def _check_dims(image, geometry, path):
    if tuple(image.dimensions) != geometry.dims:
        raise ValueError(f"{path} has dims {tuple(image.dimensions)}, expected {geometry.dims}")


def _check_length_scale(length_scale):
    if not length_scale > 0:
        raise ValueError(f"length_scale must be positive, got {length_scale!r}")


def _to_grid_order(flat, dims):
    """VTK point array (x fastest) -> ``(ny, nx, nz[, c])`` view."""
    flat = np.asarray(flat)
    n_points = int(np.prod(dims))
    channels = () if flat.ndim == 1 else (flat.size // n_points,)
    vtk_order = flat.reshape(tuple(dims) + channels, order="F")  # (nx, ny, nz[, c])
    return np.swapaxes(vtk_order, 0, 1)


def _point_array(image, name, dims, grid_slices):
    """Point array ``name`` of ``image`` in grid order, cut to ``grid_slices``."""
    values = _to_grid_order(image.point_data[name], dims)
    return values[grid_slices]


def _complex_signal(image, dims, grid_slices):
    """The complex signal stored as ``real``/``imag`` point arrays, in grid order, as complex64."""
    real = _point_array(image, "real", dims, grid_slices)
    imag = _point_array(image, "imag", dims, grid_slices)
    return (real + 1j * imag).astype(np.complex64)


def _select_frames(frames, n_frames):
    all_indices = np.arange(n_frames)
    if frames is None:
        return all_indices
    return np.atleast_1d(all_indices[frames])


def _sampling_slices(dims, steps):
    """
    Per-axis (x, y, z) native-index slices keeping every ``step``-th point from index 0, so the
    first kept point is the file's origin.
    """
    return [slice(0, dims[axis], steps[axis]) for axis in range(3)]


def _grid_order_slices(slices):
    """Per-axis (x, y, z) slices -> an index tuple for a ``(ny, nx, nz, ...)`` array."""
    return (slices[1], slices[0], slices[2])


def _slice_counts(slices, dims):
    """How many points each per-axis slice keeps."""
    counts = []
    for axis, s in enumerate(slices):
        start, stop, step = s.indices(dims[axis])
        counts.append(len(range(start, stop, step)))
    return counts


def _make_grid(spacing, counts, length_scale):
    dx, dy, dz = np.asarray(spacing, dtype=np.float64) * length_scale
    return Grid(float(dx), counts[0], float(dy), counts[1], float(dz), counts[2])


def _grid_rotation(ijk_to_xyz):
    """Unit grid-axis directions in XYZ (columns of ``ijk_to_xyz[:3, :3]``, normalized)."""
    a = np.asarray(ijk_to_xyz, dtype=np.float64)[:3, :3]
    rotation = a / np.linalg.norm(a, axis=0)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError(f"ijk_to_xyz is not a scaled rotation:\n{ijk_to_xyz}")
    return rotation


def _phase_velocities(signal, kvs):
    """Velocity along each encoding direction, ``(..., n_enc - 1)``, from the phase difference."""
    reference = np.conj(signal[..., :1])
    phase_difference = np.angle(signal[..., 1:] * reference)
    return phase_difference / kvs[1:].astype(np.float32)


def _encoding_plan(enc_dirs, vencs, venc):
    """
    Group the velocity encodings (index >= 1) by direction and pick, per direction, the
    low/high/dual-Venc velocity. Returns the unit directions ``(n_dir, 3)`` and a function mapping
    ``_phase_velocities`` output to ``(..., n_dir)``.
    """
    groups = []  # [unit direction, [(venc, encoding index)]]
    for e in range(1, len(vencs)):
        direction = enc_dirs[e] / np.linalg.norm(enc_dirs[e])
        for group in groups:
            if np.allclose(group[0], direction, atol=1e-6):
                group[1].append((vencs[e], e))
                break
        else:
            groups.append([direction, [(vencs[e], e)]])

    picks = []
    for _, members in groups:
        low_venc, low = min(members)
        _, high = max(members)
        picks.append((low - 1, high - 1, np.float32(low_venc)))

    def pick(v):
        out = []
        for low, high, low_venc in picks:
            v_low, v_high = v[..., low], v[..., high]
            if venc == "low":
                out.append(v_low)
            elif venc == "high":
                out.append(v_high)
            else:
                wraps = np.round((v_high - v_low) / (2 * low_venc))
                out.append(v_low + 2 * low_venc * wraps)
        return np.stack(out, axis=-1)

    return np.array([g[0] for g in groups]), pick


def _run_parallel(fn, n, max_workers, first_serial=False, desc=None):
    """
    Call ``fn(i)`` for ``i`` in ``range(n)`` on a thread pool; ``first_serial`` runs ``fn(0)``
    before the pool starts. A non-None ``desc`` shows a tqdm progress bar, if tqdm is installed.
    """
    bar = _progress_bar(n, desc)

    def run(i):
        fn(i)
        if bar is not None:
            bar.update()

    try:
        if first_serial and n > 0:
            run(0)
        indices = range(1 if first_serial else 0, n)
        if max_workers is None or max_workers <= 1:
            for i in indices:
                run(i)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(executor.map(run, indices))
    finally:
        if bar is not None:
            bar.close()


def _progress_bar(total, desc):
    if desc is None:
        return None
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    return tqdm(total=total, desc=desc, unit="frame")
