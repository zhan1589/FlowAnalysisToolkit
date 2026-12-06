"""
``FlowSeries``: a time series of flow data on a structured grid, independent of where it came from.

Loaders (e.g. ``datahandler.raclette``) return one; ``visualization.view_flow`` shows it and
``solve_pressure_field`` takes its arrays as they are. Anything specific to one data source
(scanner affines, frame indices in the source files, ...) goes in ``metadata``.
"""

from dataclasses import dataclass, field

import numpy as np
from utilities.grid import Grid


@dataclass
class FlowSeries:
    """
    A time series of flow data on a structured grid, in FlowAnalysisToolkit conventions.

    All grid-shaped arrays are ``(nt,) + grid.shape`` = ``(nt, ny, nx, nz)`` (a trailing channel
    axis where noted). Velocity components are along the grid axes, so they can be passed
    straight to ``solve_pressure_field``::

        solve_pressure_field(s.grid, s.U, s.V, nu, rho, s.dt, ReferencePoint((j, i, k), 0.0),
                             W=s.W, mask=s.mask)

    Attributes:
    grid: toolkit ``Grid``.
    times: ``(nt,)`` frame times (s).
    mask: ``(nt, ny, nx, nz)`` domain mask, one per frame, stored as bool (an integer mask, e.g.
        uint8 from a file, is converted). None (the default) means every voxel, and is replaced by
        an all-True array.
    origin: position of grid point ``(0, 0, 0)`` (m). Defaults to zeros.
    rotation: ``(3, 3)`` unit grid-axis directions in the world frame (columns). Defaults to the
        identity (grid axes are the world axes). ``to_xyz_components`` uses it.
    U, V, W: velocity components along grid x/y/z (m/s), or ``None`` if not loaded. U and V come
        together, and a 3D grid needs W too.
    p: pressure (Pa), or ``None``.
    magnitude: image magnitude ``(nt, ny, nx, nz)``, or with a trailing channel axis.
    extra: other fields by name, unchecked (they may carry extra axes, e.g. RACLETTE's raw
        signal).

    U, V, W, p and magnitude are checked against ``(nt,) + grid.shape`` and keep their dtype.
    metadata: source-specific values that aren't fields, e.g. a scanner affine or the frame
        indices in the source files. Each loader documents its own keys.
    """

    grid: Grid
    times: np.ndarray
    mask: np.ndarray = None
    origin: np.ndarray = None
    rotation: np.ndarray = None
    U: np.ndarray = None
    V: np.ndarray = None
    W: np.ndarray = None
    p: np.ndarray = None
    magnitude: np.ndarray = None
    extra: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.times = np.asarray(self.times, dtype=float)
        shape = (len(self.times),) + tuple(self.grid.shape)
        if self.mask is None:
            self.mask = np.ones(shape, dtype=bool)
        else:
            # Always bool: an integer (e.g. uint8) mask indexes by position (data[mask] picks
            # elements 0 and 1) and ~mask gives 254/255, both silently wrong downstream.
            self.mask = np.asarray(self.mask, dtype=bool)
            if self.mask.shape != shape:
                raise ValueError(f"mask has shape {self.mask.shape}, expected {shape}")

        # Fields keep their dtype (no float64 copies of large series); only shapes are checked.
        for name in ("U", "V", "W", "p"):
            value = getattr(self, name)
            if value is not None and np.shape(value) != shape:
                raise ValueError(f"{name} has shape {np.shape(value)}, expected {shape}")
        if self.magnitude is not None and np.shape(self.magnitude)[:len(shape)] != shape:
            raise ValueError(
                f"magnitude has shape {np.shape(self.magnitude)}, expected {shape} (optionally "
                f"with a trailing channel axis)"
            )
        if (self.U is None) != (self.V is None):
            raise ValueError("U and V must be given together (or neither).")
        if self.U is not None and self.W is None and self.grid.is_3d:
            raise ValueError("W is required with U and V on a 3D grid.")

        self.origin = np.zeros(3) if self.origin is None else np.asarray(self.origin, dtype=float)
        if self.origin.shape != (3,):
            raise ValueError(f"origin must be three values (x0, y0, z0), got shape {self.origin.shape}")
        self.rotation = (np.eye(3) if self.rotation is None
                         else np.asarray(self.rotation, dtype=float))
        if self.rotation.shape != (3, 3):
            raise ValueError(f"rotation must be (3, 3), got shape {self.rotation.shape}")

    @property
    def nt(self):
        return len(self.times)

    @property
    def spacing(self):
        """Grid spacing ``(dx, dy, dz)`` in m."""
        return np.array([self.grid.dx, self.grid.dy, self.grid.dz])

    @property
    def dt(self):
        """The (uniform) frame spacing in s. Raises if the times aren't uniformly spaced."""
        if self.nt < 2:
            raise ValueError("dt is undefined for a series with fewer than two frames.")
        steps = np.diff(self.times)
        if not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-9):
            raise ValueError(f"Frame times are not uniformly spaced: {self.times}")
        return float(steps[0])

    def to_xyz_components(self):
        """Velocity in the world frame (``rotation`` applied), shaped ``(nt, ny, nx, nz, 3)``."""
        if self.U is None:
            raise ValueError("This series has no velocity loaded.")
        u_grid = np.stack([self.U, self.V, self.W], axis=-1)
        return (u_grid @ self.rotation.T).astype(np.float32)

    def is_aligned_with(self, other):
        """
        True if ``other`` shares this series' grid shape, spacing, origin, velocity frame and frame
        times, i.e. the two can be compared voxel by voxel, frame by frame.
        """
        atol_origin = 1e-6 * float(np.min(self.spacing))
        return (
            self.grid.shape == other.grid.shape
            and np.allclose(self.spacing, other.spacing, rtol=1e-6, atol=0.0)
            and np.allclose(self.origin, other.origin, rtol=0.0, atol=atol_origin)
            and np.allclose(self.rotation, other.rotation, rtol=0.0, atol=1e-9)
            and self.times.shape == other.times.shape
            and np.allclose(self.times, other.times, rtol=0.0, atol=1e-9)
        )
