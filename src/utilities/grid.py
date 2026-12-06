import numpy as np


class Grid:
    def __init__(self, dx, nx, dy, ny, dz=None, nz=None):

        # 3D needs both dz and nz; 2D neither. Only one of them used to build a 2D grid silently
        # (review item I3).
        if (dz is None) != (nz is None):
            given, missing = ("dz", "nz") if nz is None else ("nz", "dz")
            raise ValueError(
                f"Grid got {given} but not {missing}: pass both for a 3D grid, or neither for 2D."
            )
        self.is_3d = dz is not None

        self.dx = dx
        self.dy = dy
        self.dz = dz if dz is not None else 0.0
        self.nx = nx
        self.ny = ny
        self.nz = nz if nz is not None else 1

        self.invdx = 1.0 / self.dx
        self.invdy = 1.0 / self.dy
        self.invdz = 1.0 / self.dz if self.is_3d else 0.0

    @property
    def shape(self):
        """The shape of any grid-shaped array on this grid: (ny, nx, nz)."""
        return (self.ny, self.nx, self.nz)


def normalize_mask(grid: Grid, mask):
    """
    Validates `mask` against `grid` and returns it in the canonical
    grid-shaped (ny, nx, nz) form used for masks and data fields throughout
    this codebase (nz=1 for a 2D grid).

    `mask=None` returns an all-True mask. For a 2D grid, `mask` may be
    shaped either (ny, nx) or (ny, nx, 1) -- the latter lets callers that
    already hold a grid-shaped array (e.g. another Grid's mask) pass it
    through directly without squeezing the trailing axis themselves.
    """
    if mask is None:
        return np.ones(grid.shape, dtype=bool)

    mask = np.asarray(mask, dtype=bool)
    if mask.shape == grid.shape:
        return mask
    if not grid.is_3d and mask.shape == (grid.ny, grid.nx):
        return mask[:, :, np.newaxis]

    if grid.is_3d:
        expected = f"{grid.shape}"
    else:
        expected = f"{grid.shape} or ({grid.ny}, {grid.nx})"
    raise ValueError(f"Mask shape {mask.shape} does not match grid shape {expected}")


def series_array(grid: Grid, array, nt):
    """
    Match a mask- or weights-like array against an nt-frame series on
    `grid`: returns (array, is_per_frame), the array shaped grid.shape
    (static) or (nt,) + grid.shape (per frame), or None if neither fits.
    On a 2D grid the bare forms (ny, nx) and (nt, ny, nx) are accepted too
    and get the trailing nz = 1 axis (a view), as normalize_mask does for
    one frame (review item I3).
    """
    array = np.asarray(array)
    if array.shape == grid.shape:
        return array, False
    if array.shape == (nt,) + grid.shape:
        return array, True
    if not grid.is_3d:
        if array.shape == (grid.ny, grid.nx):
            return array[..., np.newaxis], False
        if array.shape == (nt, grid.ny, grid.nx):
            return array[..., np.newaxis], True
    return None


def series_shapes_text(grid: Grid, nt):
    """The accepted static and per-frame shapes, for error messages."""
    static, per_frame = f"{grid.shape}", f"{(nt,) + grid.shape}"
    if not grid.is_3d:
        static += f" or {(grid.ny, grid.nx)}"
        per_frame += f" or {(nt, grid.ny, grid.nx)}"
    return static, per_frame


def normalize_mask_series(grid: Grid, mask, nt):
    """
    The mask of an nt-frame series: returns (mask, is_dynamic). None -> an
    all-True static mask; grid.shape -> static; (nt,) + grid.shape -> one
    mask per frame. On a 2D grid, bare (ny, nx) / (nt, ny, nx) masks are
    accepted too and returned with the nz = 1 axis. Anything else raises
    ValueError.
    """
    if mask is None:
        return normalize_mask(grid, None), False
    mask = np.asarray(mask, dtype=bool)
    matched = series_array(grid, mask, nt)
    if matched is not None:
        return matched
    static, per_frame = series_shapes_text(grid, nt)
    raise ValueError(
        f"mask shape {mask.shape} must be either the static shape {static} "
        f"or the dynamic (per-frame) shape {per_frame}."
    )


def validate_velocity_components(grid: Grid, W):
    """Check whether a through-plane velocity component is valid for this grid."""
    if grid.is_3d and W is None:
        raise ValueError("W is required for a 3D grid.")
    if not grid.is_3d and W is not None:
        raise ValueError(
            "The 2D pressure solver uses only the in-plane velocity components U and V. "
            "A single slice cannot resolve through-plane derivatives. "
            "To compute a planar pressure estimate, pass W=None."
        )


def normalize_velocity_series(grid: Grid, U, V, W=None):
    """
    Check a velocity series against `grid` and return (U, V, W), each
    shaped (nt,) + grid.shape (W None on a 2D grid). On a 2D grid, bare
    (nt, ny, nx) components are accepted too and get the nz = 1 axis (a
    view). W is required on a 3D grid and must be None on a 2D one. Raises
    ValueError otherwise.
    """
    validate_velocity_components(grid, W)
    nt = np.shape(U)[0] if np.ndim(U) else 0
    expected = (nt,) + grid.shape
    components = []
    for name, component in (("U", U), ("V", V), ("W", W)):
        if component is None:
            components.append(None)
            continue
        if not grid.is_3d and np.shape(component) == (nt, grid.ny, grid.nx):
            component = component[..., np.newaxis]
        if np.shape(component) != expected:
            accepted = f"{expected}" + ("" if grid.is_3d else f" or {(nt, grid.ny, grid.nx)}")
            raise ValueError(
                f"{name} has shape {np.shape(component)}; expected (nt,) + grid.shape, i.e. "
                f"{accepted}."
            )
        components.append(component)
    return tuple(components)


def mask_bounding_box(mask):
    """
    The (j, i, k) slices bounding every True voxel of a grid-shaped mask, or
    of any frame of a (nt,) + grid-shaped one. None if the mask is empty.
    """
    mask = np.asarray(mask, dtype=bool)
    union = mask.reshape((-1,) + mask.shape[-3:]).any(axis=0)
    box = []
    for axis in range(3):
        other_axes = tuple(a for a in range(3) if a != axis)
        indices = np.flatnonzero(union.any(axis=other_axes))
        if indices.size == 0:
            return None
        box.append(slice(int(indices[0]), int(indices[-1]) + 1))
    return tuple(box)


def crop_grid(grid: Grid, box):
    """The Grid of the sub-block `box` ((j, i, k) slices, as from mask_bounding_box)."""
    ny, nx, nz = (s.stop - s.start for s in box)
    return Grid(grid.dx, nx, grid.dy, ny, *((grid.dz, nz) if grid.is_3d else ()))
