"""
Interactive desktop volume viewer for 3D/4D data (``(nt, ny, nx, nz)`` arrays on a structured grid).

Opens a native VTK window (through PyVista) that volume-renders one scalar field at a time and lets
the user switch fields and step through frames. Any grid-shaped arrays can be shown::

    from visualization import view_volume

    view_volume({"Speed": speed, "Pressure": P}, spacing=(dx, dy, dz))   # mask optional

A ``datahandler.FlowSeries`` (from any loader) is shown with ``view_flow``: one field per scalar
quantity it holds (``series_fields``), plus its velocity as arrows (``series_vectors``)::

    from visualization import view_flow

    view_flow(series)

Several series, or more fields, go side by side by building the field list from the same pieces;
``with_shared_clim`` and ``difference_field`` make comparisons::

    from visualization import series_fields, view_flow

    view_flow(series, fields=series_fields(series) + series_fields(reference, " (reference)"))

``examples/view_raclette.py`` builds a full comparison of a reconstructed pressure with a ground truth.

Controls
--------
- Mouse: left-drag rotates, Shift+left-drag or middle-drag pans, scroll or right-drag zooms.
  ``r`` resets the camera, ``q`` closes the window.
- Field: the buttons in the lower-left corner, or ``n`` to cycle to the next field.
- Frame: the slider along the bottom, or the Left/Right arrow keys.
- ``m`` toggles masking (hiding everything outside the mask) for the current field.
- ``l`` toggles a translucent mask surface (the mask contoured at 0.5).
- ``g`` toggles velocity arrows (when the viewer has ``vectors``), coloured and scaled by speed.
  Turning them on hides the volume; turning them off brings it back.
- ``h`` hides or shows the volume (e.g. to see it together with the arrows).

The upper-left corner lists these keys (``key_hint=False`` leaves the hint out).

Digits are deliberately not used as shortcuts: VTK binds ``3`` to stereo rendering. ``s`` and
``w`` are VTK's surface/wireframe modes; PyVista binds ``v`` (isometric view) and ``b``.

Points and lines (e.g. a reference point or a vessel centreline) are drawn with ``Points`` and
``Polyline`` overlays, on one field or on all of them; labelled ones are listed in a legend.
For full control over colours and opacity, build ``Field`` objects and a ``VolumeViewer``
directly.
"""

from dataclasses import dataclass, replace

import numpy as np

_OPACITY_MODES = ("ramp", "flat", "diverging")
_N_COLORS = 256
_VOLUME_NAME = "volume"
_SURFACE_COLOR = "black"
_SURFACE_FILL_OPACITY = 0.08
_SURFACE_OUTLINE_OPACITY = 0.7
_SURFACE_OUTLINE_WIDTH = 2.0
_HEADER_NAME = "header"
_KEY_HINT_NAME = "key hint"
_KEY_HINT_TOP = 0.935  # normalized height of the hint's top edge, below the header
_VECTORS_NAME = "vectors"
_ARROW_TARGET_COUNT = 3000  # automatic stride: about this many arrows in the fullest frame
_ARROW_LENGTH_IN_VOXELS = 3.0  # an arrow at the top of the speed range, in largest spacings
_LEGEND_NAME = "legend"
_LEGEND_TOP = 0.9  # normalized height of the first legend line, below the header
_LEGEND_ROW = 0.045
_ARRAY = "values"
_MASK_ARRAY = "mask"
_BUTTON_SIZE = 28
_BUTTON_SPACING = 40


def _pyvista():
    try:
        import pyvista
    except ImportError as exc:
        raise ImportError("The volume viewer requires pyvista (pip install pyvista).") from exc
    return pyvista


@dataclass
class Points:
    """
    Spheres at grid points, drawn over the volume (never hidden by it).

    points: ``(n, 3)`` ``(j, i, k)`` grid indices, or a single ``(j, i, k)``. Non-integer
        values are rounded to the nearest voxel.
    color: any colour name or RGB tuple. The lime default stands out from both ends of
        ``coolwarm`` and from ``turbo``'s dark ends.
    radius_in_voxels: sphere radius in units of the largest grid spacing.
    label: shown in the legend; None leaves it out.
    """

    points: np.ndarray
    color: str = "lime"
    radius_in_voxels: float = 1.5
    label: str = None


@dataclass
class Polyline:
    """
    A line through grid points, in order, drawn over the volume (never hidden by it).

    points: ``(n, 3)`` ``(j, i, k)`` grid indices (a single point draws nothing), rounded to
        the nearest voxel.
    color: any colour name or RGB tuple.
    width: line width in pixels.
    label: shown in the legend; None leaves it out.
    """

    points: np.ndarray
    color: str = "yellow"
    width: float = 4
    label: str = None


@dataclass
class Vectors:
    """
    Velocity arrows for ``VolumeViewer`` (toggled with ``g``), coloured and scaled by speed.

    U, V, W: velocity components along the grid's x/y/z axes, each ``(nt, ny, nx, nz)`` (or
        ``(ny, nx, nz)`` for a single frame), like ``FlowSeries.U/V/W``. The viewer's
        ``rotation`` turns them into world directions together with the grid.
    cmap, clim: colormap and speed range. Give them the Speed field's to match its colours
        (``view_flow`` does). ``clim=None``: the 1st-99.5th speed percentile inside the mask
        over all frames, as for a ``Field``.
    stride: draw an arrow at every ``stride``-th grid point along each axis (the same points in
        every frame). None picks the smallest stride giving at most about 3000 arrows.
    length: arrow length (m) at the top of ``clim``; slower arrows are proportionally shorter,
        faster ones are capped there. None: 3 times the largest grid spacing.
    mask: where arrows are drawn, shaped like ``U`` (or one static frame). None uses the viewer's ``mask``.
    name, unit: scalar-bar title.
    """

    U: np.ndarray
    V: np.ndarray
    W: np.ndarray
    cmap: str = "turbo"
    clim: tuple = None
    stride: int = None
    length: float = None
    mask: np.ndarray = None
    name: str = "Velocity"
    unit: str = "m/s"

    @property
    def title(self):
        return f"{self.name} [{self.unit}]" if self.unit else self.name


@dataclass
class Field:
    """
    One selectable quantity for ``VolumeViewer``.

    Attributes:
    name: label shown on the button, header and scalar bar.
    data: ``(nt, ny, nx, nz)`` values (``(ny, nx, nz)`` is accepted for a single frame).
    cmap: matplotlib colormap name.
    opacity: "ramp" makes low values transparent and high values opaque (magnitude, speed).
        "flat" gives every visible voxel the same partial opacity (signed fields like pressure,
        where low values matter as much as high ones). "diverging" makes the middle of the range
        transparent and both ends opaque (signed deviations with a ``clim`` symmetric about 0, so
        small errors fade out and large ones of either sign stand out).
    clim: (low, high) colour range, finite with low < high. None: the 1st-99.5th percentile over all frames, taken over
        voxels inside the mask if ``masked`` else over all voxels, so colours are comparable over
        time.
    masked: whether voxels outside the mask are hidden initially (toggle with ``m``).
    unit: appended to the scalar-bar title.
    mask: this field's own mask, shaped like ``data`` (or one static frame), for a field whose valid domain differs
        from the viewer's (e.g. ground truth, whose CFD lumen is smaller than the MRI lumen).
        None uses the viewer's ``mask``. Drives the hiding, ``clim`` and mask surface.
    overlays: ``Points`` and ``Polyline`` drawn while this field is shown (on top of the
        viewer's own ``overlays``).
    """

    name: str
    data: np.ndarray
    cmap: str = "viridis"
    opacity: str = "ramp"
    clim: tuple = None
    masked: bool = True
    unit: str = ""
    mask: np.ndarray = None
    overlays: tuple = ()

    @property
    def title(self):
        return f"{self.name} [{self.unit}]" if self.unit else self.name


class VolumeViewer:
    """
    Desktop window volume-rendering one ``Field`` at a time on a structured grid.

    Parameters:
    fields: sequence of ``Field``, all the same shape. The first is shown initially unless
        ``initial_field`` names another.
    mask: bool ``(nt, ny, nx, nz)`` mask, or a static ``(ny, nx, nz)`` one used in every frame,
        used by every field that doesn't set its own ``Field.mask``. None (the default) means
        every voxel. ``Field.mask`` and ``Vectors.mask`` may be static too.
    times: ``(nt,)`` frame times (s), shown in the header. None numbers frames only.
    spacing: ``(dx, dy, dz)`` grid spacing (m), all positive.

    The viewer is for volumetric data: every grid axis needs at least 2 points, so 2D data (a
    toolkit 2D ``Grid`` has ``nz = 1`` and ``dz = 0``) or a one-voxel-thick slab is rejected.
    origin: position of grid point ``(0, 0, 0)`` (m).
    rotation: ``(3, 3)`` unit grid-axis directions in the world frame (columns), e.g.
        ``FlowSeries.rotation``. Used when ``anatomical`` is True.
    anatomical: True orients the volume by ``rotation`` (e.g. scanner XYZ); False shows plain
        grid axes.
    overlays: ``Points`` and ``Polyline`` drawn on every field.
    vectors: ``Vectors`` (velocity arrows, shown with ``g``), or None for none.
    key_hint: True shows the keyboard shortcuts in the upper-left corner.
    off_screen: True renders without a window (tests, screenshots).
    window_size: window size in pixels.
    initial_field, initial_frame: what to show first.
    """

    def __init__(self, fields, mask=None, times=None, spacing=(1.0, 1.0, 1.0),
                 origin=(0.0, 0.0, 0.0), rotation=None, anatomical=True, off_screen=False,
                 window_size=(1400, 900), initial_field=None, initial_frame=0, overlays=(),
                 vectors=None, key_hint=True):
        pv = _pyvista()
        fields = list(fields)
        if not fields:
            raise ValueError("VolumeViewer needs at least one field.")
        data_shape = _with_time_axis(np.asarray(fields[0].data)).shape
        if mask is None:
            mask = np.ones(data_shape, dtype=bool)
        mask = _over_frames(mask, data_shape[0] if len(data_shape) == 4 else 1)
        if mask.ndim != 4:
            raise ValueError(f"mask must be (nt, ny, nx, nz) or (ny, nx, nz), got {mask.shape}")
        self.mask = mask
        self.nt = mask.shape[0]
        grid_shape = mask.shape[1:]
        _check_volumetric(grid_shape, spacing)
        self.overlays = _checked_overlays(overlays, grid_shape, "VolumeViewer")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise ValueError(f"Field names must be unique, got {names}")
        self.fields = {}
        for f in fields:
            data = np.asarray(f.data)
            if data.ndim == 3:
                data = data[np.newaxis]
            if data.shape != mask.shape:
                raise ValueError(f"Field {f.name!r} has shape {data.shape}, expected {mask.shape}")
            if f.opacity not in _OPACITY_MODES:
                raise ValueError(f"Field {f.name!r}: opacity must be one of {_OPACITY_MODES}")

            field_mask = mask
            if f.mask is not None:
                field_mask = _over_frames(f.mask, self.nt)
                if field_mask.shape != mask.shape:
                    raise ValueError(
                        f"Field {f.name!r} has mask shape {field_mask.shape}, expected {mask.shape}"
                    )

            clim = f.clim
            if clim is not None:
                clim = _checked_clim(clim, f"Field {f.name!r}")
            else:
                clim_mask = field_mask if f.masked else None
                clim = _default_clim(data, clim_mask)

            field_overlays = _checked_overlays(f.overlays, grid_shape, f"Field {f.name!r}")
            self.fields[f.name] = Field(
                f.name, data, f.cmap, f.opacity, clim, f.masked, f.unit, field_mask,
                field_overlays,
            )
        self._masked = {name: f.masked for name, f in self.fields.items()}
        self.vectors = None if vectors is None else _checked_vectors(vectors, mask, spacing)

        self.times = None
        if times is not None:
            self.times = np.asarray(times, dtype=float)
            if self.times.shape != (self.nt,):
                raise ValueError(f"times must have shape ({self.nt},), got {self.times.shape}")

        ny, nx, nz = mask.shape[1:]
        self.image = pv.ImageData(dimensions=(nx, ny, nz), spacing=tuple(spacing),
                                  origin=tuple(origin))
        if anatomical and rotation is not None:
            self.image.direction_matrix = np.asarray(rotation, dtype=float)
        self.image.point_data[_ARRAY] = np.zeros(self.image.n_points, dtype=np.float32)
        self.image.point_data[_MASK_ARRAY] = np.zeros(self.image.n_points, dtype=np.float32)

        self.plotter = pv.Plotter(off_screen=off_screen, window_size=window_size)
        self.plotter.add_axes()
        self.field = initial_field or names[0]
        if self.field not in self.fields:
            raise ValueError(f"Unknown initial_field {self.field!r}; fields are {names}")
        self.frame = int(initial_frame) % self.nt
        self.show_surface = False
        self.show_vectors = False
        self.show_volume = True
        self._volume_before_vectors = True
        self._scalar_bar_title = None
        self._slider = None
        self._buttons = {}
        self._overlay = self._add_overlay()
        self._overlay_actors = []
        self._legend_names = []
        self._surface_actors = []
        self._surface_silhouette = None

        self._build_controls(names)
        if key_hint:
            self._add_key_hint()
        self._update_values()
        self._add_volume()
        self._update_overlay()
        self._update_header()
        # Later field switches keep the camera; only the first volume frames it.
        self.plotter.reset_camera()

    # -- public API (also what the widgets and keys call) --------------------------------------

    def set_field(self, name):
        """Show field ``name``, keeping the camera and the current frame."""
        if name not in self.fields:
            raise ValueError(f"Unknown field {name!r}; fields are {list(self.fields)}")
        self.field = name
        # Drop the old volume before writing the new field's values: otherwise the next render
        # pushes them through the old field's lookup table, and a much larger range (e.g. speed ->
        # pressure) overflows VTK's lookup texture ("required texture size ... falling back").
        self.plotter.remove_actor(_VOLUME_NAME, render=False)
        self._update_values()
        if self.show_volume:
            self._add_volume()
        self._update_overlay()
        if self.show_surface:
            self._add_surface()  # the new field may have its own mask
        self._sync_buttons()
        self._update_header()
        self.plotter.render()

    def next_field(self):
        names = list(self.fields)
        next_index = (names.index(self.field) + 1) % len(names)
        self.set_field(names[next_index])

    def set_frame(self, frame):
        """Show frame ``frame`` (wraps around), keeping the field and the camera."""
        self.frame = int(frame) % self.nt
        self._update_values()
        if self.show_surface:
            self._add_surface()
        if self.show_vectors:
            self._add_vectors()
        if self._slider is not None:
            self._slider.GetRepresentation().SetValue(self.frame)
        self._update_header()
        self.plotter.render()

    def _on_slider(self, value):
        # The slider fires on every mouse move while dragging (interaction_event="always"), mostly
        # within one frame. Redrawing the values, mask surface and arrows costs ~26 ms on n001, so
        # only an actual frame change does it (review item P3).
        frame = int(round(value))
        if frame != self.frame:
            self.set_frame(frame)

    def toggle_mask(self):
        """Hide or show the voxels outside the mask for the current field."""
        self._masked[self.field] = not self._masked[self.field]
        self._update_values()
        self._update_header()
        self.plotter.render()

    def toggle_surface(self):
        """Show or hide a translucent mask surface for the current frame."""
        self.show_surface = not self.show_surface
        if self.show_surface:
            self._add_surface()
        else:
            self._remove_surface()
        self.plotter.render()

    def toggle_vectors(self):
        """
        Show or hide the velocity arrows for the current frame (no-op without ``vectors``).

        Showing them hides the volume, which otherwise buries them (the user's choice); hiding
        them restores the volume as it was. ``h`` still shows the volume with the arrows.
        """
        if self.vectors is None:
            return
        self.show_vectors = not self.show_vectors
        if self.show_vectors:
            self._volume_before_vectors = self.show_volume
            self._set_volume_visible(False)
            self._add_vectors()
        else:
            self._remove_vectors()
            self._set_volume_visible(self._volume_before_vectors)
        self._update_header()
        self.plotter.render()

    def toggle_volume(self):
        """Hide or show the volume rendering (and its colour bar), keeping everything else."""
        self._set_volume_visible(not self.show_volume)
        self._update_header()
        self.plotter.render()

    def _set_volume_visible(self, visible):
        if visible == self.show_volume:
            return
        self.show_volume = visible
        if visible:
            self._add_volume()
        else:
            self.plotter.remove_actor(_VOLUME_NAME, render=False)
            if self._scalar_bar_title is not None:
                self.plotter.remove_scalar_bar(self._scalar_bar_title)
                self._scalar_bar_title = None

    def show(self):
        """Open the interactive window (blocks until it is closed)."""
        self.plotter.show()

    def screenshot(self, path=None):
        """Render and return the image as an array; also save it to ``path`` if given."""
        return self.plotter.screenshot(path, return_img=True)

    def close(self):
        self.plotter.close()

    # -- internals ------------------------------------------------------------------------------

    def _build_controls(self, names):
        p = self.plotter
        for index, name in enumerate(names):
            # Stacked upward from above the slider, first field at the top.
            y = 90 + (len(names) - 1 - index) * _BUTTON_SPACING
            self._buttons[name] = p.add_checkbox_button_widget(
                lambda state, name=name: self._on_button(name, state),
                value=name == self.field, position=(10, y), size=_BUTTON_SIZE, border_size=3,
                color_on="dodgerblue", color_off="grey",
            )
            p.add_text(name, position=(10 + _BUTTON_SIZE + 12, y + 4), font_size=10,
                       name=f"label:{name}")
        if self.nt > 1:
            self._slider = p.add_slider_widget(
                self._on_slider, rng=(0, self.nt - 1),
                value=self.frame, title="Frame", pointa=(0.3, 0.06), pointb=(0.9, 0.06),
                fmt="%.0f", interaction_event="always", style="modern",
            )
            p.add_key_event("Left", lambda: self.set_frame(self.frame - 1))
            p.add_key_event("Right", lambda: self.set_frame(self.frame + 1))
        p.add_key_event("n", self.next_field)
        p.add_key_event("m", self.toggle_mask)
        p.add_key_event("l", self.toggle_surface)
        p.add_key_event("g", self.toggle_vectors)
        p.add_key_event("h", self.toggle_volume)

    def _add_key_hint(self):
        """Two small grey lines listing the shortcuts that work in this viewer."""
        first = ["n next field"]
        if self.nt > 1:
            first.append("Left/Right frame")
        first += ["m mask", "l mask surface"]
        second = ["g arrows"] if self.vectors is not None else []
        second += ["h volume", "r reset view", "q quit"]
        text = "Keys:  " + "   ".join(first) + "\n" + "   ".join(second)
        actor = self.plotter.add_text(text, position=(0, 0), font_size=9,
                                      color=(0.35, 0.35, 0.35), name=_KEY_HINT_NAME)
        # Top-left, just below the centred header (which it would overlap at the very top), in
        # window-relative coordinates so it stays there when the window is resized.
        actor.prop.justification_vertical = "top"
        coordinate = actor.GetPositionCoordinate()
        coordinate.SetCoordinateSystemToNormalizedViewport()
        coordinate.SetValue(0.01, _KEY_HINT_TOP)

    def _on_button(self, name, state):
        if state and name != self.field:
            self.set_field(name)
        else:
            # Radio behaviour: clicking the active button doesn't switch it off.
            self._sync_buttons()

    def _sync_buttons(self):
        for name, widget in self._buttons.items():
            widget.GetRepresentation().SetState(int(name == self.field))

    def _range_and_opacity(self, field):
        """
        Colour range and opacity transfer function; bin 0 is the invisible out-of-mask bin.

        Opacity is on PyVista's 0-255 scale: an array with exactly ``n_colors`` entries is copied
        verbatim into the lookup table's 8-bit alpha channel, so 0-1 fractions would truncate to
        fully transparent.
        """
        low, high = field.clim
        step = (high - low) / (_N_COLORS - 2)
        range_low = low - step
        if field.opacity == "ramp":
            opacity = 0.8 * np.linspace(0.0, 1.0, _N_COLORS) ** 1.5
        elif field.opacity == "diverging":
            # Bins 1.._N_COLORS-1 span clim; their middle bin is fully transparent.
            distance_from_middle = np.abs(np.linspace(-1.0, 1.0, _N_COLORS - 1))
            opacity = np.zeros(_N_COLORS)
            opacity[1:] = 0.8 * distance_from_middle ** 1.5
        else:
            opacity = np.full(_N_COLORS, 0.35)
        opacity[0] = 0.0
        return (range_low, high), opacity * 255

    def _update_values(self):
        field = self.fields[self.field]
        color_range, _ = self._range_and_opacity(field)
        range_low = color_range[0]  # the invisible out-of-mask bin
        low, high = field.clim
        values = np.clip(field.data[self.frame], low, high).astype(np.float32)
        mask = field.mask[self.frame]
        if self._masked[self.field]:
            values = np.where(mask, values, np.float32(range_low))
        self.image.point_data[_ARRAY][:] = _to_vtk_order(values)
        self.image.point_data[_MASK_ARRAY][:] = _to_vtk_order(mask.astype(np.float32))
        self.image.Modified()

    def _add_volume(self):
        field = self.fields[self.field]
        clim, opacity = self._range_and_opacity(field)
        if self._scalar_bar_title is not None:
            self.plotter.remove_scalar_bar(self._scalar_bar_title)
        opacity_unit_distance = 2 * float(np.min(self.image.spacing))
        scalar_bar_args = {
            "title": field.title,
            "vertical": True,
            "position_x": 0.8,
            "position_y": 0.25,
            "height": 0.5,
            "title_font_size": 14,
            "label_font_size": 12,
        }
        self.plotter.add_volume(
            self.image, scalars=_ARRAY, cmap=field.cmap, clim=clim, opacity=opacity,
            n_colors=_N_COLORS, mapper="smart", name=_VOLUME_NAME, reset_camera=False,
            opacity_unit_distance=opacity_unit_distance, scalar_bar_args=scalar_bar_args,
        )
        self._scalar_bar_title = field.title

    def _vector_samples(self):
        """
        The current frame's arrow positions, world directions and speeds, as a PolyData with
        point arrays ``"vectors"``, ``"speed"`` and ``"length"`` (the glyph scale). None when the
        frame has no arrow point (an empty mask, or none on the stride lattice): PyVista refuses
        an empty PolyData ("Empty arrays are not allowed"), raised inside a key/slider callback.
        """
        pv = _pyvista()
        vectors = self.vectors
        mask = vectors.mask[self.frame] & _stride_mask(mask_shape=vectors.mask.shape[1:],
                                                        stride=vectors.stride)
        if not mask.any():
            return None
        j, i, k = np.nonzero(mask)
        index_xyz = np.stack([i, j, k], axis=1).astype(float)
        direction = np.asarray(self.image.direction_matrix)
        positions = (np.asarray(self.image.origin)
                     + (index_xyz * np.asarray(self.image.spacing)) @ direction.T)
        u_grid = np.stack([vectors.U[self.frame][mask], vectors.V[self.frame][mask],
                           vectors.W[self.frame][mask]], axis=1).astype(float)
        u_world = u_grid @ direction.T
        speed = np.linalg.norm(u_world, axis=1)
        high = vectors.clim[1]
        samples = pv.PolyData(positions)
        samples.point_data["vectors"] = u_world
        samples.point_data["speed"] = speed
        samples.point_data["length"] = vectors.length * np.clip(speed, 0.0, high) / high
        return samples

    def _add_vectors(self):
        """Draw the current frame's arrows, replacing the previous ones."""
        pv = _pyvista()
        vectors = self.vectors
        samples = self._vector_samples()
        if samples is None:
            # Nothing to draw this frame: clear the previous frame's arrows and their colour bar.
            # A later frame with points draws them again (the arrows stay switched on).
            self._remove_vectors()
            return
        arrows = samples.glyph(orient="vectors", scale="length", factor=1.0,
                               geom=pv.Arrow(tip_length=0.3, tip_radius=0.12,
                                             shaft_radius=0.04))
        scalar_bar_args = {
            "title": vectors.title,
            "vertical": True,
            "position_x": 0.9,
            "position_y": 0.25,
            "height": 0.5,
            "title_font_size": 14,
            "label_font_size": 12,
        }
        self.plotter.add_mesh(arrows, scalars="speed", cmap=vectors.cmap, clim=vectors.clim,
                              name=_VECTORS_NAME, reset_camera=False, pickable=False,
                              scalar_bar_args=scalar_bar_args)

    def _remove_vectors(self):
        self.plotter.remove_actor(_VECTORS_NAME, render=False)
        if self.vectors.title in self.plotter.scalar_bars:
            self.plotter.remove_scalar_bar(self.vectors.title)

    def _add_surface(self):
        """
        Draw the mask (contoured at 0.5) as a faint fill with a dark outline, replacing any
        previous one.

        Two VTK behaviours shape this:
        - The contour filter (checked with 9.5) ignores ``ImageData.direction_matrix``, which the
          volume rendering applies, so a rotated (anatomical) surface sat where the unrotated
          grid would be. The contour is taken on an unrotated copy and rotated here instead,
          which stays right if VTK starts honouring the direction.
        - Translucent geometry in the main renderer is drawn before the volume, so a nearly
          opaque volume (e.g. pressure with "flat" opacity) painted over a surface on its
          boundary. The surface goes in the overlay layer instead, on top of the volume, and
          its outline (``vtkPolyDataSilhouette``, following the shared camera) shows its shape.
        """
        from vtkmodules.vtkFiltersHybrid import vtkPolyDataSilhouette
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        pv = _pyvista()
        self._remove_surface()
        unrotated = self.image.copy(deep=False)
        unrotated.direction_matrix = np.eye(3)
        surface = unrotated.contour([0.5], scalars=_MASK_ARRAY)
        if not surface.n_points:
            return
        origin = np.asarray(self.image.origin)
        direction = np.asarray(self.image.direction_matrix)
        surface.points = origin + (np.asarray(surface.points) - origin) @ direction.T

        fill = pv.Actor(mapper=pv.DataSetMapper(surface))
        # The contour carries the image's point arrays; a mapper would colour by them through
        # its default lookup table (a green tint) instead of using the actor's colour.
        fill.mapper.scalar_visibility = False
        fill.prop.color = _SURFACE_COLOR
        fill.prop.opacity = _SURFACE_FILL_OPACITY

        silhouette = vtkPolyDataSilhouette()
        silhouette.SetInputData(surface)
        silhouette.SetCamera(self._overlay.GetActiveCamera())
        outline_mapper = vtkPolyDataMapper()
        outline_mapper.SetInputConnection(silhouette.GetOutputPort())
        outline_mapper.ScalarVisibilityOff()
        outline = vtkActor()
        outline.SetMapper(outline_mapper)
        outline.GetProperty().SetColor(pv.Color(_SURFACE_COLOR).float_rgb)
        outline.GetProperty().SetOpacity(_SURFACE_OUTLINE_OPACITY)
        outline.GetProperty().SetLineWidth(_SURFACE_OUTLINE_WIDTH)

        for actor in (fill, outline):
            actor.SetPickable(False)
            self._overlay.AddActor(actor)
        self._surface_actors = [fill, outline]
        self._surface_silhouette = silhouette

    def _remove_surface(self):
        for actor in self._surface_actors:
            self._overlay.RemoveActor(actor)
        self._surface_actors = []
        self._surface_silhouette = None

    def _add_overlay(self):
        """
        A second renderer layer, drawn after the main one and sharing its camera, for markers that
        must stay visible: in the main renderer, a sphere deep inside the volume is hidden by
        the volume around it.
        """
        from vtkmodules.vtkRenderingCore import vtkRenderer

        overlay = vtkRenderer()
        overlay.SetLayer(1)
        overlay.SetActiveCamera(self.plotter.renderer.GetActiveCamera())
        overlay.InteractiveOff()
        render_window = self.plotter.render_window
        render_window.SetNumberOfLayers(max(2, render_window.GetNumberOfLayers()))
        render_window.AddRenderer(overlay)
        return overlay

    def _current_overlays(self):
        return self.overlays + self.fields[self.field].overlays

    def _update_overlay(self):
        """Draw the viewer's and the current field's overlays, replacing the previous ones."""
        for actor in self._overlay_actors:
            self._overlay.RemoveActor(actor)
        self._overlay_actors = []
        for overlay in self._current_overlays():
            if isinstance(overlay, Polyline):
                if len(overlay.points) > 1:
                    self._add_overlay_line(overlay)
            else:
                self._add_overlay_spheres(overlay)
        self._update_legend()

    def _add_overlay_spheres(self, overlay):
        """One actor for all of ``overlay``'s spheres."""
        pv = _pyvista()
        radius = overlay.radius_in_voxels * float(np.max(self.image.spacing))
        positions = np.array([self._grid_point_position(p) for p in overlay.points])
        sphere = pv.Sphere(radius=radius)
        if len(positions) == 1:
            spheres = sphere.translate(positions[0], inplace=False)
        else:
            spheres = pv.PolyData(positions).glyph(geom=sphere, scale=False, orient=False)
        self._add_overlay_actor(pv.Actor(mapper=pv.DataSetMapper(spheres)), overlay.color)

    def _add_overlay_line(self, overlay):
        pv = _pyvista()
        positions = np.array([self._grid_point_position(p) for p in overlay.points])
        actor = pv.Actor(mapper=pv.DataSetMapper(pv.lines_from_points(positions)))
        actor.prop.line_width = overlay.width
        actor.prop.render_lines_as_tubes = True
        self._add_overlay_actor(actor, overlay.color)

    def _update_legend(self):
        """
        List the labelled overlays shown with the current field, one right-aligned line each in
        the overlay's colour, in the upper-right corner.

        Plain text lines rather than ``plotter.add_legend``: VTK's legend box sizes its text from
        the box height and clipped longer labels at the window edge.
        """
        for name in self._legend_names:
            self.plotter.remove_actor(name, render=False)
        self._legend_names = []
        labelled = [o for o in self._current_overlays() if o.label]
        self.legend_labels = [o.label for o in labelled]
        for row, overlay in enumerate(labelled):
            name = f"{_LEGEND_NAME}:{row}"
            actor = self.plotter.add_text(overlay.label, position=(0, 0), font_size=11,
                                          color=overlay.color, name=name)
            actor.prop.justification_horizontal = "right"
            # A dark background: the overlay colours are bright, and the default one is white.
            actor.prop.background_color = (0.15, 0.15, 0.15)
            actor.prop.background_opacity = 0.8
            # Window-relative, so the lines stay in the corner when the window is resized.
            coordinate = actor.GetPositionCoordinate()
            coordinate.SetCoordinateSystemToNormalizedViewport()
            coordinate.SetValue(0.98, _LEGEND_TOP - _LEGEND_ROW * row)
            self._legend_names.append(name)

    def _add_overlay_actor(self, actor, color):
        actor.prop.color = color
        actor.SetPickable(False)
        self._overlay.AddActor(actor)
        self._overlay_actors.append(actor)

    def _grid_point_position(self, point):
        """World position of grid point ``(j, i, k)``, including the anatomical rotation."""
        j, i, k = point
        index_xyz = np.array([i, j, k], dtype=float)
        offset_along_grid_axes = index_xyz * np.asarray(self.image.spacing)
        direction = np.asarray(self.image.direction_matrix)
        return np.asarray(self.image.origin) + direction @ offset_along_grid_axes

    def _update_header(self):
        time = f", t = {self.times[self.frame]:.3f} s" if self.times is not None else ""
        # Name what is drawn: the field (if its volume is shown), the arrows, or neither.
        shown = []
        if self.show_volume:
            masked = "" if self._masked[self.field] else " (unmasked)"
            shown.append(f"{self.field}{masked}")
        if self.show_vectors:
            shown.append(f"{self.vectors.name} arrows")
        what = " + ".join(shown) if shown else f"{self.field} (volume hidden)"
        text = f"{what} | frame {self.frame + 1}/{self.nt}{time}"
        self.plotter.add_text(text, position="upper_edge", font_size=12, name=_HEADER_NAME)


def series_fields(series, suffix=""):
    """
    One ``Field`` per scalar quantity a ``datahandler.FlowSeries`` holds, in this order:
    "Magnitude" (``magnitude``; with a channel axis, its first channel), "Speed" (from
    ``U``/``V``/``W``), "Pressure" (``p``, in Pa), then each ``extra`` entry shaped like the
    mask, under its own key. ``extra`` entries of any other shape (e.g. with a component or
    channel axis), or complex, are left out. ``suffix`` is appended to every name, e.g.
    ``" (ground truth)"`` to show a second series next to the first.

    Every field carries ``series.mask`` as its own ``Field.mask``, so fields of several series
    can share one viewer, each hidden outside its own domain. Magnitude starts unmasked. Colour
    ranges are left to the defaults (``with_shared_clim`` puts fields on one range); an ``extra``
    entry gets ``view_volume``'s defaults for a bare array.

    This only converts what the series holds. Comparisons are built from the result with
    ``with_shared_clim`` and ``difference_field`` (``examples/view_raclette.py`` shows a full one).
    """
    mask = series.mask
    shape = mask.shape
    fields = []
    if series.magnitude is not None:
        magnitude = series.magnitude
        if magnitude.ndim == len(shape) + 1:  # a channel axis: show the first channel
            magnitude = magnitude[..., 0]
        fields.append(Field("Magnitude" + suffix, magnitude, cmap="gray", opacity="ramp",
                            masked=False, mask=mask))
    if series.U is not None:
        fields.append(Field("Speed" + suffix, _speed(series), cmap="turbo", opacity="ramp",
                            unit="m/s", mask=mask))
    if series.p is not None:
        fields.append(Field("Pressure" + suffix, series.p, cmap="coolwarm", opacity="flat",
                            unit="Pa", mask=mask))
    for key, value in series.extra.items():
        value = np.asarray(value)
        if (value.shape == shape and np.issubdtype(value.dtype, np.number)
                and not np.iscomplexobj(value)):
            fields.append(replace(_default_field(key + suffix, value, mask), mask=mask))
    return fields


def series_vectors(series, like=None):
    """
    Velocity arrows for a ``datahandler.FlowSeries``, on ``series.mask``, or None without
    velocity. ``like``: a ``Field`` (e.g. the series' "Speed") whose ``cmap`` and colour range
    the arrows take, so their colours match it (its default range when it has no ``clim``).
    """
    if series.U is None:
        return None
    colours = {}
    if like is not None:
        # The field's own default when it has no clim: the arrows' default is computed in
        # float64 from the components and would differ from a float32 field's in the last digits.
        colours = dict(cmap=like.cmap, clim=with_shared_clim(like)[0].clim)
    return Vectors(series.U, series.V, series.W, mask=series.mask, **colours)


def with_shared_clim(*fields):
    """
    Copies of ``fields`` on one colour range, so equal colours mean equal values across them
    (e.g. a quantity and its ground truth). The range is the union of each field's own: its
    ``clim``, else its default, the 1st-99.5th percentile inside its own ``mask`` when
    ``masked`` (over every voxel otherwise, or without a mask).
    """
    lows, highs = [], []
    for f in fields:
        if f.clim is not None:
            low, high = _checked_clim(f.clim, f"Field {f.name!r}")
        else:
            data = _with_time_axis(np.asarray(f.data))
            mask = None
            if f.masked and f.mask is not None:
                mask = _over_frames(f.mask, data.shape[0])
            low, high = _default_clim(data, mask)
        lows.append(low)
        highs.append(high)
    clim = (min(lows), max(highs))
    return tuple(replace(f, clim=clim) for f in fields)


def difference_field(a, b, name=None):
    """
    ``a - b`` as a ``Field``, compared only where both are defined: inside both fields' masks (a
    field without a mask counts as defined everywhere), and 0 elsewhere. It is shown in
    ``coolwarm`` with a colour range symmetric about 0 and ``"diverging"`` opacity, so small
    differences fade out and large ones of either sign stand out. The unit is ``a``'s; ``name``
    defaults to ``"<a> - <b>"``.
    """
    data_a = _with_time_axis(np.asarray(a.data))
    data_b = _with_time_axis(np.asarray(b.data))
    if data_a.shape != data_b.shape:
        raise ValueError(
            f"Fields {a.name!r} and {b.name!r} have shapes {data_a.shape} and {data_b.shape}."
        )
    mask = np.ones(data_a.shape, dtype=bool)
    for f in (a, b):
        if f.mask is not None:
            mask = mask & _over_frames(f.mask, data_a.shape[0])
    data = np.where(mask, data_a - data_b, 0.0)
    return Field(name or f"{a.name} - {b.name}", data, cmap="coolwarm", opacity="diverging",
                 clim=_symmetric_clim(data, mask), unit=a.unit, mask=mask)


def view_flow(series, fields=None, overlays=(), vectors=True, show=True, **viewer_kwargs):
    """
    Volume-render a ``datahandler.FlowSeries`` in a desktop window. The viewer's mask, times,
    spacing, origin and rotation come from ``series``. Returns the ``VolumeViewer``; with
    ``show=False`` the window isn't opened, so it can be configured first or used off-screen
    (``off_screen=True``).

    fields: the fields to offer. None (the default) is ``series_fields(series)``. Pass a list to
        show more or others, e.g. ``series_fields(series) + series_fields(other, " (other)")``;
        ``examples/view_raclette.py`` builds a full comparison with a ground truth.
    overlays: ``Points``/``Polyline`` drawn on every field (``Field.overlays`` for one field).
    vectors: True (the default) gives the series' velocity as arrows (``g``), in the colours of
        the "Speed" field if there is one (``series_vectors``). False leaves them out; a
        ``Vectors`` is used as given. Without velocity there are none.
    """
    fields = series_fields(series) if fields is None else list(fields)
    if not fields:
        raise ValueError("Nothing to show: the series has no magnitude, velocity, pressure or "
                         "scalar extra field, and no fields were given.")
    if vectors is True:
        speed = next((f for f in fields if f.name == "Speed"), None)
        vectors = series_vectors(series, like=speed)
    elif vectors is False:
        vectors = None
    viewer = VolumeViewer(
        fields, mask=series.mask, times=series.times, spacing=series.spacing,
        origin=series.origin, rotation=series.rotation, overlays=overlays, vectors=vectors,
        **viewer_kwargs,
    )
    if show:
        viewer.show()
    return viewer


def view_volume(fields, mask=None, spacing=None, grid=None, origin=(0.0, 0.0, 0.0),
                rotation=None, times=None, overlays=(), vectors=None, show=True,
                **viewer_kwargs):
    """
    Volume-render any grid-shaped arrays in a desktop window, with one call.

    fields: ``{name: array}`` (each ``(nt, ny, nx, nz)`` or ``(ny, nx, nz)``), or a list of
        ``Field``. A dict value may also be a ``Field``; it is shown under the dict key. A bare
        array gets ``coolwarm`` with ``"flat"`` opacity and a colour range symmetric about 0 if
        its values inside the mask take both signs, else ``viridis`` with ``"ramp"`` opacity.
        Pass a ``Field`` for anything else (e.g. an all-negative pressure).
    mask: bool mask shaped like the fields, a static ``(ny, nx, nz)`` one for every frame, or
        None for every voxel.
    spacing: ``(dx, dy, dz)``, or ``grid``: a toolkit ``Grid`` to take it from (not both).
        Neither means unit spacing.
    origin, rotation, times, overlays: as for ``VolumeViewer`` (``rotation`` None: grid axes).
    vectors: velocity arrows (``g``): a ``Vectors``, or a ``(U, V, W)`` tuple of arrays shaped
        like the fields, which gets the defaults (``turbo``, speed range from the data).

    Returns the ``VolumeViewer``; with ``show=False`` the window isn't opened (e.g. with
    ``off_screen=True`` for screenshots). Other keywords go to ``VolumeViewer``.
    """
    if spacing is not None and grid is not None:
        raise ValueError("Pass spacing or grid, not both.")
    if grid is not None:
        spacing = (grid.dx, grid.dy, grid.dz)
    if spacing is None:
        spacing = (1.0, 1.0, 1.0)

    if isinstance(fields, dict):
        field_list = []
        for name, value in fields.items():
            if isinstance(value, Field):
                field_list.append(replace(value, name=name))
            else:
                field_list.append(_default_field(name, value, mask))
    else:
        field_list = list(fields)

    if vectors is not None and not isinstance(vectors, Vectors):
        vectors = Vectors(*vectors)
    viewer = VolumeViewer(field_list, mask=mask, times=times, spacing=spacing, origin=origin,
                          rotation=rotation, overlays=overlays, vectors=vectors,
                          **viewer_kwargs)
    if show:
        viewer.show()
    return viewer


def _default_field(name, data, mask):
    """A ``Field`` for a bare array: diverging colours for signed data, else sequential."""
    data = _with_time_axis(np.asarray(data))
    full_mask = None
    if mask is not None:
        full_mask = _over_frames(mask, data.shape[0])
        if full_mask.shape != data.shape:
            raise ValueError(f"Field {name!r} has shape {data.shape}, expected {full_mask.shape}")
    low, high = _default_clim(data, full_mask)
    if low < 0.0 < high:
        clim = _symmetric_clim(data, full_mask if full_mask is not None
                               else np.ones(data.shape, dtype=bool))
        return Field(name, data, cmap="coolwarm", opacity="flat", clim=clim)
    return Field(name, data)


def _check_volumetric(grid_shape, spacing):
    """Raise unless the grid is a volume: at least 2 points and a positive spacing on each axis."""
    if min(grid_shape) < 2:
        raise ValueError(
            f"VolumeViewer shows volumetric data, with at least 2 points along every axis; got a "
            f"(ny, nx, nz) = {tuple(grid_shape)} grid. 2D data isn't supported: show a slice with "
            f"e.g. matplotlib's imshow instead."
        )
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.all(spacing > 0):
        raise ValueError(f"spacing must be three positive values (dx, dy, dz), got {tuple(spacing)}.")


def _checked_vectors(vectors, mask, spacing):
    """A copy of ``vectors`` with 4D components and mask, a clim, a stride and a length."""
    if not isinstance(vectors, Vectors):
        raise TypeError(f"vectors must be a Vectors, got {type(vectors).__name__}")
    components = []
    for name in ("U", "V", "W"):
        component = _with_time_axis(np.asarray(getattr(vectors, name)))
        if component.shape != mask.shape:
            raise ValueError(f"Vectors {name} has shape {component.shape}, expected {mask.shape}")
        components.append(component)
    vector_mask = mask
    if vectors.mask is not None:
        vector_mask = _over_frames(vectors.mask, mask.shape[0])
        if vector_mask.shape != mask.shape:
            raise ValueError(
                f"Vectors mask has shape {vector_mask.shape}, expected {mask.shape}"
            )
    clim = vectors.clim
    if clim is not None:
        clim = _checked_clim(clim, "Vectors")
    else:
        speed = np.sqrt(sum(c.astype(float) ** 2 for c in components))
        clim = _default_clim(speed, vector_mask)
    if not clim[1] > 0:
        raise ValueError(f"Vectors clim must have a positive top, got {clim}")
    stride = vectors.stride
    if stride is None:
        stride = _auto_stride(vector_mask)
    if int(stride) != stride or stride < 1:
        raise ValueError(f"Vectors stride must be a positive integer, got {stride}")
    length = vectors.length
    if length is None:
        length = _ARROW_LENGTH_IN_VOXELS * float(np.max(spacing))
    return replace(vectors, U=components[0], V=components[1], W=components[2],
                   clim=(float(clim[0]), float(clim[1])), stride=int(stride),
                   length=float(length), mask=vector_mask)


def _auto_stride(mask):
    """The smallest stride with at most about ``_ARROW_TARGET_COUNT`` arrows in any frame."""
    grid_shape = mask.shape[1:]
    for stride in range(1, max(grid_shape) + 1):
        keep = _stride_mask(grid_shape, stride)
        if (mask & keep).sum(axis=(1, 2, 3)).max() <= _ARROW_TARGET_COUNT:
            return stride
    return max(grid_shape)


def _stride_mask(mask_shape, stride):
    """True at every ``stride``-th grid point along each axis (all of z for a 2D grid)."""
    keep = np.zeros(mask_shape, dtype=bool)
    z_step = stride if mask_shape[2] > 1 else 1
    keep[::stride, ::stride, ::z_step] = True
    return keep


def _over_frames(mask, nt):
    """
    ``mask`` as bool with a time axis: a static ``(ny, nx, nz)`` mask is broadcast over ``nt``
    frames with ``np.broadcast_to`` (a read-only view, no copy). It used to get a time axis of 1,
    so a static mask with an nt > 1 series was rejected (review item I9). Any other shape is
    returned as is, for the caller's shape check.
    """
    mask = np.asarray(mask, dtype=bool)
    return np.broadcast_to(mask, (nt,) + mask.shape) if mask.ndim == 3 else mask


def _with_time_axis(array):
    """``(ny, nx, nz)`` -> ``(1, ny, nx, nz)``; anything else is returned as is."""
    return array[np.newaxis] if array.ndim == 3 else array


def _checked_overlays(overlays, grid_shape, owner):
    """``overlays`` as a tuple of copies with ``(n, 3)`` int points, all inside the grid."""
    checked = []
    for overlay in overlays:
        if not isinstance(overlay, (Points, Polyline)):
            raise TypeError(
                f"{owner}: overlays must be Points or Polyline, got {type(overlay).__name__}"
            )
        points = np.asarray(overlay.points)
        if points.ndim == 1:
            points = points[np.newaxis]  # a single (j, i, k)
        if np.issubdtype(points.dtype, np.floating):
            # The nearest voxel; astype(int) alone truncated, 4.9 -> 4 (review item I10).
            points = np.rint(points)
        if not _on_grid(points, grid_shape):
            label = overlay.label or type(overlay).__name__
            raise ValueError(
                f"{owner}: overlay {label!r} must be (n, 3) (j, i, k) points inside the grid "
                f"{tuple(grid_shape)}"
            )
        checked.append(replace(overlay, points=points.astype(int)))
    return tuple(checked)


def _checked_clim(clim, owner):
    """
    A user colour range as two floats with ``low < high``, both finite. A reversed or zero-width
    range used to reach VTK, which only logged "Bad table range" (review item I10).
    """
    try:
        low, high = (float(c) for c in clim)
    except (TypeError, ValueError):
        raise ValueError(f"{owner}: clim must be (low, high), got {clim!r}") from None
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"{owner}: clim must be finite with low < high, got {(low, high)}")
    return (low, high)


def _on_grid(points, grid_shape):
    """True if ``points`` is a non-empty sequence of ``(j, i, k)`` points inside ``grid_shape``."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        return False
    return bool(np.all((points >= 0) & (points < np.asarray(grid_shape))))


def _speed(series):
    return np.sqrt(series.U**2 + series.V**2 + series.W**2)


def _symmetric_clim(data, mask):
    """
    ``(-a, a)`` with ``a`` the 99.5th percentile of ``|data|`` inside ``mask``, so 0 sits in the
    middle of the colour map.
    """
    values = np.abs(data[mask])
    values = values[np.isfinite(values)]
    largest = 0.0
    if values.size:
        largest = float(np.percentile(values, 99.5))
    if largest == 0.0:
        largest = 1.0
    return (-largest, largest)


def _default_clim(data, mask):
    values = data[mask] if mask is not None else data.ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (0.0, 1.0)
    low, high = np.percentile(values, [1.0, 99.5])
    if high <= low:
        high = low + 1.0
    return (float(low), float(high))


def _to_vtk_order(values):
    """``(ny, nx, nz)`` grid-order array -> flat VTK point array (x fastest)."""
    return np.swapaxes(values, 0, 1).ravel(order="F")
