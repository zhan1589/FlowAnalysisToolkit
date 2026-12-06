import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

NT, NY, NX, NZ = 3, 6, 8, 5
SPACING = (1.0e-3, 1.5e-3, 2.0e-3)
ORIGIN = np.array([0.01, -0.02, 0.03])


def _rotation(angle=0.6):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _index_field():
    """A value that encodes its own (t, j, i, k) position."""
    t, j, i, k = np.meshgrid(np.arange(NT), np.arange(NY), np.arange(NX), np.arange(NZ),
                             indexing="ij")
    return (1000 * t + 100 * j + 10 * i + k).astype(np.float32)


def _moving_mask():
    mask = np.zeros((NT, NY, NX, NZ), dtype=bool)
    for t in range(NT):
        mask[t, 1:5, 1 + t:6 + t, 1:4] = True
    return mask


def _smaller_mask():
    """Drops the outer j rows of ``_moving_mask``, like a CFD lumen inside the MRI lumen."""
    mask = np.zeros((NT, NY, NX, NZ), dtype=bool)
    mask[:, 2:4] = True
    return mask


def _grid_order_values(viewer, name="values"):
    flat = np.asarray(viewer.image.point_data[name])
    return np.swapaxes(flat.reshape((NX, NY, NZ), order="F"), 0, 1)


def _series(**overrides):
    from datahandler import FlowSeries
    from utilities.grid import Grid

    rng = np.random.default_rng(0)
    shape = (NT, NY, NX, NZ)
    kwargs = dict(
        grid=Grid(SPACING[0], NX, SPACING[1], NY, SPACING[2], NZ),
        times=0.015 + 0.04 * np.arange(NT),
        mask=_moving_mask(),
        origin=ORIGIN,
        rotation=_rotation(),
        U=rng.normal(size=shape).astype(np.float32),
        V=rng.normal(size=shape).astype(np.float32),
        W=rng.normal(size=shape).astype(np.float32),
        magnitude=rng.uniform(size=shape).astype(np.float32),
    )
    kwargs.update(overrides)
    return FlowSeries(**kwargs)


def _volume_actors(viewer):
    return [a for a in viewer.plotter.renderer.actors.values() if isinstance(a, pv.Volume)]


def _viewer(fields=None, **kwargs):
    from visualization import Field, VolumeViewer

    fields = fields or [
        Field("A", _index_field(), clim=(-1.0, 1e4), masked=False),
        Field("B", -_index_field(), cmap="coolwarm", opacity="flat"),
    ]
    kwargs = {"times": 0.015 + 0.04 * np.arange(NT), "spacing": SPACING, "origin": ORIGIN,
              "rotation": _rotation(), "off_screen": True, "window_size": (400, 300), **kwargs}
    return VolumeViewer(fields, _moving_mask(), **kwargs)


def test_series_fields_converts_what_the_series_holds():
    # Review item I11: p and scalar extra entries used to be ignored, so view_flow(gt) showed
    # only Speed.
    from visualization import series_fields

    series = _series()
    fields = series_fields(series)
    assert [f.name for f in fields] == ["Magnitude", "Speed"]
    assert not fields[0].masked and fields[1].masked
    assert all(np.array_equal(f.mask, series.mask) for f in fields)
    assert np.allclose(fields[1].data, np.sqrt(series.U**2 + series.V**2 + series.W**2))

    rng = np.random.default_rng(4)
    shape = series.mask.shape
    extra = {
        "Vorticity": rng.normal(size=shape),               # signed: diverging defaults
        "TKE": rng.uniform(size=shape),                     # one sign: sequential defaults
        "diag(RST)": rng.uniform(size=shape + (3,)),        # a component axis: left out
        "signal": np.zeros(shape, dtype=np.complex64),     # complex: left out
    }
    gt = _series(magnitude=None, p=rng.normal(size=shape), extra=extra,
                 mask=_moving_mask() & _smaller_mask())
    fields = {f.name: f for f in series_fields(gt, " (ground truth)")}
    assert list(fields) == ["Speed (ground truth)", "Pressure (ground truth)",
                            "Vorticity (ground truth)", "TKE (ground truth)"]
    assert all(np.array_equal(f.mask, gt.mask) for f in fields.values())
    pressure = fields["Pressure (ground truth)"]
    assert (pressure.cmap, pressure.opacity, pressure.unit) == ("coolwarm", "flat", "Pa")
    assert np.array_equal(pressure.data, gt.p)
    assert (fields["Vorticity (ground truth)"].cmap, fields["TKE (ground truth)"].cmap) == (
        "coolwarm", "viridis")


def test_magnitude_with_a_channel_axis_shows_the_first_channel():
    from visualization import series_fields

    magnitude = np.random.default_rng(1).uniform(size=(NT, NY, NX, NZ, 7))
    field = series_fields(_series(magnitude=magnitude, U=None, V=None, W=None))[0]
    assert np.array_equal(field.data, magnitude[..., 0])


def test_with_shared_clim_is_the_union_of_each_fields_own_range():
    from visualization import Field, series_fields, with_shared_clim
    from visualization.volume_viewer import _default_clim

    series = _series()
    gt_mask = _moving_mask() & _smaller_mask()
    gt = _series(magnitude=None, mask=gt_mask, U=3.0 * series.U)
    speed = series_fields(series)[1]
    gt_speed = series_fields(gt, " (ground truth)")[0]
    shared_speed, shared_gt = with_shared_clim(speed, gt_speed)
    own = _default_clim(speed.data, series.mask), _default_clim(gt_speed.data, gt_mask)
    assert own[0] != own[1]  # the test data does differ
    expected = (min(own[0][0], own[1][0]), max(own[0][1], own[1][1]))
    assert shared_speed.clim == shared_gt.clim == expected
    assert speed.clim is None  # copies; the inputs are unchanged

    # A field's own clim counts as its range; an unmasked field's default spans every voxel.
    a = Field("A", _index_field(), clim=(-5.0, 1.0))
    b = Field("B", _index_field(), masked=False)
    assert with_shared_clim(a, b)[0].clim == (-5.0, _default_clim(_index_field(), None)[1])


def test_difference_field_compares_inside_both_masks():
    from visualization import Field, difference_field

    rng = np.random.default_rng(3)
    shape = (NT, NY, NX, NZ)
    a_data = rng.normal(0.0, 100.0, size=shape)
    gt_mask = _moving_mask() & _smaller_mask()
    b_data = np.where(gt_mask, rng.normal(500.0, 50.0, size=shape), 0.0)
    a = Field("Pressure", a_data, unit="Pa", mask=_moving_mask())
    b = Field("Pressure (ground truth)", b_data, mask=gt_mask)
    error = difference_field(a, b)
    assert error.name == "Pressure - Pressure (ground truth)" and error.unit == "Pa"

    # Compared only inside both masks; 0 (not a - 0) everywhere else.
    both = _moving_mask() & gt_mask
    assert np.array_equal(error.mask, both)
    assert np.allclose(error.data[both], a_data[both] - b_data[both])
    assert np.all(error.data[~both] == 0.0)
    # Symmetric about 0, so 0 is the transparent middle of the diverging opacity.
    low, high = error.clim
    assert low == -high
    assert high == pytest.approx(np.percentile(np.abs(error.data[both]), 99.5))
    assert error.opacity == "diverging"
    # A field without a mask counts as defined everywhere.
    assert np.array_equal(difference_field(a, Field("C", a_data), "D").mask, _moving_mask())


def test_raclette_view_composes_the_comparison():
    # examples/view_raclette.py builds the MRI-vs-ground-truth view from the generic pieces; its fields,
    # shared ranges, error and markers are what flow_fields used to hard-code (review item I11).
    from examples.view_raclette import raclette_view
    from visualization import Points, Polyline
    from visualization.volume_viewer import _default_clim

    mri = _series()
    rng = np.random.default_rng(3)
    shape = mri.mask.shape
    pressure = rng.normal(0.0, 100.0, size=shape)
    gt_mask = _moving_mask() & _smaller_mask()
    gt = _series(magnitude=None, mask=gt_mask, U=3.0 * mri.U,
                 p=np.where(gt_mask, rng.normal(500.0, 50.0, size=shape), 0.0))
    centerline = np.array([[3, 4, 2], [3, 5, 2], [4, 6, 2]])
    viewer = raclette_view(mri, gt, pressure, centerline, (3, 4, 2), show=False,
                           off_screen=True, window_size=(300, 200))
    fields = viewer.fields
    assert list(fields) == ["Magnitude", "Speed", "Pressure", "Speed (ground truth)",
                            "Pressure (ground truth)", "Pressure error"]
    for quantity, data, truth in [("Speed", fields["Speed"].data, fields["Speed (ground truth)"]),
                                  ("Pressure", pressure, fields["Pressure (ground truth)"])]:
        own = _default_clim(data, mri.mask), _default_clim(truth.data, gt_mask)
        assert fields[quantity].clim == truth.clim == (min(own[0][0], own[1][0]),
                                                       max(own[0][1], own[1][1]))
    assert (viewer.vectors.clim, viewer.vectors.cmap) == (fields["Speed"].clim, "turbo")
    both = mri.mask & gt_mask
    assert np.allclose(fields["Pressure error"].data[both], pressure[both] - gt.p[both])

    marked = [name for name, f in fields.items() if f.overlays]
    assert marked == ["Pressure", "Pressure (ground truth)", "Pressure error"]
    line, end, reference = fields["Pressure"].overlays
    assert isinstance(line, Polyline) and np.array_equal(line.points, centerline)
    assert isinstance(end, Points) and end.points.tolist() == [centerline[-1].tolist()]
    assert isinstance(reference, Points) and reference.points.tolist() == [[3, 4, 2]]
    assert [o.label for o in fields["Pressure"].overlays] == ["centreline", "centreline end",
                                                              "reference point"]
    viewer.close()
    with pytest.raises(ValueError, match="not aligned"):
        raclette_view(mri, _series(times=np.arange(NT) * 0.01), pressure, centerline,
                      (3, 4, 2), show=False, off_screen=True)


@pytest.mark.parametrize("anatomical", [True, False])
def test_points_sphere_sits_on_its_grid_point_and_follows_the_field(anatomical):
    from visualization import Field, Points

    point = (3, 4, 2)
    viewer = _viewer([
        Field("Plain", _index_field()),
        Field("Marked", _index_field(), overlays=[Points(point)]),
    ], anatomical=anatomical)
    assert viewer._overlay_actors == []
    assert viewer._overlay.GetActors().GetNumberOfItems() == 0

    viewer.set_field("Marked")
    assert viewer._overlay.GetActors().GetNumberOfItems() == 1
    sphere = viewer._overlay_actors[0].mapper.dataset
    # The image's own point coordinates include spacing, origin and (if anatomical) rotation.
    j, i, k = point
    expected = viewer.image.points[i + NX * (j + NY * k)]
    assert np.allclose(sphere.center, expected)
    radius = (sphere.bounds[1] - sphere.bounds[0]) / 2
    assert radius == pytest.approx(1.5 * max(SPACING), rel=0.05)

    # It stays through frame changes and goes away with a field that has no overlays.
    viewer.set_frame(2)
    assert viewer._overlay.GetActors().GetNumberOfItems() == 1
    viewer.set_field("Plain")
    assert viewer._overlay_actors == []
    assert viewer._overlay.GetActors().GetNumberOfItems() == 0
    viewer.close()


def test_polyline_and_points_are_drawn_at_their_grid_points_in_their_colours():
    from visualization import Field, Points, Polyline

    centerline = np.array([[1, 1, 0], [2, 2, 1], [3, 4, 2], [4, 5, 3]])
    viewer = _viewer([
        Field("Plain", _index_field()),
        Field("Line", _index_field(), overlays=[
            Polyline(centerline, width=6),
            Points(centerline[-1], color="magenta"),
            Points([(1, 1, 0), (4, 6, 3)], color="lime", radius_in_voxels=1.0),
        ]),
    ])
    viewer.set_field("Line")
    line, end_sphere, spheres = (a.mapper.dataset for a in viewer._overlay_actors)

    def position(point):
        j, i, k = point
        return viewer.image.points[i + NX * (j + NY * k)]

    assert np.allclose(line.points, [position(p) for p in centerline])
    assert line.n_lines == len(centerline) - 1
    assert viewer._overlay_actors[0].prop.line_width == 6
    assert np.allclose(end_sphere.center, position(centerline[-1]))
    # Two spheres in one actor: every point sits one radius from its nearer centre, and each
    # centre gets half of the points.
    radius = max(SPACING)
    centres = np.array([position((1, 1, 0)), position((4, 6, 3))])
    distances = np.linalg.norm(spheres.points[:, None, :] - centres[None], axis=-1)
    assert np.allclose(distances.min(axis=1), radius, rtol=1e-3)
    assert np.bincount(distances.argmin(axis=1)).tolist() == [spheres.n_points // 2] * 2
    colors = [tuple(a.prop.color) for a in viewer._overlay_actors]
    assert len(set(colors)) == 3

    viewer.set_field("Plain")
    assert viewer._overlay.GetActors().GetNumberOfItems() == 0
    viewer.close()


def test_viewer_overlays_show_on_every_field_and_labels_go_in_the_legend():
    from visualization import Field, Points, Polyline

    viewer = _viewer([
        Field("Plain", _index_field()),
        Field("Own", _index_field(), overlays=[Points((2, 2, 1), label="own point")]),
    ], overlays=[Polyline([(1, 1, 1), (4, 6, 3)], label="path"), Points((3, 3, 2))])
    assert viewer._overlay.GetActors().GetNumberOfItems() == 2
    assert viewer.legend_labels == ["path"]  # unlabelled overlays stay out of the legend
    assert len(viewer._legend_names) == 1

    viewer.set_field("Own")
    assert viewer._overlay.GetActors().GetNumberOfItems() == 3
    assert viewer.legend_labels == ["path", "own point"]
    legend = [viewer.plotter.renderer.actors[name] for name in viewer._legend_names]
    assert [a.input for a in legend] == ["path", "own point"]
    assert tuple(legend[1].prop.color) == tuple(pv.Color("lime"))

    viewer.set_field("Plain")
    assert viewer.legend_labels == ["path"]
    assert all(name not in viewer.plotter.renderer.actors for name in ["legend:1"])
    viewer.close()


def test_points_stay_visible_inside_an_opaque_volume():
    from visualization import Field, Points

    # A uniform, unmasked, nearly opaque block with the marker at its centre.
    data = np.ones((NT, NY, NX, NZ), dtype=np.float32)
    point = (NY // 2, NX // 2, NZ // 2)
    with_marker = Field("Marked", data, clim=(0.0, 2.0), masked=False,
                        overlays=[Points(point)])
    without_marker = Field("Plain", data, clim=(0.0, 2.0), masked=False)
    viewer = _viewer([with_marker, without_marker], window_size=(400, 300))
    viewer.plotter.background_color = "black"

    def green_pixels():
        image = viewer.screenshot().astype(int)
        red, green, blue = image[..., 0], image[..., 1], image[..., 2]
        return np.sum((green > 150) & (red < 100) & (blue < 100))

    marked = green_pixels()
    viewer.set_field("Plain")
    unmarked = green_pixels()  # a few, from the axes widget's green y arrow
    assert marked > unmarked + 500
    viewer.close()


def test_overlays_must_be_on_the_grid():
    from visualization import Field, Points, Polyline

    with pytest.raises(ValueError, match="inside the grid"):
        _viewer([Field("F", _index_field(), overlays=[Points((NY, 0, 0))])])
    with pytest.raises(ValueError, match="inside the grid"):
        _viewer([Field("F", _index_field(), overlays=[Points((0, 0))])])
    with pytest.raises(ValueError, match="'path'"):
        _viewer([Field("F", _index_field(),
                       overlays=[Polyline([[0, 0, 0], [0, NX, 0]], label="path")])])
    with pytest.raises(ValueError, match="VolumeViewer"):
        _viewer(overlays=[Polyline([[0, 0]])])
    with pytest.raises(TypeError, match="Points or Polyline"):
        _viewer(overlays=[(0, 0, 0)])


def test_diverging_opacity_hides_the_middle_and_shows_both_ends():
    from visualization import Field

    viewer = _viewer([Field("E", -_index_field(), clim=(-10.0, 10.0), opacity="diverging")])
    (range_low, high), opacity = viewer._range_and_opacity(viewer.fields["E"])
    middle = (len(opacity) - 1) // 2 + 1
    assert opacity[0] == 0.0  # the out-of-mask bin
    assert opacity[middle] == 0.0
    assert opacity[1] == opacity[-1] > 50
    assert np.allclose(opacity[1:], opacity[1:][::-1])  # symmetric
    viewer.close()


def test_adapter_validation():
    from visualization import Field, difference_field, view_flow, with_shared_clim

    with pytest.raises(ValueError, match="Nothing to show"):
        view_flow(_series(U=None, V=None, W=None, magnitude=None), show=False, off_screen=True)
    with pytest.raises(ValueError, match="have shapes"):
        difference_field(Field("A", _index_field()), Field("B", _index_field()[:2]))
    with pytest.raises(ValueError, match="clim must be"):
        with_shared_clim(Field("A", _index_field(), clim=(1.0, 0.0)))


def test_values_land_at_matching_vtk_points():
    viewer = _viewer()
    values = np.asarray(viewer.image.point_data["values"])
    data = _index_field()
    for j, i, k in [(0, 0, 0), (2, 5, 1), (NY - 1, NX - 1, NZ - 1)]:
        point = i + NX * (j + NY * k)
        assert values[point] == pytest.approx(data[0, j, i, k])
    viewer.set_frame(2)
    values = np.asarray(viewer.image.point_data["values"])
    assert values[3 + NX * (4 + NY * 2)] == pytest.approx(data[2, 4, 3, 2])
    viewer.close()


def test_masking_uses_invisible_sentinel_and_toggles():
    viewer = _viewer(initial_field="B")
    mask = _moving_mask()[0]
    values = np.swapaxes(np.asarray(viewer.image.point_data["values"]).reshape(
        (NX, NY, NZ), order="F"), 0, 1)
    (range_low, _), opacity = viewer._range_and_opacity(viewer.fields["B"])
    assert np.all(values[~mask] == np.float32(range_low))
    assert np.all(values[mask] > range_low)
    assert opacity[0] == 0.0 and np.all(opacity[1:] > 0)

    viewer.toggle_mask()
    values = np.swapaxes(np.asarray(viewer.image.point_data["values"]).reshape(
        (NX, NY, NZ), order="F"), 0, 1)
    assert np.all(values > range_low)
    viewer.close()


def test_field_with_its_own_mask_hides_outside_that_mask():
    from visualization import Field

    own_mask = _moving_mask() & _smaller_mask()
    data = -_index_field()
    viewer = _viewer([
        Field("Viewer mask", data, opacity="flat"),
        Field("Own mask", data, opacity="flat", mask=own_mask),
    ])
    assert np.array_equal(viewer.fields["Viewer mask"].mask, _moving_mask())
    # clim comes from the field's own mask.
    expected_clim = tuple(np.percentile(data[own_mask], [1.0, 99.5]))
    assert np.allclose(viewer.fields["Own mask"].clim, expected_clim)

    for name, mask in [("Viewer mask", _moving_mask()), ("Own mask", own_mask)]:
        viewer.set_field(name)
        viewer.set_frame(1)
        (range_low, _), _ = viewer._range_and_opacity(viewer.fields[name])
        values = _grid_order_values(viewer)
        assert np.all(values[~mask[1]] == np.float32(range_low))
        assert np.all(values[mask[1]] > range_low)
        # The mask surface is contoured from the same mask.
        assert np.array_equal(_grid_order_values(viewer, "mask") > 0.5, mask[1])
    viewer.close()


@pytest.mark.parametrize("opacity", ["ramp", "flat", "diverging"])
def test_volume_is_actually_visible(opacity):
    from visualization import Field

    viewer = _viewer([Field("F", _index_field(), opacity=opacity, masked=False)])
    viewer.plotter.background_color = "black"
    alpha = viewer.plotter.mapper.lookup_table.values[:, -1]
    assert alpha[0] == 0 and alpha[1:].max() > 50

    with_volume = viewer.screenshot().astype(int)
    viewer.plotter.remove_actor("volume")
    without_volume = viewer.screenshot().astype(int)
    changed = np.abs(with_volume - without_volume).sum(axis=-1) > 30
    assert changed.sum() > 100
    viewer.close()


def test_default_clim_spans_all_frames_within_mask():
    viewer = _viewer()
    data, mask = -_index_field(), _moving_mask()
    expected = tuple(np.percentile(data[mask], [1.0, 99.5]))
    assert viewer.fields["B"].clim == pytest.approx(expected)
    viewer.close()


def test_field_and_frame_changes_render_and_keep_camera():
    viewer = _viewer()
    first = viewer.screenshot()
    camera = viewer.plotter.camera_position

    viewer.set_field("B")
    second = viewer.screenshot()
    assert viewer.field == "B"
    assert not np.array_equal(first, second)
    assert viewer.plotter.camera_position == camera
    assert len(_volume_actors(viewer)) == 1
    assert list(viewer.plotter.scalar_bars.keys()) == ["B"]
    assert [w.GetRepresentation().GetState() for w in viewer._buttons.values()] == [0, 1]

    viewer.set_frame(1)
    assert viewer.frame == 1
    assert viewer._slider.GetRepresentation().GetValue() == 1
    assert not np.array_equal(second, viewer.screenshot())

    viewer.next_field()
    assert viewer.field == "A"
    viewer.set_frame(-1)
    assert viewer.frame == NT - 1
    with pytest.raises(ValueError):
        viewer.set_field("C")
    viewer.close()


def test_surface_toggle_adds_and_removes_mask_mesh_in_the_overlay_layer():
    viewer = _viewer()

    def overlay_count():
        return viewer._overlay.GetActors().GetNumberOfItems()

    viewer.toggle_surface()
    assert len(viewer._surface_actors) == 2  # fill and outline
    assert overlay_count() == 2
    first = viewer._surface_actors[0].mapper.dataset
    viewer.set_frame(1)  # the mask moves, so the surface is rebuilt, not added again
    assert overlay_count() == 2
    assert not np.allclose(viewer._surface_actors[0].mapper.dataset.center, first.center)
    viewer.set_field("B")
    assert overlay_count() == 2
    viewer.toggle_surface()
    assert viewer._surface_actors == [] and overlay_count() == 0
    viewer.close()


def test_mask_surface_shows_over_a_nearly_opaque_volume():
    from visualization import Field

    # Translucent geometry in the main renderer is drawn before the volume, so an opaque
    # volume used to paint over the surface on its boundary. In the overlay layer it shows.
    data = np.ones((NT, NY, NX, NZ), dtype=np.float32)
    # "ramp" with every value at the top of the range: the most opaque the viewer gets.
    viewer = _viewer([Field("Opaque", data, clim=(0.0, 1.0))])
    without = viewer.screenshot().astype(int)
    viewer.toggle_surface()
    with_surface = viewer.screenshot().astype(int)
    darker = (without.sum(axis=-1) - with_surface.sum(axis=-1)) > 60
    assert darker.sum() > 200
    viewer.close()


@pytest.mark.parametrize("anatomical", [True, False])
def test_mask_surface_sits_on_the_mask_like_the_volume(anatomical):
    # Frame 0 of _moving_mask is the box j 1..4, i 1..5, k 1..3. Mapped back to grid indices,
    # the surface (the mask contoured at 0.5) must lie on that box grown by half a voxel. VTK's
    # contour filter ignores the image's direction matrix, which once left the surface unrotated.
    viewer = _viewer(anatomical=anatomical)
    viewer.toggle_surface()
    surface = viewer._surface_actors[0].mapper.dataset
    direction = np.asarray(viewer.image.direction_matrix)
    xyz_index = ((np.asarray(surface.points) - ORIGIN) @ direction) / np.asarray(SPACING)
    low, high = np.array([0.5, 0.5, 0.5]), np.array([5.5, 4.5, 3.5])  # (i, j, k)
    assert np.all(xyz_index >= low - 1e-6) and np.all(xyz_index <= high + 1e-6)
    assert np.allclose(xyz_index.min(axis=0), low) and np.allclose(xyz_index.max(axis=0), high)
    viewer.close()


def test_viewer_without_a_mask_shows_every_voxel():
    from visualization import Field, VolumeViewer

    data = _index_field()
    viewer = VolumeViewer([Field("A", data, cmap="coolwarm", opacity="flat")], off_screen=True,
                          window_size=(300, 200))
    assert viewer.mask.shape == data.shape and viewer.mask.all()
    (range_low, _), _ = viewer._range_and_opacity(viewer.fields["A"])
    assert np.all(_grid_order_values(viewer) > range_low)
    assert viewer.fields["A"].clim == pytest.approx(tuple(np.percentile(data, [1.0, 99.5])))
    viewer.close()


def test_view_volume_picks_colours_by_sign_and_takes_spacing_from_a_grid():
    from utilities.grid import Grid
    from visualization import Field, view_volume

    signed = _index_field() - 1000.0
    positive = _index_field() + 1.0
    viewer = view_volume(
        {"Signed": signed, "Positive": positive, "Own": Field("ignored", positive, cmap="gray")},
        grid=Grid(SPACING[0], NX, SPACING[1], NY, SPACING[2], NZ), show=False, off_screen=True,
        window_size=(300, 200),
    )
    assert list(viewer.fields) == ["Signed", "Positive", "Own"]
    signed_field = viewer.fields["Signed"]
    assert (signed_field.cmap, signed_field.opacity) == ("coolwarm", "flat")
    assert signed_field.clim[0] == -signed_field.clim[1]
    assert (viewer.fields["Positive"].cmap, viewer.fields["Positive"].opacity) == ("viridis",
                                                                                   "ramp")
    assert viewer.fields["Own"].cmap == "gray"
    assert np.allclose(viewer.image.spacing, SPACING)
    assert viewer.mask.all()

    viewer.plotter.background_color = "black"
    image = viewer.screenshot().astype(int)
    assert np.sum(image.sum(axis=-1) > 60) > 500  # the volume (and widgets) render
    viewer.close()


def test_view_volume_with_a_mask_single_frame_and_overlays():
    from visualization import Points, view_volume

    mask = _moving_mask()[0]
    data = _index_field()[0] - 100.0  # signed outside the mask, positive inside it
    viewer = view_volume({"F": data}, mask=mask, spacing=SPACING,
                         overlays=[Points((2, 3, 2), label="probe")], show=False,
                         off_screen=True, window_size=(300, 200))
    assert viewer.nt == 1
    assert viewer.fields["F"].cmap == "viridis"  # only values inside the mask decide
    assert viewer.legend_labels == ["probe"]
    viewer.close()

    with pytest.raises(ValueError, match="spacing or grid"):
        from utilities.grid import Grid
        view_volume({"F": data}, spacing=SPACING, grid=Grid(1.0, NX, 1.0, NY, 1.0, NZ),
                    show=False, off_screen=True)
    with pytest.raises(ValueError, match="shape"):
        view_volume({"F": data[:2]}, mask=mask, show=False, off_screen=True)


def test_slider_drag_redraws_only_on_a_frame_change(monkeypatch):
    # Review item P3: the slider fires on every mouse move while dragging; moves within one frame
    # must not redo the values, surface and arrows.
    viewer = _viewer()
    redraws = []
    original = viewer.set_frame
    monkeypatch.setattr(viewer, "set_frame", lambda frame: (redraws.append(frame), original(frame)))
    representation = viewer._slider.GetRepresentation()

    def drag_to(value):
        representation.SetValue(value)
        viewer._slider.InvokeEvent("InteractionEvent")

    for value in (0.1, 0.3, 0.45, 0.7, 0.9, 1.2, 1.4):
        drag_to(value)
    assert redraws == [1]
    assert viewer.frame == 1
    drag_to(0.2)
    assert redraws == [1, 0] and viewer.frame == 0
    viewer.close()


def test_single_frame_has_no_slider():
    from visualization import Field, VolumeViewer

    viewer = VolumeViewer([Field("A", _index_field()[0])], _moving_mask()[0], off_screen=True,
                          window_size=(300, 200))
    assert viewer.nt == 1 and viewer._slider is None
    viewer.set_frame(5)
    assert viewer.frame == 0
    viewer.close()


def test_anatomical_orientation_rotates_the_volume():
    rotated = _viewer()
    plain = _viewer(anatomical=False)
    extent = np.array([(NX - 1) * SPACING[0], (NY - 1) * SPACING[1], (NZ - 1) * SPACING[2]])
    plain_bounds = np.array(plain.image.bounds).reshape(3, 2)
    assert np.allclose(plain_bounds[:, 0], ORIGIN)
    assert np.allclose(plain_bounds[:, 1], ORIGIN + extent)
    assert not np.allclose(np.array(rotated.image.bounds).reshape(3, 2), plain_bounds)
    rotated.close()
    plain.close()


def test_viewer_argument_validation():
    from visualization import Field, VolumeViewer

    mask = _moving_mask()
    with pytest.raises(ValueError, match="at least one field"):
        VolumeViewer([], mask, off_screen=True)
    with pytest.raises(ValueError, match="unique"):
        VolumeViewer([Field("A", _index_field()), Field("A", _index_field())], mask,
                     off_screen=True)
    with pytest.raises(ValueError, match="shape"):
        VolumeViewer([Field("A", _index_field()[:2])], mask, off_screen=True)
    with pytest.raises(ValueError, match="opacity"):
        VolumeViewer([Field("A", _index_field(), opacity="glow")], mask, off_screen=True)
    with pytest.raises(ValueError, match="mask shape"):
        VolumeViewer([Field("A", _index_field(), mask=mask[:2])], mask, off_screen=True)


def _vectors(**overrides):
    from visualization import Vectors

    shape = (NT, NY, NX, NZ)
    kwargs = dict(U=np.full(shape, 1.0), V=np.full(shape, 0.5), W=np.zeros(shape),
                  clim=(0.0, 2.0), stride=2)
    kwargs.update(overrides)
    return Vectors(**kwargs)


@pytest.mark.parametrize("anatomical", [True, False])
def test_vectors_sit_on_strided_mask_points_with_world_directions(anatomical):
    viewer = _viewer(vectors=_vectors(), anatomical=anatomical)
    viewer.toggle_vectors()
    samples = viewer._vector_samples()

    # Every 2nd grid point along each axis, inside frame 0's mask.
    keep = np.zeros((NY, NX, NZ), dtype=bool)
    keep[::2, ::2, ::2] = True
    j, i, k = np.nonzero(_moving_mask()[0] & keep)
    assert samples.n_points == len(j)
    assert np.allclose(samples.points, viewer.image.points[i + NX * (j + NY * k)])

    # Grid-axis components become world directions with the volume's rotation.
    direction = _rotation() if anatomical else np.eye(3)
    assert np.allclose(samples.point_data["vectors"], direction @ [1.0, 0.5, 0.0])
    speed = np.hypot(1.0, 0.5)
    assert np.allclose(samples.point_data["speed"], speed)
    # Length is proportional to speed: the top of clim (2 m/s) gets 3 largest spacings.
    assert np.allclose(samples.point_data["length"], 3 * max(SPACING) * speed / 2.0)
    viewer.close()


def test_vectors_follow_frames_and_toggle_off():
    viewer = _viewer(vectors=_vectors())
    assert viewer.show_vectors is False and "vectors" not in viewer.plotter.renderer.actors
    viewer.toggle_vectors()
    assert "vectors" in viewer.plotter.renderer.actors
    assert "Velocity [m/s]" in viewer.plotter.scalar_bars
    first = viewer._vector_samples().points.copy()
    viewer.set_frame(1)  # the mask moves one voxel along x
    assert not np.array_equal(viewer._vector_samples().points, first)
    assert "vectors" in viewer.plotter.renderer.actors
    viewer.toggle_vectors()
    assert "vectors" not in viewer.plotter.renderer.actors
    assert "Velocity [m/s]" not in viewer.plotter.scalar_bars
    viewer.close()


def test_vector_lengths_cap_at_the_top_of_clim_and_colour_by_speed():
    shape = (NT, NY, NX, NZ)
    U = np.zeros(shape)
    U[:, :, : NX // 2] = 4.0  # twice the top of clim
    U[:, :, NX // 2:] = 1.0
    viewer = _viewer(vectors=_vectors(U=U, V=np.zeros(shape), length=0.01))
    viewer.toggle_vectors()
    samples = viewer._vector_samples()
    speed = samples.point_data["speed"]
    assert np.allclose(samples.point_data["length"][speed == 4.0], 0.01)
    assert np.allclose(samples.point_data["length"][speed == 1.0], 0.005)
    mapper = viewer.plotter.renderer.actors["vectors"].mapper
    assert tuple(mapper.scalar_range) == (0.0, 2.0)
    viewer.close()


def test_vector_defaults_clim_stride_and_length():
    from visualization.volume_viewer import _auto_stride

    viewer = _viewer(vectors=_vectors(clim=None, stride=None))
    vectors = viewer.vectors
    speed = np.hypot(1.0, 0.5)
    assert vectors.clim == pytest.approx((speed, speed + 1.0))  # flat data: high = low + 1
    assert vectors.stride == 1  # a few hundred points fit without thinning
    assert vectors.length == pytest.approx(3 * max(SPACING))
    viewer.close()

    # About 3000 arrows at most in the fullest frame: 14**3 = 2744 at stride 3 in a 40**3 box.
    assert _auto_stride(np.ones((1, 40, 40, 40), dtype=bool)) == 3
    # A 2D grid isn't thinned along z: 50**2 = 2500 at stride 2.
    assert _auto_stride(np.ones((2, 100, 100, 1), dtype=bool)) == 2


def test_arrows_render_and_hiding_the_volume_keeps_them():
    viewer = _viewer(vectors=_vectors(), initial_field="B")
    viewer.plotter.background_color = "black"
    viewer.toggle_volume()
    assert _volume_actors(viewer) == [] and list(viewer.plotter.scalar_bars.keys()) == []
    empty = viewer.screenshot().astype(int)
    viewer.toggle_vectors()
    with_arrows = viewer.screenshot().astype(int)
    assert (np.abs(with_arrows - empty).sum(axis=-1) > 30).sum() > 200

    # A field switch while hidden keeps the volume hidden; showing it brings back its bar.
    viewer.set_field("A")
    assert _volume_actors(viewer) == []
    viewer.toggle_volume()
    assert len(_volume_actors(viewer)) == 1
    assert set(viewer.plotter.scalar_bars.keys()) == {"A", "Velocity [m/s]"}
    viewer.close()


def test_view_flow_arrows_use_the_speed_field_colours():
    from visualization import view_flow

    series = _series()
    viewer = view_flow(series, show=False, off_screen=True, window_size=(300, 200))
    speed = viewer.fields["Speed"]
    assert (viewer.vectors.cmap, viewer.vectors.clim) == (speed.cmap, speed.clim)
    assert np.array_equal(viewer.vectors.U, series.U)
    viewer.close()

    no_arrows = view_flow(series, vectors=False, show=False, off_screen=True,
                          window_size=(300, 200))
    assert no_arrows.vectors is None
    no_arrows.toggle_vectors()  # a no-op without vectors
    assert no_arrows.show_vectors is False
    no_arrows.close()
    no_velocity = view_flow(_series(U=None, V=None, W=None), show=False, off_screen=True,
                            window_size=(300, 200))
    assert no_velocity.vectors is None
    no_velocity.close()


def test_view_flow_shows_given_fields_overlays_and_the_series_pressure():
    from visualization import Field, Points, series_fields, view_flow

    gt = _series(magnitude=None, p=np.random.default_rng(5).normal(size=(NT, NY, NX, NZ)))
    viewer = view_flow(gt, overlays=[Points((3, 4, 2), label="here")], show=False,
                       off_screen=True, window_size=(300, 200))
    assert list(viewer.fields) == ["Speed", "Pressure"]  # used to be Speed only (I11)
    assert [o.label for o in viewer.overlays] == ["here"]
    viewer.close()

    extra = Field("Index", _index_field())
    viewer = view_flow(gt, fields=series_fields(gt) + [extra], vectors=False, show=False,
                       off_screen=True, window_size=(300, 200))
    assert list(viewer.fields) == ["Speed", "Pressure", "Index"]
    viewer.close()


def test_view_volume_takes_a_velocity_tuple():
    from visualization import view_volume

    U, V, W = (np.full((NT, NY, NX, NZ), c) for c in (1.0, 0.0, 0.0))
    viewer = view_volume({"F": _index_field()}, vectors=(U, V, W), spacing=SPACING,
                         show=False, off_screen=True, window_size=(300, 200))
    assert viewer.vectors.cmap == "turbo" and viewer.vectors.stride == 1
    viewer.close()


def test_vectors_validation():
    from visualization import Vectors

    with pytest.raises(ValueError, match="Vectors V has shape"):
        _viewer(vectors=_vectors(V=np.zeros((NT, NY, NX))))
    with pytest.raises(ValueError, match="stride"):
        _viewer(vectors=_vectors(stride=0))
    with pytest.raises(ValueError, match="mask has shape"):
        _viewer(vectors=_vectors(mask=_moving_mask()[:2]))
    with pytest.raises(ValueError, match="positive top"):
        _viewer(vectors=_vectors(clim=(-1.0, 0.0)))
    with pytest.raises(ValueError, match="low < high"):  # review item I10
        _viewer(vectors=_vectors(clim=(2.0, 1.0)))
    with pytest.raises(TypeError, match="Vectors"):
        _viewer(vectors=(np.zeros(3),) * 3)
    assert Vectors(1, 2, 3).title == "Velocity [m/s]"


def _header(viewer):
    return viewer.plotter.renderer.actors["header"].GetText(7)  # the upper-edge slot


def test_arrows_hide_the_volume_and_turning_them_off_restores_it():
    viewer = _viewer(vectors=_vectors(), initial_field="B")
    assert len(_volume_actors(viewer)) == 1
    viewer.toggle_vectors()
    assert viewer.show_volume is False and _volume_actors(viewer) == []
    assert list(viewer.plotter.scalar_bars.keys()) == ["Velocity [m/s]"]
    assert _header(viewer).startswith("Velocity arrows | frame 1/")
    viewer.toggle_vectors()
    assert viewer.show_volume is True and len(_volume_actors(viewer)) == 1
    assert _header(viewer).startswith("B | frame 1/")

    # h brings the volume back alongside the arrows; g off then leaves it shown.
    viewer.toggle_vectors()
    viewer.toggle_volume()
    assert len(_volume_actors(viewer)) == 1 and "vectors" in viewer.plotter.renderer.actors
    assert _header(viewer).startswith("B + Velocity arrows |")
    viewer.toggle_vectors()
    assert len(_volume_actors(viewer)) == 1

    # A volume hidden before the arrows stays hidden after them.
    viewer.toggle_volume()
    assert _header(viewer).startswith("B (volume hidden) |")
    viewer.toggle_vectors()
    viewer.toggle_vectors()
    assert viewer.show_volume is False and _volume_actors(viewer) == []
    viewer.close()


def test_key_hint_lists_the_keys_that_work_here():
    from visualization import Field, VolumeViewer

    with_arrows = _viewer(vectors=_vectors())
    hint = with_arrows.plotter.renderer.actors["key hint"].input
    for key in ["n next field", "Left/Right frame", "m mask", "l mask surface", "g arrows",
                "h volume", "r reset view", "q quit"]:
        assert key in hint
    with_arrows.close()

    single_frame = VolumeViewer([Field("A", _index_field()[0])], off_screen=True,
                                window_size=(300, 200))
    hint = single_frame.plotter.renderer.actors["key hint"].input
    assert "g arrows" not in hint and "Left/Right" not in hint
    single_frame.close()

    no_hint = _viewer(key_hint=False)
    assert "key hint" not in no_hint.plotter.renderer.actors
    no_hint.close()


def test_arrows_survive_frames_without_arrow_points():
    # Review item B4: stepping to a frame with no arrow point raised "Empty arrays are not
    # allowed" inside the key/slider callback.
    from visualization import Field, VolumeViewer

    masks = _moving_mask()
    masks[1] = False                     # an empty frame
    masks[2] = False
    masks[2, 1, 1, 1] = True             # a frame whose only voxel is off the stride-2 lattice
    shape = masks.shape
    viewer = VolumeViewer(
        [Field("A", _index_field())], masks, off_screen=True, window_size=(300, 200),
        vectors=_vectors(stride=2),
    )
    viewer.toggle_vectors()
    assert "vectors" in viewer.plotter.renderer.actors

    for frame in (1, 2):
        viewer.set_frame(frame)
        assert viewer.show_vectors  # still switched on, just nothing to draw
        assert "vectors" not in viewer.plotter.renderer.actors
        assert "Velocity [m/s]" not in viewer.plotter.scalar_bars
        viewer.screenshot()  # renders without error

    viewer.set_frame(0)  # arrows come back on a frame with points
    assert "vectors" in viewer.plotter.renderer.actors
    assert "Velocity [m/s]" in viewer.plotter.scalar_bars

    # Turning the arrows on while on an empty frame is fine too.
    viewer.toggle_vectors()
    viewer.set_frame(1)
    viewer.toggle_vectors()
    assert viewer.show_vectors and "vectors" not in viewer.plotter.renderer.actors
    viewer.close()


@pytest.mark.parametrize("grid_shape", [(6, 8, 1), (6, 1, 5), (1, 8, 5)])
def test_viewer_rejects_data_that_isnt_volumetric(grid_shape):
    # Review item B6: the viewer is for volumes; 2D data and one-voxel slabs are refused.
    from visualization import Field, VolumeViewer

    data = np.ones((2,) + grid_shape, dtype=np.float32)
    with pytest.raises(ValueError, match="volumetric data.*2D data isn't supported"):
        VolumeViewer([Field("A", data)], off_screen=True)


def test_view_volume_and_view_flow_reject_a_2d_grid():
    from datahandler import FlowSeries
    from utilities.grid import Grid
    from visualization import view_flow, view_volume

    grid = Grid(1e-3, 8, 1e-3, 6)  # 2D: nz = 1, dz = 0
    data = np.ones((2,) + grid.shape)
    with pytest.raises(ValueError, match="volumetric"):
        view_volume({"A": data}, grid=grid, show=False, off_screen=True)
    series = FlowSeries(grid, times=[0.0, 0.1], U=data, V=data, W=data)
    with pytest.raises(ValueError, match="volumetric"):
        view_flow(series, show=False, off_screen=True)


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 0.0), (1.0, -1.0, 1.0), (1.0, 1.0)])
def test_viewer_rejects_bad_spacing(spacing):
    from visualization import Field, VolumeViewer

    with pytest.raises(ValueError, match="three positive values"):
        VolumeViewer([Field("A", _index_field())], spacing=spacing, off_screen=True)


def test_a_uint8_series_mask_gives_the_same_colour_ranges_as_bool():
    # Review item B8 end to end: the default colour range is taken inside the mask.
    from visualization import series_fields, with_shared_clim

    bool_speed = series_fields(_series())[1]
    uint8_speed = series_fields(_series(mask=_moving_mask().astype(np.uint8)))[1]
    assert with_shared_clim(uint8_speed)[0].clim == with_shared_clim(bool_speed)[0].clim


def test_static_mask_is_used_in_every_frame():
    # A (ny, nx, nz) mask with an nt > 1 series used to be rejected (review item I9). It is
    # broadcast over the frames (a view, no copy) and behaves like the mask repeated per frame,
    # for the viewer, a Field's own mask, Vectors and view_volume.
    from visualization import Field, view_volume

    static = _moving_mask()[1]
    repeated = np.repeat(static[np.newaxis], NT, axis=0)

    def run(mask, field_mask, vector_mask):
        fields = [Field("A", _index_field()), Field("B", -_index_field(), mask=field_mask)]
        viewer = _viewer(fields=fields, vectors=_vectors(mask=vector_mask))
        shots, samples = [], []
        viewer.toggle_surface()
        for name in ("A", "B"):
            viewer.set_field(name)
            for t in range(NT):
                viewer.set_frame(t)
                shots.append(viewer.screenshot())
        viewer.toggle_vectors()
        for t in range(NT):
            viewer.set_frame(t)
            arrows = viewer._vector_samples()
            samples.append((np.asarray(arrows.points), np.asarray(arrows["vectors"])))
        result = (viewer.nt, viewer.mask.copy(), viewer.fields["B"].mask.copy(), shots, samples)
        viewer.close()
        return result

    nt, mask, field_mask, shots, samples = run(static, static, static)
    expected = run(repeated, repeated, repeated)
    assert nt == expected[0] == NT
    assert np.array_equal(mask, expected[1]) and np.array_equal(field_mask, expected[2])
    for got, want in zip(shots, expected[3]):
        assert np.array_equal(got, want)
    for got, want in zip(samples, expected[4]):
        assert all(np.array_equal(g, w) for g, w in zip(got, want))

    viewer = view_volume({"F": _index_field()}, mask=static, spacing=SPACING, show=False,
                         off_screen=True, window_size=(300, 200))
    assert viewer.mask.shape == (NT, NY, NX, NZ) and np.shares_memory(viewer.mask, static)
    viewer.close()


@pytest.mark.parametrize("clim", [(1.0, 0.0), (0.5, 0.5), (0.0, np.inf), (np.nan, 1.0), (1.0,)])
def test_field_clim_must_be_finite_and_increasing(clim):
    # A reversed or zero-width clim used to reach VTK, which only logged "Bad table range"
    # (review item I10).
    from visualization import Field

    with pytest.raises(ValueError, match="clim must be"):
        _viewer(fields=[Field("A", _index_field(), clim=clim)])


def test_overlay_points_are_rounded_to_the_nearest_voxel():
    # astype(int) alone truncated them: 4.9 -> 4 (review item I10).
    from visualization import Points, Polyline

    viewer = _viewer(overlays=[Points([(4.9, 2.2, 1.6)]),
                               Polyline([(0.4, 0.6, 1.5), (np.int64(3), 4, 2)])])
    assert viewer.overlays[0].points.tolist() == [[5, 2, 2]]
    assert viewer.overlays[1].points.tolist() == [[0, 1, 2], [3, 4, 2]]
    viewer.close()
    with pytest.raises(ValueError, match="inside the grid"):  # rounds to NY, past the grid
        _viewer(overlays=[Points([(NY - 0.4, 0, 0)])])
