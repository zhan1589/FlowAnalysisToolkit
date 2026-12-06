import numpy as np
import pytest

from tests.test_utils import create_linear_field


def _make_scenario(is_3d):
    """
    Build a Grid (2D or 3D), a linear test field, and the gradient/ref_points
    inputs needed to reconstruct it, shared by the least-squares and Poisson
    processor tests below.
    """
    from utilities.grid import Grid, normalize_mask

    dx = 1.0
    dy = 2.0
    nx = 4
    ny = 5
    cx = 1.0
    cy = 2.0

    if is_3d:
        dz = 3.0
        nz = 6
        cz = 3.0
        ref_points = [(0, 1, 2)]
    else:
        dz = None
        nz = None
        cz = 0.0
        ref_points = [(0, 1, 0)]

    grid = Grid(dx, nx, dy, ny, dz, nz)
    mask = normalize_mask(grid, None)

    grad_x = np.ones(grid.shape) * cx
    grad_y = np.ones(grid.shape) * cy
    grad_z = np.ones(grid.shape) * cz
    test_field = create_linear_field(grid, cx=cx, cy=cy, cz=cz)
    ref_values = [test_field[index_tuple] for index_tuple in ref_points]

    return grid, mask, ref_points, grad_x, grad_y, grad_z, ref_values, test_field


@pytest.mark.parametrize("is_3d", [True, False])
@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_integration_processor(method, is_3d):
    from utilities.least_squares_integration_processor import (
        LeastSquaresIntegrationProcessor,
    )

    grid, mask, ref_points, grad_x, grad_y, grad_z, ref_values, test_field = _make_scenario(
        is_3d
    )

    # Create the integration processor with a reference point at the center of the grid
    ip = LeastSquaresIntegrationProcessor(grid, mask, ref_points, method=method)

    # Solve for the integrated field values and compared to the test field.
    integrated_field = ip.solve(grad_x, grad_y, grad_z, ref_values=ref_values)

    assert np.allclose(
        integrated_field, test_field, atol=1e-3, rtol=1e-3
    ), "Integration processor failed to recover the original field from its gradients."


@pytest.mark.parametrize("is_3d", [True, False])
@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_poisson_integration_processor(method, is_3d):
    from utilities.poisson_integration_processor import PoissonIntegrationProcessor

    grid, mask, ref_points, grad_x, grad_y, grad_z, ref_values, test_field = _make_scenario(
        is_3d
    )

    # Create the integration processor with a reference point at the center of the grid
    ip = PoissonIntegrationProcessor(grid, mask, ref_points, method=method)

    # Solve for the integrated field values and compared to the test field.
    integrated_field = ip.solve(grad_x, grad_y, grad_z, ref_values=ref_values)

    assert np.allclose(
        integrated_field, test_field, atol=1e-3, rtol=1e-3
    ), "Poisson integration processor failed to recover the original field from its gradients."


def _weighted_scenario(is_3d, seed=0):
    """
    A larger grid with an exact linear field, its exact gradient, and a copy of
    the gradient with strong seeded noise in the upper half (j >= ny // 2).
    The reference point sits in the clean lower half.
    """
    from utilities.grid import Grid

    nx, ny = 16, 16
    if is_3d:
        grid = Grid(1.0, nx, 1.5, ny, 2.0, 5)
        cz = 3.0
        ref_points = [(1, 1, 1)]
    else:
        grid = Grid(1.0, nx, 1.5, ny)
        cz = 0.0
        ref_points = [(1, 1, 0)]
    cx, cy = 1.0, 2.0
    field = create_linear_field(grid, cx=cx, cy=cy, cz=cz)
    exact = [np.full(grid.shape, c, dtype=np.float64) for c in (cx, cy, cz)]

    rng = np.random.default_rng(seed)
    noisy_region = np.zeros(grid.shape, dtype=bool)
    noisy_region[ny // 2 :] = True
    noisy = [g + 5.0 * rng.standard_normal(grid.shape) * noisy_region for g in exact]
    ref_values = [field[p] for p in ref_points]
    return grid, ref_points, ref_values, field, exact, noisy, noisy_region


def _components(grads, grid):
    return grads[0], grads[1], (grads[2] if grid.is_3d else None)


def _rmse(a, b, where):
    return float(np.sqrt(np.mean((a[where] - b[where]) ** 2)))


@pytest.mark.parametrize("is_3d", [True, False])
@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_weights_neutral_cases(method, is_3d):
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid, ref_points, ref_values, _, _, noisy, _ = _weighted_scenario(is_3d)
    ip = LeastSquaresIntegrationProcessor(grid, None, ref_points, method=method)
    gx, gy, gz = _components(noisy, grid)

    unweighted = ip.solve(gx, gy, gz, ref_values=ref_values)
    ones = ip.solve(gx, gy, gz, ref_values=ref_values, weights=np.ones(grid.shape))
    if method == "splu":
        assert np.allclose(ones, unweighted, atol=1e-8, rtol=1e-10)
    else:  # the unweighted lsqr stops at looser tolerances than the weighted one
        assert np.allclose(ones, unweighted, atol=1e-2, rtol=0)

    # Only relative weights matter.
    w = np.random.default_rng(1).uniform(0.1, 10.0, grid.shape)
    assert np.allclose(
        ip.solve(gx, gy, gz, ref_values=ref_values, weights=7.3 * w),
        ip.solve(gx, gy, gz, ref_values=ref_values, weights=w),
        atol=1e-6,
        rtol=1e-8,
    )


@pytest.mark.parametrize("is_3d", [True, False])
@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_weights_do_not_bias_exact_gradient(method, is_3d):
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid, ref_points, ref_values, field, exact, _, _ = _weighted_scenario(is_3d)
    ip = LeastSquaresIntegrationProcessor(grid, None, ref_points, method=method)
    rng = np.random.default_rng(2)
    weights = tuple(10.0 ** rng.uniform(-2, 2, grid.shape) for _ in range(3 if is_3d else 2))
    result = ip.solve(*_components(exact, grid), ref_values=ref_values, weights=weights)
    assert np.allclose(result, field, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("is_3d", [True, False])
@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_downweighting_noisy_region_protects_clean_region(method, is_3d):
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid, ref_points, ref_values, field, _, noisy, noisy_region = _weighted_scenario(is_3d)
    ip = LeastSquaresIntegrationProcessor(grid, None, ref_points, method=method)
    gx, gy, gz = _components(noisy, grid)
    weights = np.where(noisy_region, 1e-3, 1.0)

    clean = ~noisy_region
    error_unweighted = _rmse(ip.solve(gx, gy, gz, ref_values=ref_values), field, clean)
    error_weighted = _rmse(ip.solve(gx, gy, gz, ref_values=ref_values, weights=weights), field, clean)
    assert error_weighted < error_unweighted / 5


@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_per_component_weights(method):
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid, ref_points, ref_values, field, exact, noisy, noisy_region = _weighted_scenario(True)
    ip = LeastSquaresIntegrationProcessor(grid, None, ref_points, method=method)
    # Only dP/dx is corrupted, in the upper half.
    gx, gy, gz = noisy[0], exact[1], exact[2]
    low = np.where(noisy_region, 1e-3, 1.0)
    ones = np.ones(grid.shape)

    per_component = ip.solve(gx, gy, gz, ref_values=ref_values, weights=(low, ones, ones))
    shared = ip.solve(gx, gy, gz, ref_values=ref_values, weights=low)
    everywhere = np.ones(grid.shape, dtype=bool)
    assert _rmse(per_component, field, everywhere) < _rmse(shared, field, everywhere)

    # A tuple of equal arrays is the same as one shared array.
    assert np.allclose(
        ip.solve(gx, gy, gz, ref_values=ref_values, weights=(low, low, low)), shared, atol=1e-6
    )


@pytest.mark.parametrize("is_3d", [True, False])
def test_weighted_lsqr_and_splu_agree_and_splu_reuses_factorization(is_3d):
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid, ref_points, ref_values, _, _, noisy, noisy_region = _weighted_scenario(is_3d)
    gx, gy, gz = _components(noisy, grid)
    weights = np.where(noisy_region, 1e-3, 1.0)

    ip_lsqr = LeastSquaresIntegrationProcessor(grid, None, ref_points, method="lsqr")
    ip_splu = LeastSquaresIntegrationProcessor(grid, None, ref_points, method="splu")
    p_lsqr = ip_lsqr.solve(gx, gy, gz, ref_values=ref_values, weights=weights)
    p_splu = ip_splu.solve(gx, gy, gz, ref_values=ref_values, weights=weights)
    assert np.allclose(p_lsqr, p_splu, atol=1e-3, rtol=1e-4)

    lu = ip_splu._weighted_lu
    ip_splu.solve(gx, gy, gz, ref_values=ref_values, weights=weights.copy())
    assert ip_splu._weighted_lu is lu
    ip_splu.solve(gx, gy, gz, ref_values=ref_values, weights=weights + 1.0)
    assert ip_splu._weighted_lu is not lu


def test_splu_factorizes_unweighted_system_only_when_needed():
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid, ref_points, ref_values, _, _, noisy, _ = _weighted_scenario(True)
    gx, gy, gz = _components(noisy, grid)
    ip = LeastSquaresIntegrationProcessor(grid, None, ref_points, method="splu")
    assert ip._lu is None
    ip.solve(gx, gy, gz, ref_values=ref_values, weights=np.ones(grid.shape))
    assert ip._lu is None  # weighted solves never build it
    ip.solve(gx, gy, gz, ref_values=ref_values)
    lu = ip._lu
    assert lu is not None
    ip.solve(gx, gy, gz, ref_values=ref_values)
    assert ip._lu is lu


def test_weights_validation():
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.poisson_integration_processor import PoissonIntegrationProcessor

    grid = Grid(1.0, 5, 1.0, 5, 1.0, 4)
    mask = np.ones(grid.shape, dtype=bool)
    mask[0, 0, 0] = False
    ip = LeastSquaresIntegrationProcessor(grid, mask, [(2, 2, 2)])
    g = np.zeros(grid.shape)

    def solve(weights):
        return ip.solve(g, g, g, ref_values=[0.0], weights=weights)

    for bad_value in (0.0, -1.0, np.nan, np.inf):
        w = np.ones(grid.shape)
        w[1, 1, 1] = bad_value
        with pytest.raises(ValueError):
            solve(w)
    # Values outside the mask are ignored.
    w = np.ones(grid.shape)
    w[0, 0, 0] = np.nan
    solve(w)

    with pytest.raises(ValueError):
        solve(np.ones((5, 5, 3)))
    with pytest.raises(ValueError):
        solve((np.ones(grid.shape), np.ones(grid.shape)))  # 3D grid needs 3 components

    poisson = PoissonIntegrationProcessor(grid, mask, [(2, 2, 2)])
    with pytest.raises(ValueError):
        poisson.solve(g, g, g, ref_values=[0.0], weights=np.ones(grid.shape))


def test_weights_2d_accepts_bare_shape():
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid = Grid(1.0, 6, 1.0, 5)
    ip = LeastSquaresIntegrationProcessor(grid, None, [(0, 0, 0)])
    g = np.random.default_rng(3).standard_normal(grid.shape)
    w = np.random.default_rng(4).uniform(0.5, 2.0, (5, 6))
    assert np.allclose(
        ip.solve(g, g, ref_values=[0.0], weights=w),
        ip.solve(g, g, ref_values=[0.0], weights=w[..., np.newaxis]),
    )


def test_integration_processor_is_abstract():
    from utilities.grid import Grid
    from utilities.integration_processor import IntegrationProcessor

    grid = Grid(1.0, 4, 2.0, 5, 3.0, 6)
    with pytest.raises(TypeError):
        IntegrationProcessor(grid, None, [(0, 1, 2)])


@pytest.mark.parametrize("method", ["lsqr", "splu"])
def test_poisson_recovers_exact_pressure_in_a_masked_duct(method):
    # P = 100 z + 3e4 x^2 is reproduced exactly by the stencils: central differences are exact for
    # a quadratic, and the one-sided boundary rows (trapezoid of the gradient) for a linear
    # gradient. At scipy's default lsqr tolerances (1e-6) the masked duct's unsymmetric Laplacian
    # left a 5.6% error here while lsqr reported success (review item B1).
    from utilities.grid import Grid
    from utilities.poisson_integration_processor import PoissonIntegrationProcessor

    n, h = 20, 1e-3
    grid = Grid(h, n, h, n, dz=h, nz=n)
    j, i, k = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    centre = (n - 1) / 2
    duct = ((j - centre) ** 2 + (i - centre) ** 2) < (0.4 * n) ** 2
    x, z = i * h, k * h
    pressure = 100.0 * z + 3e4 * x**2
    gx, gy, gz = 6e4 * x, np.zeros(grid.shape), np.full(grid.shape, 100.0)
    ref = (n // 2, n // 2, 0)

    processor = PoissonIntegrationProcessor(grid, duct, [ref], method=method)
    result = processor.solve(gx, gy, gz, ref_values=[pressure[ref]])
    error = np.abs(result - pressure)[duct].max() / np.ptp(pressure[duct])
    assert error < 1e-6


def _two_blobs():
    """A 3D grid with two separate boxes, a linear field and its exact gradient."""
    from utilities.grid import Grid

    grid = Grid(1.0, 12, 1.0, 12, 1.0, 12)
    first = np.zeros(grid.shape, dtype=bool)
    first[1:5, 1:5, 1:5] = True
    second = np.zeros(grid.shape, dtype=bool)
    second[7:11, 7:11, 7:11] = True
    field = create_linear_field(grid, cx=1.0, cy=2.0, cz=3.0)
    gradients = (np.full(grid.shape, 1.0), np.full(grid.shape, 2.0), np.full(grid.shape, 3.0))
    return grid, first, second, field, gradients


# Unweighted least-squares lsqr stops at 1e-6 tolerances (~1e-4 off here); the bug left ~2 off.
_ATOL = 1e-3
_PROCESSORS = [("least_squares", "lsqr"), ("least_squares", "splu"),
               ("poisson", "lsqr"), ("poisson", "splu")]


def _processor_class(formulation):
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor
    from utilities.poisson_integration_processor import PoissonIntegrationProcessor

    return {"least_squares": LeastSquaresIntegrationProcessor,
            "poisson": PoissonIntegrationProcessor}[formulation]


@pytest.mark.parametrize("formulation, method", _PROCESSORS)
def test_piece_without_a_reference_point_is_dropped_with_a_warning(formulation, method):
    # Review item B2: the unpinned piece used to come out at an arbitrary offset (~2 Pa off).
    from utilities.integration_processor import MaskPiecesDroppedWarning

    grid, first, second, field, gradients = _two_blobs()
    ref = (2, 2, 2)
    with pytest.warns(MaskPiecesDroppedWarning, match="1 of the mask's 2 separate pieces"):
        processor = _processor_class(formulation)(grid, first | second, [ref], method=method)
    assert np.array_equal(processor.mask, first)
    assert np.array_equal(processor.dropped_mask, second)
    assert processor.npts == first.sum()

    result = processor.solve(*gradients, ref_values=[field[ref]])
    assert np.allclose(result[first], field[first], atol=_ATOL)
    assert np.all(result[second] == 0.0)


@pytest.mark.parametrize("formulation, method", _PROCESSORS)
def test_a_stray_voxel_no_longer_makes_the_solve_fail(formulation, method):
    # An isolated voxel used to make splu raise "Factor is exactly singular".
    from utilities.integration_processor import MaskPiecesDroppedWarning

    grid, first, _, field, gradients = _two_blobs()
    mask = first.copy()
    mask[6, 6, 6] = True  # touches the box only at a corner: a separate piece
    ref = (2, 2, 2)
    with pytest.warns(MaskPiecesDroppedWarning, match=r"\(1 voxels\)"):
        processor = _processor_class(formulation)(grid, mask, [ref], method=method)
    result = processor.solve(*gradients, ref_values=[field[ref]])
    assert np.allclose(result[first], field[first], atol=_ATOL)
    assert result[6, 6, 6] == 0.0


@pytest.mark.parametrize("formulation, method", _PROCESSORS)
def test_every_piece_with_a_reference_point_is_kept_without_warning(formulation, method):
    import warnings

    grid, first, second, field, gradients = _two_blobs()
    refs = [(2, 2, 2), (8, 8, 8)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        processor = _processor_class(formulation)(grid, first | second, refs, method=method)
    assert not processor.dropped_mask.any()
    result = processor.solve(*gradients, ref_values=[field[r] for r in refs])
    assert np.allclose(result[first | second], field[first | second], atol=_ATOL)


@pytest.mark.parametrize("formulation, method", _PROCESSORS)
def test_bare_j_i_reference_point_on_a_2d_grid(formulation, method):
    # (j, i) means k = 0 on a 2D grid, as a bare (ny, nx) mask does; it used to fail with
    # "not enough values to unpack" (review item I3).
    from utilities.grid import Grid

    grid = Grid(1.0, 7, 1.5, 6)
    field = create_linear_field(grid, 0.3, -0.2, 0.0)
    gradients = (np.full(grid.shape, 0.3), np.full(grid.shape, -0.2), None)
    cls = _processor_class(formulation)
    bare = cls(grid, None, [(2, 3)], method=method)
    full = cls(grid, None, [(2, 3, 0)], method=method)
    assert bare.ref_points == full.ref_points == [(2, 3, 0)]
    result = bare.solve(*gradients, ref_values=[field[2, 3, 0]])
    assert np.array_equal(result, full.solve(*gradients, ref_values=[field[2, 3, 0]]))
    assert np.allclose(result, field, atol=_ATOL)


def test_reference_point_length_is_checked():
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    with pytest.raises(ValueError, match=r"must be \(j, i, k\) grid indices"):
        LeastSquaresIntegrationProcessor(Grid(1.0, 4, 1.0, 4, dz=1.0, nz=4), None, [(1, 2)])
    with pytest.raises(ValueError, match=r"must be \(j, i\) or \(j, i, k\) grid indices"):
        LeastSquaresIntegrationProcessor(Grid(1.0, 4, 1.0, 4), None, [(1, 2, 0, 0)])


@pytest.mark.parametrize("point, match", [
    ((-3, -3), "outside the grid"),       # used to wrap to (3, 5), inside the mask, and be accepted
    ((-1, -1), "outside the grid"),
    ((6, 3), "outside the grid"),         # used to be numpy's IndexError
    ((2, 8, 0), "outside the grid"),
    ((2, 3, 1), "outside the grid"),      # k must be 0 on a 2D grid
    ((2.5, 3), "whole grid indices"),
    ((0, 0), "within the valid mask"),    # inside the grid, outside the mask, as before
])
def test_reference_point_must_be_inside_the_grid(point, match):
    # The same bounds check as ReferencePoint's (review item I3).
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid = Grid(1.0, 8, 1.0, 6)
    mask = np.zeros(grid.shape, dtype=bool)
    mask[1:5, 1:7] = True
    with pytest.raises(ValueError, match=match):
        LeastSquaresIntegrationProcessor(grid, mask, [point])


def test_reference_point_whole_floats_and_numpy_ints_become_ints():
    from utilities.grid import Grid
    from utilities.least_squares_integration_processor import LeastSquaresIntegrationProcessor

    grid = Grid(1.0, 8, 1.0, 6)
    processor = LeastSquaresIntegrationProcessor(grid, None, [(2.0, 3.0), np.array([4, 5, 0])])
    assert processor.ref_points == [(2, 3, 0), (4, 5, 0)]
    assert all(type(c) is int for point in processor.ref_points for c in point)


@pytest.mark.parametrize("formulation", ["least_squares", "poisson"])
def test_method_is_checked_by_the_base_class(formulation):
    # One check in IntegrationProcessor for both formulations (review item I4).
    from utilities.grid import Grid
    from utilities.integration_processor import IntegrationProcessor

    cls = _processor_class(formulation)
    assert cls.METHODS is IntegrationProcessor.METHODS
    assert "__init__" not in cls.__dict__
    with pytest.raises(ValueError, match="Invalid method 'cg'"):
        cls(Grid(1.0, 4, 1.0, 4), None, [(1, 1)], method="cg")
    assert cls(Grid(1.0, 4, 1.0, 4), None, [(1, 1)], method="splu").method == "splu"


@pytest.mark.parametrize("formulation, method", _PROCESSORS)
def test_solve_checks_its_inputs_with_value_errors(formulation, method):
    # ValueError, not assert, so the checks survive python -O (review item I3).
    from utilities.grid import Grid

    grid3 = Grid(1.0, 5, 1.0, 4, dz=1.0, nz=3)
    processor = _processor_class(formulation)(grid3, None, [(1, 1, 1), (2, 2, 1)], method=method)
    g = np.zeros(grid3.shape)
    for args, kwargs, match in [
        ((np.zeros((4, 5)), g, g), dict(ref_values=[0, 0]), r"gradient_x has shape \(4, 5\)"),
        ((g, g[:, :, :2], g), dict(ref_values=[0, 0]), "gradient_y has shape"),
        ((g, g), dict(ref_values=[0, 0]), "gradient_z is required"),
        ((g, g, g), {}, "ref_values is required"),
        ((g, g, g), dict(ref_values=[0]), "1 values for 2 reference points"),
    ]:
        with pytest.raises(ValueError, match=match):
            processor.solve(*args, **kwargs)


@pytest.mark.parametrize("formulation, method", _PROCESSORS)
def test_solve_accepts_bare_2d_gradients(formulation, method):
    from utilities.grid import Grid

    grid = Grid(1.0, 7, 1.5, 6)
    field = create_linear_field(grid, 0.3, -0.2, 0.0)
    processor = _processor_class(formulation)(grid, None, [(2, 3)], method=method)
    gx, gy = np.full(grid.shape, 0.3), np.full(grid.shape, -0.2)
    full = processor.solve(gx, gy, ref_values=[field[2, 3, 0]])
    bare = processor.solve(gx[..., 0], gy[..., 0], ref_values=[field[2, 3, 0]])
    assert bare.shape == grid.shape
    assert np.array_equal(bare, full)
    with pytest.raises(ValueError, match=r"expected \(6, 7, 1\) or \(6, 7\)"):
        processor.solve(gx[:, :5, 0], gy, ref_values=[0.0])
