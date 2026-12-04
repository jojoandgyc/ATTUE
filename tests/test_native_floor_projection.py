import math
from unittest.mock import patch

import numpy as np
import pytest

from attue import raster_native
from attue.history_map import _in_frame, _resample


def assert_matches(source, u, v, angle):
    expected = _resample(lambda i, j: _in_frame(source, i, j), u, v, angle, conservative_free=True)
    actual = raster_native.conservative_floor(source, u, v, angle)
    assert actual.shape == u.shape and actual.dtype == np.int8
    np.testing.assert_array_equal(actual, expected)
    return actual


@pytest.mark.parametrize('angle', [
    0., math.pi/2, math.pi, -math.pi/2, .25, -.9, math.pi/4,
    math.pi/2-2.e-9, math.pi/2+.5e-9, math.pi-.5e-9,
])
def test_exact_rotated_overlaps_match_the_reference(angle):
    rng = np.random.default_rng(453)
    source = rng.choice([-1, 0, 0, 0, 1], size=(31, 41)).astype(np.int8)[:, ::-1]
    yy, xx = np.indices((34, 50), dtype=np.float64) - 2
    for shift in (0., .5, .5-1.e-9, .5+1.e-9):
        assert_matches(source, (xx+shift)[:, ::2], (yy+.5)[:, ::2], angle)
    assert_matches(source, rng.uniform(-4., 45., 3000), rng.uniform(-3., 34., 3000), angle)


def test_nearly_aligned_projection_selects_cell_centres_for_the_entire_array():
    source = np.zeros((3, 4), dtype=np.int8)
    source[1, 2] = 1
    y = np.array([1.5, 1.5])
    angle = .95e-9
    same_centres = assert_matches(source, np.array([1.5+.9e-9, .5]), y, angle)
    mixed = assert_matches(source, np.array([1.5+.9e-9, .2]), y, angle)
    assert same_centres[0] == 0 and mixed[0] == 1


@pytest.mark.parametrize('angle', [0., .27, math.pi/2])
def test_outside_coverage_and_unknown_cells_never_prove_free(angle):
    source = np.zeros((4, 4), dtype=np.int8)
    u = np.array([-1.e8, -.2, .2, .8, 1.5, 4.1, 1.e8])
    v = np.full_like(u, 1.5)
    initial = assert_matches(source, u, v, angle)
    assert np.all(initial[[0, 1, 2, 5, 6]] == -1) and initial[4] == 0
    source[1, 0] = 1
    source[1, 1] = -1
    hits = assert_matches(source, u, v, angle)
    assert np.all(hits[[1, 2, 3]] == 1)


def test_scalar_empty_and_python_fallback():
    source = np.array([[-1, 1], [0, 0]], dtype=np.int8)
    for u, v in [(np.array(.25), np.array(.65)), (np.empty((2, 0)), np.empty((2, 0)))]:
        assert_matches(source, u, v, .32)
        with patch.object(raster_native, 'floor_kernel', None):
            assert_matches(source, u, v, .32)


def test_invalid_geometry_does_not_produce_floor_evidence():
    valid = np.zeros((3, 4), dtype=np.int8)
    for src, u, v, yaw in ((valid, [0.], [np.inf], 0.), (valid, [np.nan], [0.], .34),
                           (valid, [0.], [], 0.), ([], [0.], [0.], 0.), (valid, [0.], [0.], np.nan)):
        with pytest.raises(ValueError):
            raster_native.conservative_floor(src, u, v, yaw)
