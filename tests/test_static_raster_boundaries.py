import numpy as np
import pytest

from attue import live_mapping as mapping
from attue.evidence_map import _extend_clipped_foreground


@pytest.mark.parametrize('divider', [0., 1.20, None])
def test_clipped_sleeve_uses_two_rows_and_cannot_cross_an_independent_surface(divider):
    depth = np.zeros((12, 24))
    person = np.zeros(depth.shape, bool)
    edges = np.zeros(depth.shape, bool)
    depth[:5, 3:20] = 1. + np.arange(17)[None, :] * .003
    person[7, 6:20] = True
    edges[:2, 6] = True
    edges[3, 6] = True  # A single row cannot seed a second expansion.
    if divider is not None:
        depth[:2, 9] = divider
    _extend_clipped_foreground(depth, person, edges, 160.)
    assert edges[0, 7] and edges[1, 7]
    assert not edges[3, 7] and not edges[0, 5] and not edges[0, 19]
    assert bool(edges[0, 10]) == (divider is None)


@pytest.mark.parametrize('case', ['isolated', 'above_bin', 'holes', 'raised_neighbour', 'same_cell_leg'])
def test_floor_quantization_preserves_independent_raised_returns(case):
    z = np.full((5, 5), 1.276)
    xyz = np.zeros((5, 5, 3))
    row, col = np.indices(z.shape)
    xyz[..., 0] = 2. + .10 * row
    xyz[..., 1] = .10 * col
    xyz[..., 2] = -.008
    xyz[4, 2, 2] = .0353415  # CAP186, with a vertical half-bin of about 0.351 mm.
    if case == 'above_bin':
        xyz[4, 2, 2] = .036
    elif case == 'holes':
        z[4, 1] = z[4, 3] = 0.
    elif case == 'raised_neighbour':
        xyz[3, 2, 2] = .08
    elif case == 'same_cell_leg':
        xyz[0, 0] = (*xyz[4, 2, :2], .20)
    rc = tuple(np.floor((xyz[4, 2, :2]-mapping.ORIGIN)/mapping.pc.RESOLUTION).astype(int)[::-1])
    static = np.full(mapping.pc.GRID_SHAPE, -1, np.int8)
    static[rc] = 1
    mapping._defer_quantized_floor_cells(static, xyz, z, np.zeros_like(z, bool), .93, .035, .08, 4.)
    assert static[rc] == (-1 if case == 'isolated' else 1)
