import numpy as np
import pytest

from attue.swept_geometry import first_contact
from attue.unified_execution import ROUTE_CLEARANCE_M, tracking_body


def contact(cell, *, newly_swept, expanded, distance=2., angle=0.):
    # Same 5 cm grid and axle origin as the archived 11:58 depth rasters.
    mask = np.zeros((160, 180), dtype=bool)
    mask[cell] = True
    options = {'newly_swept_start_body': tracking_body(ROUTE_CLEARANCE_M)} if expanded else {}
    return first_contact(lambda r0,r1,c0,c1: mask[r0:r1,c0:c1], mask.shape,
                         (-.5, -4.), .05, (0., 0., 0.), distance, angle, 1.,
                         clearance=ROUTE_CLEARANCE_M, newly_swept=newly_swept, **options)


def test_straight_departure_does_not_need_new_visibility_at_previous_rear_corner():
    rear_cell = (71, 5)  # Centre (-0.225, -0.425) in the 11:58 run.
    assert contact(rear_cell, newly_swept=True, expanded=False)[:2] == rear_cell
    assert contact(rear_cell, newly_swept=True, expanded=True) is None
    assert contact(rear_cell, newly_swept=False, expanded=True)[:2] == rear_cell


@pytest.mark.parametrize('cell,distance,angle', [
    ((71, 34), 2., 0.),   # A small part of this cell extends past the start margin.
    ((80, 50), 2., 0.),   # Further ahead in the corridor.
    ((88, 33), 0., .3),   # Only the turning front corner enters this area.
])
def test_coverage_still_required_where_body_moves_into_new_space(cell, distance, angle):
    assert contact(cell, distance=distance, angle=angle, newly_swept=True, expanded=True)[:2] == cell
