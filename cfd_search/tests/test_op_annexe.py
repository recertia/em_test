"""SYS-OP-07: Annex E manufactured linear tangential fields (gate 1e-12)."""

import pytest

from cfd_search.solver import boundary
from cfd_search.solver.boundary import FaceBC

H = 0.125

CASES = [
    ("no_slip", "no_slip", (0.0, 0.0), 0, 0.0, 2.0),
    ("no_slip_t1", "no_slip", (0.0, 0.0), 1, 0.0, -1.5),
    ("moving", "moving_wall", (2.0, -0.5), 0, 2.0, 3.0),
    ("moving_t1", "moving_wall", (2.0, -0.5), 1, -0.5, 1.0),
    ("slip", "slip", (0.0, 0.0), 0, 5.0, 0.0),
    ("slip_t1", "slip", (0.0, 0.0), 1, 5.0, 0.0),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_annex_e_linear_field(
    case: tuple[str, str, tuple[float, float], int, float, float],
) -> None:
    _, face_type, tangents, tangent, a, b = case
    face = FaceBC(face_type=face_type, tangential_values=tangents, pressure_type="neumann")
    c0 = a + b * (H / 2.0)
    c1 = a + b * (3.0 * H / 2.0)
    ghost = boundary.ghost_value(c0, face, tangent, H)
    wall = boundary.reconstructed_wall_value(c0, face, tangent, H)
    curv = boundary.tangential_second_derivative(c0, c1, face, tangent, H)
    assert abs(ghost - (a - b * H / 2.0)) <= 1e-12
    assert abs(wall - a) <= 1e-12
    assert abs(curv) <= 1e-12
