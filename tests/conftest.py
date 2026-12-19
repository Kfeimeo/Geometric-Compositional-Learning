import numpy as np
import pytest

from geonesy.geometry import Arc, Bezier, BernsteinRadius, ConstantRadius, Dot, LinearRadius, PiecewiseRadius, Segment

ABS = 1e-9          # tolerance for identities that are exact up to float rounding
NUM = 1e-6          # tolerance for numerical algorithms (quadrature / inversion)


def chain(seed=0):
    """Three positive-length, exactly connected primitives of different types."""
    s = Segment([0, 0], [1, 0], LinearRadius(0.1, 0.2))
    a = Arc([1, 1], 1.0, -np.pi / 2, np.pi / 2, ConstantRadius(0.2))
    b = Bezier([[2, 1], [2, 2], [3, 2], [3, 3]], BernsteinRadius((0.2, 0.05, 0.3)))
    return s, a, b


@pytest.fixture
def prims():
    return chain()


T_INNER = np.linspace(0, 1, 41)[1:-1]
