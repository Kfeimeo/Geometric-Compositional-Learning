from .base import Predicate
from .curves import (Closed, Collinear, EndpointTouch, Intersect, Parallel, Perpendicular, SameLength, SmoothJoin,
                     Symmetric, Tangent)
from .layout import (Above, Aligned, Below, Inside, LeftOf, Overlap, RightOf, Subscript, Superscript,
                     layout_residuals)

ALL = [Parallel, Perpendicular, Intersect, EndpointTouch, Tangent, SmoothJoin, Collinear, Closed, Inside, SameLength,
       Aligned, Symmetric, Above, Below, LeftOf, RightOf, Overlap, Superscript, Subscript]
