"""Smooth distance through Generalized Alternating Projection (GAP).

See 'A Differentiable Distance Metric for Robotics Through Generalized
Alternating Projection'. Only available in C++.
"""

from dataclasses import dataclass
from typing import List, NamedTuple, Optional

import numpy as np

from uaibot.utils.types import Vector
from uaibot.utils._backends import get_cpp_backend

from ._common import check_no_iter_max, check_p_init, check_scalar, cpp_dist
from ._registry import register_distance


@dataclass(frozen=True)
class GAP:
    """Smooth (differentiable) distance; h and eps are the smoothing parameters.

    At least one of h and eps must be positive (h = eps = 0 is GJK).
    """

    h: float
    eps: float
    tol: float = 1e-3
    no_iter_max: int = 20
    p_init: Optional[Vector] = None

    def __post_init__(self):
        check_scalar(self.h, "h", positive=False)
        check_scalar(self.eps, "eps", positive=False)
        if self.h == 0 and self.eps == 0:
            raise ValueError("GAP needs h > 0 or eps > 0; use GJK() for the Euclidean distance")
        check_scalar(self.tol, "tol", positive=True)
        check_no_iter_max(self.no_iter_max)
        check_p_init(self.p_init)


class GAPResult(NamedTuple):
    point_a: np.matrix
    point_b: np.matrix
    distance: float
    hist_error: List[float]


@register_distance(GAP)
def _gap(obj_a, obj_b, method: GAP) -> GAPResult:
    backend = get_cpp_backend()
    return GAPResult(*cpp_dist(obj_a, obj_b, backend, method.h, method.eps,
                               method.tol, method.no_iter_max, method.p_init))
