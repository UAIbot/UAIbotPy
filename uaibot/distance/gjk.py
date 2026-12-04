"""Exact Euclidean distance (GJK in C++, alternating projections in Python)."""

from dataclasses import dataclass
from typing import List, NamedTuple, Optional

import numpy as np

from uaibot.utils.basic import cvt
from uaibot.utils.types import Vector
from uaibot.utils.typecheck import is_a_metric_object
from uaibot.utils._backends import get_backend
from uaibot.utils._cpp import GeometryKind, get_cpp_kind
from uaibot.utils.distances import _compute_dist_python

from ._common import check_mode, check_no_iter_max, check_p_init, check_scalar, cpp_dist
from ._registry import register_distance


@dataclass(frozen=True)
class GJK:
    """Exact Euclidean distance.

    In C++ it uses GJK (or a KD-tree when one object is a point cloud); tol,
    no_iter_max and p_init are ignored there. In Python it uses alternating
    projections, which need tol, no_iter_max and p_init, and does not support
    point clouds.

    mode : 'cpp' (or 'c++'), 'python' or 'auto' ('cpp' if available).
    """

    tol: float = 1e-3
    no_iter_max: int = 20
    p_init: Optional[Vector] = None
    mode: str = "auto"

    def __post_init__(self):
        check_scalar(self.tol, "tol", positive=True)
        check_no_iter_max(self.no_iter_max)
        check_p_init(self.p_init)
        check_mode(self.mode)


class GJKResult(NamedTuple):
    point_a: np.matrix
    point_b: np.matrix
    distance: float
    hist_error: List[float]


@register_distance(GJK)
def _gjk(obj_a, obj_b, method: GJK) -> GJKResult:
    backend = get_backend(method.mode)
    if backend is not None:
        return GJKResult(*cpp_dist(obj_a, obj_b, backend, 0.0, 0.0,
                                   method.tol, method.no_iter_max, method.p_init))

    if not (is_a_metric_object(obj_a) and is_a_metric_object(obj_b)):
        raise TypeError("Python distance requires two Metric objects")
    if any(get_cpp_kind(obj) is GeometryKind.POINT_CLOUD for obj in (obj_a, obj_b)):
        raise NotImplementedError(
            "Point-cloud distance is not supported by the Python implementation"
        )
    p_a = cvt(np.random.uniform(-3, 3, size=3)) if method.p_init is None else cvt(method.p_init)
    return GJKResult(*_compute_dist_python(obj_a, obj_b, p_a, method.tol, method.no_iter_max))
