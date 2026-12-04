"""Validation and C++ helpers shared by the GJK and GAP methods."""

import numpy as np

from uaibot.utils.basic import cvt
from uaibot.utils.typecheck import (
    is_a_number,
    is_a_natural_number,
    is_a_vector,
    is_a_metric_object,
)
from uaibot.utils._cpp import is_a_cpp_object, obj_to_cpp


def check_scalar(value, label, positive):
    message = label + (
        " must be positive and finite" if positive else " must be nonnegative and finite"
    )
    if not is_a_number(value):
        raise ValueError(message)
    try:
        value = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(message)


def check_no_iter_max(value):
    if not is_a_natural_number(value) or value == 0:
        raise ValueError("no_iter_max must be a positive integer")


def check_p_init(value):
    if value is not None and (
        not is_a_vector(value, 3) or not np.isfinite(np.asarray(value)).all()
    ):
        raise ValueError("p_init must be a finite 3-D vector or None")


def check_mode(value):
    if not isinstance(value, str) or value not in ("python", "cpp", "c++", "auto"):
        raise ValueError("mode must be 'python', 'cpp', 'c++', or 'auto'")


def to_native(obj, backend):
    if is_a_cpp_object(obj, backend=backend):
        return obj
    if not is_a_metric_object(obj):
        raise TypeError("C++ distance requires Metric or native primitive objects")
    return obj_to_cpp(obj)


def cpp_dist(obj_a, obj_b, backend, h, eps, tol, no_iter_max, p_a):
    """Call the C++ dist_to: h=eps=0 runs GJK (or the KD-tree for point clouds),
    otherwise the smooth distance (GAP, or the smooth KD-tree)."""
    obj_a_cpp, obj_b_cpp = to_native(obj_a, backend), to_native(obj_b, backend)
    if p_a is None:
        if h >= 1.0e-5:
            seed = obj_a_cpp.dist_to(obj_b_cpp, 0.0, 0.0, tol, no_iter_max, cvt([0.0, 0.0, 0.0]))
            p_a = cvt(seed.proj_A)
        else:
            p_a = cvt(np.random.uniform(-3, 3, size=3))
    else:
        p_a = cvt(p_a)
    result = obj_a_cpp.dist_to(obj_b_cpp, h, eps, tol, no_iter_max, p_a)
    return cvt(result.proj_A), cvt(result.proj_B), result.dist, result.hist_error
