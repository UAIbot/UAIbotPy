import numpy as np
from collections.abc import Sequence as _Sequence
from typing import List, Optional, Tuple
from math import exp
from .basic import cvt
from .types import Vector, MetricObject
from .typecheck import is_a_number, is_a_natural_number, is_a_vector, is_a_metric_object
from ._backends import get_backend, get_holder_backend as _get_holder_backend
from ._cpp import GeometryKind, get_cpp_kind, is_a_cpp_object, obj_to_cpp


def softmin(x: List[float], h: float) -> float:
    minval = np.min(x)
    s = 0

    for val in x:
        s += exp(-h * (val - minval))

    return minval - (1 / h) * np.log(s)


def softselectmin(x: List[Vector], y: List[float], h: float) -> np.matrix:
    minval = np.min(x)
    s = 0

    coef = []
    for val in x:
        coef.append(exp(-(val - minval) / h))
        s += coef[-1]

    coef = [c / s for c in coef]

    sselect = 0 * y[0]
    for i in range(len(coef)):
        sselect += coef[i] * y[i]

    return sselect, minval - h * np.log(s / len(coef))


def softmax(x: List[float], h: float) -> float:
    return softmin(x, -h)


def softselectmax(x: List[Vector], y: List[float], h: float) -> np.matrix:
    return softselectmin(x, y, -h)


def compute_aabbdist(obj1: MetricObject, obj2: MetricObject) -> float:

    box1 = obj1.aabb()
    box2 = obj2.aabb()
    delta = box1.htm[0:3, -1] - box2.htm[0:3, -1]

    dx = max(abs(delta[0, 0]) - (box1.width + box2.width) / 2, 0)
    dy = max(abs(delta[1, 0]) - (box1.depth + box2.depth) / 2, 0)
    dz = max(abs(delta[2, 0]) - (box1.height + box2.height) / 2, 0)

    return np.sqrt(dx**2 + dy**2 + dz**2)


def _compute_dist_python(
    obj_a: MetricObject,
    obj_b: MetricObject,
    p_a: Vector,
    tol: float = 0.001,
    no_iter_max: int = 20,
) -> Tuple[np.matrix, np.matrix, float, List]:

    project_a = obj_a.projection
    project_b = obj_b.projection
    kwargs_a = {"mode": "python"} if get_cpp_kind(obj_a) is not None else {}
    kwargs_b = {"mode": "python"} if get_cpp_kind(obj_b) is not None else {}
    converged = False
    i = 0

    hist_error = []

    while (not converged) and i < no_iter_max:
        p_a_ant = p_a
        p_b, _ = project_b(p_a, **kwargs_b)
        p_b = cvt(p_b)
        p_a, _ = project_a(p_b, **kwargs_a)
        p_a = cvt(p_a)
        hist_error.append(np.linalg.norm(p_a - p_a_ant))
        converged = hist_error[-1] < tol
        i += 1

    dist = np.linalg.norm(p_a - p_b)

    return p_a, p_b, dist, hist_error


def _scalar(value, label, positive):
    message = label + (
        " must be positive and finite"
        if positive
        else " must be nonnegative and finite"
    )
    if not is_a_number(value):
        raise ValueError(message)
    try:
        value = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(message)
    return value


def holder_distance(
    objects_a,
    objects_b=None,
    gamma: float = 2.0,
    is_conservative: bool = True,
    skip_gradient: bool = False,
    epsilon: float = 1e-6,
    eps_edge: float = 1e-6,
    mode: str = "auto",
    *,
    device=None,
):
    """Compute Hölder distances and spatial pose gradients for convex objects.

    Either argument can be a Box, a ConvexPolytope, or a sequence of them.
    Distances have shape (N_A, N_B), including shape (1, 1) for a pair.
    The gradient dictionary has keys grad_HA and grad_HB with shapes
    (N_A, 6) and (N_B, 6). Each row differentiates the sum of all distances
    involving that object under a left perturbation exp(t * hat(xi)) @ H.
    Coordinates are ordered [vx, vy, vz, wx, wy, wz] in the world frame.
    If objects_b is omitted, both entries give the total derivative with
    respect to the shared poses. With skip_gradient=True the second result
    is None.

    The conservative option uses face directions. With is_conservative=False,
    both signs of every physical edge direction are included. These candidate
    sets can miss some separating axes. eps_edge is forwarded to the native
    candidate generator, which currently uses edge directions directly.

    Mode "auto" prefers the C++ extension and falls back to Torch. Supplying
    device with mode "auto" selects Torch. C++ returns NumPy arrays. Torch
    returns tensors on the selected device, defaulting to CUDA when available.
    """
    gamma = _scalar(gamma, "gamma", True)
    epsilon = _scalar(epsilon, "epsilon", False)
    eps_edge = _scalar(eps_edge, "eps_edge", False)
    backend = _get_holder_backend(mode, device)
    shared_poses = objects_b is None
    a = tuple(objects_a) if isinstance(objects_a, _Sequence) else (objects_a,)
    b = a if shared_poses else (
        tuple(objects_b) if isinstance(objects_b, _Sequence) else (objects_b,)
    )
    supported = (GeometryKind.BOX, GeometryKind.CONVEX_POLYTOPE)
    for obj in a + b:
        if get_cpp_kind(obj) not in supported and (
            backend is None or not is_a_cpp_object(obj, backend=backend)
        ):
            raise TypeError("Hölder distance requires Box or ConvexPolytope objects")

    if backend is None:
        from uaibot.gpu.distance import (
            holder_distance_objects,
            holder_distance_objects_with_grad,
        )

        options = dict(
            gamma=gamma, eps=epsilon, device=device, is_conservative=is_conservative
        )
        torch_b = None if shared_poses else b
        if skip_gradient:
            return holder_distance_objects(a, torch_b, **options), None
        return holder_distance_objects_with_grad(a, torch_b, **options)

    def native(obj):
        return obj if is_a_cpp_object(obj, backend=backend) else obj_to_cpp(obj)

    native_a = [native(obj) for obj in a]
    native_b = native_a if shared_poses else [native(obj) for obj in b]
    distances, gradients = backend.holder_distance(
        native_a, native_b, gamma, is_conservative, skip_gradient, epsilon, eps_edge
    )
    if shared_poses and gradients is not None:
        gradient = gradients["grad_HA"] + gradients["grad_HB"]
        gradients = {"grad_HA": gradient, "grad_HB": gradient}
    return distances, gradients


def compute_dist(
    obj_a: MetricObject,
    obj_b: MetricObject,
    p_a_init: Optional[Vector] = None,
    tol: float = 0.001,
    no_iter_max: int = 20,
    h: float = 0,
    eps: float = 0,
    mode: str = "auto",
    *,
    distance: Optional[str] = None,
    **holder_options,
):
    """Compute an object-to-object distance selected by the keyword distance.

    'euclidean' returns unsigned closest-point distance. 'gdf' uses the C++
    Generalized Distance Function. Both return the legacy tuple
    (point_a, point_b, distance, convergence_history). Explicit GDF uses
    h=eps=0.01 when both are zero. At least one must reach the C++ smoothing
    threshold (1e-5) when supplying nonzero smoothing parameters.

    'holder' (also 'hdsdf') returns (distance_matrix, pose_gradients) as
    described by holder_distance. Its keyword options include gamma, epsilon,
    skip_gradient and device.

    p_a_init is an optional three-dimensional starting point. tol and
    no_iter_max control the iterative Python Euclidean and C++ GDF paths.
    Omit distance to preserve the legacy h/eps-based selection. 'python'
    uses alternating projections for Euclidean distance. 'cpp' (or 'c++')
    requires the extension. 'auto' tries C++ before the applicable fallback.
    """
    if distance is not None:
        if not isinstance(distance, str) or distance.lower() not in (
            "euclidean", "gdf", "holder", "hdsdf"
        ):
            raise ValueError("distance must be 'euclidean', 'gdf', 'holder', or 'hdsdf'")
        distance = distance.lower()

    h, eps = _scalar(h, "h", False), _scalar(eps, "eps", False)
    if distance in ("holder", "hdsdf"):
        if (h, eps, tol, no_iter_max) != (0, 0, 0.001, 20) or p_a_init is not None:
            raise ValueError(
                "Hölder distance does not use h, eps, p_a_init, tol, or no_iter_max"
            )
        return holder_distance(obj_a, obj_b, mode=mode, **holder_options)
    if holder_options:
        names = ", ".join(sorted(holder_options))
        raise TypeError(f"Hölder distance options require distance='holder': {names}")
    if mode == "torch":
        raise NotImplementedError("mode='torch' is available for Hölder distance")
    if distance == "euclidean" and (h != 0 or eps != 0):
        raise ValueError("Euclidean distance requires h=eps=0")
    if distance == "gdf":
        if h == 0 and eps == 0:
            h = eps = 0.01
        elif max(h, eps) < 1.0e-5:
            raise ValueError("GDF requires h or eps to be at least 1e-5")

    tol = _scalar(tol, "tol", True)
    if not is_a_natural_number(no_iter_max) or no_iter_max == 0:
        raise ValueError("no_iter_max must be a positive integer")
    no_iter_max = int(no_iter_max)
    if p_a_init is not None:
        if not is_a_vector(p_a_init, 3) or not np.isfinite(np.asarray(p_a_init)).all():
            raise ValueError("p_a_init must be a finite 3-D vector or None")
        p_a = cvt(p_a_init)
    else:
        p_a = None

    backend = get_backend(mode)
    if backend is None:
        if distance == "gdf":
            raise NotImplementedError("GDF requires the C++ backend")
        if not (is_a_metric_object(obj_a) and is_a_metric_object(obj_b)):
            raise TypeError("Python distance requires two Metric objects")
        if any(get_cpp_kind(obj) is GeometryKind.POINT_CLOUD for obj in (obj_a, obj_b)):
            raise NotImplementedError(
                "Point-cloud distance is not supported by the Python implementation"
            )
        if h != 0 or eps != 0:
            raise ValueError(
                "Python distance requires h=eps=0; select mode='cpp' for smoothing"
            )
        if p_a is None:
            p_a = cvt(np.random.uniform(-3, 3, size=3))
        return _compute_dist_python(obj_a, obj_b, p_a, tol, no_iter_max)

    def native(obj):
        if is_a_cpp_object(obj, backend=backend):
            return obj
        if not is_a_metric_object(obj):
            raise TypeError("C++ distance requires Metric or native primitive objects")
        return obj_to_cpp(obj)

    obj_a_cpp, obj_b_cpp = native(obj_a), native(obj_b)
    if p_a is None:
        if h >= 1.0e-5:
            seed = obj_a_cpp.dist_to(
                obj_b_cpp, 0.0, 0.0, tol, no_iter_max, cvt([0.0, 0.0, 0.0])
            )
            p_a = cvt(seed.proj_A)
        else:
            p_a = cvt(np.random.uniform(-3, 3, size=3))
    result = obj_a_cpp.dist_to(obj_b_cpp, h, eps, tol, no_iter_max, p_a)
    return cvt(result.proj_A), cvt(result.proj_B), result.dist, result.hist_error
