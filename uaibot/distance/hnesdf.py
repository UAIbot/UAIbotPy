"""h-NESDF distance between two (possibly non-convex) oriented surfaces.

See "h-NESDF: An Infinitely Differentiable Signed Distance Between Two Sets
with Robotic Applications" (arXiv:2611.03944). The kernel lives in
uaibot.gpu.hnesdf (PyTorch, imported lazily).

Supported objects expose ``_hnesdf_surface()`` returning
(points_local (m,3), normals_local (m,3), weights (m,), centers (k,3), htm),
or None when they have no oriented surface, plus an ``_hnesdf_cache``
attribute. Currently: PointCloud with normals.
"""

from dataclasses import dataclass
from numbers import Real
from typing import NamedTuple, Optional

import numpy as np

from ._registry import register_distance

_DTYPES = (None, "float32", "float64")


@dataclass(frozen=True)
class HNESDF:
    """Directed h-NESDF N^h_{A,B} (A through its h-ESDF, B through its samples).

    N^h_{A,B} and N^h_{B,A} are different in general.

    h : smoothing bandwidth (> 0), in length units; sample spacing should be
        smaller than h.
    compute_gradient : also return the pose gradients of both objects.
    device : 'auto' (CUDA if available, else CPU), 'cpu', 'cuda' or 'cuda:N'.
    dtype : 'float32', 'float64' or None (float32).
    """

    h: float = 0.1
    compute_gradient: bool = True
    device: str = "auto"
    dtype: Optional[str] = None

    def __post_init__(self):
        if (isinstance(self.h, bool) or not isinstance(self.h, Real)
                or not np.isfinite(self.h) or self.h <= 0):
            raise ValueError("h must be a finite positive number")
        if not isinstance(self.compute_gradient, bool):
            raise ValueError("compute_gradient must be a bool")
        if not isinstance(self.device, str):
            raise ValueError("device must be a string such as 'auto', 'cpu' or 'cuda'")
        if self.dtype not in _DTYPES:
            raise ValueError("dtype must be 'float32', 'float64' or None")


class HNESDFResult(NamedTuple):
    distance: float
    grad_a: Optional[np.ndarray]  # (6,) [v, w], world frame, left perturbation
    grad_b: Optional[np.ndarray]


def _surface_cache(obj, kernel):
    surface = obj._hnesdf_surface() if hasattr(obj, "_hnesdf_surface") else None
    if surface is None:
        raise TypeError(
            "h-NESDF requires objects with an oriented surface (e.g. PointCloud with normals)"
        )
    points, normals, weights, centers, htm = surface
    if obj._hnesdf_cache is None:
        obj._hnesdf_cache = kernel.SurfaceDistanceCache(points, normals, weights, centers)
    return obj._hnesdf_cache, np.asarray(htm, dtype=float)


def _left_perturbation(operator, origin):
    """[w, v_origin] (rotation about the body origin) -> [v, w] (left perturbation)."""
    w, v = operator[:3], operator[3:]
    return np.concatenate((v, w + np.cross(origin, v)))


@register_distance(HNESDF)
def _hnesdf(obj_a, obj_b, method: HNESDF) -> HNESDFResult:
    import torch
    from uaibot.gpu import hnesdf as kernel

    cache_a, htm_a = _surface_cache(obj_a, kernel)
    cache_b, htm_b = _surface_cache(obj_b, kernel)
    device = kernel.resolve_device(method.device)
    dtype = kernel.resolve_dtype(None if method.dtype is None else getattr(torch, method.dtype))

    surface_a = cache_a.get_tensors(device, dtype)
    surface_b = cache_b.get_tensors(device, dtype)
    minimum = cache_a.minimum(method.h, device, dtype)
    pose_a = kernel.as_tensor(htm_a, device, dtype)
    pose_b = kernel.as_tensor(htm_b, device, dtype)
    args = (surface_a, surface_b, pose_a, pose_b, method.h, minimum)

    if not method.compute_gradient:
        with torch.no_grad():
            return HNESDFResult(float(kernel.nesdf(*args)), None, None)

    distance, operator = kernel.nesdf_and_gradient(*args, create_graph=False)
    operator = operator.detach().cpu().double().numpy()
    return HNESDFResult(
        float(distance.detach()),
        _left_perturbation(operator[:6], htm_a[:3, 3]),
        _left_perturbation(operator[6:], htm_b[:3, 3]),
    )
