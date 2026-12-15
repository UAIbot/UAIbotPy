"""Smooth distance of Beker et al. (IROS 2025) with a single parameter h.

The original formulation has two temperatures: epsilon1 (length^2) in the
soft signed distance, eq. (9), and epsilon2 (length) in the soft minimum of
the separation field, Section III-B.3. Here both come from h:

    epsilon1 = 2 h^2   (SSDF kernel exp(-||p - p_i||^2 / (2 h^2)))
    epsilon2 = h

The distance is symmetric. Every sample has the same mass, as in the paper
(PointCloud weights are not used). Kernel in uaibot.gpu.beker (PyTorch).
"""

from dataclasses import dataclass
from numbers import Real
from typing import NamedTuple, Optional

import numpy as np

from ._registry import register_distance
from .hnesdf import _surface_cache


@dataclass(frozen=True)
class Beker:
    """Beker et al. smooth distance between two oriented point clouds.

    h : smoothing parameter (> 0), in length units.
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
        if self.dtype not in (None, "float32", "float64"):
            raise ValueError("dtype must be 'float32', 'float64' or None")


class BekerResult(NamedTuple):
    distance: float
    grad_a: Optional[np.ndarray]  # (6,) [v, w], world frame, left perturbation
    grad_b: Optional[np.ndarray]


@register_distance(Beker)
def _beker(obj_a, obj_b, method: Beker) -> BekerResult:
    import torch
    from uaibot.gpu import beker as kernel
    from uaibot.gpu import hnesdf as surfaces

    cache_a, htm_a = _surface_cache(obj_a, surfaces)
    cache_b, htm_b = _surface_cache(obj_b, surfaces)
    device = surfaces.resolve_device(method.device)
    dtype = surfaces.resolve_dtype(None if method.dtype is None else getattr(torch, method.dtype))
    a = cache_a.get_tensors(device, dtype)
    b = cache_b.get_tensors(device, dtype)
    args = (a.points, a.normals, b.points, b.normals,
            surfaces.as_tensor(htm_a, device, dtype), surfaces.as_tensor(htm_b, device, dtype),
            2 * method.h ** 2, method.h)

    if not method.compute_gradient:
        with torch.no_grad():
            return BekerResult(float(kernel.object_distance(*args)), None, None)

    distance, grad_a, grad_b = kernel.object_distance_and_gradient(*args)
    to_np = lambda x: x.detach().cpu().double().numpy()
    return BekerResult(float(distance), to_np(grad_a), to_np(grad_b))
