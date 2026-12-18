"""h-NESDF distance between two (possibly non-convex) oriented surfaces.

See "h-NESDF: An Infinitely Differentiable Signed Distance Between Two Sets
with Robotic Applications" (arXiv:2611.03944). The kernel lives in
uaibot.gpu.hnesdf (PyTorch, imported lazily). Supported objects: see
uaibot.distance._surface.
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from ._registry import register_distance
from ._surface import check_torch_options, device_and_dtype, surface_cache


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
        check_torch_options(self.h, self.compute_gradient, self.device, self.dtype)


class HNESDFResult(NamedTuple):
    distance: float
    grad_a: Optional[np.ndarray]  # (6,) [v, w], world frame, left perturbation
    grad_b: Optional[np.ndarray]


def _left_perturbation(operator, origin):
    """[w, v_origin] (rotation about the body origin) -> [v, w] (left perturbation)."""
    w, v = operator[:3], operator[3:]
    return np.concatenate((v, w + np.cross(origin, v)))


@register_distance(HNESDF)
def _hnesdf(obj_a, obj_b, method: HNESDF) -> HNESDFResult:
    import torch
    from uaibot.gpu import hnesdf as kernel
    from uaibot.gpu.surface import as_tensor

    cache_a, htm_a = surface_cache(obj_a)
    cache_b, htm_b = surface_cache(obj_b)
    device, dtype = device_and_dtype(method)

    surface_a = cache_a.get_tensors(device, dtype)
    surface_b = cache_b.get_tensors(device, dtype)
    minimum = kernel.cached_minimum(cache_a, method.h, device, dtype)
    pose_a = as_tensor(htm_a, device, dtype)
    pose_b = as_tensor(htm_b, device, dtype)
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
