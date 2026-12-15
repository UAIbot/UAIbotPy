"""Hölder distance between Box/ConvexPolytope pairs (C++ or Torch backend)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from uaibot.utils.distances import _holder_distance

from ._common import check_scalar
from ._registry import register_distance


@dataclass(frozen=True)
class Holder:
    """Hölder distance between one pair of Box/ConvexPolytope objects.

    is_conservative uses face directions; False also includes both signs of
    every edge direction. mode is 'cpp' (or 'c++'), 'torch' or 'auto' (C++ if
    available, else Torch; setting device with 'auto' selects Torch). device
    is only valid with 'torch' or 'auto'.
    """

    gamma: float = 2.0
    is_conservative: bool = True
    compute_gradient: bool = True
    epsilon: float = 1e-6
    eps_edge: float = 1e-6
    mode: str = "auto"
    device: Optional[str] = None

    def __post_init__(self):
        check_scalar(self.gamma, "gamma", positive=True)
        check_scalar(self.epsilon, "epsilon", positive=False)
        check_scalar(self.eps_edge, "eps_edge", positive=False)
        if not isinstance(self.is_conservative, bool):
            raise ValueError("is_conservative must be a bool")
        if not isinstance(self.compute_gradient, bool):
            raise ValueError("compute_gradient must be a bool")
        if self.mode not in ("cpp", "c++", "torch", "auto"):
            raise ValueError("mode must be 'cpp', 'c++', 'torch', or 'auto'")
        if self.device is not None and self.mode not in ("torch", "auto"):
            raise ValueError("device can only be set with mode='torch' or mode='auto'")


class HolderResult(NamedTuple):
    distance: float
    grad_a: Optional[np.ndarray]  # (6,) [v, w], world frame, left perturbation
    grad_b: Optional[np.ndarray]


def _to_numpy(x):
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


@register_distance(Holder)
def _holder(obj_a, obj_b, method: Holder) -> HolderResult:
    if isinstance(obj_a, Sequence) or isinstance(obj_b, Sequence):
        raise TypeError("compute_dist is pairwise; pass single objects")
    distances, gradients = _holder_distance(
        obj_a,
        obj_b,
        gamma=method.gamma,
        is_conservative=method.is_conservative,
        skip_gradient=not method.compute_gradient,
        epsilon=method.epsilon,
        eps_edge=method.eps_edge,
        mode=method.mode,
        device=method.device,
    )
    distance = float(_to_numpy(distances)[0, 0])
    if gradients is None:
        return HolderResult(distance, None, None)
    return HolderResult(
        distance,
        _to_numpy(gradients["grad_HA"])[0],
        _to_numpy(gradients["grad_HB"])[0],
    )
