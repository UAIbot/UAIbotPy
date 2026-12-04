"""Hölder distance (pairwise). TODO: not implemented yet."""

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from ._registry import register_distance


@dataclass(frozen=True)
class Holder:
    """Hölder distance between Box/ConvexPolytope objects (GPU kernel in uaibot.gpu)."""

    gamma: float = 2.0
    eps: float = 1e-3
    compute_gradient: bool = True
    device: Optional[str] = None


class HolderResult(NamedTuple):
    distance: float
    grad_a: Optional[np.ndarray]  # (6,) [v, w], world frame, left perturbation
    grad_b: Optional[np.ndarray]


@register_distance(Holder)
def _holder(obj_a, obj_b, method: Holder) -> HolderResult:
    # TODO: wrap uaibot.gpu.distance.holder_distance_objects(_with_grad).
    raise NotImplementedError("Holder distance is not implemented yet")
