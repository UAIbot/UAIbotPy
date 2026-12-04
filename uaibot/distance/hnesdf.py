"""h-NESDF distance between a box and an oriented point cloud. TODO: not implemented yet."""

from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import numpy as np

from ._registry import register_distance


@dataclass(frozen=True)
class HNESDF:
    """Smooth box-to-oriented-point-cloud distance (pedro55562/hnesdf-chomp)."""

    h: float = 0.08
    compute_gradient: bool = True
    gradient_method: str = "autograd"  # or "finite_difference"
    fd_steps: Tuple[float, float] = (1e-3, 1e-3)
    device: Optional[str] = None


class HNESDFResult(NamedTuple):
    distance: float
    grad_a: Optional[np.ndarray]  # (6,) [v, w], world frame, left perturbation


@register_distance(HNESDF)
def _hnesdf(obj_a, obj_b, method: HNESDF) -> HNESDFResult:
    # TODO: needs an oriented point-cloud / non-convex object representation;
    # kernel goes to uaibot.gpu.hnesdf.
    raise NotImplementedError("h-NESDF distance is not implemented yet")
