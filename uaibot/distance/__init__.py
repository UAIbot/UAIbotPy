"""Pairwise distances between objects, with pluggable methods.

Usage: compute_dist(obj_a, obj_b, method), where method is GJK() (default),
GAP(h, eps), Holder(), HNESDF() or Beker(). New methods register their implementation
with register_distance.
"""

from ._registry import compute_dist, register_distance
from .gjk import GJK, GJKResult
from .gap import GAP, GAPResult
from .holder import Holder, HolderResult
from .hnesdf import HNESDF, HNESDFResult
from .beker import Beker, BekerResult

__all__ = [
    "compute_dist",
    "register_distance",
    "GJK",
    "GJKResult",
    "GAP",
    "GAPResult",
    "Holder",
    "HolderResult",
    "HNESDF",
    "HNESDFResult",
    "Beker",
    "BekerResult",
]
