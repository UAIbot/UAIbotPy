"""Oriented surface samples resident on a device, shared by the surface distances.

Surface points and outward normals are (m, 3) row vectors in the object's
frame; weights are the area (quadrature weight) of each sample.
"""

from dataclasses import dataclass

import numpy as np
import torch


def resolve_device(device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Distances support CPU and CUDA devices.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    return device


def resolve_dtype(dtype, *inputs):
    if dtype is None:
        dtype = (torch.float64 if any(isinstance(x, torch.Tensor) and x.dtype == torch.float64
                                     for x in inputs) else torch.float32)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Distances support torch.float32 and torch.float64.")
    return dtype


def as_tensor(value, device, dtype):
    # as_tensor/to preserve an existing tensor's autograd history.
    return torch.as_tensor(value, device=device, dtype=dtype)


@dataclass
class SurfaceTensors:
    points: torch.Tensor
    normals: torch.Tensor
    log_weights: torch.Tensor


class SurfaceCache:
    """Resident tensors for one immutable surface geometry.

    A geometry change replaces this object; a rigid motion does not touch it.
    ``derived`` holds quantities a distance method computes once per geometry
    (e.g. the h-NESDF minimum), under keys chosen by that method.
    """

    def __init__(self, points, normals, weights, component_centers):
        if len(points) == 0:
            raise ValueError("Distance queries require a nonempty oriented surface.")
        self._points = points
        self._normals = normals
        self._weights = weights
        self.component_centers = component_centers
        self.tensors = {}
        self.derived = {}

    def get_tensors(self, device, dtype):
        key = (device, dtype)
        if key not in self.tensors:
            # Cached constants must remain usable in autograd even if the first
            # query is made inside inference_mode().
            with torch.inference_mode(False):
                self.tensors[key] = SurfaceTensors(
                    torch.tensor(self._points, device=device, dtype=dtype),
                    torch.tensor(self._normals, device=device, dtype=dtype),
                    torch.tensor(np.log(self._weights), device=device, dtype=dtype))
        return self.tensors[key]
