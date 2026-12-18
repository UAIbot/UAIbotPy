"""Helpers shared by the distances between oriented surfaces (HNESDF, Beker).

Supported objects expose ``_oriented_surface()`` returning
(points_local (m,3), normals_local (m,3), weights (m,), centers (k,3), htm),
or None when they have no oriented surface, plus a ``_surface_cache``
attribute. Currently: PointCloud with normals.
"""

from numbers import Real

import numpy as np


def check_torch_options(h, compute_gradient, device, dtype):
    """Validate the options common to the Torch surface distances."""
    if isinstance(h, bool) or not isinstance(h, Real) or not np.isfinite(h) or h <= 0:
        raise ValueError("h must be a finite positive number")
    if not isinstance(compute_gradient, bool):
        raise ValueError("compute_gradient must be a bool")
    if not isinstance(device, str):
        raise ValueError("device must be a string such as 'auto', 'cpu' or 'cuda'")
    if dtype not in (None, "float32", "float64"):
        raise ValueError("dtype must be 'float32', 'float64' or None")


def device_and_dtype(method):
    """torch device and dtype of a method with 'device' and 'dtype' options."""
    import torch
    from uaibot.gpu.surface import resolve_device, resolve_dtype

    dtype = None if method.dtype is None else getattr(torch, method.dtype)
    return resolve_device(method.device), resolve_dtype(dtype)


def surface_cache(obj):
    """The object's SurfaceCache (built on first use) and its htm (4x4 array)."""
    from uaibot.gpu.surface import SurfaceCache

    surface = obj._oriented_surface() if hasattr(obj, "_oriented_surface") else None
    if surface is None:
        raise TypeError(
            "This distance requires objects with an oriented surface "
            "(e.g. PointCloud with normals)"
        )
    points, normals, weights, centers, htm = surface
    if obj._surface_cache is None:
        obj._surface_cache = SurfaceCache(points, normals, weights, centers)
    return obj._surface_cache, np.asarray(htm, dtype=float)
