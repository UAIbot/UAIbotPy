"""Smoothed h-ESDF / h-NESDF between oriented surface samples (h > 0).

Ported from pedro55562/uaibot-hnesdf (uaibot/utils/hnesdf.py), keeping only
the smoothed (h > 0) branch. See "h-NESDF: An Infinitely Differentiable Signed
Distance Between Two Sets with Robotic Applications" (arXiv:2611.03944).

Surface points and outward normals use row vectors in the object's local
frame; area weights act as quadrature weights. Geometry is fixed: autograd
differentiates query points and rigid poses, not the cached numerical minimum.
"""

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


# Bound pairwise workspaces instead of materializing the whole B x A surface.
_PAIR_BUDGET = 262_144


def validate_h(h):
    if isinstance(h, bool) or not isinstance(h, Real) or not np.isfinite(h) or h <= 0:
        raise ValueError("h must be a finite positive number.")
    return float(h)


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


def relative_pose(pose_a, pose_b):
    """inv(T_A) T_B for rigid poses, without a generic matrix inverse."""
    rotation = pose_a[:3, :3].T @ pose_b[:3, :3]
    translation = pose_a[:3, :3].T @ (pose_b[:3, 3] - pose_a[:3, 3])
    return rotation, translation


def so3_exp(rotation_vector):
    """SO(3) exponential, differentiable at zero (including higher derivatives)."""
    x, y, z = rotation_vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    return torch.matrix_exp(skew.reshape(*rotation_vector.shape[:-1], 3, 3))


def integrate_world_velocity(pose, velocity, dt):
    """Integrate [omega_world, velocity_of_body_origin_world] on SE(3).

    Translation is independent of angular velocity; this is not a spatial
    screw twist, whose translational component would need a lever-arm term.
    """
    rotation = so3_exp(dt * velocity[:3]) @ pose[:3, :3]
    position = pose[:3, 3] + dt * velocity[3:]
    return torch.cat((torch.cat((rotation, position[:, None]), dim=1), pose[3:4]), dim=0)


def nesdf_and_gradient(surface_a, surface_b, pose_a, pose_b, h, minimum, *, create_graph=True):
    """Distance and L=[wA,vA,wB,vB], using world perturbations about body origins.

    At delta=0, R(delta)=exp([delta_w]x)R and p(delta)=p+delta_v.
    Autograd differentiates these six coordinates per body, not matrix entries.
    The cached minimum is invariant under both rigid poses.
    """
    h = validate_h(h)
    with torch.enable_grad():
        increment = torch.zeros(12, device=pose_a.device, dtype=pose_a.dtype, requires_grad=True)
        perturbed_a = integrate_world_velocity(pose_a, increment[:6], 1.0)
        perturbed_b = integrate_world_velocity(pose_b, increment[6:], 1.0)
        distance = nesdf(surface_a, surface_b, perturbed_a, perturbed_b, h, minimum)
        operator, = torch.autograd.grad(distance, increment, create_graph=create_graph,
                                        retain_graph=True)
    return distance, operator


@dataclass
class SurfaceTensors:
    points: torch.Tensor
    normals: torch.Tensor
    log_weights: torch.Tensor
    minima: dict = field(default_factory=dict)


def _esdf_block(query, surface, h, gradient):
    offset = query[:, None, :] - surface.points[None, :, :]
    squared = offset.square().sum(-1)
    # Remove a common exponent before division, then use softmax's log-sum-exp
    # stabilization. Even remote queries do not produce a 0/0 quotient.
    logits = -(squared - squared.amin(dim=1, keepdim=True)) / (2 * h * h)
    weights = torch.softmax(logits + surface.log_weights, dim=1)
    projection = (offset * surface.normals).sum(-1)
    distance = (weights * projection).sum(-1)
    if not gradient:
        return distance
    # Analytic derivative of the normalized Gaussian sum. The covariance can
    # use p instead of (y-p), avoiding another pairwise vector workspace.
    grad = (weights @ surface.normals
            + (weights * (projection - distance[:, None])) @ surface.points / (h * h))
    return distance, grad


def esdf(query, surface, h, *, gradient=False):
    """D_A^h (equation 15) and its optional spatial gradient.

    Query chunks bound forward memory. For large differentiable batches the
    chunks are checkpointed, recomputing their workspaces during backward.
    """
    h = validate_h(h)
    if query.ndim == 0 or query.shape[-1] != 3:
        raise ValueError("Query points must have shape (3,) or (..., 3).")
    shape = query.shape[:-1]
    flat = query.reshape(-1, 3)
    if len(flat) == 0:
        empty = flat.sum(-1).reshape(shape)
        return (empty, flat.reshape(*shape, 3)) if gradient else empty
    chunk = max(1, min(256, _PAIR_BUDGET // len(surface.points)))
    distances, gradients = [], []
    for block in flat.split(chunk):
        def evaluate(q):
            return _esdf_block(q, surface, h, gradient)

        if torch.is_grad_enabled() and block.requires_grad and len(flat) > chunk:
            result = checkpoint(evaluate, block, use_reentrant=False)
        else:
            result = evaluate(block)
        if gradient:
            distance, grad = result
            gradients.append(grad)
        else:
            distance = result
        distances.append(distance)
    distance = torch.cat(distances).reshape(shape)
    return (distance, torch.cat(gradients).reshape(*shape, 3)) if gradient else distance


def energy(query, surface, h, minimum, *, gradient=False):
    """E = (D-d)^2/2 - d^2/2, including the constant in equation (6)."""
    result = esdf(query, surface, h, gradient=gradient)
    distance, grad = result if gradient else (result, None)
    value = 0.5 * (distance - minimum).square() - 0.5 * minimum.square()
    if gradient:
        return value, (distance - minimum)[..., None] * grad
    return value


def nesdf(surface_a, surface_b, pose_a, pose_b, h, minimum):
    """Directed N_{A,B}^h. Transform B into A's frame; never move A's cache."""
    h = validate_h(h)
    rotation, translation = relative_pose(pose_a, pose_b)
    query = surface_b.points @ rotation.T + translation
    normals = surface_b.normals @ rotation.T
    values, gradients = energy(query, surface_a, h, minimum, gradient=True)
    logits = -(values - values.amin()) / (h * h) + surface_b.log_weights
    weights = torch.softmax(logits, dim=0)
    return minimum - (weights * (normals * gradients).sum(-1)).sum()


@dataclass(frozen=True)
class MinimumEstimate:
    """Numerical diagnostics, never a certificate of global optimality."""

    value: float
    point: tuple
    starts: int
    iterations: int
    gradient_norm: float
    global_guaranteed: bool = False
    method: str = "multistart_lbfgs"


def _minimum_starts(surface, component_centers, inward_distance):
    points = surface.points
    lower, upper = points.amin(0), points.amax(0)
    unit = torch.quasirandom.SobolEngine(3, scramble=False).draw(32).to(points)
    indices = torch.linspace(0, len(points) - 1, min(16, len(points)),
                             device=points.device).long()
    return torch.cat((lower + unit * (upper - lower),
                      ((lower + upper) / 2)[None], component_centers.to(points),
                      points[indices] - inward_distance * surface.normals[indices]))


def estimate_minimum(surface, h, component_centers):
    """Deterministic multistart L-BFGS in R^3 (no global guarantee).

    Starts cover the local bounding box, component centers and inward surface
    offsets. All starts are optimized together with a summed separable
    objective. L-BFGS shares a line search, but each start has its own 3-vector.
    This is a heuristic for the discretized field, not an exact inradius.
    """
    h = validate_h(h)
    starts = _minimum_starts(surface, component_centers, h)
    positions = starts.clone().requires_grad_(True)
    optimizer = torch.optim.LBFGS([positions], lr=1, max_iter=150,
                                  tolerance_grad=1e-8, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")

    def closure():
        # Supply the analytic gradient: optimization does not need an autograd
        # graph of every surface pair and the cached result is pose invariant.
        with torch.no_grad():
            values, gradients = esdf(positions, surface, h, gradient=True)
            positions.grad = gradients
            return values.sum()

    optimizer.step(closure)
    with torch.no_grad():
        candidates = torch.cat((starts, positions.detach()))
        values, gradients = esdf(candidates, surface, h, gradient=True)
        if not torch.isfinite(values).all():
            raise RuntimeError("The numerical minimum search produced nonfinite values.")
        best = values.argmin()
        return MinimumEstimate(values[best].item(), tuple(candidates[best].cpu().tolist()),
                               len(starts), optimizer.state[positions]["n_iter"],
                               gradients[best].norm().item())


class SurfaceDistanceCache:
    """Resident tensors and minima for one immutable local surface geometry.

    A geometry change replaces this object. A rigid motion does not touch it.
    Each h is optimized once, in float64 on the first requested device. Only
    its scalar result is copied if another device/dtype is subsequently used.
    """

    def __init__(self, points, normals, weights, component_centers):
        if len(points) == 0:
            raise ValueError("Distance queries require a nonempty oriented surface.")
        self._points = points
        self._normals = normals
        self._weights = weights
        self._component_centers = component_centers
        self.tensors = {}
        self.minimum_estimates = {}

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

    def minimum(self, h, device, dtype):
        h = validate_h(h)
        if h not in self.minimum_estimates:
            with torch.inference_mode(False), torch.enable_grad():
                surface = self.get_tensors(device, torch.float64)
                centers = torch.tensor(self._component_centers, device=device, dtype=torch.float64)
                self.minimum_estimates[h] = estimate_minimum(surface, h, centers)
        surface = self.get_tensors(device, dtype)
        if h not in surface.minima:
            with torch.inference_mode(False):
                surface.minima[h] = torch.tensor(self.minimum_estimates[h].value,
                                                device=device, dtype=dtype)
        return surface.minima[h]
