"""Smooth object distance of Beker et al. between oriented point clouds.

O. Beker et al., "A Smooth Analytical Formulation of Collision Detection and
Rigid Body Dynamics With Contact", IROS 2025, eqs. (2), (8), (9) and
Section III-B.3:

    d_i(p)   = ||p - p_i||^2                                  (8)
    SSDF(p)  = sum_i softmax_eps1(-d(p))_i n_i^T (p - p_i)     (9)
    Phi_12   = [SSDF_2(points of 1), SSDF_1(points of 2)]
    distance = softmax_eps2(-Phi_12)^T Phi_12

with softmax_eps(x)_i = exp(x_i / eps) / sum_n exp(x_n / eps)   (2).
Every sample has the same mass. Surfaces are (m, 3) row vectors in each
object's local frame; poses map local to world coordinates.
"""

import torch
from torch.utils.checkpoint import checkpoint

# Bound pairwise workspaces instead of materializing all query x sample pairs.
_PAIR_BUDGET = 262_144


def _ssdf_block(query, points, normals, epsilon1):
    offset = query[:, None, :] - points[None, :, :]
    squared = offset.square().sum(-1)  # (8): squared Euclidean distance
    # Subtracting the row minimum leaves the softmax unchanged and avoids underflow.
    weights = torch.softmax(-(squared - squared.amin(-1, keepdim=True)) / epsilon1, dim=-1)
    return (weights * (offset * normals).sum(-1)).sum(-1)  # (9)


def ssdf(query, points, normals, epsilon1):
    """Soft signed distance of queries (q, 3) to a surface, eq. (9)."""
    chunk = max(1, min(256, _PAIR_BUDGET // len(points)))
    differentiable = torch.is_grad_enabled() and query.requires_grad
    values = []
    for block in query.split(chunk):
        if differentiable and len(query) > chunk:
            values.append(checkpoint(_ssdf_block, block, points, normals, epsilon1,
                                     use_reentrant=False))
        else:
            values.append(_ssdf_block(block, points, normals, epsilon1))
    return torch.cat(values)


def object_distance(points_a, normals_a, points_b, normals_b, pose_a, pose_b,
                    epsilon1, epsilon2):
    """Symmetric smooth separation softmax_eps2(-Phi)^T Phi, Section III-B.3."""
    rotation = pose_a[:3, :3].T @ pose_b[:3, :3]
    translation = pose_a[:3, :3].T @ (pose_b[:3, 3] - pose_a[:3, 3])
    b_in_a = points_b @ rotation.T + translation
    a_in_b = (points_a - translation) @ rotation
    field = torch.cat((ssdf(a_in_b, points_b, normals_b, epsilon1),
                       ssdf(b_in_a, points_a, normals_a, epsilon1)))
    weights = torch.softmax(-(field - field.amin()) / epsilon2, dim=0)
    return (weights * field).sum()


def _skew(w):
    zero = torch.zeros_like(w[0])
    return torch.stack((torch.stack((zero, -w[2], w[1])),
                        torch.stack((w[2], zero, -w[0])),
                        torch.stack((-w[1], w[0], zero))))


def _left_perturb(pose, xi):
    """exp(hat(xi)) @ pose to first order, xi = [v, w] in the world frame."""
    rotation = torch.matrix_exp(_skew(xi[3:]))
    top = torch.cat((rotation @ pose[:3, :3], (rotation @ pose[:3, 3] + xi[:3])[:, None]), dim=1)
    return torch.cat((top, pose[3:4]), dim=0)


def object_distance_and_gradient(points_a, normals_a, points_b, normals_b, pose_a, pose_b,
                                 epsilon1, epsilon2):
    """Distance and its gradients [v, w] (left perturbation, world frame) per object."""
    with torch.enable_grad():
        xi = torch.zeros(12, device=pose_a.device, dtype=pose_a.dtype, requires_grad=True)
        distance = object_distance(points_a, normals_a, points_b, normals_b,
                                   _left_perturb(pose_a, xi[:6]), _left_perturb(pose_b, xi[6:]),
                                   epsilon1, epsilon2)
        gradient, = torch.autograd.grad(distance, xi)
    return distance.detach(), gradient[:6], gradient[6:]
