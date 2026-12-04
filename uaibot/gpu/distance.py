import torch
from uaibot.gpu.pairwise import (
    pairwise_difference,
    pairwise_direction_vertex_dot,
    pairwise_concat_objects,
)
from uaibot.gpu.functional import (
    holder_max,
    holder_min,
    shaping_function,
)
from collections import defaultdict
from uaibot.gpu.geometry import extract_VEF

_DEFAULT_DTYPE = torch.float32
# -------------------------------------------------------------------- #
#                            DISTANCE ONLY
# -------------------------------------------------------------------- #


def _aggregate_holder_distance(values, gamma, eps=1e-3):
    r"""Aggregate distances using Hölder min/max operations.

    This function applies the final aggregation steps of the Hölder
    distance: it applies the Hölder min/max over aggregated values.

    Parameters
    ----------
    values : torch.Tensor
        Distances of shape ``(N_A, N_B, D, V)``, where ``D`` is
        the number of directions (edges and normals) and ``V`` is the number
        of vertex differences.
    gamma : float
        Positive parameter controlling the sharpness and differentiability
        of the aggregation.
    eps : float, optional
        Small positive value used for numerical smoothing. Default is 1e-3.

    Returns
    -------
    torch.Tensor
        Aggregated distance of shape ``(N_A, N_B)``.
    """
    # Group vertices
    x1 = holder_min(values, gamma, dim=3, eps=eps)  # (O1, O2, N)

    # Group normals
    x2 = holder_max(
        shaping_function(x1, gamma, eps=eps), gamma, dim=2, eps=eps
    )  # (O1, O2)

    return shaping_function(x2, gamma, eps=eps)


def _projected_differences(vertices_a, edges_a, normals_a, vertices_b, edges_b, normals_b):
    edges = pairwise_concat_objects(edges_a, edges_b)
    # For min(n · (a - b)), use inward faces of A and outward faces of B.
    faces = pairwise_concat_objects(-normals_a, normals_b)
    directions = torch.cat((edges, -edges, faces), dim=2)
    differences = pairwise_difference(vertices_a, vertices_b)
    return pairwise_direction_vertex_dot(directions, differences)


def holder_distance(
    vertexA: torch.Tensor,
    edgesA: torch.Tensor,
    facenormalsA: torch.Tensor,
    vertexB: torch.Tensor,
    edgesB: torch.Tensor,
    facenormalsB: torch.Tensor,
    gamma: float,
    eps: float = 1e-3,
) -> torch.Tensor:
    r"""Compute the Hölder distance between two batches of convex
    polyhedra.

    The Hölder distance is a differentiable signed distance between
    convex polyhedra. This function computes the distance between every
    pair of objects from batch ``A`` and batch ``B``.

    Parameters
    ----------
    vertexA : torch.Tensor
        Vertices of objects in batch A, shape ``(N_A, V_A, 3)``.
    edgesA : torch.Tensor
        Edge direction vectors of objects in batch A, shape ``(N_A, E_A, 3)``.
    facenormalsA : torch.Tensor
        Outward face normal vectors of objects in batch A, shape ``(N_A, F_A, 3)``.
    vertexB : torch.Tensor
        Vertices of objects in batch B, shape ``(N_B, V_B, 3)``.
    edgesB : torch.Tensor
        Edge direction vectors of objects in batch B, shape ``(N_B, E_B, 3)``.
    facenormalsB : torch.Tensor
        Outward face normal vectors of objects in batch B, shape ``(N_B, F_B, 3)``.
    gamma : float
        Positive parameter controlling the differentiability order and the
        sharpness of the Hölder min/max approximation. For integer values,
        the distance is ``gamma``-times differentiable with respect to the
        object geometry.
    eps : float, optional
        Small positive value used by the shaping function and the Hölder
        min/max aggregations to avoid numerical issues. Smaller values
        approximate the true distance more closely but can increase
        gradient magnitudes. Default is 1e-3.

    Returns
    -------
    torch.Tensor
        Signed distance between each pair of objects from A and B, with
        shape ``(N_A, N_B)``.

    Notes
    -----
    All input tensors must be on the same device and have a floating-point
    dtype. The objects in each batch need to have the same number of
    vertices, edges, or normals.

    For the mathematical definition, see Definition 3.2 in
    https://arxiv.org/abs/2608.07707.
    """
    pnv = _projected_differences(vertexA, edgesA, facenormalsA, vertexB, edgesB, facenormalsB)
    return _aggregate_holder_distance(pnv, gamma, eps=eps)


def _holder_geometry_batches(
    objects_a, objects_b, htms_a, htms_b, device, local_cache, is_conservative
):
    shared_poses = objects_b is None and htms_b is None
    if objects_b is None:
        objects_b = objects_a
    if htms_a is None:
        htms_a = [obj.htm for obj in objects_a]
    if htms_b is None:
        htms_b = htms_a if shared_poses else [obj.htm for obj in objects_b]
    if len(htms_a) != len(objects_a) or len(htms_b) != len(objects_b):
        raise ValueError("Each object needs one pose")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    poses = htms_a if len(htms_a) else htms_b
    dtype = poses[0].dtype if len(poses) and isinstance(poses[0], torch.Tensor) else _DEFAULT_DTYPE

    def batches(objects, htms):
        groups = defaultdict(list)
        for i, (obj, htm) in enumerate(zip(objects, htms)):
            vertices, edges, normals = extract_VEF(
                obj, htm, device=device, dtype=dtype, local_cache=local_cache
            )
            if is_conservative:
                edges = edges[:0]
            signature = (len(vertices), len(edges), len(normals))
            groups[signature].append((i, vertices, edges, normals))

        result = []
        for entries in groups.values():
            indices, vertices, edges, normals = zip(*entries)
            result.append((indices, torch.stack(vertices), torch.stack(edges), torch.stack(normals)))
        return result

    groups_a = batches(objects_a, htms_a)
    groups_b = groups_a if shared_poses else batches(objects_b, htms_b)
    return groups_a, groups_b, (len(objects_a), len(objects_b)), device, dtype, shared_poses


def holder_distance_objects(
    objects_a,
    objects_b=None,
    htms_a=None,
    htms_b=None,
    gamma=2.0,
    eps=1e-3,
    device=None,
    local_cache=None,
    *,
    is_conservative=False,
):
    """Compute the Hölder distance between two heterogeneous sets of objects.

    Parameters
    ----------
    objects_a : sequence of Box or ConvexPolytope
        First collection of objects.
    objects_b : sequence of Box or ConvexPolytope, optional
        Second collection. If None, objects_a is used for both sides.
    htms_a: list
        Custom HTMs for each object in objects_a.
    htms_b: list
        Custom HTMs for each object in objects_b. For a self-comparison,
        an omitted htms_b reuses htms_a.
    gamma : float
        Hölder distance parameter.
    eps : float
        Numerical smoothing parameter.
    device : torch.device, optional
        Device on which to perform the computation. Defaults to CUDA if available.

    is_conservative : bool, optional
        Use only the face directions when True. Otherwise also use both
        signs of each edge direction.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape ``(len(objects_a), len(objects_b))``.
    """
    groups_a, groups_b, shape, device, dtype, _ = _holder_geometry_batches(
        objects_a, objects_b, htms_a, htms_b, device, local_cache, is_conservative
    )
    dist = torch.empty(shape, dtype=dtype, device=device)
    for indices_a, v_a, e_a, n_a in groups_a:
        rows = torch.as_tensor(indices_a, device=device)
        for indices_b, v_b, e_b, n_b in groups_b:
            cols = torch.as_tensor(indices_b, device=device)
            dist[rows[:, None], cols[None, :]] = holder_distance(
                v_a, e_a, n_a, v_b, e_b, n_b, gamma, eps
            )
    return dist


# -------------------------------------------------------------------- #
#                            GRADIENT
# -------------------------------------------------------------------- #


@torch.inference_mode(False)
def holder_distance_with_grad(
    vertexA: torch.Tensor,
    edgesA: torch.Tensor,
    facenormalsA: torch.Tensor,
    vertexB: torch.Tensor,
    edgesB: torch.Tensor,
    facenormalsB: torch.Tensor,
    gamma: float,
    eps: float,
    reduce_fn=None,
):
    """Compute the Hölder distance between two batches of convex polyhedra,
    and the gradient of the sum of all distances with respect to the
    intermediate projected values (pnv).

    Parameters
    ----------
    vertexA, edgesA, facenormalsA, vertexB, edgesB,
    facenormalsB : torch.Tensor
        Batched geometry tensors, shapes as in `holder_distance`.
    gamma : float
        Hölder parameter.
    eps : float
        Numerical smoothing.

    Returns
    -------
    dist : torch.Tensor
        Distance matrix of shape ``(N_A, N_B)``.
    grad_pnv : torch.Tensor
        Gradient of ``dist.sum()`` with respect to the projected dot
        products ``pnv``. Shape: ``(N_A, N_B, D, V)``, where
        ``D = 2 * (E_A + E_B) + F_A + F_B`` (after concatenation and duplication)
        and ``V = V_A * V_B``.
    """
    # Compute the projected values in double precision, then differentiate
    # the reduction independently of the input geometry.
    with torch.no_grad():
        pnv = _projected_differences(
            vertexA.double(), edgesA.double(), facenormalsA.double(),
            vertexB.double(), edgesB.double(), facenormalsB.double(),
        )
    with torch.enable_grad():
        leaf = pnv.requires_grad_(True)
        dist = _aggregate_holder_distance(leaf, gamma, eps)
        loss = dist.sum() if reduce_fn is None else reduce_fn(dist)
        (gradient,) = torch.autograd.grad(loss, leaf)
    return dist.detach(), gradient


def se3_generators(dtype=_DEFAULT_DTYPE, device=None):
    """Return the six 4x4 SE(3) Lie algebra generators.

    Shape: (6, 4, 4). The ordering is:
      S[0] = translation along x-axis (linear velocity v_x)
      S[1] = translation along y-axis (linear velocity v_y)
      S[2] = translation along z-axis (linear velocity v_z)
      S[3] = rotation about x-axis   (angular velocity ω_x)
      S[4] = rotation about y-axis   (angular velocity ω_y)
      S[5] = rotation about z-axis   (angular velocity ω_z)
    """
    S = torch.zeros(6, 4, 4, dtype=dtype, device=device)
    # Translation generators
    S[0, 0, 3] = 1.0  # x translation
    S[1, 1, 3] = 1.0  # y translation
    S[2, 2, 3] = 1.0  # z translation
    # Rotation generators (skew-symmetric)
    # x-axis rotation
    S[3, 1, 2] = -1.0
    S[3, 2, 1] = 1.0
    # y-axis rotation
    S[4, 0, 2] = 1.0
    S[4, 2, 0] = -1.0
    # z-axis rotation
    S[5, 0, 1] = -1.0
    S[5, 1, 0] = 1.0
    return S


def pnv_grad_SE3(normals_A, vertices_A, normals_B, vertices_B, S=None):
    """Compute the L-operator gradients of pnv = n^T (a - b) with respect to
    SE(3) poses, for all combinations of normals from A/B and vertices
    from A/B.

    The function assumes that under a pose H, vertices and normals transform
    as H * v (homogeneous, last=1) and H * n (last=0), respectively.
    Both A and B are subject to independent poses H_A and H_B.

    Parameters
    ----------
    normals_A : torch.Tensor, shape (N_A, 3)
        Unit normals (face + edges) of object A in world frame.
    vertices_A : torch.Tensor, shape (V_A, 3)
        Vertices of object A in world frame.
    normals_B : torch.Tensor, shape (N_B, 3)
        Unit normals (face + edges) of object B.
    vertices_B : torch.Tensor, shape (V_B, 3)
        Vertices of object B.
    S : torch.Tensor, shape (6,4,4), optional
        SE(3) Lie algebra generators. If None, uses the default basis.

    Returns
    ------
    dict of torch.Tensor:
        'nA_grad_HA': shape (N_A, V_A, V_B, 6)
            Gradient of pnv w.r.t. pose A for normals from A.
        'nA_grad_HB': shape (N_A, V_A, V_B, 6)
            Gradient of pnv w.r.t. pose B for normals from A.
        'nB_grad_HA': shape (N_B, V_A, V_B, 6)
            Gradient of pnv w.r.t. pose A for normals from B.
        'nB_grad_HB': shape (N_B, V_A, V_B, 6)
            Gradient of pnv w.r.t. pose B for normals from B.
    """
    # Promote all inputs to a common dtype (highest precision wins).
    # Critical: obstacle tensors can arrive as float32 while the UAV is
    # float64 (see get_aclecian's autograd path).
    common_dtype = torch.promote_types(normals_A.dtype, normals_B.dtype)
    common_dtype = torch.promote_types(common_dtype, vertices_A.dtype)
    common_dtype = torch.promote_types(common_dtype, vertices_B.dtype)

    normals_A = normals_A.to(common_dtype)
    normals_B = normals_B.to(common_dtype)
    vertices_A = vertices_A.to(common_dtype)
    vertices_B = vertices_B.to(common_dtype)

    if S is None:
        S = se3_generators(dtype=common_dtype, device=normals_A.device)

    # Convert to homogeneous coordinates
    # (F_A,4)
    nA_h = torch.cat([normals_A, torch.zeros_like(normals_A[..., :1])], dim=-1)
    # (F_B,4)
    nB_h = torch.cat([normals_B, torch.zeros_like(normals_B[..., :1])], dim=-1)
    # (V_A,4)
    vA_h = torch.cat([vertices_A, torch.ones_like(vertices_A[..., :1])], dim=-1)
    # (V_B,4)
    vB_h = torch.cat([vertices_B, torch.ones_like(vertices_B[..., :1])], dim=-1)

    NA, VA = nA_h.shape[0], vA_h.shape[0]
    NB, VB = nB_h.shape[0], vB_h.shape[0]

    # n_a^T S_g v_b  -> (NA, VB, 6)
    S = S.to(dtype=nA_h.dtype, device=nA_h.device)
    prod_nA_S_vB = torch.einsum("fi,gij,vj->fvg", nA_h, S, vB_h)
    # n_b^T S_g v_a  -> (NB, VA, 6)
    prod_nB_S_vA = torch.einsum("fi,gij,vj->fvg", nB_h, S, vA_h)

    grad_HA_nA = prod_nA_S_vB[:, None, :, :].expand(NA, VA, VB, 6)
    grad_HB_nA = -prod_nA_S_vB[:, None, :, :].expand(NA, VA, VB, 6)
    grad_HA_nB = prod_nB_S_vA[:, :, None, :].expand(NB, VA, VB, 6)
    grad_HB_nB = -prod_nB_S_vA[:, :, None, :].expand(NB, VA, VB, 6)

    return {
        "nA_grad_HA": grad_HA_nA,
        "nA_grad_HB": grad_HB_nA,
        "nB_grad_HA": grad_HA_nB,
        "nB_grad_HB": grad_HB_nB,
    }


def holder_distance_objects_with_grad(
    objects_a,
    objects_b=None,
    htms_a=None,
    htms_b=None,
    gamma=2.0,
    eps=1e-3,
    device=None,
    reduce_fn=None,
    local_cache=None,
    *,
    is_conservative=False,
):
    """
    Compute Hölder distances and pose gradients for heterogeneous object sets.

    Distances are computed between all objects in `objects_a` and `objects_b`
    (or between objects in `objects_a` if `objects_b` is `None`). Gradients
    are returned for the sum of all distances with respect to left‑perturbations
    of the SE(3) poses.

    Parameters
    ----------
    objects_a : list
        Objects (e.g., `ub.Box`) in batch A.
    objects_b : list, optional
        Objects in batch B. If `None`, uses `objects_a` (self‑comparison).
    htms_a: list
        Custom HTMs for each object in objects_a.
    htms_b: list
        Custom HTMs for each object in objects_b. For a self-comparison,
        an omitted htms_b reuses htms_a.
    gamma : float, default 2.0
        Hölder parameter.
    eps : float, default 1e-3
        Numerical smoothing.
    device : torch.device, optional
        Device for tensors. If `None`, uses CUDA if available, else CPU.

    is_conservative : bool, optional
        Use only the face directions when True. Otherwise also use both
        signs of each edge direction.

    Returns
    -------
    dist : torch.Tensor, shape (N_A, N_B)
        Distance matrix.
    grad_dict : dict of torch.Tensor
        'grad_HA' : (N_A, 6) – gradient w.r.t. pose of each object in A.
        'grad_HB' : (N_B, 6) – gradient w.r.t. pose of each object in B.
        Gradient vector order: [v_x, v_y, v_z, ω_x, ω_y, ω_z]
        (linear velocity first, angular velocity second).
        When objects_b and htms_b are omitted, both entries contain the
        total derivative with respect to the shared poses.
    """

    groups_a, groups_b, shape, device, dtype, shared_poses = _holder_geometry_batches(
        objects_a, objects_b, htms_a, htms_b, device, local_cache, is_conservative
    )
    dist = torch.empty(shape, dtype=dtype, device=device)
    grad_a = torch.zeros((shape[0], 6), dtype=dtype, device=device)
    grad_b = torch.zeros((shape[1], 6), dtype=dtype, device=device)
    generators = se3_generators(dtype=torch.float64, device=device)

    for indices_a, v_a, e_a, n_a in groups_a:
        rows = torch.as_tensor(indices_a, device=device)
        directions_a = torch.cat((e_a, -n_a), dim=1).double()
        for indices_b, v_b, e_b, n_b in groups_b:
            cols = torch.as_tensor(indices_b, device=device)
            directions_b = torch.cat((e_b, n_b), dim=1).double()
            block, weights = holder_distance_with_grad(
                v_a, e_a, n_a, v_b, e_b, n_b, gamma, eps, reduce_fn=reduce_fn
            )
            dist[rows[:, None], cols[None, :]] = block.to(dtype)
            for i, row in enumerate(indices_a):
                for j, col in enumerate(indices_b):
                    derivatives = pnv_grad_SE3(
                        directions_a[i], v_a[i], directions_b[j], v_b[j], generators
                    )
                    edges_a, faces_a = derivatives["nA_grad_HA"].split(
                        (e_a.shape[1], n_a.shape[1]), dim=0
                    )
                    edges_b, faces_b = derivatives["nB_grad_HA"].split(
                        (e_b.shape[1], n_b.shape[1]), dim=0
                    )
                    # Match the order in _projected_differences.
                    jacobian_a = torch.cat((edges_a, edges_b, -edges_a, -edges_b, faces_a, faces_b))
                    pair_weights = weights[i, j].reshape(jacobian_a.shape[:-1])
                    contribution = torch.einsum("dab,dabk->k", pair_weights, jacobian_a)
                    grad_a[row] += contribution
                    # A common left perturbation leaves the distance invariant.
                    grad_b[col] -= contribution

    if shared_poses:
        grad_a = grad_b = grad_a + grad_b
    return dist, {"grad_HA": grad_a, "grad_HB": grad_b}
