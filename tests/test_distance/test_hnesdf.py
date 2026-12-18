"""h-NESDF between PointClouds with normals (pairwise compute_dist)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import uaibot as ub
from uaibot.distance import GJK, HNESDF, HNESDFResult, compute_dist

torch = pytest.importorskip("torch")
from uaibot.gpu import hnesdf as kernel  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def box_surface(center, size, spacing):
    """Cell-centered samples on a box surface: points, outward normals and areas."""
    center, half = np.asarray(center, float), np.asarray(size, float) / 2
    points, normals, areas = [], [], []
    for axis in range(3):
        tangents = [k for k in range(3) if k != axis]
        counts = np.ceil(2 * half[tangents] / spacing).astype(int)
        grids = [(np.arange(n) + 0.5) * (2 * half[k] / n) - half[k]
                 for k, n in zip(tangents, counts)]
        grid = np.stack(np.meshgrid(*grids, indexing="ij"), -1).reshape(-1, 2)
        cell = np.prod(2 * half[tangents] / counts)
        for side in (-1, 1):
            local = np.zeros((len(grid), 3))
            local[:, tangents] = grid
            local[:, axis] = side * half[axis]
            normal = np.zeros(3)
            normal[axis] = side
            points.append(local + center)
            normals.append(np.tile(normal, (len(grid), 1)))
            areas.append(np.full(len(grid), cell))
    return np.concatenate(points), np.concatenate(normals), np.concatenate(areas)


def cloud(points, normals, weights):
    return ub.PointCloud(points=points.T, normals=normals.T, weights=weights)


def box_cloud(center, size=(0.6, 0.4, 0.5), spacing=0.05):
    return cloud(*box_surface(center, size, spacing))


def moved(pc, rotvec, translation):
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    return cloud(pc.points.T @ rotation.T + translation, pc.normals.T @ rotation.T, pc.weights)


def numpy_esdf(query, points, normals, weights, h):
    offset = np.asarray(query)[..., None, :] - points
    logits = np.log(weights) - np.sum(offset ** 2, axis=-1) / (2 * h ** 2)
    w = np.exp(logits - logits.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return np.sum(w * np.sum(offset * normals, axis=-1), axis=-1)


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def test_matches_paper_definition(device):
    """Equations (6) and (13) evaluated independently in NumPy."""
    a, b = box_cloud([0, 0, 0]), box_cloud([0.9, 0.1, 0.05], size=(0.3, 0.5, 0.4))
    h = 0.08
    res = compute_dist(a, b, HNESDF(h=h, device=device, dtype="float64", compute_gradient=False))
    minimum = a._surface_cache.derived[("hnesdf_minimum", h)].value
    surf_a = (a.points.T, a.normals.T, a.weights)
    points, normals, areas = b.points.T, b.normals.T, b.weights
    distances = numpy_esdf(points, *surf_a, h)
    energies = 0.5 * (distances - minimum) ** 2 - 0.5 * minimum ** 2
    step = 1e-6
    dgrad = np.column_stack([
        (numpy_esdf(points + step * e, *surf_a, h) - numpy_esdf(points - step * e, *surf_a, h))
        / (2 * step) for e in np.eye(3)])
    grad = (distances - minimum)[:, None] * dgrad
    logits = np.log(areas) - energies / h ** 2
    weights = np.exp(logits - logits.max())
    expected = minimum - np.sum(weights * np.sum(normals * grad, axis=1)) / weights.sum()
    assert res.distance == pytest.approx(expected, abs=2e-8)


def test_minimum_is_inside(device):
    a = box_cloud([0.3, -0.2, 0.1])
    compute_dist(a, box_cloud([2, 0, 0]), HNESDF(device=device, compute_gradient=False))
    estimate = a._surface_cache.derived[("hnesdf_minimum", 0.1)]
    # Deepest point of a 0.6 x 0.4 x 0.5 box: about -0.2 (smoothing shifts it a little).
    assert -0.25 < estimate.value < -0.12
    np.testing.assert_allclose(estimate.point, [0.3, -0.2, 0.1], atol=0.05)


@pytest.mark.parametrize("gap", [0.5, 0.25])
def test_sign_and_euclidean_agreement(gap):
    """Separated: positive and close to the Euclidean distance for small h."""
    size = (0.6, 0.4, 0.5)
    a = box_cloud([0, 0, 0], size, spacing=0.02)
    b = box_cloud([size[0] + gap, 0, 0], size, spacing=0.02)
    d = compute_dist(a, b, HNESDF(h=0.03, dtype="float64", compute_gradient=False)).distance
    euclid = compute_dist(ub.Box(width=0.6, depth=0.4, height=0.5),
                          ub.Box(htm=ub.Utils.trn([size[0] + gap, 0, 0]),
                                 width=0.6, depth=0.4, height=0.5), GJK()).distance
    assert d > 0
    assert d == pytest.approx(euclid, abs=0.03)


def test_overlap_is_negative():
    a, b = box_cloud([0, 0, 0]), box_cloud([0.3, 0, 0])
    assert compute_dist(a, b, HNESDF(h=0.05, compute_gradient=False)).distance < 0


def test_gradients_finite_differences(device):
    a = box_cloud([0, 0, 0])
    b = moved(box_cloud([0, 0, 0], size=(0.3, 0.5, 0.4)), [0.2, -0.1, 0.3], [0.8, 0.2, 0.1])
    method = HNESDF(h=0.08, device=device, dtype="float64")
    res = compute_dist(a, b, method)
    assert isinstance(res, HNESDFResult)
    assert res.grad_a.shape == res.grad_b.shape == (6,)

    # grad_b: left perturbation exp(t xi) applied to every point/normal of B.
    no_grad = HNESDF(h=0.08, device=device, dtype="float64", compute_gradient=False)
    step, expected = 1e-5, []
    for xi in np.eye(6):
        values = []
        for sign in (1, -1):
            rotation = Rotation.from_rotvec(sign * step * xi[3:]).as_matrix()
            moved_b = cloud(b.points.T @ rotation.T + sign * step * xi[:3],
                            b.normals.T @ rotation.T, b.weights)
            values.append(compute_dist(a, moved_b, no_grad).distance)
        expected.append((values[0] - values[1]) / (2 * step))
    np.testing.assert_allclose(res.grad_b, expected, atol=1e-6)
    # A common rigid motion keeps the distance: grad_a = -grad_b.
    np.testing.assert_allclose(res.grad_a, -res.grad_b, atol=1e-9)


def test_without_gradient_and_cache_reuse(monkeypatch):
    a, b = box_cloud([0, 0, 0]), box_cloud([1, 0, 0])
    first = compute_dist(a, b, HNESDF(dtype="float64"))

    def forbidden(*args, **kwargs):
        raise AssertionError("The minimum must be cached per object and h.")

    monkeypatch.setattr(kernel, "estimate_minimum", forbidden)
    d, grad_a, grad_b = compute_dist(a, b, HNESDF(dtype="float64", compute_gradient=False))
    assert isinstance(d, float) and grad_a is None and grad_b is None
    assert d == pytest.approx(first.distance, abs=1e-12)


def test_directed():
    a, b = box_cloud([0, 0, 0]), box_cloud([1, 0, 0], size=(0.2, 0.2, 0.2))
    ab = compute_dist(a, b, HNESDF(compute_gradient=False)).distance
    ba = compute_dist(b, a, HNESDF(compute_gradient=False)).distance
    assert ab != pytest.approx(ba, abs=1e-6)


def test_invalid():
    with_normals = box_cloud([0, 0, 0])
    without = ub.PointCloud(points=with_normals.points)
    with pytest.raises(TypeError):
        compute_dist(with_normals, without, HNESDF())
    with pytest.raises(TypeError):
        compute_dist(ub.Box(), with_normals, HNESDF())
    for kwargs in (dict(h=0), dict(h=-1), dict(dtype="float16"), dict(compute_gradient=1)):
        with pytest.raises(ValueError):
            HNESDF(**kwargs)


def test_pointcloud_normals_and_weights():
    points = np.array([[0, 1, 2], [0, 0, 0], [0, 0, 0.]])
    pc = ub.PointCloud(points=points, normals=[[2, 0, 0], [0, 3, 0], [0, 0, 1]])
    np.testing.assert_allclose(np.linalg.norm(pc.normals, axis=0), 1)
    np.testing.assert_allclose(pc.weights, 1)
    copy = pc.copy()
    np.testing.assert_allclose(copy.normals, pc.normals)
    np.testing.assert_allclose(copy.weights, pc.weights)
    assert ub.PointCloud(points=points).normals is None
    with pytest.raises(Exception):
        ub.PointCloud(points=points, weights=[1, 1, 1])
    with pytest.raises(Exception):
        ub.PointCloud(points=points, normals=np.ones((3, 2)))
    with pytest.raises(Exception):
        ub.PointCloud(points=points, normals=np.zeros((3, 3)))
    with pytest.raises(Exception):
        ub.PointCloud(points=points, normals=np.ones((3, 3)), weights=[1, 0, 1])
