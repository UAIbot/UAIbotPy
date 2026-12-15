"""Beker et al. smooth distance between PointClouds with normals."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import uaibot as ub
from uaibot.distance import GJK, Beker, BekerResult, compute_dist

torch = pytest.importorskip("torch")
from test_hnesdf import box_cloud, cloud, moved  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def numpy_beker(points_a, normals_a, points_b, normals_b, h):
    """Eqs. (8), (9) and Section III-B.3 with epsilon1 = 2 h^2, epsilon2 = h."""
    def ssdf(query, points, normals):
        offset = query[:, None, :] - points[None]
        logits = -np.sum(offset ** 2, axis=-1) / (2 * h ** 2)
        w = np.exp(logits - logits.max(axis=-1, keepdims=True))
        w /= w.sum(axis=-1, keepdims=True)
        return np.sum(w * np.sum(offset * normals, axis=-1), axis=-1)

    field = np.concatenate((ssdf(points_a, points_b, normals_b),
                            ssdf(points_b, points_a, normals_a)))
    w = np.exp(-(field - field.min()) / h)
    return np.sum(w * field) / w.sum()


def test_matches_paper_formula(device):
    a = box_cloud([0, 0, 0])
    b = moved(box_cloud([0, 0, 0], size=(0.3, 0.5, 0.4)), [0.2, -0.1, 0.3], [0.8, 0.2, 0.1])
    res = compute_dist(a, b, Beker(h=0.08, device=device, dtype="float64", compute_gradient=False))
    expected = numpy_beker(a.points.T, a.normals.T, b.points.T, b.normals.T, 0.08)
    assert res.distance == pytest.approx(expected, abs=1e-10)


def test_symmetric():
    a, b = box_cloud([0, 0, 0]), box_cloud([1, 0.1, 0], size=(0.2, 0.3, 0.2))
    method = Beker(dtype="float64", compute_gradient=False)
    assert compute_dist(a, b, method).distance == pytest.approx(
        compute_dist(b, a, method).distance, abs=1e-12)


def test_ignores_area_weights():
    base = box_cloud([0, 0, 0])
    points, normals = base.points, base.normals
    a = ub.PointCloud(points=points, normals=normals)
    a_weighted = ub.PointCloud(points=points, normals=normals,
                               weights=np.random.default_rng(0).uniform(0.5, 2, points.shape[1]))
    b = box_cloud([1, 0, 0])
    method = Beker(dtype="float64", compute_gradient=False)
    assert compute_dist(a, b, method).distance == compute_dist(a_weighted, b, method).distance


@pytest.mark.parametrize("gap", [0.5, 0.25])
def test_sign_and_euclidean_agreement(gap):
    size = (0.6, 0.4, 0.5)
    a = box_cloud([0, 0, 0], size, spacing=0.02)
    b = box_cloud([size[0] + gap, 0, 0], size, spacing=0.02)
    d = compute_dist(a, b, Beker(h=0.03, dtype="float64", compute_gradient=False)).distance
    euclid = compute_dist(ub.Box(width=0.6, depth=0.4, height=0.5),
                          ub.Box(htm=ub.Utils.trn([size[0] + gap, 0, 0]),
                                 width=0.6, depth=0.4, height=0.5), GJK()).distance
    assert d > 0
    assert d == pytest.approx(euclid, abs=0.03)


def test_overlap_is_negative():
    a, b = box_cloud([0, 0, 0]), box_cloud([0.3, 0, 0])
    assert compute_dist(a, b, Beker(h=0.05, compute_gradient=False)).distance < 0


def test_gradients_finite_differences(device):
    a = box_cloud([0, 0, 0])
    b = moved(box_cloud([0, 0, 0], size=(0.3, 0.5, 0.4)), [0.2, -0.1, 0.3], [0.8, 0.2, 0.1])
    res = compute_dist(a, b, Beker(h=0.08, device=device, dtype="float64"))
    assert isinstance(res, BekerResult)
    assert res.grad_a.shape == res.grad_b.shape == (6,)

    no_grad = Beker(h=0.08, device=device, dtype="float64", compute_gradient=False)
    step = 1e-5

    def fd(target):
        expected = []
        for xi in np.eye(6):
            values = []
            for sign in (1, -1):
                rotation = Rotation.from_rotvec(sign * step * xi[3:]).as_matrix()
                pc = cloud(target.points.T @ rotation.T + sign * step * xi[:3],
                           target.normals.T @ rotation.T, target.weights)
                pair = (pc, b) if target is a else (a, pc)
                values.append(compute_dist(*pair, no_grad).distance)
            expected.append((values[0] - values[1]) / (2 * step))
        return expected

    np.testing.assert_allclose(res.grad_a, fd(a), atol=1e-6)
    np.testing.assert_allclose(res.grad_b, fd(b), atol=1e-6)
    np.testing.assert_allclose(res.grad_a, -res.grad_b, atol=1e-9)


def test_without_gradient():
    d, grad_a, grad_b = compute_dist(box_cloud([0, 0, 0]), box_cloud([1, 0, 0]),
                                     Beker(compute_gradient=False))
    assert isinstance(d, float) and grad_a is None and grad_b is None


def test_invalid():
    with_normals = box_cloud([0, 0, 0])
    with pytest.raises(TypeError):
        compute_dist(with_normals, ub.PointCloud(points=with_normals.points), Beker())
    with pytest.raises(TypeError):
        compute_dist(ub.Box(), with_normals, Beker())
    for kwargs in (dict(h=0), dict(h=-1), dict(dtype="float16"), dict(compute_gradient=1)):
        with pytest.raises(ValueError):
            Beker(**kwargs)
