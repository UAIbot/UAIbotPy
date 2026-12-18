"""Box oriented surface (surface_spacing) for HNESDF and Beker."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import uaibot as ub
from uaibot.distance import GJK, HNESDF, Holder, Beker, compute_dist

torch = pytest.importorskip("torch")
from test_hnesdf import box_surface, cloud  # noqa: E402
from uaibot.gpu import hnesdf as kernel  # noqa: E402

METHODS = [HNESDF, Beker]
SIZE = (0.6, 0.4, 0.5)


def pose(rotvec, translation):
    htm = np.identity(4)
    htm[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    htm[:3, 3] = translation
    return np.matrix(htm)


def box(htm=np.identity(4), size=SIZE, spacing=0.05):
    return ub.Box(htm=htm, width=size[0], depth=size[1], height=size[2], surface_spacing=spacing)


def world_cloud(b):
    """The box samples moved to the world by its current htm, as a PointCloud."""
    points, normals, weights, _ = b._oriented_surface()
    htm = np.asarray(b.htm)
    return cloud(points @ htm[:3, :3].T + htm[:3, 3], normals @ htm[:3, :3].T, weights)


def faces(points, normals):
    """Samples grouped by face: {(axis, side): points}."""
    groups = {}
    for p, n in zip(points, normals):
        axis = int(np.argmax(np.abs(n)))
        groups.setdefault((axis, int(np.sign(n[axis]))), []).append(p)
    return {k: np.array(v) for k, v in groups.items()}


# ----------------------------------------------------------------------------
# surface_spacing = None (default)
# ----------------------------------------------------------------------------

def test_default_builds_no_surface():
    a, b = ub.Box(), ub.Box(htm=ub.Utils.trn([2, 0, 0]))
    assert a.surface_spacing is None
    compute_dist(a, b, GJK())
    compute_dist(a, b, Holder())
    assert a._surface_cache is None and b._surface_cache is None


@pytest.mark.parametrize("method", METHODS)
def test_default_rejected_by_surface_distances(method):
    a, b = ub.Box(), box(ub.Utils.trn([2, 0, 0]))
    for pair in ((a, b), (b, a)):
        with pytest.raises(TypeError, match="surface_spacing"):
            compute_dist(*pair, method())
    assert a._surface_cache is None


@pytest.mark.parametrize("spacing", [0, -0.1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_spacing(spacing):
    with pytest.raises(Exception, match="surface_spacing"):
        ub.Box(surface_spacing=spacing)


def test_copy_keeps_spacing_but_not_cache():
    a = box(pose([0.1, 0.2, 0.3], [1, 2, 3]), spacing=0.07)
    compute_dist(a, box(ub.Utils.trn([5, 0, 0])), Beker())
    copy = a.copy()
    assert copy.surface_spacing == 0.07 and copy._surface_cache is None
    for x, y in zip(copy._oriented_surface(), a._oriented_surface()):
        np.testing.assert_array_equal(x, y)


# ----------------------------------------------------------------------------
# Sampling geometry
# ----------------------------------------------------------------------------

GEOMETRIES = [
    (SIZE, 0.05),          # divisible sides
    (SIZE, 0.07),          # non-divisible sides
    ((0.6, 0.03, 0.5), 0.05),  # one side smaller than the spacing
    ((1.0, 1.0, 1.0), 2.0),    # spacing larger than every side
]


@pytest.mark.parametrize("size,spacing", GEOMETRIES)
def test_samples_cover_the_surface(size, spacing):
    points, normals, weights, centers = box(size=size, spacing=spacing)._oriented_surface()
    half = np.array(size) / 2
    w, d, h = size

    # Quadrature weights integrate the area exactly.
    assert weights.sum() == pytest.approx(2 * (w * d + w * h + d * h), rel=1e-12)
    assert np.all(weights > 0)
    np.testing.assert_array_equal(centers, np.zeros((1, 3)))
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1)

    for (axis, side), pts in faces(points, normals).items():
        # On the face, outward normal.
        np.testing.assert_allclose(pts[:, axis], side * half[axis])
        tangents = [k for k in range(3) if k != axis]
        for k in tangents:
            coords = np.unique(np.round(pts[:, k], 12))
            n = int(np.ceil(2 * half[k] / spacing))
            assert len(coords) == n
            step = 2 * half[k] / n
            assert step <= spacing + 1e-12
            # Cell centers: equally spaced, half a step away from the edges.
            np.testing.assert_allclose(np.diff(coords), step)
            np.testing.assert_allclose(coords[0], -half[k] + step / 2)
            np.testing.assert_allclose(coords[-1], half[k] - step / 2)
        assert len(pts) == np.prod([len(np.unique(np.round(pts[:, k], 12))) for k in tangents])
    assert set(faces(points, normals)) == {(a, s) for a in range(3) for s in (-1, 1)}


def test_matches_reference_sampler():
    """Same samples as the box_surface helper used by the PointCloud tests."""
    points, normals, weights, _ = box(size=SIZE, spacing=0.05)._oriented_surface()
    ref = box_surface([0, 0, 0], SIZE, 0.05)
    ours = np.column_stack((points, normals, weights))
    theirs = np.column_stack(ref)
    order = lambda x: x[np.lexsort(np.round(x, 12).T[::-1])]
    np.testing.assert_allclose(order(ours), order(theirs), atol=1e-15)


def test_samples_are_in_the_box_frame():
    still = box()._oriented_surface()
    moved = box(pose([0.4, -0.3, 1.2], [3, -2, 1]))._oriented_surface()
    for x, y in zip(still, moved):
        np.testing.assert_array_equal(x, y)


# ----------------------------------------------------------------------------
# Distances with a posed Box
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_box_equals_its_samples_in_world(method):
    """A posed Box gives the distance and gradients of its world-frame samples."""
    a = box(pose([0.3, -0.2, 0.5], [0.2, -0.1, 0.4]))
    b = box(pose([-0.4, 0.1, 0.2], [1.1, 0.3, 0.2]), size=(0.3, 0.5, 0.4), spacing=0.04)
    m = method(h=0.08, dtype="float64")
    for x, y in ((a, b), (b, a)):
        res = compute_dist(x, y, m)
        ref = compute_dist(world_cloud(x), world_cloud(y), m)
        assert res.distance == pytest.approx(ref.distance, abs=1e-10)
        np.testing.assert_allclose(res.grad_a, ref.grad_a, atol=1e-9)
        np.testing.assert_allclose(res.grad_b, ref.grad_b, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_moving_reuses_the_surface(method, monkeypatch):
    """A rigid motion changes only the pose: no new samples, no new minimum."""
    a, b = box(), box(ub.Utils.trn([1.5, 0, 0]))
    built, minima = [], []
    original_surface = ub.Box._oriented_surface
    original_minimum = kernel.estimate_minimum
    monkeypatch.setattr(ub.Box, "_oriented_surface",
                        lambda self: built.append(self) or original_surface(self))
    monkeypatch.setattr(kernel, "estimate_minimum",
                        lambda *args: minima.append(args[1]) or original_minimum(*args))
    m = method(dtype="float64", compute_gradient=False)
    first = compute_dist(a, b, m).distance
    cache = a._surface_cache
    distances = [first]
    for k in range(1, 5):
        a.set_ani_frame(pose([0.1 * k, 0.2, -0.1 * k], [0.05 * k, 0.1, 0]))
        distances.append(compute_dist(a, b, m).distance)
    assert a._surface_cache is cache
    assert len(built) == 2  # one per box
    assert len(minima) == (1 if method is HNESDF else 0)
    assert len(set(distances)) == len(distances)  # the pose is really used


@pytest.mark.parametrize("method", METHODS)
def test_gradients_finite_differences(method):
    """grad_a and grad_b against H <- exp(t xi) H, xi = [v, w] in the world frame."""
    a = box(pose([0.2, 0.1, -0.3], [0.1, 0.0, 0.2]))
    b = box(pose([-0.3, 0.2, 0.1], [0.95, 0.2, 0.1]), size=(0.3, 0.5, 0.4))
    m = method(h=0.08, dtype="float64")
    res = compute_dist(a, b, m)
    no_grad = method(h=0.08, dtype="float64", compute_gradient=False)
    step = 1e-5

    def fd(target):
        start = target.htm
        expected = []
        for xi in np.eye(6):
            values = []
            for sign in (1, -1):
                target.set_ani_frame(pose(sign * step * xi[3:], sign * step * xi[:3]) * start)
                values.append(compute_dist(a, b, no_grad).distance)
            expected.append((values[0] - values[1]) / (2 * step))
        target.set_ani_frame(start)
        return expected

    np.testing.assert_allclose(res.grad_a, fd(a), atol=1e-6)
    np.testing.assert_allclose(res.grad_b, fd(b), atol=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_common_rigid_motion_invariance(method):
    a = box(pose([0.2, 0.1, -0.3], [0.1, 0.0, 0.2]))
    b = box(pose([-0.3, 0.2, 0.1], [0.95, 0.2, 0.1]), size=(0.3, 0.5, 0.4))
    m = method(h=0.08, dtype="float64")
    before = compute_dist(a, b, m)
    motion = pose([1.0, -0.5, 2.0], [3.0, -1.0, 0.5])
    a.set_ani_frame(motion * a.htm)
    b.set_ani_frame(motion * b.htm)
    after = compute_dist(a, b, m)
    assert after.distance == pytest.approx(before.distance, abs=1e-10)
    np.testing.assert_allclose(after.grad_a, -after.grad_b, atol=1e-9)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("gap", [0.5, 0.25])
def test_agrees_with_gjk_for_small_h(method, gap):
    """Face contact (A rotated about the separation axis keeps the faces parallel).

    Edge and vertex contacts have a larger O(h) smoothing bias, so they are not
    compared with a fixed tolerance here.
    """
    rotation = [0.3, 0.0, 0.0]
    a = box(pose(rotation, [0, 0, 0]), spacing=0.02)
    b = box(pose([0, 0, 0], [0.75 + gap, 0, 0]), spacing=0.02)
    d = compute_dist(a, b, method(h=0.03, dtype="float64", compute_gradient=False)).distance
    euclid = compute_dist(a, b, GJK()).distance
    assert d > 0
    assert d == pytest.approx(euclid, abs=0.03)


def test_hnesdf_minimum_is_pose_independent():
    """The minimum lives in the box frame: deepest point at the local origin."""
    a = box(pose([0.5, -0.4, 0.3], [2.0, 1.0, -1.0]))
    compute_dist(a, box(ub.Utils.trn([9, 0, 0])), HNESDF(compute_gradient=False))
    estimate = a._surface_cache.derived[("hnesdf_minimum", 0.1)]
    assert -0.25 < estimate.value < -0.12
    np.testing.assert_allclose(estimate.point, [0, 0, 0], atol=0.05)
