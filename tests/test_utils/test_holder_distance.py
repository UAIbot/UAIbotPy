import numpy as np
import pytest
from scipy.spatial import ConvexHull

from uaibot import Ball, Box, ConvexPolytope, Cylinder, Robot
from uaibot.robot.links import Link
from uaibot.distance import GAP, GJK, Holder, compute_dist
from uaibot.utils import _backends, rotx, roty, rotz, trn
from uaibot.utils.distances import _holder_distance


def _backend_options(mode):
    pytest.importorskip("uaibot_cpp_bind" if mode == "cpp" else "torch")
    return {"mode": mode, **({"device": "cpu"} if mode == "torch" else {})}


def _boxes():
    a = Box(
        htm=trn([0.3, -0.4, 0.2]) @ rotx(0.2),
        width=0.9,
        depth=0.4,
        height=0.45,
    )
    b = Box(
        htm=trn([1.4, 0.6, -0.3]) @ rotz(0.4),
        width=0.3,
        depth=0.45,
        height=0.8,
    )
    return a, b


@pytest.mark.parametrize("shape", [Box, Ball, Cylinder, ConvexPolytope])
def test_explicit_euclidean_uses_python_projection(shape, monkeypatch):
    a, b = shape(), Box(htm=trn([2, 0, 0]))
    project = b.projection

    def python_projection(point, *, mode):
        assert mode == "python"
        return project(point, mode=mode)

    monkeypatch.setattr(b, "projection", python_projection)
    p_a, p_b, distance, history = a.compute_dist(b, GJK(p_init=[0, 0, 0], mode="python"))
    assert p_a.shape == p_b.shape == (3, 1)
    assert distance == pytest.approx(np.linalg.norm(p_a - p_b))
    assert distance > 0
    assert history


def test_euclidean_and_smooth_box_distances():
    pytest.importorskip("uaibot_cpp_bind")
    a, b = Box(), Box(htm=trn([2, 0, 0]))
    euclidean = a.compute_dist(b, GJK(mode="cpp"))
    gap = a.compute_dist(b, GAP(h=0.01, eps=0.01))

    assert euclidean.distance == pytest.approx(1.0)
    assert gap.distance < euclidean.distance
    with pytest.raises(ValueError, match="GAP needs h > 0 or eps > 0"):
        GAP(h=0, eps=0)


@pytest.mark.parametrize("mode", ["cpp", "torch"])
@pytest.mark.parametrize("conservative, expected", [
    (True, 0.4596574902534485),
    (False, 0.7860056757926941),
])
def test_holder_preserves_original_cpp_box_distances(mode, conservative, expected):
    # Reference values from the unmodified C++ distance_box2box at c398924.
    options = _backend_options(mode)
    a, b = Box(), Box(htm=trn([2, 0, 0]))
    res = compute_dist(a, b, Holder(is_conservative=conservative, **options))

    assert res.distance == pytest.approx(expected, abs=5e-7)
    assert res.grad_a.shape == res.grad_b.shape == (6,)
    only = compute_dist(
        a, b, Holder(is_conservative=conservative, compute_gradient=False, **options)
    )
    assert only.distance == pytest.approx(res.distance, abs=5e-7)
    assert only.grad_a is None and only.grad_b is None


@pytest.mark.parametrize("conservative", [True, False])
def test_holder_cpp_and_torch_pose_gradients_agree_for_mixed_batches(conservative):
    _backend_options("cpp")
    _backend_options("torch")
    from uaibot.gpu.distance import holder_distance_objects_with_grad

    a, b = _boxes()
    polytope = ConvexPolytope()
    polytope.set_ani_frame(trn([0.1, -0.3, 0.5]) @ rotz(0.4))
    batch_a, batch_b = [a, polytope], [b, a, polytope]
    options = dict(is_conservative=conservative)
    native_d, native_g = _holder_distance(batch_a, batch_b, mode="cpp", **options)
    torch_d, torch_g = _holder_distance(batch_a, batch_b, device="cpu", **options)
    direct_d, direct_g = holder_distance_objects_with_grad(
        batch_a, batch_b, device="cpu", eps=1e-6, **options
    )

    assert native_d.shape == torch_d.shape == (2, 3)
    assert native_g["grad_HA"].shape == torch_g["grad_HA"].shape == (2, 6)
    assert native_g["grad_HB"].shape == torch_g["grad_HB"].shape == (3, 6)
    np.testing.assert_allclose(native_d, torch_d, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(torch_d, direct_d)
    for key in native_g:
        np.testing.assert_allclose(native_g[key], torch_g[key], atol=1e-5, rtol=0)
        np.testing.assert_array_equal(torch_g[key], direct_g[key])
    np.testing.assert_allclose(
        native_g["grad_HA"].sum(axis=0), -native_g["grad_HB"].sum(axis=0), atol=1e-12
    )


@pytest.mark.parametrize("mode", ["cpp", "torch"])
def test_holder_spatial_pose_gradients_match_finite_differences(mode):
    options = {"is_conservative": False, **_backend_options(mode)}
    a, b = _boxes()
    res = compute_dist(a, b, Holder(**options))
    gradients = {"grad_HA": res.grad_a, "grad_HB": res.grad_b}
    no_grad = Holder(compute_gradient=False, **options)
    step = 1e-3
    rotations = (rotx, roty, rotz)

    for obj, name in ((a, "grad_HA"), (b, "grad_HB")):
        pose = obj.htm
        numeric = []
        for i in range(6):
            def perturb(amount):
                if i < 3:
                    return trn(amount * np.eye(3)[i]) @ pose
                return rotations[i - 3](amount) @ pose

            obj.set_ani_frame(perturb(step))
            upper = compute_dist(a, b, no_grad).distance
            obj.set_ani_frame(perturb(-step))
            lower = compute_dist(a, b, no_grad).distance
            obj.set_ani_frame(pose)
            numeric.append((upper - lower) / (2 * step))

        np.testing.assert_allclose(gradients[name], numeric, atol=1e-4, rtol=0)


@pytest.mark.parametrize("mode", ["cpp", "torch"])
def test_holder_box_and_cuboid_have_matching_pose_gradients(mode):
    options = _backend_options(mode)
    a, b = _boxes()

    def as_polytope(box):
        # ConvexHull describes each rectangular plane with two triangle rows.
        hull = ConvexHull(np.asarray(box.get_vertices(**options)))
        planes = hull.equations
        planes = np.vstack((planes, [1, 0, 0, -10]))
        return ConvexPolytope(htm=box.htm, A=planes[:, :3], b=-planes[:, 3])

    poly_a, poly_b = as_polytope(a), as_polytope(b)
    a_faces, b_faces, edge_dirs = a.get_candidate_normals(
        poly_b, is_conservative=False, **options
    )
    assert np.asarray(a_faces).shape == np.asarray(b_faces).shape == (6, 3)
    assert np.asarray(edge_dirs).shape == (48, 3)

    for is_conservative in (True, False):
        method = Holder(is_conservative=is_conservative, **options)
        reference = compute_dist(a, b, method)
        for left, right in ((a, poly_b), (poly_a, b), (poly_a, poly_b)):
            res = compute_dist(left, right, method)
            assert res.distance == pytest.approx(reference.distance, abs=1e-6)
            np.testing.assert_allclose(res.grad_a, reference.grad_a, atol=1e-5, rtol=0)
            np.testing.assert_allclose(res.grad_b, reference.grad_b, atol=1e-5, rtol=0)


@pytest.mark.parametrize("mode", ["cpp", "torch"])
def test_holder_self_comparison_accumulates_both_pose_roles(mode):
    options = _backend_options(mode)
    objects = _boxes()
    distance, gradients = _holder_distance(objects, **options)
    expected_d, independent = _holder_distance(objects, objects, **options)
    shared = independent["grad_HA"] + independent["grad_HB"]

    np.testing.assert_allclose(distance, expected_d, atol=1e-7)
    for name in gradients:
        np.testing.assert_allclose(gradients[name], shared, atol=1e-7)


def test_holder_auto_fallback_and_touching_gradient(monkeypatch):
    torch = pytest.importorskip("torch")

    def unavailable():
        raise ImportError("C++ extension missing")

    monkeypatch.setattr(_backends, "get_cpp_backend", unavailable)
    a, b = Box(), Box(htm=trn([1, 0, 0]))
    with torch.inference_mode():
        distance, gradients = _holder_distance(a, b, gamma=0.5, epsilon=1e-3)
        res = compute_dist(a, b, Holder(gamma=0.5, epsilon=1e-3))
    assert isinstance(distance, torch.Tensor)
    assert distance.item() == 0
    for gradient in gradients.values():
        assert torch.count_nonzero(gradient).item() == 0
    assert res.distance == 0
    assert np.count_nonzero(res.grad_a) == np.count_nonzero(res.grad_b) == 0
    with pytest.raises(ImportError, match="C\\+\\+ extension missing"):
        compute_dist(a, b, Holder(mode="cpp"))


def test_robot_holder_methods_return_joint_space_structures():
    pytest.importorskip("uaibot_cpp_bind")
    links = [Link(i, 0, 0, 0, 1.0, 0, []) for i in range(3)]
    for link in links:
        link.attach_col_object(Box(), np.eye(4))
    robot = Robot("holder_regression", links)
    obstacle = Box(htm=trn([5, 0.3, 0]))
    external = robot.compute_dist(obstacle, method=Holder(gamma=2))
    internal = robot.compute_dist_auto(method=Holder(gamma=2))
    assert external.no_items == 3
    assert internal.no_items == 1
    assert external.jac_dist_mat.shape == (3, 3)
    assert internal.jac_dist_mat.shape == (1, 3)
    assert not hasattr(robot, "signed_distance")
    assert not hasattr(robot, "holder_distance")


def test_holder_cuda_results_stay_on_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    a, b = _boxes()
    cuda_d, cuda_g = _holder_distance(a, b, device="cuda")
    cpu_d, cpu_g = _holder_distance(a, b, device="cpu")
    assert cuda_d.is_cuda
    torch.testing.assert_close(cuda_d.cpu(), cpu_d, atol=1e-6, rtol=0)
    for name in cuda_g:
        assert cuda_g[name].is_cuda
        torch.testing.assert_close(cuda_g[name].cpu(), cpu_g[name], atol=1e-5, rtol=0)
