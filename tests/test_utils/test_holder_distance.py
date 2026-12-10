import numpy as np
import pytest
from scipy.spatial import ConvexHull

from uaibot import Ball, Box, ConvexPolytope, Cylinder, Robot
from uaibot.robot.links import Link
from uaibot.utils import _backends, compute_dist, holder_distance, rotx, roty, rotz, trn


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
    p_a, p_b, distance, history = a.compute_dist(
        b, p_init=[0, 0, 0], distance="euclidean", mode="python"
    )
    assert p_a.shape == p_b.shape == (3, 1)
    assert distance == pytest.approx(np.linalg.norm(p_a - p_b))
    assert distance > 0
    assert history


def test_explicit_gdf_and_legacy_smoothing():
    pytest.importorskip("uaibot_cpp_bind")
    a, b = Box(), Box(htm=trn([2, 0, 0]))
    euclidean = a.compute_dist(b, distance="euclidean", mode="cpp")
    gdf = a.compute_dist(b, distance="gdf", mode="cpp")
    legacy = compute_dist(a, b, h=0.01, eps=0.01, mode="c++")

    assert euclidean[2] == pytest.approx(1.0)
    assert gdf[2] == pytest.approx(legacy[2])
    assert gdf[2] < euclidean[2]
    with pytest.raises(ValueError, match="requires h=eps=0"):
        a.compute_dist(b, distance="euclidean", h=0.01)
    with pytest.raises(NotImplementedError, match="GDF requires"):
        a.compute_dist(b, distance="gdf", mode="python")


@pytest.mark.parametrize("mode", ["cpp", "torch"])
@pytest.mark.parametrize("conservative, expected", [
    (True, 0.4596574902534485),
    (False, 0.7860056757926941),
])
def test_holder_preserves_original_cpp_box_distances(mode, conservative, expected):
    # Reference values from the unmodified C++ distance_box2box at c398924.
    options = _backend_options(mode)
    a, b = Box(), Box(htm=trn([2, 0, 0]))
    distance, gradients = compute_dist(
        a, b, distance="hdsdf", is_conservative=conservative, **options
    )

    assert distance.shape == (1, 1)
    assert float(distance[0, 0]) == pytest.approx(expected, abs=5e-7)
    assert gradients["grad_HA"].shape == gradients["grad_HB"].shape == (1, 6)
    only, skipped = a.holder_distance(
        b, is_conservative=conservative, skip_gradient=True, **options
    )
    np.testing.assert_allclose(only, distance, atol=5e-7, rtol=0)
    assert skipped is None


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
    native_d, native_g = holder_distance(batch_a, batch_b, mode="cpp", **options)
    torch_d, torch_g = holder_distance(batch_a, batch_b, device="cpu", **options)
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
    _, gradients = a.holder_distance(b, **options)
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
            upper, _ = a.holder_distance(b, skip_gradient=True, **options)
            obj.set_ani_frame(perturb(-step))
            lower, _ = a.holder_distance(b, skip_gradient=True, **options)
            obj.set_ani_frame(pose)
            numeric.append(float((upper[0, 0] - lower[0, 0]) / (2 * step)))

        np.testing.assert_allclose(gradients[name][0], numeric, atol=1e-4, rtol=0)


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
        args = dict(is_conservative=is_conservative, **options)
        reference_d, reference_g = a.holder_distance(b, **args)
        for left, right in ((a, poly_b), (poly_a, b), (poly_a, poly_b)):
            distance, gradients = left.holder_distance(right, **args)
            np.testing.assert_allclose(distance, reference_d, atol=1e-6, rtol=0)
            for name in gradients:
                np.testing.assert_allclose(
                    gradients[name], reference_g[name], atol=1e-5, rtol=0
                )


@pytest.mark.parametrize("mode", ["cpp", "torch"])
def test_holder_self_comparison_accumulates_both_pose_roles(mode):
    options = _backend_options(mode)
    objects = _boxes()
    distance, gradients = holder_distance(objects, **options)
    expected_d, independent = holder_distance(objects, objects, **options)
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
        distance, gradients = a.holder_distance(b, gamma=0.5, epsilon=1e-3)
    assert isinstance(distance, torch.Tensor)
    assert distance.item() == 0
    for gradient in gradients.values():
        assert torch.count_nonzero(gradient).item() == 0
    with pytest.raises(ImportError, match="C\\+\\+ extension missing"):
        a.holder_distance(b, mode="cpp")


def test_robot_holder_methods_return_joint_space_structures():
    pytest.importorskip("uaibot_cpp_bind")
    links = [Link(i, 0, 0, 0, 1.0, 0, []) for i in range(3)]
    for link in links:
        link.attach_col_object(Box(), np.eye(4))
    robot = Robot("holder_regression", links)
    obstacle = Box(htm=trn([5, 0.3, 0]))
    external = robot.holder_distance(obstacle, gamma=2)
    internal = robot.holder_distance_auto(gamma=2)
    assert external.no_items == 3
    assert internal.no_items == 1
    assert external.jac_dist_mat.shape == (3, 3)
    assert internal.jac_dist_mat.shape == (1, 3)
    assert not hasattr(robot, "signed_distance")


def test_holder_cuda_results_stay_on_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    a, b = _boxes()
    cuda_d, cuda_g = a.holder_distance(b, device="cuda")
    cpu_d, cpu_g = a.holder_distance(b, device="cpu")
    assert cuda_d.is_cuda
    torch.testing.assert_close(cuda_d.cpu(), cpu_d, atol=1e-6, rtol=0)
    for name in cuda_g:
        assert cuda_g[name].is_cuda
        torch.testing.assert_close(cuda_g[name].cpu(), cpu_g[name], atol=1e-5, rtol=0)
