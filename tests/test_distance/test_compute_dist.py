import numpy as np
import pytest

import uaibot as ub
from uaibot.distance import (
    GAP,
    GJK,
    GAPResult,
    GJKResult,
    HNESDF,
    Holder,
    HolderResult,
    compute_dist,
    register_distance,
)


@pytest.fixture
def boxes():
    a = ub.Box(width=1, depth=1, height=1)
    b = ub.Box(htm=ub.Utils.trn([3, 0, 0]), width=1, depth=1, height=1)
    return a, b


def test_default_is_gjk(boxes):
    res = compute_dist(*boxes)
    assert isinstance(res, GJKResult)
    assert res.distance == pytest.approx(2.0, abs=1e-4)


@pytest.mark.parametrize("mode", ["cpp", "python"])
def test_gjk_matches_utils(boxes, mode):
    p_a, p_b, d, hist = compute_dist(*boxes, GJK(mode=mode, tol=1e-6, no_iter_max=2000))
    d_ref = ub.Utils.compute_dist(*boxes, tol=1e-6, no_iter_max=2000, mode=mode)[2]
    assert d == pytest.approx(d_ref, abs=1e-3)
    assert np.linalg.norm(p_a - p_b) == pytest.approx(d, abs=1e-3)


def test_gap_matches_utils(boxes):
    res = compute_dist(*boxes, GAP(h=0.1, eps=0.02, tol=1e-5, no_iter_max=2000))
    assert isinstance(res, GAPResult)
    d_ref = ub.Utils.compute_dist(*boxes, tol=1e-5, no_iter_max=2000, h=0.1, eps=0.02)[2]
    assert res.distance == pytest.approx(d_ref, abs=1e-4)


def test_gap_rejects_zero_smoothing():
    with pytest.raises(ValueError):
        GAP(h=0, eps=0)


def test_invalid_parameters():
    with pytest.raises(ValueError):
        GJK(tol=0)
    with pytest.raises(ValueError):
        GJK(mode="gpu")


def test_todo_methods(boxes):
    with pytest.raises(NotImplementedError):
        compute_dist(*boxes, HNESDF())


def _holder_options(mode):
    pytest.importorskip("uaibot_cpp_bind" if mode == "cpp" else "torch")
    return {"mode": mode, **({"device": "cpu"} if mode == "torch" else {})}


@pytest.mark.parametrize("mode", ["cpp", "torch"])
@pytest.mark.parametrize("conservative", [True, False])
def test_holder_matches_utils(boxes, mode, conservative):
    options = _holder_options(mode)
    res = compute_dist(*boxes, Holder(is_conservative=conservative, **options))
    assert isinstance(res, HolderResult)
    d_ref, g_ref = ub.Utils.holder_distance(*boxes, is_conservative=conservative, **options)
    to_np = lambda x: x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    assert res.distance == pytest.approx(float(to_np(d_ref)[0, 0]), abs=1e-6)
    assert res.grad_a.shape == res.grad_b.shape == (6,)
    np.testing.assert_allclose(res.grad_a, to_np(g_ref["grad_HA"])[0], atol=1e-6)
    np.testing.assert_allclose(res.grad_b, to_np(g_ref["grad_HB"])[0], atol=1e-6)


def test_holder_without_gradient(boxes):
    d, grad_a, grad_b = compute_dist(*boxes, Holder(compute_gradient=False))
    assert isinstance(d, float)
    assert grad_a is None and grad_b is None


def test_holder_invalid(boxes):
    with pytest.raises(ValueError):
        Holder(gamma=0)
    with pytest.raises(ValueError):
        Holder(mode="python")
    with pytest.raises(ValueError):
        Holder(mode="cpp", device="cpu")
    with pytest.raises(TypeError):
        compute_dist(ub.Ball(), boxes[1], Holder())
    with pytest.raises(TypeError):
        compute_dist(list(boxes), boxes[1], Holder())


def test_unknown_method(boxes):
    class Unknown:
        pass

    with pytest.raises(TypeError):
        compute_dist(*boxes, Unknown())


def test_register_new_method(boxes):
    class Constant:
        pass

    @register_distance(Constant)
    def _constant(obj_a, obj_b, method):
        return 42.0

    assert compute_dist(*boxes, Constant()) == 42.0
