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


@pytest.mark.parametrize("method", [Holder(), HNESDF()])
def test_todo_methods(boxes, method):
    with pytest.raises(NotImplementedError):
        compute_dist(*boxes, method)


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
