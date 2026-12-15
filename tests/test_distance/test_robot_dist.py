"""Robot distance structures selected by a uaibot.distance method."""

import numpy as np
import pytest

import uaibot as ub
from uaibot.distance import GAP, GJK, HNESDF, Holder, compute_dist
from uaibot.robot.links import Link
from uaibot.utils import trn

pytest.importorskip("uaibot_cpp_bind")


@pytest.fixture
def robot():
    links = [Link(i, 0, 0, 0, 1.0, 0, []) for i in range(3)]
    for link in links:
        link.attach_col_object(ub.Box(width=0.3, depth=0.3, height=0.3), np.eye(4))
    return ub.Robot("box_robot", links)


@pytest.fixture
def obstacle():
    return ub.Box(htm=trn([2.5, 0.3, 0.1]), width=0.4, depth=0.4, height=0.4)


def test_default_is_gjk(robot, obstacle):
    q = np.matrix([0.2, 0.5, -0.4]).T
    default = robot.compute_dist(obstacle, q=q)
    explicit = robot.compute_dist(obstacle, q=q, method=GJK(tol=0.0005))
    np.testing.assert_allclose(np.asarray(default.dist_vect), np.asarray(explicit.dist_vect), atol=1e-5)
    np.testing.assert_allclose(np.asarray(default.jac_dist_mat), np.asarray(explicit.jac_dist_mat), atol=1e-5)
    assert default.no_items == 3
    assert default.jac_dist_mat.shape == (3, 3)


def test_gjk_matches_pairwise_distance(robot, obstacle):
    q = np.matrix([0.2, 0.5, -0.4]).T
    ds = robot.compute_dist(obstacle, q=q)
    _, mth = robot.jac_geo(q, "dh")
    for i in range(3):
        link_box = robot.links[i].col_objects[0][0].copy()
        link_box.set_ani_frame(mth[i] * robot.links[i].col_objects[0][1])
        expected = compute_dist(obstacle, link_box).distance
        assert ds.get_item(i, 0).distance == pytest.approx(expected, abs=1e-3)


def test_gjk_python_matches_cpp(robot, obstacle):
    q = np.matrix([0.2, 0.5, -0.4]).T
    cpp = robot.compute_dist(obstacle, q=q)
    np.random.seed(0)
    py = robot.compute_dist(obstacle, q=q, method=GJK(tol=1e-6, no_iter_max=2000, mode="python"))
    np.testing.assert_allclose(np.asarray(py.dist_vect), np.asarray(cpp.dist_vect), atol=1e-3)


def test_gap_and_holder(robot, obstacle):
    q = np.matrix([0.2, 0.5, -0.4]).T
    gjk = robot.compute_dist(obstacle, q=q)
    gap = robot.compute_dist(obstacle, q=q, method=GAP(h=0.05, eps=0.02))
    holder = robot.compute_dist(obstacle, q=q, method=Holder())
    assert np.all(np.asarray(gap.dist_vect) < np.asarray(gjk.dist_vect))
    assert holder.no_items == 3
    assert robot.compute_dist_auto(q=q, method=GAP(h=0.05, eps=0.02)).no_items == 1
    assert robot.compute_dist_auto(q=q, method=Holder()).no_items == 1


def test_warm_start(robot, obstacle):
    q = np.matrix([0.2, 0.5, -0.4]).T
    method = GAP(h=0.05, eps=0.02)
    first = robot.compute_dist(obstacle, q=q, method=method)
    again = robot.compute_dist(obstacle, q=q, method=method, old_dist_struct=first)
    np.testing.assert_allclose(np.asarray(again.dist_vect), np.asarray(first.dist_vect), atol=1e-4)
    auto = robot.compute_dist_auto(q=q, method=method)
    assert robot.compute_dist_auto(q=q, method=method, old_dist_struct=auto).no_items == 1


def test_invalid(robot, obstacle):
    with pytest.raises(NotImplementedError):
        robot.compute_dist(obstacle, method=HNESDF())
    with pytest.raises(NotImplementedError):
        robot.compute_dist_auto(method=HNESDF())
    with pytest.raises(ValueError):
        robot.compute_dist(obstacle, method=GJK(p_init=[0, 0, 0]))
    with pytest.raises(NotImplementedError):
        robot.compute_dist(obstacle, method=Holder(mode="torch"))
    with pytest.raises(TypeError):
        robot.compute_dist(obstacle, h=0.1)
    assert not hasattr(robot, "holder_distance_auto")


def test_metric_compute_dist(obstacle):
    a = ub.Box()
    assert a.compute_dist(obstacle).distance == pytest.approx(compute_dist(a, obstacle).distance, abs=1e-6)
    res = a.compute_dist(obstacle, GAP(h=0.05, eps=0.02))
    assert res.distance < a.compute_dist(obstacle).distance
    for obj in (ub.Ball(), ub.Cylinder(), ub.ConvexPolytope(), ub.PointCloud(points=np.zeros((3, 4)))):
        assert obj.compute_dist(obstacle).distance > 0
