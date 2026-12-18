"""Oriented-surface cache shared by HNESDF and Beker (uaibot.gpu.surface)."""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from uaibot.distance import HNESDF, Beker, compute_dist

torch = pytest.importorskip("torch")
from test_hnesdf import box_cloud  # noqa: E402
from uaibot.gpu import hnesdf as kernel  # noqa: E402
from uaibot.gpu.surface import SurfaceCache, resolve_device  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
METHODS = [HNESDF, Beker]


def pair():
    return box_cloud([0, 0, 0]), box_cloud([0.9, 0.1, 0.05], size=(0.3, 0.5, 0.4))


def forbid_minimum(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("estimate_minimum must not run here")

    monkeypatch.setattr(kernel, "estimate_minimum", forbidden)


@pytest.mark.parametrize("device", DEVICES)
def test_one_cache_shared_by_both_methods(device):
    """Beker and HNESDF on the same object reuse its cache and its tensors."""
    a, b = pair()
    compute_dist(a, b, Beker(device=device, dtype="float64"))
    cache = a._surface_cache
    assert isinstance(cache, SurfaceCache)
    tensors = dict(cache.tensors)
    compute_dist(a, b, HNESDF(device=device, dtype="float64"))
    assert a._surface_cache is cache
    for key, value in tensors.items():
        assert cache.tensors[key] is value


def test_beker_never_estimates_the_minimum(monkeypatch):
    """The h-NESDF minimum (L-BFGS) is not a cost of the Beker distance."""
    forbid_minimum(monkeypatch)
    a, b = pair()
    compute_dist(a, b, Beker(dtype="float64"))
    assert a._surface_cache.derived == {}


@pytest.mark.parametrize("method", METHODS)
def test_result_independent_of_cache_history(method):
    """Using the other method first on the same objects does not change the result."""
    other = Beker if method is HNESDF else HNESDF
    fresh = compute_dist(*pair(), method(dtype="float64"))
    a, b = pair()
    compute_dist(a, b, other(dtype="float64"))
    compute_dist(b, a, other(dtype="float32"))
    reused = compute_dist(a, b, method(dtype="float64"))
    assert reused.distance == fresh.distance
    np.testing.assert_array_equal(reused.grad_a, fresh.grad_a)
    np.testing.assert_array_equal(reused.grad_b, fresh.grad_b)


def test_minimum_estimated_once_per_h(monkeypatch):
    """One L-BFGS run per (geometry, h), whatever the device and dtype."""
    calls = []
    original = kernel.estimate_minimum
    monkeypatch.setattr(kernel, "estimate_minimum",
                        lambda *args: calls.append(args[1]) or original(*args))
    a, b = pair()
    for device in DEVICES:
        for dtype in ("float32", "float64"):
            for h in (0.05, 0.1):
                compute_dist(a, b, HNESDF(h=h, device=device, dtype=dtype,
                                          compute_gradient=False))
    assert sorted(calls) == [0.05, 0.1]
    # Every copy holds the float64 estimate, rounded to its dtype.
    for h in (0.05, 0.1):
        value = a._surface_cache.derived[("hnesdf_minimum", h)].value
        copies = [v for k, v in a._surface_cache.derived.items()
                  if len(k) == 4 and k[1] == h]
        assert len(copies) == 2 * len(DEVICES)
        for copy in copies:
            assert copy.item() == torch.tensor(value, dtype=copy.dtype).item()


@pytest.mark.parametrize("method", METHODS)
def test_cache_built_in_inference_mode_supports_gradients(method):
    """A first query inside inference_mode must not poison the cached tensors."""
    a, b = pair()
    with torch.inference_mode():
        compute_dist(a, b, method(dtype="float64", compute_gradient=False))
    reused = compute_dist(a, b, method(dtype="float64"))
    fresh = compute_dist(*pair(), method(dtype="float64"))
    np.testing.assert_array_equal(reused.grad_a, fresh.grad_a)
    np.testing.assert_array_equal(reused.grad_b, fresh.grad_b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("method", METHODS)
def test_cuda_aliases_share_tensors(method):
    """'auto', 'cuda' and 'cuda:N' name one device: no duplicated tensors."""
    a, b = pair()
    index = torch.cuda.current_device()
    for device in ("auto", "cuda", f"cuda:{index}"):
        compute_dist(a, b, method(device=device, dtype="float32", compute_gradient=False))
    # HNESDF also keeps float64 tensors: its minimum is always estimated in float64.
    expected = {torch.float32} | ({torch.float64} if method is HNESDF else set())
    keys = list(a._surface_cache.tensors)
    assert {device for device, _ in keys} == {resolve_device("cuda")}
    assert sorted(map(str, (dtype for _, dtype in keys))) == sorted(map(str, expected))


def test_copy_does_not_share_the_cache():
    a, b = pair()
    compute_dist(a, b, Beker())
    assert a._surface_cache is not None
    assert a.copy()._surface_cache is None


def test_empty_surface_rejected():
    with pytest.raises(ValueError):
        SurfaceCache(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros((1, 3)))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kwargs", [
    dict(h=0), dict(h=-0.1), dict(h=float("nan")), dict(h=float("inf")), dict(h=True),
    dict(h="0.1"), dict(compute_gradient=1), dict(compute_gradient=None),
    dict(device=0), dict(device=None), dict(dtype="float16"), dict(dtype=torch.float32),
])
def test_same_validation_for_both_methods(method, kwargs):
    with pytest.raises(ValueError):
        method(**kwargs)


@pytest.mark.parametrize("method", METHODS)
def test_valid_options(method):
    for kwargs in (dict(h=1), dict(h=np.float64(0.2)), dict(dtype=None), dict(device="cpu")):
        method(**kwargs)


def test_beker_does_not_load_the_hnesdf_kernel():
    """Running Beker must not import uaibot.gpu.hnesdf."""
    code = textwrap.dedent("""
        import sys
        import numpy as np
        import uaibot as ub
        from uaibot.distance import Beker, compute_dist
        a = ub.PointCloud(points=np.eye(3), normals=np.eye(3))
        b = ub.PointCloud(points=np.eye(3) + 2, normals=np.eye(3))
        compute_dist(a, b, Beker(device="cpu"))
        assert "uaibot.gpu.beker" in sys.modules
        assert "uaibot.gpu.hnesdf" not in sys.modules, "Beker imported the h-NESDF kernel"
    """)
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
