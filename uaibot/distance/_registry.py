"""Distance-method registry and the pairwise dispatch entry point."""

_REGISTRY = {}


def register_distance(method_cls):
    """Register the implementation of a distance method; usable as decorator.

    The implementation is called as ``impl(obj_a, obj_b, method)`` and returns
    the result structure of that method.
    """
    if not isinstance(method_cls, type):
        raise TypeError("register_distance expects a method class")

    def register(impl):
        _REGISTRY[method_cls] = impl
        return impl

    return register


def compute_dist(obj_a, obj_b, method=None):
    """Compute the distance between two objects with the given method.

    Parameters
    ----------
    obj_a, obj_b : objects supported by the selected method.
    method : a distance-method instance (e.g. GJK(), GAP(h=0.1, eps=0.02)).
        If None, GJK() is used.

    Returns
    -------
    The result structure of the selected method (e.g. GJKResult).
    """
    if method is None:
        from .gjk import GJK

        method = GJK()
    impl = _REGISTRY.get(type(method))
    if impl is None:
        raise TypeError(f"Unknown distance method: {type(method).__name__}")
    return impl(obj_a, obj_b, method)
