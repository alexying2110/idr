"""Rust kernels vs. the readable Python reference implementations."""
import numpy
import pytest

import idr
from idr import _core
from idr.optimization import EM_iteration, EM_iteration_py
from idr.utility import compute_pseudo_value_pair, simulate_values


def py_pairwise(a):
    n = len(a)
    if n < 8:
        r = 0.0
        for x in a:
            r += x
        return r
    if n <= 128:
        r = list(a[:8])
        i = 8
        while i < n - n % 8:
            for j in range(8):
                r[j] += a[i + j]
            i += 8
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
        for x in a[i:]:
            res += x
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return py_pairwise(a[:n2]) + py_pairwise(a[n2:])


def py_legacy_sum(a):
    acc = 0.0
    for s in range(0, len(a), 8192):
        acc += py_pairwise(list(a[s:s + 8192]))
    return acc


@pytest.mark.parametrize("n", [0, 1, 7, 8, 129, 8191, 8192, 8193, 30001])
def test_legacy_sum(n):
    a = numpy.random.default_rng(n).random(n) * 1e3
    assert _core.legacy_sum(a) == py_legacy_sum(a)
    assert _core.pairwise_sum(a) == py_pairwise(list(a))


def test_global_idr_equals_prefix_means():
    rng = numpy.random.default_rng(3)
    local = numpy.clip(rng.random(20000) ** 3, 1e-6, 1)
    local[::7] = 1.0  # ties
    s = numpy.sort(local)
    got = _core.global_idr_sorted(s)
    ranks = numpy.searchsorted(s, s, side="right")
    for i in list(range(0, 20000, 997)) + [19999]:
        assert got[i] == _core.legacy_mean(s[:ranks[i]])


def test_pseudo_values_invert_cdf():
    r = numpy.random.default_rng(1).permutation(500)
    z1, z2 = compute_pseudo_value_pair(r, r[::-1].copy(), 1.5, 1.2, 0.4, EPS=1e-12)
    for k in range(0, 500, 50):
        target = (r[k] + 1) / 501
        assert abs(_core.cdf(z1[k], 1.5, 1.2, 0.4) - target) < 1e-12


def test_rust_em_matches_python_reference():
    numpy.random.seed(0)
    (r1, r2), _ = simulate_values(3000, (2.0, 1.0, 0.8, 0.4))
    z1, z2 = compute_pseudo_value_pair(r1, r2, 0.1, 1.0, 0.5)
    theta0 = numpy.array([0.1, 1.0, 0.2, 0.5])
    a = EM_iteration(z1, z2, theta0, 30, eps=1e-7)
    b = EM_iteration_py(z1, z2, theta0.copy(), 30, eps=1e-7)
    assert numpy.array_equal(a[0], b[0]) and a[1] == b[1] and a[2] == b[2]
