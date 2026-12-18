import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vmc.estatistica import blocking, resumo_cadeias, tau_integrado  # noqa: E402


def ar1(phi, n, W, rng):
    x = np.zeros((W, n))
    e = rng.normal(size=(W, n))
    x[:, 0] = e[:, 0] / math.sqrt(1 - phi ** 2)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


def test_tau_int_ar1():
    """AR(1): tau_int = (1 + phi) / (2 (1 - phi))."""
    rng = np.random.default_rng(0)
    for phi in (0.0, 0.5, 0.8):
        tau, _ = tau_integrado(ar1(phi, 4000, 64, rng))
        exato = (1 + phi) / (2 * (1 - phi))
        assert abs(tau - exato) / exato < 0.08


def test_blocking_ar1():
    rng = np.random.default_rng(1)
    phi = 0.7
    x = ar1(phi, 2 ** 17, 1, rng)[0]
    var = 1 / (1 - phi ** 2)
    exato = math.sqrt(var * (1 + phi) / (1 - phi) / len(x))
    plat = blocking(x)[3]
    assert abs(plat - exato) / exato < 0.25


def test_resumo_cadeias_consistente():
    rng = np.random.default_rng(2)
    s = ar1(0.6, 1000, 200, rng)
    r = resumo_cadeias(s)
    assert abs(r["erro"] - r["erro_tau"]) / r["erro"] < 0.2
    assert r["ic95"][0] < 0 < r["ic95"][1] or abs(r["media"]) < 4 * r["erro"]
