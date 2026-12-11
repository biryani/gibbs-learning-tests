import os
import sys

import numpy as np
import pytest

from gibbs_learn import ExactExpectations, SampledExpectations, gibbs_state, hamiltonian_qobj, states
from gibbs_learn.osm import OSM
from gibbs_learn.paulis import encode, geometrically_local

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tfim6():
    n, beta = 6, 0.5
    terms = states.tfim_terms(n, 1.0)
    rho = gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False)
    V = geometrically_local(n, 2)
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(k, 0.0) for k in encode(V).tolist()])
    return rho, V, beta * u


@pytest.mark.parametrize("d", [1, 2, 3])
def test_gradient_matches_finite_differences(tfim6, d):
    rho, V, truth = tfim6
    P = OSM(ExactExpectations(rho), V, d)
    th = truth + 0.1 * np.random.default_rng(d).normal(size=len(V))
    L, g = P.loss_grad(th)
    rng = np.random.default_rng(10 + d)
    for i in rng.choice(len(V), 8, replace=False):
        e = np.zeros(len(V)); e[i] = 1e-6
        fd = (P.loss_grad(th + e)[0] - P.loss_grad(th - e)[0]) / 2e-6
        assert fd == pytest.approx(g[i], rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("d", [1, 2])
def test_matches_old_code(tfim6, d):
    rho, V, truth = tfim6
    sys.path.insert(0, REPO)
    try:
        import osm as old
    finally:
        sys.path.remove(REPO)
    th = truth + 0.05 * np.random.default_rng(0).normal(size=len(V))
    Lo, go = old.OSM(rho, 6, V.astype(np.int64), d).fg(th)
    Ln, gn = OSM(ExactExpectations(rho), V, d).loss_grad(th)
    assert Ln == pytest.approx(Lo, rel=1e-11)
    assert np.allclose(gn, go, atol=1e-10)


def test_lbfgs_converges_toward_truth(tfim6):
    """At beta = 0.5 the error shrinks with depth (Taylor bias), as in the old n = 6 check."""
    rho, V, truth = tfim6
    src = ExactExpectations(rho)
    errs, th = [], None
    for d in (1, 2, 3):
        th, info = OSM(src, V, d).solve(th)
        assert info["grad"] < 1e-6
        errs.append(np.abs(th - truth).max())
    assert errs[2] < errs[1] < errs[0]


def test_sampled_data_runs(tfim6):
    rho, V, truth = tfim6
    S = SampledExpectations(ExactExpectations(rho), 10 ** 6, seed=0)
    th, info = OSM(S, V, 1).solve()
    assert np.isfinite(info["loss"]) and S.distinct_strings_used() > 0
    th_exact, _ = OSM(ExactExpectations(rho), V, 1).solve()
    assert np.abs(th - th_exact).max() < 0.05          # 1e6 shots: small perturbation of the d=1 solution


# ---------------- Chebyshev variant ----------------
from gibbs_learn.osm_cheb import ChebOSM, cheb_coeffs, interval_from  # noqa: E402


def test_cheb_coeffs_interpolate_and_reduce_to_taylor():
    c = cheb_coeffs(4, 3.0)
    xs = np.cos(np.pi * (np.arange(5) + 0.5) / 5) * 3.0          # Chebyshev nodes on [-3, 3]
    assert np.allclose(np.polyval(c[::-1], xs), 1 - np.exp(-xs), atol=1e-12)
    small = cheb_coeffs(3, 1e-3)                                  # tiny interval -> Taylor
    assert np.allclose(small, [0, 1, -0.5, 1 / 6], atol=1e-4)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_cheb_gradient_matches_finite_differences(tfim6, d):
    rho, V, truth = tfim6
    P = ChebOSM(ExactExpectations(rho), V, d, a=4.0)
    th = truth + 0.1 * np.random.default_rng(d).normal(size=len(V))
    L, g = P.loss_grad(th)
    for i in np.random.default_rng(20 + d).choice(len(V), 8, replace=False):
        e = np.zeros(len(V)); e[i] = 1e-6
        fd = (P.loss_grad(th + e)[0] - P.loss_grad(th - e)[0]) / 2e-6
        assert fd == pytest.approx(g[i], rel=1e-5, abs=1e-7)


def test_taylor_default_unchanged_by_coeffs_arg(tfim6):
    rho, V, truth = tfim6
    th = truth + 0.05
    src = ExactExpectations(rho)
    taylor = [0, 1, -0.5]
    assert OSM(src, V, 2).loss_grad(th)[0] == pytest.approx(OSM(src, V, 2, coeffs=taylor).loss_grad(th)[0], rel=1e-13)


def test_interval_from_truth(tfim6):
    rho, V, truth = tfim6
    a = interval_from(truth, V, 1, 6)
    assert 0 < a < 2 * np.abs(truth).sum()
