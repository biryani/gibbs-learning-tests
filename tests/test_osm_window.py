import numpy as np
import pytest

from gibbs_learn import ExactExpectations, gibbs_state, hamiltonian_qobj, states
from gibbs_learn.osm import OSM
from gibbs_learn.osm_window import WindowOSM
from gibbs_learn.paulis import encode, geometrically_local


@pytest.fixture(scope="module")
def tfim6():
    n, beta = 6, 0.5
    terms = states.tfim_terms(n, 1.0)
    rho = gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False)
    V = geometrically_local(n, 2)
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(k, 0.0) for k in encode(V).tolist()])
    return ExactExpectations(rho), rho, V, beta * u


def test_full_window_equals_converged_taylor(tfim6):
    src, rho, V, truth = tfim6
    th = truth + 0.05 * np.random.default_rng(0).normal(size=len(V))
    Lw, gw = WindowOSM(src, V, 5, rho=rho).loss_grad(th)
    Lt, gt = OSM(src, V, 30).loss_grad(th)
    assert Lw == pytest.approx(Lt, rel=1e-12)
    assert np.abs(gw - gt).max() < 1e-10


def test_gradient_matches_finite_differences(tfim6):
    src, rho, V, truth = tfim6
    th = truth + 0.05 * np.random.default_rng(1).normal(size=len(V))
    P = WindowOSM(src, V, 2)
    _, g = P.loss_grad(th)
    for i in (0, 3, 10, 20):
        e = np.zeros(len(V)); e[i] = 1e-6
        fd = (P.loss_grad(th + e)[0] - P.loss_grad(th - e)[0]) / 2e-6
        assert fd == pytest.approx(g[i], rel=1e-6, abs=1e-8)


def test_window_bias_vanishes_with_full_data(tfim6):
    src, rho, V, truth = tfim6
    g = [np.abs(WindowOSM(src, V, r, rho=rho).loss_grad(truth)[1]).max() for r in (1, 2, 3, 5)]
    assert g[0] > g[1] > g[2] > g[3]
    assert g[3] < 1e-10
