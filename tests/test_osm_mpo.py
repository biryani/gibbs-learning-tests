import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gibbs_learn import ExactExpectations, gibbs_state, hamiltonian_qobj, states
from gibbs_learn.osm import OSM
from gibbs_learn.osm_mpo import HamiltonianMPO, MPOOSM, mpo_dense
from gibbs_learn.paulis import encode, geometrically_local, symmetric_strings, to_qobj


def _setup(model, n, beta, k):
    terms = states.tfim_terms(n, 1.0) if model == "clean" else states.disordered_nnn_terms(n)[0]
    rho = gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False)
    V = geometrically_local(n, k)
    coeff = dict(zip(encode(np.array([d for d, _ in terms])).tolist(), [c for _, c in terms]))
    u = np.array([coeff.get(key, 0.0) for key in encode(V).tolist()])
    return ExactExpectations(rho), V, beta * u


@pytest.fixture(scope="module")
def tfim6():
    return _setup("clean", 6, 0.5, 2)


@pytest.fixture(scope="module")
def dis7():
    return _setup("dis", 7, 1.0, 3)


def test_hamiltonian_mpo_is_sum_of_strings():
    W = 4
    V = geometrically_local(W, 3)
    th = np.random.default_rng(0).normal(size=len(V))
    Hd = sum(c * to_qobj(dg).full() for dg, c in zip(V, th))
    Hm = mpo_dense(HamiltonianMPO(V)(torch.tensor(th)))
    assert np.abs(Hm - Hd).max() < 1e-12


@pytest.mark.parametrize("d", [1, 2, 3])
def test_matches_dense_clean(tfim6, d):
    src, V, truth = tfim6
    th = truth + 0.1 * np.random.default_rng(d).normal(size=len(V))
    Ld, gd = OSM(src, V, d).loss_grad(th)
    Lm, gm = MPOOSM(src, V, d).loss_grad(th)
    assert Lm == pytest.approx(Ld, rel=1e-9, abs=1e-11)
    assert np.abs(gm - gd).max() < 1e-8 * max(1.0, np.abs(gd).max())


@pytest.mark.parametrize("d", [1, 2])
def test_matches_dense_disordered(dis7, d):
    src, V, truth = dis7
    th = truth + 0.1 * np.random.default_rng(d).normal(size=len(V))
    Ld, gd = OSM(src, V, d).loss_grad(th)
    Lm, gm = MPOOSM(src, V, d).loss_grad(th)
    assert Lm == pytest.approx(Ld, rel=1e-9, abs=1e-11)
    assert np.abs(gm - gd).max() < 1e-8 * max(1.0, np.abs(gd).max())


@pytest.mark.xfail(reason="known limitation: near low-rank points (here the free-fermion truth) the "
                          "SVD backward loses accuracy; see osm_mpo module notes", strict=False)
def test_gradient_near_structured_points(tfim6):
    """theta = 0 and theta = truth lower the operator ranks (the fixed-rank gradient is wrong
    exactly there); 1e-4 away it is still off by ~1e-7."""
    src, V, truth = tfim6
    rng = np.random.default_rng(5)
    for th in (truth, np.zeros(len(V))):
        th = th + 1e-4 * rng.normal(size=len(V))
        _, gd = OSM(src, V, 3).loss_grad(th)
        _, gm = MPOOSM(src, V, 3).loss_grad(th)
        assert np.abs(gm - gd).max() < 1e-8 * max(1.0, np.abs(gd).max())


def test_solve_matches_dense(tfim6):
    src, V, _ = tfim6
    xd, _ = OSM(src, V, 2).solve()
    xm, info = MPOOSM(src, V, 2).solve()
    assert info["success"]
    assert np.abs(xm - xd).max() < 1e-5


def test_symmetric_set_exact_at_symmetric_point(tfim6):
    """With the full string set the OSM minimiser has exactly-zero symmetry-forbidden coefficients
    (a low-rank point); restricted to the symmetric strings, a generic symmetric theta is generic
    for the MPO ranks and the gradient is exact."""
    src, V, truth = tfim6
    m = symmetric_strings(V)
    Vs, ts = V[m], truth[m] + 0.05 * np.random.default_rng(3).normal(size=m.sum())
    _, gd = OSM(src, Vs, 3).loss_grad(ts)
    _, gm = MPOOSM(src, Vs, 3).loss_grad(ts)
    assert np.abs(gm - gd).max() < 1e-8 * max(1.0, np.abs(gd).max())


def test_partial_trace_window_matches_pauli_rdm(tfim6):
    from gibbs_learn.expectations import reduced_density_matrix
    from gibbs_learn.osm_mpo import partial_trace_window
    src, V, truth = tfim6
    rho = gibbs_state(hamiltonian_qobj(states.tfim_terms(6, 1.0)), 0.5, as_qobj=False)
    for lo, W in [(0, 3), (1, 4), (2, 4), (0, 6)]:
        assert np.abs(partial_trace_window(rho, 6, lo, W) - reduced_density_matrix(src, lo, W)).max() < 1e-12
