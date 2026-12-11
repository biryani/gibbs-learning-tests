import os
import sys

import numpy as np
import pytest
import qutip

from gibbs_learn import ExactExpectations, SampledExpectations, gibbs_state, hamiltonian_qobj
from gibbs_learn import paulis as pl
from gibbs_learn import states

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rand_rho(n, seed):
    return qutip.rand_dm([2] * n, seed=seed)


@pytest.mark.parametrize("method", ["table", "direct"])
@pytest.mark.parametrize("n", [1, 3, 6])
def test_exact_matches_qutip(method, n):
    rho = rand_rho(n, seed=n)
    src = ExactExpectations(rho, method=method)
    rng = np.random.default_rng(n)
    P = rng.integers(0, 4, (40, n))
    ref = np.array([qutip.expect(pl.to_qobj(p), rho) for p in P])
    assert np.allclose(src(P), ref, atol=1e-12)


def test_exact_shapes_labels_identity():
    src = ExactExpectations(rand_rho(3, 1))
    assert src(np.zeros(3, int)) == pytest.approx(1.0)
    assert src(pl.geometrically_local(3, 2)).shape == (len(pl.geometrically_local(3, 2)),)
    assert src(np.zeros((2, 5, 3), int)).shape == (2, 5)
    assert src("XZY") == pytest.approx(src(pl.from_label("XZY")))


def test_direct_cache_consistent():
    src = ExactExpectations(rand_rho(4, 2), method="direct", chunk_elems=32)  # force chunking
    P = np.random.default_rng(0).integers(0, 4, (60, 4))
    first = src(P)
    assert np.array_equal(src(P[::-1]), first[::-1])
    assert np.allclose(first, ExactExpectations(src.rho, method="table")(P), atol=1e-13)


def test_rejects_bad_rho():
    with pytest.raises(ValueError):
        ExactExpectations(2 * np.eye(4) / 4)
    with pytest.raises(ValueError):
        ExactExpectations(np.eye(3) / 3)


def test_gibbs_state_and_models():
    terms = states.tfim_terms(4, 1.0)
    H = hamiltonian_qobj(terms)
    rho = gibbs_state(H, 2.0)
    ref = (-2.0 * H).expm()
    assert np.allclose(rho.full(), (ref / ref.tr()).full(), atol=1e-12)
    # energy from Pauli expectation values = tr(rho H)
    src = ExactExpectations(rho)
    E = sum(c * src(d) for d, c in terms)
    assert E == pytest.approx(qutip.expect(H, rho), abs=1e-12)
    # disordered chain reproduces sweep_dis.disordered_terms (seed 7, n = 12)
    _, par = states.disordered_nnn_terms(12)
    assert par["J"][0] == pytest.approx(1.075, abs=5e-4) and par["g"][-1] == pytest.approx(0.305, abs=5e-4)


@pytest.fixture(scope="module")
def tfim8():
    rho = gibbs_state(hamiltonian_qobj(states.tfim_terms(8, 1.0)), 1.5, as_qobj=False)
    return ExactExpectations(rho)


def test_matches_old_code(tfim8):
    sys.path.insert(0, REPO)
    try:
        import eeb
    finally:
        sys.path.remove(REPO)
    old = eeb.pauli_table(eeb.gibbs(eeb.dense_from_terms(8, eeb.tfim_terms(8, 1.0)), 1.5), 8)
    assert np.allclose(tfim8.table, old.real, atol=1e-12)
    # plug-in: the new source as the old EEBProblem's data gives the same G matrix
    G_old = eeb.EEBProblem(old, 8, 2, verbose=False).G
    G_new = eeb.EEBProblem(tfim8, 8, 2, verbose=False).G
    assert np.allclose(G_new, G_old, atol=1e-12)


# ---------------- sampling ----------------
def test_infinite_shots_is_exact(tfim8):
    P = pl.geometrically_local(8, 3)
    assert np.array_equal(SampledExpectations(tfim8, None, seed=1)(P), tfim8(P))


def test_sampled_grid_range_identity(tfim8):
    N = 1000
    S = SampledExpectations(tfim8, N, seed=3)
    P = np.vstack([np.zeros((1, 8), int), pl.geometrically_local(8, 3)])
    v = S(P)
    assert v[0] == 1.0
    assert np.all(np.abs(v) <= 1)
    X = (v + 1) * N / 2
    assert np.allclose(X, np.round(X), atol=1e-9)
    assert S.distinct_strings_used() == len(P) - 1
    assert S.total_shots() == (len(P) - 1) * N


def test_sampled_order_independent(tfim8):
    P = pl.geometrically_local(8, 2)
    a = SampledExpectations(tfim8, 500, seed=11)(P)
    S = SampledExpectations(tfim8, 500, seed=11)
    perm = np.random.default_rng(0).permutation(len(P))
    b = np.empty_like(a)
    b[perm[:30]] = S(P[perm[:30]])                       # different batching and order
    b[perm[30:]] = S(P[perm[30:]])
    assert np.array_equal(a, b)
    assert np.array_equal(S(np.stack([P[5]] * 3)), np.full(3, a[5]))   # repetition
    assert not np.array_equal(a, SampledExpectations(tfim8, 500, seed=12)(P))  # new dataset


def test_sampled_statistics(tfim8):
    """Mean and variance over many independent datasets match Binomial theory."""
    P = pl.geometrically_local(8, 2)[::7]
    N, R = 200, 2000
    m = tfim8(P)
    draws = np.array([SampledExpectations(tfim8, N, seed=s)(P) for s in range(R)])
    var = (1 - m ** 2) / N
    se_mean = np.sqrt(var / R)
    assert np.all(np.abs(draws.mean(0) - m) < 5 * se_mean + 1e-12)
    ok = var > 1e-6
    rel = draws.var(0, ddof=1)[ok] / var[ok]
    assert np.all(np.abs(rel - 1) < 5 * np.sqrt(2 / (R - 1)))
    S = SampledExpectations(tfim8, N, seed=0)
    assert np.allclose(S.variance(P), var)
    assert np.allclose(S.variance_hat(P), (1 - S(P) ** 2) / N)


def test_shots_validation(tfim8):
    with pytest.raises(ValueError):
        SampledExpectations(tfim8, 0)
    with pytest.raises(ValueError):
        SampledExpectations(tfim8, 2.5)
