import numpy as np
import pytest

pytest.importorskip("tenpy")

from gibbs_learn import ExactExpectations, SampledExpectations, gibbs_state, hamiltonian_qobj
from gibbs_learn import paulis as pl
from gibbs_learn import states
from gibbs_learn.expectations import reduced_density_matrix, window_keys, window_strings
from gibbs_learn.tn import gibbs_mps, purified_gibbs


@pytest.fixture(scope="module")
def nnn8():
    n, beta = 8, 1.0
    terms, _ = states.disordered_nnn_terms(n)
    ed = ExactExpectations(gibbs_state(hamiltonian_qobj(terms), beta, as_qobj=False))
    mps = purified_gibbs(terms, n, beta, chi=32, dt=0.1, order=6)
    return n, ed, mps


def test_windows_match_ed(nnn8):
    n, ed, mps = nnn8
    for lo, W in [(0, 4), (2, 4), (4, 4), (5, 3), (1, 5)]:
        P = window_strings(n, lo, W)
        ref = ed(P)
        assert np.abs(mps.window_values(lo, W) - ref).max() < 1e-8
        assert np.abs(mps(P) - ref).max() < 1e-8
        assert np.abs(reduced_density_matrix(mps, lo, W) - reduced_density_matrix(ed, lo, W)).max() < 1e-8


def test_pair_products_match_ed(nnn8):
    n, ed, mps = nnn8
    A = np.concatenate([pl.geometrically_local(n, 2), pl.geometrically_local(n, 3)])
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, len(A), (2, 3000))
    P, _ = pl.multiply(A[i], A[j])
    P = np.concatenate([P, rng.integers(0, 4, (500, n))])  # plus arbitrary strings
    assert np.abs(mps(P) - ed(P)).max() < 1e-8
    # cached second call, other order
    assert np.array_equal(mps(P[::-1]), mps(P)[::-1])


def test_save_load_and_cache(tmp_path, nnn8):
    n, ed, _ = nnn8
    terms, _ = states.disordered_nnn_terms(n)
    a = gibbs_mps(terms, n, 1.0, chi=16, dt=0.25, order=2, name="t", directory=str(tmp_path))
    b = gibbs_mps(terms, n, 1.0, chi=16, dt=0.25, order=2, name="t", directory=str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 1
    P = pl.geometrically_local(n, 2)
    assert np.array_equal(a(P), b(P))
    other, _ = states.disordered_nnn_terms(n, seed=8)
    with pytest.raises(ValueError):
        gibbs_mps(other, n, 1.0, chi=16, dt=0.25, order=2, name="t", directory=str(tmp_path))


@pytest.mark.parametrize("n", [32, 40, 70])
def test_long_keys(n):
    rng = np.random.default_rng(n)
    D = rng.integers(0, 4, (500, n)).astype(np.int8)
    D[0] = 0
    D[1] = D[2]
    k = pl.encode(D)
    assert k.shape == (500,) and k.dtype.kind == "V"
    assert np.array_equal(pl.decode(k, n), D)
    assert pl.is_identity_key(k)[0] and pl.is_identity_key(k).sum() == (~D.any(1)).sum()
    assert len(np.unique(k)) == len(np.unique(D, axis=0))
    # bytewise key order = lexicographic order of the digit strings
    order = np.argsort(k, kind="stable")
    lex = np.lexsort(D.T[::-1])
    assert np.array_equal(D[order], D[lex])
    assert np.array_equal(pl.encode(D.reshape(5, 100, n)), k.reshape(5, 100))
    assert np.array_equal(window_keys(n, 3, 3), pl.encode(window_strings(n, 3, 3)))


def test_short_keys_unchanged():
    D = np.random.default_rng(0).integers(0, 4, (50, 31))
    k = pl.encode(D)
    assert k.dtype == np.int64
    assert np.array_equal(k, D.astype(np.int64) @ (4 ** np.arange(30, -1, -1, dtype=np.int64)))
    assert np.array_equal(window_keys(31, 4, 3), pl.encode(window_strings(31, 4, 3)))


@pytest.fixture(scope="module")
def tfim40():
    n = 40
    return purified_gibbs(states.tfim_terms(n, 1.0), n, 0.6, chi=16, dt=0.1, order=4)


def test_long_chain_mps(tfim40):
    src = tfim40
    n = src.n
    # translation-invariant bulk: <Z_i Z_{i+1}> nearly site independent in the middle
    zz = src(np.array([np.eye(n, dtype=np.int8)[i] * 3 + np.eye(n, dtype=np.int8)[i + 1] * 3 for i in range(n - 1)]))
    assert np.ptp(zz[15:25]) < 1e-6 and 0 < zz[20] < 1
    # bulk strings agree with the window route; odd-Y and parity-odd strings vanish
    P = window_strings(n, 30, 4)
    v = src.window_values(30, 4)
    assert np.abs(src(P) - v).max() < 1e-10  # window_tol Schmidt cut
    assert np.abs(v[(P == 2).sum(1) % 2 == 1]).max() < 1e-12
    A = pl.geometrically_local(n, 2)
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, len(A), (2, 400))
    Q, _ = pl.multiply(A[i], A[j])
    vals = src(Q)
    # far-apart products factorise approximately (finite correlation length)
    far = (np.abs(np.argmax(A[i] != 0, 1) - np.argmax(A[j] != 0, 1)) > 20)
    assert np.abs(vals[far] - src(A[i][far]) * src(A[j][far])).max() < 1e-4


def test_sampled_on_mps(tfim40):
    src = tfim40
    n = src.n
    s1 = SampledExpectations(src, shots=1000, seed=3)
    s2 = SampledExpectations(src, shots=1000, seed=3)
    P = window_strings(n, 10, 3)
    a = s1(P)
    assert np.array_equal(a, s2(P[::-1])[::-1])
    assert a[0] == 1.0 and np.all(np.abs(a) <= 1)
    assert np.array_equal(s1.window_values(10, 3), a)
    assert s1.distinct_strings_used() == 63
    assert np.abs(a - src(P)).max() < 0.2
    assert not np.array_equal(a, SampledExpectations(src, shots=1000, seed=4)(P))
    assert np.array_equal(SampledExpectations(src, None)(P), src(P))
    # reduced density matrix from sampled data: Hermitian, unit trace
    r = reduced_density_matrix(s1, 10, 3)
    assert abs(np.trace(r) - 1) < 1e-12 and np.abs(r - r.conj().T).max() < 1e-12


def test_unsupported_terms():
    n = 4
    d = np.zeros(n, np.int8)
    d[0], d[1] = 1, 1
    with pytest.raises(ValueError):
        purified_gibbs([(d, 1.0)], n, 1.0, chi=4)
