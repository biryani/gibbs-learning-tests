import numpy as np
import pytest
import qutip

from gibbs_learn import paulis as pl


def rand_strings(rng, m, n):
    return rng.integers(0, 4, (m, n)).astype(pl.DTYPE)


def test_labels_roundtrip():
    d = pl.from_label("XIZY")
    assert d.tolist() == [1, 0, 3, 2]
    assert pl.to_label(d) == "XIZY"
    with pytest.raises(ValueError):
        pl.from_label("XQ")


def test_encode_decode():
    rng = np.random.default_rng(0)
    d = rand_strings(rng, 50, 7)
    assert np.array_equal(pl.decode(pl.encode(d), 7), d)
    assert pl.encode(pl.from_label("ZI")) == 3 * 4


@pytest.mark.parametrize("n", [1, 3, 5])
def test_multiply_matches_dense(n):
    rng = np.random.default_rng(n)
    A, B = rand_strings(rng, 20, n), rand_strings(rng, 20, n)
    C, e = pl.multiply(A, B)
    for a, b, c, ph in zip(A, B, C, e):
        lhs = (pl.to_qobj(a) * pl.to_qobj(b)).full()
        assert np.allclose(lhs, pl.IPOW[ph] * pl.to_qobj(c).full())


@pytest.mark.parametrize("n", [2, 4, 5])
def test_anticommutes_matches_dense(n):
    rng = np.random.default_rng(10 + n)
    A, B = rand_strings(rng, 30, n), rand_strings(rng, 30, n)
    for a, b, ac in zip(A, B, pl.anticommutes(A, B)):
        Pa, Pb = pl.to_dense(a), pl.to_dense(b)
        assert np.allclose(Pa @ Pb + Pb @ Pa, 0) == bool(ac)


def test_to_dense_matches_qobj():
    rng = np.random.default_rng(3)
    for d in rand_strings(rng, 10, 4):
        assert np.allclose(pl.to_dense(d), pl.to_qobj(d).full())


def test_span_support_weight():
    d = pl.from_label("IXIZI")
    assert pl.span(d) == 3 and pl.weight(d) == 2 and pl.support(d).tolist() == [1, 3]
    assert pl.span(pl.from_label("III")) == 0


@pytest.mark.parametrize("n,k", [(5, 1), (6, 2), (6, 3), (4, 4)])
def test_geometrically_local(n, k):
    P = pl.geometrically_local(n, k)
    assert len(np.unique(pl.encode(P))) == len(P)          # no duplicates
    assert (pl.span(P) <= k).all() and (pl.span(P) >= 1).all()
    # count: every non-identity string with span <= k
    allP = pl.decode(np.arange(1, 4 ** n), n)
    assert len(P) == int((pl.span(allP) <= k).sum())
