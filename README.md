# Learning Gibbs-state Hamiltonians at low temperature: SDP (matrix EEB) vs operator score matching

Noise-free numerical comparison of two Hamiltonian-learning methods on 1D spin chains:

* **SDP / matrix EEB**: Artymowicz, arXiv:2403.18061, implemented in its dense form with no
  symmetry reductions.
* **Operator score matching (OSM)**: Shukla, Jayakumar, Lokhov, arXiv:2609.25246, with the
  Taylor-truncated score of depth `d`.

Ground rules for every experiment:

* The temperature is absorbed into the Hamiltonian, so the learning target is `β·H_true`.
* Data are exact Gibbs-state expectation values, with no sampling noise.
* The figure of merit is the absolute (L∞) error of the learned parameters.

See [RESULTS.md](RESULTS.md) for every table. It is regenerated from `results/*.json` by
`python make_tables.py`.

## Models

| name | Hamiltonian | variational set | exact data |
|---|---|---|---|
| clean critical TFIM | `H = -Σ Z_iZ_{i+1} - Σ X_i` (g = 1), open chain | all geometrically 2-local Paulis (3n + 9(n−1)) | ED (n=12) and free fermions (n=24, 40) |
| disordered NNN chain, Z-ordered | `H = -Σ J_i Z_iZ_{i+1} - Σ K_i Z_iZ_{i+2} - Σ g_i X_i`; J~U[0.7,1.3], K~U[0.1,0.4], g~U[0.3,0.7], seed 7 | all geometrically 3-local Paulis (495 at n=12) | ED (n=12) |

## Methods as implemented

### SDP (matrix EEB): `eeb.py`, `sweep.py`, `sweep_dis.py`

The program is `min μ  s.t.  log Δ + H(h) + μI ⪰ 0,  H(h) = H(h)†`. The perturbing set is all
geometrically k-local Pauli strings, whitened so that their connected covariance is the identity.

How it is solved:

1. The linear equality constraints are eliminated exactly through the null space of the
   stationarity map.
2. That leaves `max λ_min(L + sB)` over one scalar, which is concave and solved by bisection.
3. Exact zero modes (h itself and conserved charges) are projected out.
4. The full feasible interval is reported. The "worst case" error is taken over that interval.

The SDP has a double-precision limit. `Δ_min ~ e^{-β ω_max(k)}`, so it fails at low T and large k;
these cells are marked ✗.

### OSM: `osm.py`, `sweep_osm.py`, `adam_osm.py`

* **Directions:** `F ∈ {X_m, Z_m}`.
* **Truncated score:** `D^(d)H = Σ_{l=1}^d (-1)^{l+1}/l! ad_H^l F` (paper Eq. 12).
* **Loss:** `L(θ) = Σ_F ⟨(D^(d)H_θ)† D^(d)H_θ⟩ − 2 Re⟨[F, D^(d)H_θ]⟩` (paper Eq. 8). This is the
  integration-by-parts form, so the exact score of the data is never needed.
* **Evaluation:** each term lives in the depth-d light cone of F and is evaluated with dense
  matrices on that window, using the reduced density matrix.
* **Gradient:** exact reverse-mode, using the adjoint of `ad_H` under the Hilbert–Schmidt product.

Optimisers:

* **`solve`:** damped Newton with a finite-difference Hessian of the exact gradient (exact for
  d = 1, where the loss is quadratic). Uses a Levenberg shift when the Hessian is not positive
  definite, plus backtracking.
* **`solve_lbfgs`:** L-BFGS, used when a window has ≥ 9 sites.
* **`solve_adam`:** Adam, the first-order optimiser in the paper's spirit. `adam_osm.py` compares
  it with Newton.
* **Initialisation:** continuation from the depth d−1 solution. As a check, each problem is
  re-solved starting from the true parameters to detect spurious local minima.

**Matching k between the methods.** The SDP's k is the size of the perturbing operators. For OSM
the analogous quantity is the largest span of the Pauli strings in the truncated score
`D^(d)H_θ`. Each commutator with a variational term of span s adds s−1 sites, so:

* clean model: **k = d + 1**
* NNN model: **k = 2d + 1**

## Files

| file | purpose |
|---|---|
| `eeb.py` | Pauli algebra, models, ED Gibbs states, Pauli tables, the EEB problem builder and solvers |
| `ff.py`, `ffeval.py` | free-fermion (Jordan–Wigner, Pfaffian) Gibbs correlators for the NN TFIM; Pauli-table evaluator for long chains |
| `sweep.py` | SDP sweep, clean TFIM: `python sweep.py n g kmax betas out.json` (set `FF=1` for free fermions) |
| `sweep_dis.py` | SDP sweep, disordered NNN chain: `python sweep_dis.py n kmax betas out.json` |
| `osm.py` | operator score matching: loss, exact gradient, Newton / L-BFGS / Adam |
| `sweep_osm.py` | OSM sweep at n = 12: `python sweep_osm.py {clean,dis} dmax betas out.json` |
| `adam_osm.py` | Adam vs Newton for OSM: `python adam_osm.py betas dmax steps lr out.json` |
| `make_tables.py` | writes `RESULTS.md` from `results/*.json` |
| `test_osm.py` | OSM gradient vs finite differences; check of the integration-by-parts identity against the exact score |
| `test_osm2.py` | OSM error → 0 as d grows (n = 6) |
| `validate_ff.py`, `xcheck.py` | free-fermion correlators vs ED; FF evaluator vs the ED Pauli table |
| `test_small.py`, `scan_null.py` | small SDP smoke test; spectrum of the stationarity Gram matrix |
| `results/` | raw JSON and logs of every run |

## Environment

Python 3.11, numpy 1.23, scipy 1.10. For runs that use the multiprocessing pool in `osm.py`, set
`OMP_NUM_THREADS=1`.

## Status

The OSM sweeps were **stopped early on purpose**. The committed OSM results cover only:

* clean model, β = 0.5, d = 1–3;
* Adam vs Newton at β = 0.5, d = 1–2.

Not yet run: the remaining temperatures, the disordered NNN chain under OSM, and Adam at d = 3.
To finish them:

```bash
OMP_NUM_THREADS=1 python sweep_osm.py clean 3 0.5,1,2,3,4,6 results/n12_g1_osm.json
OMP_NUM_THREADS=1 python sweep_osm.py dis 2 0.5,1,2,3,4,6 results/n12_disNNN_osm.json
OMP_NUM_THREADS=1 python adam_osm.py 0.5,1,2,4 3 10000 0.03 results/n12_g1_adam.json
python make_tables.py
```

### Findings so far (clean critical TFIM, n = 12, β = 0.5)

| matched k | SDP worst-case L∞ | OSM L∞ |
|---|---|---|
| 2 | 1.0e-6 | 0.16 (d=1) |
| 3 | < 1e-12 | 0.098 (d=2) |
| 4 | < 1e-12 | 0.057 (d=3) |

At the same operator size, the OSM error is dominated by the bias from truncating the Taylor
series, and it shrinks only slowly with d.

* Re-solving from the true parameters reaches the same minimum, so the gap is not a local-minimum
  artefact.
* Adam converges to the same minimiser as Newton, to about 1e-5.
* On n = 6, OSM does converge to the truth as d grows: L∞ = 4e-7 at d = 14 (β = 0.5), but only
  3e-2 at d = 14 (β = 1). This is consistent with the paper's d ∝ β.
