# State of the exploration and what is left to do

Last updated 2026-12-10 (second session). All computations were stopped on request. Every result produced so far is
in `results/`, and the tables in `RESULTS.md` are regenerated with `python make_tables.py`.

## Where things stand

### SDP (matrix EEB, arXiv:2403.18061): done
- **Clean critical TFIM:**
  - n = 12: k = 1–4
  - n = 24: k = 1–3
  - n = 40: k = 1–3 (free-fermion data)
- **Disordered NNN chain:** n = 12, k = 1–4.
- **Low-T limit:** double precision breaks down where `Δ_min ~ e^{-β ω_max(k)}` gets too small. These
  cells are marked ✗.

### Operator score matching (arXiv:2609.25246): partial
- **Clean TFIM, n = 12, damped Newton** (`n12_g1_osm.json`):
  - complete for d = 1–3 (k = 2–4) at all β ∈ {0.5, 1, 2, 3, 4, 6};
  - each case also re-solved from the true parameters (non-convexity check).
- **Clean TFIM, n = 12, L-BFGS for d ≥ 3** (`n12_g1_osm_d4.json`; parameter vectors are stored in the
  JSON):
  - d = 4 (k = 5) done at all β ∈ {0.5, 1, 2, 3, 4, 6}. For β ≥ 2 the error is still ≈ β at d = 4.
- **Disordered NNN, n = 12** (`n12_disNNN_osm.json`):
  - d = 1, 2 (k = 3, 5) done at β = 0.5 and 1;
  - β = 2: d = 1, 2 done (d = 2 re-solved from the truth too: same minimum);
  - β = 3 has d = 1 only; stopped during β = 3, d = 2. β = 4, 6 not started.
- **Adam vs Newton** (`n12_g1_adam.json`):
  - done at β = 0.5 (d = 1–3) and β = 1 (d = 1–2), then abandoned;
  - Adam always reached the same minimiser as Newton (to 1e-5–7e-4) but was 10–16× slower.

## Findings so far (for orientation)
- **Accuracy at matched k:**
  - OSM's error at the same k is many orders of magnitude worse than the SDP's.
  - Clean chain, β = 0.5: OSM gives 0.16 → 0.036 for k = 2 → 5, against 1e-6 → <1e-12 for the SDP.
- **No improvement with depth at lower T:**
  - For β ≥ 1, OSM's error does not decrease with d up to d = 4.
  - For β ≥ 2 the error is about the size of the coefficients themselves (≈ β).
- **Why:** with Taylor truncation, the depth needed scales like β·(local energy scale), as the
  paper notes (d_1% ∝ β).
- **Convergence check:** on n = 6, OSM reaches the truth as d grows (4e-7 at d = 14, β = 0.5), but
  only 3e-2 at d = 14 for β = 1.
- **Local minima:** spurious minima appeared only once (clean, β = 6, d = 2). Starting from the truth
  gave a higher-loss minimum there. Everywhere else, the continuation start and the truth start
  agree, so the error is truncation bias, not the optimiser.
- **Cost:** the OSM window grows as 2d+1 sites (clean) or 4d+1 (NNN), and the work is dense on
  2^W-dimensional matrices.
  - d = 5 on the clean chain needs W = 11: about 77 s for one direction's gradient.
  - The test machine has 8 GB of RAM, so run W ≥ 11 with PROCS ≤ 4.

## To do
1. **Finish the disordered OSM sweep** (clean d ≤ 4 is done). `APPEND=1` resumes into the same file,
   skipping finished (β, d) and warm-starting from their `theta`:
   ```bash
   OMP_NUM_THREADS=1 APPEND=1 python sweep_osm.py dis 2 3,4,6 results/n12_disNNN_osm.json
   ```
   Each d = 2 solve (W = 9, with the truth re-solve) took ~16 min at β = 2 on a 20-thread i7-12700F.
2. **d = 5 / k = 6 on the clean chain:**
   ```bash
   DMIN=5 INIT=results/n12_g1_osm_d4.json PROCS=4 LBFGS_W=7 NOTRUTH=1 python sweep_osm.py clean 5 0.5,1 results/n12_g1_osm_d5.json
   ```
   Expect hours per β. A 2026-12-10 attempt with PROCS=6 was stopped after 12 min, before finishing
   any iteration. Its workers used ~7 GB, so close other memory-heavy programs first on a 16 GB machine.
3. **Larger d at small n**, to locate the d needed for 1% error as a function of β on the clean chain.
   Example: n = 8, d up to ~15. Compare with the paper's d_1% ∝ β.
4. **SDP at k = 5 on the disordered chain** (n = 12: block of about 3078), to match OSM d = 2 (k = 5)
   exactly. Only feasible at high T (β ≤ 1) in double precision.
5. **Other ways to match k.** This study used k = max Pauli-string span in the truncated score.
   Alternatives to consider:
   - match by the size of the data window (OSM needs reduced density matrices on W sites; the SDP
     needs ⟨a_i† a_j⟩ for all pairs);
   - match by wall-clock time or memory.
6. **The paper's polynomial alternative** (Eq. 11, `D_poly = F − q_d(ad_H) F`) or other resummations
   of the score. The Taylor truncation is the bottleneck at low T.
7. **Longer chains for OSM.** OSM only needs local reduced density matrices, so the free-fermion
   evaluator (`ff.py`) could supply them for the clean TFIM at n = 24, 40.
   - Needed: build ρ_W from Pauli tables on contiguous windows (`TFIMGibbs.contiguous_table`).
8. **More disorder realizations** (seeds other than 7), for both methods.

## Code notes
- **`osm.py`:**
  - `Direction` is the Pauli-structured fast path, the one actually used.
  - `DirectionDense` is the dense reference.
  - `test_osm_fast.py` checks that the two agree to 1e-15.
- **Checks:**
  - `test_osm.py` checks the gradient and the integration-by-parts identity.
  - `test_osm2.py` checks convergence to the truth as d grows.
- **`sweep_osm.py` environment options:**
  - `LBFGS_W`: use L-BFGS when the window has at least this many sites.
  - `NOTRUTH`: skip the re-solve from the true parameters.
  - `DMIN`, `INIT`: warm-start at a given depth from a previous JSON.
  - `PROCS`: number of worker processes.
  - `APPEND=1`: keep the records already in the output file and resume (records without `theta` are recomputed).
- **Threads:** set `OMP_NUM_THREADS=1` for multi-process runs.
