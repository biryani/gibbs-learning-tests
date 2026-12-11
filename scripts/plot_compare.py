"""Figure + summary table for scripts/compare.py output.

One panel per beta: median (over dataset seeds) L-inf error vs total shots = N x distinct strings,
one line per method and size (SDP: blue, OSM: orange, Chebyshev-OSM: aqua; marker = k). Exact-data errors are printed in
the table, not plotted. The dotted line is the error of learning nothing (h = 0), which equals beta.

    python scripts/plot_compare.py results/compare/tfim_n12.jsonl [more.jsonl ...] results/compare/tfim_n12.png
"""
import json
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLOR = {"sdp": "#257de0", "osm": "#f47230", "cheb": "#00b894"}
NAME = {"sdp": "SDP", "osm": "OSM", "cheb": "Cheb-OSM"}
STYLE = {"sdp": "-", "osm": "--", "cheb": "-."}
MARKER = {1: "v", 2: "o", 3: "s", 4: "D", 5: "^"}
TEXT, GRID = "#191919", "#e6e6e6"


def load(paths):
    rows = [json.loads(l) for path in paths for l in open(path)]
    curves = defaultdict(lambda: defaultdict(list))      # (method, k, beta) -> shots -> [(budget, err)]
    for r in rows:
        err = r["linf"] if r["linf"] is not None else np.nan
        curves[(r["method"], r["k"], r["beta"])][r["shots"]].append((r["total_shots"], err))
    out = {}
    for key, by_n in curves.items():
        pts = []
        for shots, vals in by_n.items():
            errs = np.array([e for _, e in vals])
            pts.append((shots, np.median([b for b, _ in vals]) if shots else None,
                        np.nanmedian(errs) if np.isfinite(errs).any() else np.nan, int(np.isnan(errs).sum())))
        out[key] = sorted(pts, key=lambda p: np.inf if p[0] is None else p[0])
    return out


def best_at(curves, method, beta, budget):
    """Lowest median error the method reaches with at most `budget` total shots (any k)."""
    best = (np.nan, None)
    for (m, k, b), pts in curves.items():
        if m != method or b != beta:
            continue
        for shots, bud, err, _ in pts:
            if bud is not None and bud <= budget and np.isfinite(err) and not (err >= best[0]):
                best = (err, k)
    return best


def main(paths, png):
    curves = load(paths)
    betas = sorted({b for _, _, b in curves})
    fig, axes = plt.subplots(1, len(betas), figsize=(4.2 * len(betas), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, beta in zip(axes, betas):
        for (m, k, b), pts in sorted(curves.items()):
            if b != beta:
                continue
            x = [p[1] for p in pts if p[1] is not None]
            y = [p[2] for p in pts if p[1] is not None]
            ax.plot(x, y, color=COLOR[m], lw=2, marker=MARKER.get(k, "o"), ms=8, mec="white", mew=1.5,
                    ls=STYLE[m], label=f"{NAME[m]} k={k}")
            fin = [(xi, yi) for xi, yi in zip(x, y) if np.isfinite(yi)]
            if fin:
                ax.annotate(f"k={k}", fin[-1], xytext=(4, 0), textcoords="offset points", fontsize=8,
                            color=TEXT, va="center")
        ax.axhline(beta, color="#666666", lw=1, ls=":")
        ax.text(0.02, beta * 1.12, "learns nothing (error = β)", fontsize=8, color="#666666",
                transform=ax.get_yaxis_transform())
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"β = {beta:g}", color=TEXT)
        ax.set_xlabel("total shots (N × strings measured)", color=TEXT)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("L∞ error of β·H (median of seeds)", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(png, dpi=150)
    print(f"wrote {png}")

    # ---- table: best error within a total-shot budget, per method ----
    budgets = [10 ** e for e in range(4, 17, 2)]
    methods = [m for m in ("sdp", "osm", "cheb") if any(k[0] == m for k in curves)]
    tag = {"sdp": "S", "osm": "O", "cheb": "C"}
    print("\nBest median L-inf error with at most this many total shots, [k used]; winner last:")
    for beta in betas:
        print(f"beta = {beta:g}")
        for bud in budgets:
            res = {m: best_at(curves, m, beta, bud) for m in methods}
            fin = {m: e for m, (e, _) in res.items() if np.isfinite(e)}
            cells = "  ".join(f"{tag[m]} " + ("   —     " if not np.isfinite(e) else f"{e:.1e}[{k}]")
                              for m, (e, k) in res.items())
            print(f"  ≤1e{int(np.log10(bud)):<2d}  {cells}  -> {tag[min(fin, key=fin.get)] if fin else '-'}")
    print("\nExact data (N = ∞), median L-inf error:")
    for beta in betas:
        parts = []
        for (m, k, b), pts in sorted(curves.items()):
            if b == beta:
                ex = [p[2] for p in pts if p[0] is None]
                if ex:
                    parts.append(f"{NAME[m]} k={k}: {ex[0]:.1e}")
        print(f"  β={beta:g}: " + ", ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1:-1], sys.argv[-1])
