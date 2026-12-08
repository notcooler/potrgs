"""Plot `potr compact-sweep` CSVs like POTR Fig. 9 (three panels over log10 λ):
AC sparsity, mean |x̂| of the non-zero AC coefficients (quantization units) and test PSNR.

usage: python scripts/plot_compact_sweep.py out.png sweep.csv [--title TITLE] [--norm NORM]

One line per (weight_norm, alpha). Baselines are horizontal lines: "none" (no energy
compaction, quantized only), "dc_inf" (DC only, λ = +∞) and "dc_naive" (DC only,
AC := 0 without re-solving DC). The Table II point ("table2") is a star.
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LINESTYLES = ["-", "--", ":", "-."]
# Colour = α (fixed order), line style = weight normalisation.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8a5cd6", "#d6457a"]
BASELINES = {
    "none": ("No energy compaction", "#555555", "-"),
    "dc_inf": ("DC only (λ = +∞)", "#555555", "--"),
    "dc_naive": ("DC only (naive)", "#555555", ":"),
}
PANELS = [
    ("sparsity", "Sparsity AC coef."),
    ("mean_abs_nonzero_q", "Avg. |x̂| non-zero AC"),
    ("psnr", "PSNR (dB)"),
]


def num(v):
    return None if v in ("", "-", None) else float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("csv")
    ap.add_argument("--title", default="")
    ap.add_argument("--norm", default="", help="only rows with this weight_norm")
    ap.add_argument("--parallel", default="", help="only rows with this parallel_mode")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))

    def keep(r):
        return (not a.norm or r["weight_norm"] == a.norm) and (
            not a.parallel or r.get("parallel_mode", "") == a.parallel
        )

    fig, axes = plt.subplots(3, 1, figsize=(6, 8), sharex=True)
    series = {}
    for r in rows:
        if r["label"] == "ridge" and keep(r):
            key = (r["weight_norm"], float(r["alpha"]))
            series.setdefault(key, []).append(r)
    for (col, ylabel), ax in zip(PANELS, axes):
        alphas = sorted({k[1] for k in series}, reverse=True)
        norms = sorted({k[0] for k in series})
        for key, pts in sorted(series.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
            pts = sorted(pts, key=lambda r: float(r["log10_lambda"]))
            color = SERIES[alphas.index(key[1]) % len(SERIES)]
            ls = LINESTYLES[norms.index(key[0]) % len(LINESTYLES)]
            xs = [float(r["log10_lambda"]) for r in pts]
            ys = [num(r[col]) for r in pts]
            label = f"α = {key[1]:g}" + (f" ({key[0]})" if len({k[0] for k in series}) > 1 else "")
            ax.plot(xs, ys, marker="o", ls=ls, lw=2, ms=4, color=color, label=label)
        for r in rows:
            if r["label"] in BASELINES and num(r[col]) is not None:
                name, c, ls = BASELINES[r["label"]]
                ax.axhline(num(r[col]), color=c, ls=ls, lw=1, label=name)
            if r["label"] == "table2" and num(r[col]) is not None and keep(r):
                ax.plot(float(r["log10_lambda"]), num(r[col]), "*", ms=11, color="#191919",
                        label=f"Table II (α = {float(r['alpha']):.2f})")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7, loc="lower right")
    axes[-1].set_xlabel("log10 λ")
    if a.title:
        axes[0].set_title(a.title)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)


if __name__ == "__main__":
    main()
