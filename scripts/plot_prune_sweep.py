"""Plot `potr prune-sweep` CSVs as PSNR vs % of splats removed (Fig. 8 / Fig. 12 style).

usage: python scripts/plot_prune_sweep.py out.png sweep1.csv [sweep2.csv ...]
         [--metric psnr_gt|psnr_vs_original|train_psnr_ct] [--title TITLE]

One line per (CSV, iteration count). The unpruned baseline (iterations = 0) is drawn
as a horizontal dashed line.
"""
import argparse
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--metric", default="psnr_gt")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(6, 4))
    for path in a.csvs:
        rows = list(csv.DictReader(open(path)))
        series = {}
        for r in rows:
            v = r[a.metric]
            if v in ("", "-"):
                continue
            v = float(v)
            it = int(r["iterations"])
            if it == 0:
                if math.isfinite(v):
                    ax.axhline(v, ls="--", lw=0.8, color="grey", label="no pruning")
                continue
            series.setdefault(it, []).append((float(r["removed_pct"]), v))
        for it, pts in sorted(series.items()):
            pts.sort()
            label = f"{it} iter" + (f" ({path})" if len(a.csvs) > 1 else "")
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, label=label)
    ax.set_xlabel("% of splats removed")
    ax.set_ylabel(a.metric.replace("_", " "))
    ax.set_xlim(40, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if a.title:
        ax.set_title(a.title)
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)


if __name__ == "__main__":
    main()
