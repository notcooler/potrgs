#!/usr/bin/env python3
"""Collect milestone 7 results from the run scratch directory into per-scene CSVs.

Reads `<scratch>/logs/eval_*.log` (`potr eval` output: splats, file size) and
`<scratch>/eval/*.csv` (`potr eval --per-view`: per-image PSNR/SSIM/LPIPS) and writes,
in docs/results/m7/:
  baseline.csv  dataset,scene,psnr,ssim,lpips,mb,splats            (unpruned models)
  sweep.csv     dataset,scene,q,psnr,ssim,lpips,mb,splats          (POTR, every q run)
  potr_ft.csv   dataset,scene,q,psnr,ssim,lpips,mb,splats          (POTR-FT runs)
Metrics are means over the test views (as INRIA's metrics.py); MB = bytes / 1e6.
Usage: scripts/m7_collect.py [--scratch /root/potrgs-m7-scratch]
"""

import argparse
import csv
import glob
import os
import re

DATASETS = {
    "tandt": ["truck", "train"],
    "db": ["drjohnson", "playroom"],
    "360": ["bicycle", "flowers", "garden", "stump", "treehill", "room", "counter", "kitchen", "bonsai"],
    "nerfsynth": ["chair", "drums", "ficus", "hotdog", "lego", "materials", "mic", "ship"],
}
SCENE_DS = {s: d for d, ss in DATASETS.items() for s in ss}


def read_eval(log, per_view):
    text = open(log).read()
    splats = int(re.search(r"^splats\s+(\d+)", text, re.M).group(1))
    size = int(re.search(r"^file size\s+(\d+) bytes", text, re.M).group(1))
    rows = list(csv.DictReader(open(per_view)))
    n = len(rows)
    mean = lambda k: sum(float(r[k]) for r in rows) / n
    lp = mean("lpips") if rows and rows[0]["lpips"] != "" else float("nan")
    return dict(psnr=mean("psnr"), ssim=mean("ssim"), lpips=lp, mb=size / 1e6, splats=splats, views=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="/root/potrgs-m7-scratch")
    ap.add_argument("--out", default="docs/results/m7")
    a = ap.parse_args()
    base, sweep, ft = [], [], []
    for done in sorted(glob.glob(os.path.join(a.scratch, "logs", "eval_*.done"))):
        name = os.path.basename(done)[len("eval_"):-len(".done")]
        log = os.path.join(a.scratch, "logs", f"eval_{name}.log")
        pv = os.path.join(a.scratch, "eval", f"{name}.csv")
        if not os.path.exists(pv):
            continue
        m = read_eval(log, pv)
        if name.startswith("base_"):
            s = name[len("base_"):]
            base.append(dict(dataset=SCENE_DS[s], scene=s, **m))
            continue
        kind, rest = name.split("_", 1)  # enc_<scene>_q040 / ft_<scene>_q040
        s, qs = rest.rsplit("_", 1)
        q = int(qs[1:]) / 100
        row = dict(dataset=SCENE_DS[s], scene=s, q=q, **m)
        (sweep if kind == "enc" else ft).append(row)
    cols = ["dataset", "scene", "q", "psnr", "ssim", "lpips", "mb", "splats", "views"]
    for fname, rows in (("baseline.csv", base), ("sweep.csv", sweep), ("potr_ft.csv", ft)):
        c = [k for k in cols if not (fname == "baseline.csv" and k == "q")]
        order = {s: i for i, s in enumerate(sum(DATASETS.values(), []))}
        rows.sort(key=lambda r: (order[r["scene"]], r.get("q", 0)))
        with open(os.path.join(a.out, fname), "w") as f:
            w = csv.writer(f)
            w.writerow(c)
            for r in rows:
                w.writerow([
                    f"{r[k]:.6f}" if k in ("psnr", "lpips") else f"{r[k]:.6f}" if k == "ssim"
                    else f"{r[k]:.4f}" if k == "mb" else f"{r[k]:.2f}" if k == "q" else r[k]
                    for k in c
                ])
        print(f"{fname}: {len(rows)} rows")


if __name__ == "__main__":
    main()
