#!/usr/bin/env python3
"""Validate potr's LPIPS-VGG against INRIA's lpipsPyTorch (torch reference).

Run with a Python that has torch + torchvision (e.g. the INRIA 3DGS venv) and the
INRIA repository's `lpipsPyTorch` package on the path:

  <venv>/bin/python scripts/validate_lpips.py --inria /root/inria-3dgs \
      --renders R --gt G --ours ours.csv [--weights data/weights/lpips_vgg.bin]

`ours.csv` is `potr lpips --renders R --gt G --out ours.csv`. Images are read exactly as
INRIA's metrics.py does (PIL -> torchvision to_tensor, [:3]). The torch LPIPS is run
twice, in full f32 (TF32 disabled) and with PyTorch's defaults (cuDNN TF32 allowed on
Ampere GPUs, which is what metrics.py gets), and both are compared with ours. With
--weights the converted weights are also compared with the tensors torch loads.
"""

import argparse
import csv
import os
import struct
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inria", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--weights")
    ap.add_argument("--out", help="per-image CSV: name,ours,torch_f32,torch_default")
    a = ap.parse_args()
    sys.path.insert(0, a.inria)
    import torch
    import torchvision.transforms.functional as tf
    from PIL import Image
    from lpipsPyTorch.modules.lpips import LPIPS

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    crit = LPIPS("vgg", "0.1").to(dev)

    if a.weights:
        with open(a.weights, "rb") as f:
            b = f.read()
        assert b[:8] == b"POTRLPV1"
        pos = 8
        (count,) = struct.unpack_from("<I", b, pos)
        pos += 4
        sd = {k: v for k, v in crit.net.layers.state_dict().items()}
        lin = crit.lin.state_dict()
        maxdiff = 0.0
        for _ in range(count):
            (nl,) = struct.unpack_from("<I", b, pos)
            pos += 4
            name = b[pos:pos + nl].decode()
            pos += nl
            (nd,) = struct.unpack_from("<I", b, pos)
            pos += 4
            dims = struct.unpack_from(f"<{nd}I", b, pos)
            pos += 4 * nd
            n = 1
            for d in dims:
                n *= d
            vals = torch.tensor(struct.unpack_from(f"<{n}f", b, pos)).reshape(dims)
            pos += 4 * n
            if name.startswith("features."):
                ref = sd[name[len("features."):]].cpu()
            else:
                ref = lin[name.replace("lin", "").replace(".weight", ".1.weight")].cpu()
            maxdiff = max(maxdiff, (vals - ref).abs().max().item())
        print(f"converted weights vs torch: max abs diff {maxdiff}")

    ours = {}
    with open(a.ours) as f:
        for r in csv.DictReader(f):
            ours[r["name"]] = float(r["lpips"])
    names = sorted(ours)
    rows = []
    for name in names:
        x = tf.to_tensor(Image.open(os.path.join(a.renders, name))).unsqueeze(0)[:, :3].to(dev)
        y = tf.to_tensor(Image.open(os.path.join(a.gt, name))).unsqueeze(0)[:, :3].to(dev)
        with torch.no_grad():
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            v32 = crit(x, y).item()
            torch.backends.cudnn.allow_tf32 = True
            vdef = crit(x, y).item()
        rows.append((name, ours[name], v32, vdef))
    d32 = [abs(o - t) for _, o, t, _ in rows]
    ddef = [abs(o - t) for _, o, _, t in rows]
    n = len(rows)
    mean = lambda i: sum(r[i] for r in rows) / n
    print(f"{n} images; mean LPIPS ours {mean(1):.7f}  torch f32 {mean(2):.7f}  torch default {mean(3):.7f}")
    print(f"ours vs torch f32:     max abs diff {max(d32):.3e}  mean {sum(d32) / n:.3e}")
    print(f"ours vs torch default: max abs diff {max(ddef):.3e}  mean {sum(ddef) / n:.3e}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("name,ours,torch_f32,torch_default\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]:.9f},{r[2]:.9f},{r[3]:.9f}\n")


if __name__ == "__main__":
    main()
