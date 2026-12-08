#!/usr/bin/env python3
"""Fetch and convert the LPIPS (VGG, v0.1) weights used by INRIA's metrics.py.

INRIA 3DGS metrics.py calls lpipsPyTorch's `lpips(x, y, net_type='vgg')`, which uses
  - torchvision `vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features`
    https://download.pytorch.org/models/vgg16-397923af.pth
  - the LPIPS v0.1 linear layers of richzhang/PerceptualSimilarity
    https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth

Both files are in PyTorch's legacy (pre-1.6, non-zip) serialization format. This
script parses them with the Python standard library only (no torch needed), checks
their sha256, and writes the 13 conv layers of vgg16.features (weight + bias) and the
5 linear-layer weights to `data/weights/lpips_vgg.bin`:

  magic b"POTRLPV1", u32 tensor count, then per tensor:
  u32 name length, name (utf-8), u32 ndim, u32 dims[ndim], f32 data (little-endian,
  row-major, PyTorch layout).

Names: features.{0,2,5,7,10,12,14,17,19,21,24,26,28}.{weight,bias}, lin{0..4}.weight.
Usage: scripts/fetch_lpips_weights.py [--out data/weights] [--keep-sources]
"""

import argparse
import collections
import hashlib
import os
import pickle
import struct
import sys
import urllib.request

SOURCES = {
    "vgg16-397923af.pth": (
        "https://download.pytorch.org/models/vgg16-397923af.pth",
        "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    ),
    "lpips_v0.1_vgg.pth": (
        "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth",
        "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
    ),
}
VGG_CONVS = [0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28]
ELEM = {"FloatStorage": ("f", 4)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, dest_dir):
    url, digest = SOURCES[name]
    path = os.path.join(dest_dir, name)
    if not os.path.exists(path):
        print(f"downloading {url}")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    got = sha256(path)
    if got != digest:
        sys.exit(f"sha256 mismatch for {path}: {got} != {digest}")
    print(f"{name}: sha256 {got} ok")
    return path


class Storage:
    def __init__(self, key, dtype):
        self.key, self.dtype, self.data = key, dtype, None


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)

    def values(self):
        """Row-major f32 values (handles any stride)."""
        fmt, es = ELEM[self.storage.dtype]
        n = len(self.storage.data) // es
        flat = struct.unpack(f"<{n}{fmt}", self.storage.data)
        out = []
        dims = self.size

        def rec(d, base):
            if d == len(dims):
                out.append(flat[base])
                return
            for i in range(dims[d]):
                rec(d + 1, base + i * self.stride[d])

        if dims and self.stride == contiguous_stride(dims):
            count = 1
            for s in dims:
                count *= s
            return list(flat[self.offset:self.offset + count])
        rec(0, self.offset)
        return out


def contiguous_stride(dims):
    st, acc = [], 1
    for s in reversed(dims):
        st.append(acc)
        acc *= s
    return tuple(reversed(st))


def rebuild_tensor(storage, offset, size, stride, *rest):
    return Tensor(storage, offset, size, stride)


class LegacyUnpickler(pickle.Unpickler):
    def __init__(self, f, storages):
        super().__init__(f, encoding="latin1")
        self.storages = storages

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return rebuild_tensor
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name in ELEM:
            return name
        raise pickle.UnpicklingError(f"unexpected global {module}.{name}")

    def persistent_load(self, pid):
        typename, storage_type, key, _location, _size = pid[:5]
        assert typename == "storage", pid
        if key not in self.storages:
            self.storages[key] = Storage(key, storage_type)
        return self.storages[key]


def load_legacy(path):
    """torch.load for the legacy format, float tensors only."""
    with open(path, "rb") as f:
        magic = pickle.load(f)
        assert magic == 0x1950A86A20F9469CFC6C, "not a legacy torch file"
        assert pickle.load(f) == 1001, "unexpected protocol version"
        sys_info = pickle.load(f)
        assert sys_info.get("little_endian", True)
        storages = {}
        obj = LegacyUnpickler(f, storages).load()
        keys = pickle.load(f)
        for key in keys:
            (n,) = struct.unpack("<q", f.read(8))
            _, es = ELEM[storages[key].dtype]
            storages[key].data = f.read(n * es)
            assert len(storages[key].data) == n * es
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/weights")
    ap.add_argument("--keep-sources", action="store_true", help="keep the downloaded .pth files")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vgg_path = fetch("vgg16-397923af.pth", a.out)
    lin_path = fetch("lpips_v0.1_vgg.pth", a.out)
    vgg = load_legacy(vgg_path)
    lin = load_legacy(lin_path)
    tensors = []
    for i in VGG_CONVS:
        for p in ("weight", "bias"):
            tensors.append((f"features.{i}.{p}", vgg[f"features.{i}.{p}"]))
    for i in range(5):
        tensors.append((f"lin{i}.weight", lin[f"lin{i}.model.1.weight"]))
    out = os.path.join(a.out, "lpips_vgg.bin")
    with open(out, "wb") as f:
        f.write(b"POTRLPV1")
        f.write(struct.pack("<I", len(tensors)))
        for name, t in tensors:
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", len(t.size)))
            f.write(struct.pack(f"<{len(t.size)}I", *t.size))
            vals = t.values()
            f.write(struct.pack(f"<{len(vals)}f", *vals))
            print(f"  {name:22s} {t.size}")
    print(f"wrote {out} sha256 {sha256(out)}")
    if not a.keep_sources:
        os.remove(vgg_path)


if __name__ == "__main__":
    main()
