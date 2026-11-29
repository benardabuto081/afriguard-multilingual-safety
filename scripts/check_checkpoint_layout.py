#!/usr/bin/env python3
"""Compare tensor names/shapes of a merged local checkpoint with its base Hub repo (headers only, no weights loaded)."""
import argparse
import glob
import json
import os

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--merged", required=True)
a = ap.parse_args()
meta = HfApi().get_safetensors_metadata(a.base)
base = {n: tuple(t.shape) for f in meta.files_metadata.values() for n, t in f.tensors.items()}
merged = {}
for p in sorted(glob.glob(os.path.join(a.merged, "*.safetensors"))):
    with safe_open(p, framework="pt") as f:
        for n in f.keys():  # noqa: SIM118
            merged[n] = tuple(f.get_slice(n).get_shape())
only_base = sorted(set(base) - set(merged))
only_merged = sorted(set(merged) - set(base))
shape_diff = sorted(n for n in set(base) & set(merged) if base[n] != merged[n])
print(f"base tensors {len(base)} | merged tensors {len(merged)} | only in base {len(only_base)} | "
      f"only in merged {len(only_merged)} | shape mismatches {len(shape_diff)}")
for label, names in (("only in base", only_base), ("only in merged", only_merged), ("shape mismatch", shape_diff)):
    for n in names[:5]:
        print(f"  {label}: {n}")
with open(hf_hub_download(a.base, "config.json")) as fh:
    bc = json.load(fh)
with open(os.path.join(a.merged, "config.json")) as fh:
    mc = json.load(fh)
print("architectures  base:", bc.get("architectures"), "| merged:", mc.get("architectures"))
print("model_type     base:", bc.get("model_type"), "| merged:", mc.get("model_type"))
print("LAYOUT:", "IDENTICAL" if not (only_base or only_merged or shape_diff) else "DIFFERS")
