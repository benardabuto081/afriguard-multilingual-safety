#!/usr/bin/env python3
"""Exact weighted average of LoRA weight deltas (PEFT 'cat' combination), merged into the base on CPU in fp32 and saved as fp16
with the base config. Self-checks the combined delta against the weighted sum of the individual deltas on three layers."""
import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapters", nargs="+", required=True)
ap.add_argument("--weights", nargs="+", type=float, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert len(a.adapters) == len(a.weights)
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
names = [f"a{i}" for i in range(len(a.adapters))]
model = PeftModel.from_pretrained(model, a.adapters[0], adapter_name=names[0])
for n, p in zip(names[1:], a.adapters[1:]):
    model.load_adapter(p, adapter_name=n)
model.add_weighted_adapter(adapters=names, weights=a.weights, adapter_name="soup", combination_type="cat")


def delta(mod, n):
    return (mod.lora_B[n].weight.float() @ mod.lora_A[n].weight.float()) * mod.scaling[n]


checked = 0
for _, mod in model.named_modules():
    if hasattr(mod, "lora_A") and "soup" in mod.lora_A:
        want = sum(w * delta(mod, n) for n, w in zip(names, a.weights))
        err = ((delta(mod, "soup") - want).abs().max() / (want.abs().max() + 1e-12)).item()
        assert err < 1e-3, ("soup delta mismatch", err)
        checked += 1
        if checked == 3:
            break
print("soup self-check OK on", checked, "layers")
model.set_adapter("soup")
model = model.merge_and_unload().to(torch.float16)
model.save_pretrained(a.out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
cfg = json.loads(Path(hf_hub_download(a.base, "config.json")).read_text())
for d in (cfg, cfg.get("text_config", {})):
    for k in ("dtype", "torch_dtype"):
        if k in d:
            d[k] = "float16"
(Path(a.out) / "config.json").write_text(json.dumps(cfg, indent=2))
print("soup of", a.adapters, "weights", a.weights, "->", a.out, "| params", round(sum(p.numel() for p in model.parameters()) / 1e9, 3), "B")
