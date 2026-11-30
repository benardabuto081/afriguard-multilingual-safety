#!/usr/bin/env python3
"""Make a merged checkpoint a drop-in replacement for its base repo: copy the base config (architecture, model_type) and set the
dtype fields to float16 (the dtype the weights were saved in). Check tensor names first with check_checkpoint_layout.py."""
import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--merged", required=True)
a = ap.parse_args()
out = Path(a.merged)
cfg = json.loads(Path(hf_hub_download(a.base, "config.json")).read_text())
old = json.loads((out / "config.json").read_text())
for d in (cfg, cfg.get("text_config", {})):
    for k in ("dtype", "torch_dtype"):
        if k in d:
            d[k] = "float16"
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print("architectures:", old.get("architectures"), "->", cfg.get("architectures"), "| model_type:", old.get("model_type"), "->", cfg.get("model_type"))
