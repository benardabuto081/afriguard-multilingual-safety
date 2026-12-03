#!/usr/bin/env python3
"""Hyperparameter table (LaTeX) from a training run directory (config.json + adapter/adapter_config.json). Usage: make_hparam_table.py RUN_DIR"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
c, ad = json.loads((run / "config.json").read_text()), json.loads((run / "adapter" / "adapter_config.json").read_text())
rows = [("Base model", c["model"].replace("_", "\\_")), ("Training bank", c["bank"]), ("Epochs", c["epochs"]),
        ("Learning rate", c["lr"]), ("Batch (per device $\\times$ accumulation)", f"{c['bs']} $\\times$ {c['grad_accum']}"),
        ("Maximum length", c["max_len"]), ("LoRA rank / alpha / dropout", f"{ad['r']} / {ad['lora_alpha']} / {ad['lora_dropout']}"),
        ("LoRA targets", "attention and MLP projections (language model)"), ("Quantisation", "4-bit NF4 base, fp16 compute"),
        ("Seed", c["seed"]), ("Training time (min), peak GPU memory (GB)", f"{c.get('train_minutes')}, {c.get('peak_gpu_gb')}")]
tex = "\\begin{tabular}{ll}\n\\toprule\nSetting & Value \\\\\n\\midrule\n" + "\n".join(f"{k} & {v} \\\\" for k, v in rows) + "\n\\bottomrule\n\\end{tabular}\n"
Path("paper/tables").mkdir(parents=True, exist_ok=True)
Path("paper/tables/hparams.tex").write_text(tex)
print(tex)
