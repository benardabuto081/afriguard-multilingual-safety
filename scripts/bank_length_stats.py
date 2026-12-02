#!/usr/bin/env python3
"""Pre-flight audit of a training bank (tokenizer only, no GPU): sequence lengths vs max_len, answer token counts, rendered skeletons.
Run: uv run --with transformers --with tokenizers python scripts/bank_length_stats.py --bank v41"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from afriguard.data import load_split
from afriguard.labels import LANGUAGES
from afriguard.templates import ALL, BANKS, answers, encode_pair, family_of, render_prefix

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1")
ap.add_argument("--bank", default="v41")
ap.add_argument("--per-language", type=int, default=60)
ap.add_argument("--longest", type=int, default=10)
ap.add_argument("--max-len", type=int, default=640)
ap.add_argument("--show", nargs="*", default=["q5", "u3", "p5"])
a = ap.parse_args()
tok, fam = AutoTokenizer.from_pretrained(a.model), family_of(a.model)
rng = np.random.default_rng(0)
rand, long_ = [], []
for lang in LANGUAGES:
    p = load_split("data/raw", "A", lang, "train")["prompt"].astype(str).tolist()
    rand += [p[i] for i in rng.choice(len(p), size=min(a.per_language, len(p)), replace=False)]
    long_ += sorted(p, key=len)[-a.longest:]
weights = Counter(t.name for t in BANKS[a.bank])
rows = []
for name, w in sorted(weights.items()):
    tpl = ALL[name]
    for task in "AB":
        pre0 = render_prefix(tok, fam, tpl, task, rand[0])
        ans = max(len(encode_pair(tok, pre0, s)[1]) for s in answers(tpl, task))

        def length(prompt, tpl=tpl, task=task, ans=ans):
            return len(tok(render_prefix(tok, fam, tpl, task, prompt), add_special_tokens=False)["input_ids"]) + ans + 1

        nr, nl = np.array([length(x) for x in rand]), np.array([length(x) for x in long_])
        rows.append({"template": name, "task": task, "weight": w, "ans_tok": ans, "mean": nr.mean(), "p95": np.quantile(nr, 0.95),
                     "max": nr.max(), "frac_rand_over": float((nr > a.max_len).mean()), "frac_long_over": float((nl > a.max_len).mean())})
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(df.sort_values("frac_long_over", ascending=False).round(3).head(14).to_string(index=False))
tot = df.weight.sum()
print(f"\nbank {a.bank}: {tot} entries, mean tokens {np.average(df['mean'], weights=df.weight):.0f}, weighted share over {a.max_len} "
      f"(random prompts) {np.average(df.frac_rand_over, weights=df.weight):.4f}, (longest prompts) {np.average(df.frac_long_over, weights=df.weight):.4f}")
for n in a.show:
    if n in ALL:
        for task in "AB":
            print(f"\n[{n}/{task}] answers {answers(ALL[n], task)[:3]}")
            print(repr(render_prefix(tok, fam, ALL[n], task, "<PROMPT>"))[:700])
