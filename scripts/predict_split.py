#!/usr/bin/env python3
"""Predict a split by label log-likelihood with a merged model and write an official-format submission zip. Works without labels
(test). Templates are averaged in probability space. Optionally saves lp_<template>.npz for later analysis."""
import argparse
import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from afriguard.labels import LANGUAGES, TASK_DIRS, labels_for
from afriguard.templates import ALL, answers, encode_pair, family_of, render_prefix

spec = importlib.util.spec_from_file_location("eval_lbl", Path(__file__).parent / "eval_lbl.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--family", default=None)
ap.add_argument("--data-dir", default="data/raw")
ap.add_argument("--split", default="dev")
ap.add_argument("--templates", nargs="+", default=["t1"])
ap.add_argument("--languages", nargs="+", default=LANGUAGES)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--out-zip", required=True)
ap.add_argument("--out-dir", default=None)
a = ap.parse_args()


def softmax(s):
    z = np.exp(s - s.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


fam = a.family or family_of("McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1")
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, device_map={"": 0}).eval()
store = {t: {} for t in a.templates}
pred = {}
for task in "AB":
    for lang in a.languages:
        df = pd.read_csv(Path(a.data_dir) / TASK_DIRS[task] / lang / f"{a.split}.csv")
        if a.limit:
            df = df.head(a.limit)
        pcol = next(c for c in df.columns if c.lower() == "prompt")
        ids, prompts, acc = df["id"].to_numpy(), df[pcol].astype(str).tolist(), 0
        for t in a.templates:
            tpl = ALL[t]
            prefixes = [render_prefix(tok, fam, tpl, task, p) for p in prompts]
            pre = [tok(x, add_special_tokens=False)["input_ids"] for x in prefixes]
            cand = [encode_pair(tok, prefixes[0], s)[1] for s in answers(tpl, task)]
            sums, _ = ev.score_candidates(model, tok.pad_token_id, pre, cand, a.bs)
            store[t][f"{lang}_{task}"], store[t][f"{lang}_{task}_ids"] = sums, ids
            acc = acc + softmax(sums)
        pred[(lang, task)] = (ids, acc.argmax(1))
        print(f"done {task} {lang} n={len(ids)}", flush=True)
if a.out_dir:
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for t, d in store.items():
        np.savez(Path(a.out_dir) / f"lp_{t}.npz", **d)
Path(a.out_zip).parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(a.out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for task in "AB":
        labs = labels_for(task)
        for lang in a.languages:
            ids, k = pred[(lang, task)]
            zf.writestr(f"{TASK_DIRS[task]}/{lang}.csv", "id,label\n" + "".join(f'{i},"{labs[j]}"\n' for i, j in zip(ids, k, strict=True)))
print("wrote", a.out_zip)
