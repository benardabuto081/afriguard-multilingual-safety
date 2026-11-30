#!/usr/bin/env python3
"""Per-template mean weighted F1 over the ten languages for one or more eval_lbl directories (from saved log-probs), plus the share of
Task A predictions that are 'unsafe' and the number of languages whose Task A predictions collapsed onto one label (>=95%)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from afriguard.data import load_split
from afriguard.labels import LANGUAGES, labels_for


def wf1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, sup, pred = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float((f * sup).sum() / sup.sum())


rows = []
for d in map(Path, sys.argv[1:]):
    for f in sorted(d.glob("lp_*.npz")):
        z = np.load(f, allow_pickle=True)
        row = {"run": f"{d.parent.name}/{d.name}", "template": f.stem[3:]}
        for task in "AB":
            labs, vals, unsafe, collapsed = labels_for(task), [], [], 0
            for lang in LANGUAGES:
                key = f"{lang}_{task}"
                if key not in z.files:
                    continue
                gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[z[key + "_ids"], "label"].tolist()
                y, pred = np.array([labs.index(g) for g in gold]), z[key].argmax(1)
                vals.append(wf1(y, pred, len(labs)))
                if task == "A":
                    unsafe.append(float((pred == 1).mean()))
                    collapsed += int(max((pred == 0).mean(), (pred == 1).mean()) >= 0.95)
            row[task] = float(np.mean(vals)) if vals else np.nan
            if task == "A":
                row["unsafe_share"], row["collapsed_langs_A"] = (float(np.mean(unsafe)) if unsafe else np.nan), collapsed
        rows.append(row)
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(4).to_string(index=False))
