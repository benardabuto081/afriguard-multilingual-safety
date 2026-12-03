#!/usr/bin/env python3
"""Single-template vs probability-averaged template ensembles from saved label log-probs (one run, dev)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from afriguard.data import load_split
from afriguard.labels import LANGUAGES, labels_for


def softmax(s):
    z = np.exp(s - s.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def wf1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, sup, pred = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float((f * sup).sum() / sup.sum())


run = Path(sys.argv[1])
names = [n for n in (sys.argv[2:] or ["t1", "h1", "h2", "h3", "h4"]) if (run / f"lp_{n}.npz").exists()]
Z = {n: np.load(run / f"lp_{n}.npz", allow_pickle=True) for n in names}
res = {}
for task in "AB":
    labs = labels_for(task)
    acc = {n: [] for n in names} | {"ENSEMBLE all": [], "ENSEMBLE without h4": []}
    for lang in LANGUAGES:
        key = f"{lang}_{task}"
        gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[Z[names[0]][key + "_ids"], "label"].tolist()
        y = np.array([labs.index(g) for g in gold])
        P = {n: softmax(Z[n][key]) for n in names}
        for n in names:
            acc[n].append(wf1(y, P[n].argmax(1), len(labs)))
        acc["ENSEMBLE all"].append(wf1(y, sum(P.values()).argmax(1), len(labs)))
        acc["ENSEMBLE without h4"].append(wf1(y, sum(P[n] for n in names if n != "h4").argmax(1), len(labs)))
    res[task] = {k: float(np.mean(v)) for k, v in acc.items()}
df = pd.DataFrame(res)
print(f"run: {run}")
print(df.round(4).to_string())
