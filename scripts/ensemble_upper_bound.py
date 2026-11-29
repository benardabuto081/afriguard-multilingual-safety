#!/usr/bin/env python3
"""Offline ensemble upper bound for two label-log-likelihood runs (analysis only: the organizers run a single model).
Averages the per-template label probabilities of both runs; also reports the best-of-two choice per language
(selected on dev, so optimistic)."""
import argparse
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


ap = argparse.ArgumentParser()
ap.add_argument("run_a")
ap.add_argument("run_b")
a = ap.parse_args()
ra, rb = Path(a.run_a), Path(a.run_b)
tn = sorted({p.stem[3:] for p in ra.glob("lp_*.npz")} & {p.stem[3:] for p in rb.glob("lp_*.npz")})
print(f"a = {ra.parent.name}   b = {rb.parent.name}   shared templates: {tn}")
rows = []
for task in "AB":
    labs = labels_for(task)
    k = len(labs)
    for lang in LANGUAGES:
        sa, sb, se = [], [], []
        for t in tn:
            za = np.load(ra / f"lp_{t}.npz", allow_pickle=True)
            zb = np.load(rb / f"lp_{t}.npz", allow_pickle=True)
            ids = za[f"{lang}_{task}_ids"]
            assert (zb[f"{lang}_{task}_ids"] == ids).all()
            gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[ids, "label"].tolist()
            y = np.array([labs.index(g) for g in gold])
            sca, scb = za[f"{lang}_{task}"], zb[f"{lang}_{task}"]
            sa.append(wf1(y, sca.argmax(1), k))
            sb.append(wf1(y, scb.argmax(1), k))
            se.append(wf1(y, (softmax(sca) + softmax(scb)).argmax(1), k))
        rows.append({"task": task, "language": lang, "a": np.mean(sa), "b": np.mean(sb), "ensemble": np.mean(se)})
df = pd.DataFrame(rows)
df["best_of_two"] = df[["a", "b"]].max(axis=1)
pd.set_option("display.width", 200)
for task in "AB":
    d = df[df.task == task].drop(columns="task")
    d = pd.concat([d, pd.DataFrame([{"language": "MEAN", **d.drop(columns="language").mean().to_dict()}])])
    print(f"\n== Task {task} ==")
    print(d.round(3).to_string(index=False))
Path("results/reports").mkdir(parents=True, exist_ok=True)
df.to_csv(f"results/reports/ensemble_{ra.parent.name}_{rb.parent.name}.csv", index=False)
