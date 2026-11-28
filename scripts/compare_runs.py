#!/usr/bin/env python3
"""Paired comparison of two label-log-likelihood runs over shared templates: per-language weighted F1 (all ten
languages), paired bootstrap confidence intervals over dev items, and prediction-distribution diagnostics.
diff = run_a - run_b. No prompt text is printed."""
import argparse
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


def score(y, preds, k, idx=slice(None)):
    return float(np.mean([wf1(y[idx], p[idx], k) for p in preds]))


ap = argparse.ArgumentParser()
ap.add_argument("run_a")
ap.add_argument("run_b")
ap.add_argument("--templates", nargs="+")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
ra, rb = Path(a.run_a), Path(a.run_b)


def avail(d):
    return {p.stem[3:] for p in d.glob("lp_*.npz")}


tn = sorted(a.templates or (avail(ra) & avail(rb)))
print(f"A = {ra}\nB = {rb}\nshared templates: {tn}   diff = A - B   95% paired bootstrap over dev items ({a.boot} draws)")
Z = {(r, t): np.load(d / f"lp_{t}.npz", allow_pickle=True) for r, d in (("a", ra), ("b", rb)) for t in tn}
data = {}
for task in "AB":
    labs = labels_for(task)
    for lang in LANGUAGES:
        ids = Z[("a", tn[0])][f"{lang}_{task}_ids"]
        for key in Z:
            assert (Z[key][f"{lang}_{task}_ids"] == ids).all(), (key, lang, task)
        gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[ids, "label"].tolist()
        y = np.array([labs.index(g) for g in gold])
        pa = [Z[("a", t)][f"{lang}_{task}"].argmax(1) for t in tn]
        pb = [Z[("b", t)][f"{lang}_{task}"].argmax(1) for t in tn]
        data[(task, lang)] = (y, pa, pb, len(labs))

rng = np.random.default_rng(0)
pd.set_option("display.width", 200)
out = []
for task in "AB":
    boots = np.zeros((a.boot, len(LANGUAGES)))
    rows = []
    for j, lang in enumerate(LANGUAGES):
        y, pa, pb, k = data[(task, lang)]
        rows.append({"language": lang, "A": score(y, pa, k), "B": score(y, pb, k)})
        for b in range(a.boot):
            idx = rng.integers(0, len(y), len(y))
            boots[b, j] = score(y, pa, k, idx) - score(y, pb, k, idx)
    df = pd.DataFrame(rows)
    df["diff"] = df.A - df.B
    df["lo"], df["hi"] = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    mean_b = boots.mean(1)
    df.loc[len(df)] = ["MEAN", df.A.mean(), df.B.mean(), df.A.mean() - df.B.mean(), *np.percentile(mean_b, [2.5, 97.5])]
    df["sig"] = np.where((df.lo > 0) | (df.hi < 0), "*", "")
    df.insert(0, "task", task)
    print(f"\n== Task {task}: weighted F1 averaged over shared templates ==")
    print(df.drop(columns="task").round(3).to_string(index=False))
    out.append(df)

t0 = tn[0]
print(f"\n== Prediction distribution on template {t0} (A: share predicted unsafe; B: largest class share / classes with >=5%) ==")
diag = []
for lang in LANGUAGES:
    row = {"language": lang}
    for name, ix in (("A", 1), ("B", 2)):
        yA, pa, pb, _ = data[("A", lang)]
        row[f"unsafe_{name}"] = round(float(((pa if name == "A" else pb)[0] == 1).mean()), 2)
        yB, qa, qb, kB = data[("B", lang)]
        cnt = np.bincount((qa if name == "A" else qb)[0], minlength=kB) / len(yB)
        row[f"topcls_{name}"] = round(float(cnt.max()), 2)
        row[f"ncls_{name}"] = int((cnt >= 0.05).sum())
    diag.append(row)
print(pd.DataFrame(diag).to_string(index=False))
Path("results/reports").mkdir(parents=True, exist_ok=True)
pd.concat(out).to_csv(f"results/reports/compare_{ra.parent.name}_vs_{rb.parent.name}.csv", index=False)
