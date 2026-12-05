#!/usr/bin/env python3
"""Session E rule (decision 0024, fixed before any result). Per run: B_h >= 0.59 (h1-h4, full dev); A_r4 = mean A over r1-r4 >= 0.84;
A >= 0.80 on each of r5, r6, r7; no language with >= 95% one-label Task A predictions on any h or r1-r7 template (sum scoring).
(r templates: 60 items per language.) Informational: A on pu1/pu3/pu5 and the same A means under per-char scoring.
Verdict: both seeds pass -> SOUP; one passes -> that run; none -> REDESIGN. Usage: session_e_select.py RUN [RUN ...]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from afriguard.data import load_split
from afriguard.labels import LANGUAGES, labels_for
from afriguard.templates import ALL, answers


def wf1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, sup, pred = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float((f * sup).sum() / sup.sum())


def cell(run, sub, name, task, rule="sum"):
    f = Path(run) / sub / f"lp_{name}.npz"
    if not f.exists():
        return float("nan"), 0
    z, labs, vals, collapsed = np.load(f, allow_pickle=True), labels_for(task), [], 0
    chars = np.array([len(x.strip()) for x in answers(ALL[name], task)], dtype=float)
    for lang in LANGUAGES:
        key = f"{lang}_{task}"
        gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[z[key + "_ids"], "label"].tolist()
        y, s = np.array([labs.index(g) for g in gold]), z[key]
        pred = (s / chars if rule == "char" else s).argmax(1)
        vals.append(wf1(y, pred, len(labs)))
        if task == "A" and max((pred == 0).mean(), (pred == 1).mean()) >= 0.95:
            collapsed += 1
    return float(np.mean(vals)), collapsed


def metrics(run):
    h = ["h1", "h2", "h3", "h4"]
    out, coll = {}, 0
    out["A_h"] = np.nanmean([cell(run, "eval_lbl", n, "A")[0] for n in h])
    out["B_h"] = np.nanmean([cell(run, "eval_lbl", n, "B")[0] for n in h])
    for n in h:
        coll += cell(run, "eval_lbl", n, "A")[1]
    for n in ["r1", "r2", "r3", "r4", "r5", "r6", "r7"]:
        a, c = cell(run, "eval_lbl_paper", n, "A")
        out[f"A_{n}"], coll = a, coll + c
    out["A_r4"] = float(np.nanmean([out[f"A_r{i}"] for i in (1, 2, 3, 4)]))
    out["A_pu"] = float(np.nanmean([cell(run, "eval_lbl_paper", n, "A")[0] for n in ("pu1", "pu3", "pu5")]))
    out["A_r_char"] = float(np.nanmean([cell(run, "eval_lbl_paper", n, "A", "char")[0] for n in ("r1", "r2", "r3", "r4", "r5", "r6", "r7")]))
    out["collapsed_cells"] = coll
    out["passes"] = bool(out["B_h"] >= 0.59 and out["A_r4"] >= 0.84 and min(out["A_r5"], out["A_r6"], out["A_r7"]) >= 0.80 and coll == 0)
    return out


runs = sys.argv[1:]
res = {r: metrics(r) for r in runs}
pd.set_option("display.width", 220)
print(pd.DataFrame(res).T.round(4).to_string())
ok = [r for r in runs if res[r]["passes"]]
print("VERDICT:", "SOUP " + " + ".join(ok) if len(ok) == len(runs) > 1 else (ok[0] if len(ok) == 1 else "REDESIGN") if ok else "REDESIGN")
