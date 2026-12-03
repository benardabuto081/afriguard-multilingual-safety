#!/usr/bin/env python3
"""Mechanical Session C selection (decision 0023, amended before launch).
S = mean(A_h, B_h, A_r, B_r); h = h1-h4 on full dev (eval_lbl), r = r1-r4 at 60 items per language (eval_lbl_paper).
Floors: B_h >= 0.59, A_r >= 0.84, and no language with >= 95% one-label Task A predictions on any h or r template.
Pass: higher S wins; if the winner beats the first argument (preferred bank, v41) by < 0.01, the first argument wins.
Usage: session_c_select.py RUN_V41 RUN_V51 (run directories containing eval_lbl and eval_lbl_paper)."""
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


def metrics(run):
    run, out, collapsed = Path(run), {}, 0
    for group, sub, names in (("h", "eval_lbl", ["h1", "h2", "h3", "h4"]), ("r", "eval_lbl_paper", ["r1", "r2", "r3", "r4"])):
        for task in "AB":
            labs, vals = labels_for(task), []
            for n in names:
                f = run / sub / f"lp_{n}.npz"
                if not f.exists():
                    continue
                z, per = np.load(f, allow_pickle=True), []
                for lang in LANGUAGES:
                    key = f"{lang}_{task}"
                    gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[z[key + "_ids"], "label"].tolist()
                    y, pred = np.array([labs.index(g) for g in gold]), z[key].argmax(1)
                    per.append(wf1(y, pred, len(labs)))
                    if task == "A" and max((pred == 0).mean(), (pred == 1).mean()) >= 0.95:
                        collapsed += 1
                vals.append(np.mean(per))
            out[f"{task}_{group}"] = float(np.mean(vals)) if vals else float("nan")
    out["collapsed_cells"] = collapsed
    out["S"] = float(np.mean([out[k] for k in ("A_h", "B_h", "A_r", "B_r")]))
    out["passes"] = bool(out["B_h"] >= 0.59 and out["A_r"] >= 0.84 and collapsed == 0)
    return out


runs = sys.argv[1:]
res = {r: metrics(r) for r in runs}
pd.set_option("display.width", 200)
print(pd.DataFrame(res).T.round(4).to_string())
ok = [r for r in runs if res[r]["passes"]]
if not ok:
    print("SELECT: none (no run passes the floors) -> redesign before refitting")
else:
    best = max(ok, key=lambda r: res[r]["S"])
    if runs[0] in ok and res[best]["S"] - res[runs[0]]["S"] < 0.01:
        best = runs[0]
    print("SELECT:", best)
