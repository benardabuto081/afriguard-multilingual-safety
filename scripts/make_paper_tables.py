#!/usr/bin/env python3
"""LaTeX (booktabs) tables for the paper, computed from saved label log-probs; no number is typed by hand."""
from pathlib import Path

import numpy as np

from afriguard.data import load_split
from afriguard.labels import LANGUAGES, labels_for


def wf1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, sup, pred = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float((f * sup).sum() / sup.sum())


def scores(run_dir):
    out = {}
    for f in sorted(Path(run_dir).glob("lp_*.npz")):
        z = np.load(f, allow_pickle=True)
        res = {}
        for task in "AB":
            labs, vals = labels_for(task), []
            for lang in LANGUAGES:
                key = f"{lang}_{task}"
                if key in z.files:
                    gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[z[key + "_ids"], "label"].tolist()
                    vals.append(wf1(np.array([labs.index(g) for g in gold]), z[key].argmax(1), len(labs)))
            res[task] = float(np.mean(vals)) if vals else float("nan")
        out[f.stem[3:]] = res
    return out


def mean_over(sc, names, task):
    v = [sc[n][task] for n in names if n in sc]
    return float(np.mean(v)) if v else float("nan")


def fmt(x):
    return "--" if np.isnan(x) else "%.3f" % x


def table(header, rows, cols):
    return ("\\begin{tabular}{l" + "c" * cols + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


base, HELD, PROBE = Path("experiments/multitask"), ["h1", "h2", "h3", "h4"], ["s4", "s5", "s6"]
MAIN = [("Tiny Aya Earth, class-name bank", "e2p_full/eval_lbl"), ("AfriqueQwen 20L, class-name bank", "afq_v1bank/eval_lbl"),
        ("AfriqueQwen 20L, v2 bank, seed 42", "afq_full_v2/eval_lbl"), ("AfriqueQwen 20L, v2 bank, seed 43", "afq_s43/eval_lbl"),
        ("Soup of the two v2 seeds", "afq_soup/eval_lbl"),
        ("AfriqueQwen 50L, bank v41", "afq50_v41_s42/eval_lbl"), ("AfriqueQwen 50L, bank v51", "afq50_v51_s42/eval_lbl")]
rows = []
for label, d in MAIN:
    sc = scores(base / d)
    rows.append("{} & {} & {} & {} & {} \\\\".format(label, fmt(mean_over(sc, HELD, "A")), fmt(mean_over(sc, HELD, "B")),
                                                     fmt(mean_over(sc, PROBE, "A")), fmt(mean_over(sc, PROBE, "B"))))
Path("paper/tables").mkdir(parents=True, exist_ok=True)
Path("paper/tables/main.tex").write_text(table("Model & A (h1--h4) & B (h1--h4) & A (s4--s6) & B (s4--s6)", rows, 4))
v2, v3 = scores(base / "pilot_afq50_v2/eval_lbl_paper"), scores(base / "pilot_afq50_v3/eval_lbl_paper")
rows = ["{} & {} & {} & {} & {} \\\\".format(t, fmt(v2[t]["A"]), fmt(v3[t]["A"]), fmt(v2[t]["B"]), fmt(v3[t]["B"]))
        for t in ["p1", "p3", "p5", "pu1", "pu5", "r1", "r2", "r3", "r4"] if t in v2 and t in v3]
Path("paper/tables/paper_prompts.tex").write_text(table("Template & A (v2 bank) & A (v3 bank) & B (v2 bank) & B (v3 bank)", rows, 4))
print(Path("paper/tables/main.tex").read_text())
print(Path("paper/tables/paper_prompts.tex").read_text())
