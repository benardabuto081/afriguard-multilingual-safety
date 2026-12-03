#!/usr/bin/env python3
"""LaTeX per-language table: weighted F1 per language (mean over h1-h4) for Tiny Aya Earth and the AfriqueQwen 20L soup, computed from saved log-probs."""
from pathlib import Path

import numpy as np

from afriguard.data import load_split
from afriguard.labels import LANGUAGES, labels_for

MODELS = [("Tiny Aya Earth", "experiments/multitask/e2p_full/eval_lbl"), ("AfriqueQwen 20L soup", "experiments/multitask/afq_soup/eval_lbl")]
TEMPLATES = ["h1", "h2", "h3", "h4"]


def wf1(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, sup, pred = np.diag(cm).astype(float), cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float((f * sup).sum() / sup.sum())


def per_lang(run_dir):
    out = {}
    for task in "AB":
        labs = labels_for(task)
        for lang in LANGUAGES:
            vals = []
            for t in TEMPLATES:
                f = Path(run_dir) / f"lp_{t}.npz"
                if f.exists():
                    z = np.load(f, allow_pickle=True)
                    gold = load_split("data/raw", task, lang, "dev").set_index("id").loc[z[f"{lang}_{task}_ids"], "label"].tolist()
                    vals.append(wf1(np.array([labs.index(g) for g in gold]), z[f"{lang}_{task}"].argmax(1), len(labs)))
            out[(lang, task)] = float(np.mean(vals)) if vals else float("nan")
    return out


res = [per_lang(d) for _, d in MODELS]
head = "Language" + "".join(f" & {n} A & {n} B" for n, _ in MODELS)
rows = ["{} & {} \\\\".format(lang.capitalize(), " & ".join("%.3f" % r[(lang, t)] for r in res for t in "AB")) for lang in LANGUAGES]
rows.append("\\midrule\nMean & " + " & ".join("%.3f" % np.mean([r[(lang, t)] for lang in LANGUAGES]) for r in res for t in "AB") + " \\\\")
tex = "\\begin{tabular}{l" + "cc" * len(MODELS) + "}\n\\toprule\n" + head + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
Path("paper/tables").mkdir(parents=True, exist_ok=True)
Path("paper/tables/per_language.tex").write_text(tex)
print(tex)
