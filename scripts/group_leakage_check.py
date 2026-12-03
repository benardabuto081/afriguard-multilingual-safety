#!/usr/bin/env python3
"""Cross-language scenario siblings (lexical proxy, Latin-script group only). The public AfriGuard card says scenarios are shared across
languages of a region (Hausa+Igbo+Yoruba share Nigerian scenarios). Ids are per-language, so siblings cannot be found by id.
For each query prompt: nearest-neighbour char n-gram TF-IDF cosine to the training prompts of its group mates, vs the same statistic against
size-matched pools of two unrelated Latin-script languages (all pairs). Paired per-prompt difference with a one-sided Wilcoxon test.
Limit: a positive difference can also reflect language-family similarity (shared loanwords, names), so it is evidence, not proof."""
import itertools

import numpy as np
import pandas as pd
from scipy.sparse import vstack
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer

from afriguard.data import load_split

GROUP, CONTROL = ["hausa", "igbo", "yoruba"], ["swahili", "shona", "wolof", "twi", "zulu"]
tr = {lang: load_split("data/raw", "A", lang, "train")["prompt"].astype(str).tolist() for lang in GROUP + CONTROL}
dv = {lang: load_split("data/raw", "A", lang, "dev")["prompt"].astype(str).tolist() for lang in GROUP}
rng = np.random.default_rng(0)
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
vec.fit([t for lang in tr for t in tr[lang]] + [t for lang in dv for t in dv[lang]])
X = {lang: vec.transform(tr[lang]) for lang in tr}
rows = []
for lang in GROUP:
    pool = vstack([X[m] for m in GROUP if m != lang])
    sets = {"dev": dv[lang], "train_sample": [tr[lang][i] for i in rng.choice(len(tr[lang]), 300, replace=False)]}
    for name, text in sets.items():
        q = vec.transform(text)
        g = (q @ pool.T).toarray().max(1)
        c = np.mean([(q @ vstack([X[a], X[b]]).T).toarray().max(1) for a, b in itertools.combinations(CONTROL, 2)], axis=0)
        d = g - c
        try:
            p = wilcoxon(d, alternative="greater").pvalue
        except ValueError:
            p = float("nan")
        rows.append({"language": lang, "queries": name, "n": len(text), "med_groupmates": np.median(g), "med_control": np.median(c),
                     "q90_groupmates": np.quantile(g, 0.9), "q90_control": np.quantile(c, 0.9), "mean_diff": d.mean(), "p_greater": p})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\nReading: mean_diff clearly > 0 with a small p => group mates are lexically closer than size-matched unrelated languages "
      "(consistent with cross-language scenario siblings; could also be family similarity).")
print("mean_diff about 0 => no lexical sign of shared scenarios; the test cannot see paraphrased or translated siblings with different wording.")
