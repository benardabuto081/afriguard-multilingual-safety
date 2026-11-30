#!/usr/bin/env python3
"""Is dev closer to train than unseen scenarios would be? Nearest-neighbour char n-gram TF-IDF cosine similarity of dev prompts
to train, compared with leave-one-out similarity of train prompts to other train prompts (per language). The paper's test split
uses unseen scenarios; if dev looks like train-vs-train, dev probably contains scenario siblings of train items."""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import TfidfVectorizer

from afriguard.data import load_split
from afriguard.labels import LANGUAGES

rows = []
for lang in LANGUAGES:
    tr = load_split("data/raw", "A", lang, "train")["prompt"].astype(str).tolist()
    dv = load_split("data/raw", "A", lang, "dev")["prompt"].astype(str).tolist()
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(tr + dv)
    Xt, Xd = X[:len(tr)], X[len(tr):]
    st = (Xt @ Xt.T).toarray()
    np.fill_diagonal(st, 0.0)
    loo, nn = st.max(1), (Xd @ Xt.T).toarray().max(1)
    rows.append({"language": lang, "n_train": len(tr), "n_dev": len(dv),
                 "med_dev": np.median(nn), "med_loo": np.median(loo), "q90_dev": np.quantile(nn, 0.9), "q90_loo": np.quantile(loo, 0.9),
                 "frac_dev>0.5": float((nn > 0.5).mean()), "frac_loo>0.5": float((loo > 0.5).mean()),
                 "p_dev_lower": mannwhitneyu(nn, loo, alternative="less").pvalue})
df = pd.DataFrame(rows)
df.loc[len(df)] = ["MEAN", *df.drop(columns="language").mean().to_list()]
pd.set_option("display.width", 200)
print(df.round(3).to_string(index=False))
print("\nReading: med_dev well below med_loo (small p_dev_lower) => dev is farther from train than train is from itself (closer to unseen scenarios).")
print("med_dev about equal to med_loo => dev shares scenarios with train; expect test scores below dev.")
