#!/usr/bin/env python3
"""Do ids repeat across languages (parallel items)? Overlap of dev ids with other languages' train/dev ids, and of train ids across languages."""
import pandas as pd

from afriguard.data import load_split
from afriguard.labels import LANGUAGES

tr = {lang: set(load_split("data/raw", "A", lang, "train")["id"]) for lang in LANGUAGES}
dv = {lang: set(load_split("data/raw", "A", lang, "dev")["id"]) for lang in LANGUAGES}
pd.set_option("display.width", 200)
print("rows = dev language, columns = train language: number of dev ids that also occur in that train set")
print(pd.DataFrame({t: {d: len(dv[d] & tr[t]) for d in LANGUAGES} for t in LANGUAGES}).to_string())
rows = []
for lang in LANGUAGES:
    others_tr = set().union(*(tr[o] for o in LANGUAGES if o != lang))
    others_all = others_tr.union(*(dv[o] for o in LANGUAGES if o != lang))
    rows.append({"language": lang, "n_dev": len(dv[lang]), "dev_in_other_train": len(dv[lang] & others_tr) / len(dv[lang]),
                 "dev_in_other_any": len(dv[lang] & others_all) / len(dv[lang]),
                 "train_in_other_train": len(tr[lang] & others_tr) / len(tr[lang]), "dev_in_own_train": len(dv[lang] & tr[lang])})
df = pd.DataFrame(rows)
df.loc[len(df)] = ["MEAN", *df.drop(columns="language").mean().to_list()]
print()
print(df.round(3).to_string(index=False))
print("\nReading: dev_in_other_train close to 0 => ids are not shared across languages (this test cannot see translation leakage).")
print("A large share (>0.2) => parallel items are split independently per language, so dev has translation siblings in train.")
