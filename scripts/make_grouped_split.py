#!/usr/bin/env python3
"""Build data/grouped: the same train+dev items re-split so that ids shared across languages (parallel items) are held out together.
Dev ids are stored in splits/grouped_dev_ids.json (ids only) so the split can be rebuilt on any machine that has data/raw."""
import argparse
import json
from pathlib import Path

import pandas as pd

from afriguard.labels import LANGUAGES
from afriguard.splits import grouped_dev_ids

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw")
ap.add_argument("--out", default="data/grouped")
ap.add_argument("--frac", type=float, default=0.122)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--ids-file", default="splits/grouped_dev_ids.json")
a = ap.parse_args()
raw, out, ids_file = Path(a.raw), Path(a.out), Path(a.ids_file)
DIRS = ("task_a_safety", "task_b_category")
frames = {d: {lang: pd.concat([pd.read_csv(raw / d / lang / "train.csv"), pd.read_csv(raw / d / lang / "dev.csv")], ignore_index=True)
              for lang in LANGUAGES} for d in DIRS}
ids = {lang: set(frames[DIRS[0]][lang]["id"]) for lang in LANGUAGES}
if ids_file.exists():
    dev_ids = set(json.loads(ids_file.read_text()))
else:
    dev_ids = grouped_dev_ids(ids, a.frac, a.seed)
    ids_file.parent.mkdir(parents=True, exist_ok=True)
    ids_file.write_text(json.dumps(sorted(dev_ids)))
rows = []
for d in DIRS:
    for lang in LANGUAGES:
        df = frames[d][lang]
        is_dev = df["id"].isin(dev_ids)
        (out / d / lang).mkdir(parents=True, exist_ok=True)
        df[~is_dev].to_csv(out / d / lang / "train.csv", index=False)
        df[is_dev].to_csv(out / d / lang / "dev.csv", index=False)
        if d == DIRS[0]:
            others = set().union(*(ids[o] for o in LANGUAGES if o != lang))
            rows.append({"language": lang, "n_train": int((~is_dev).sum()), "n_dev": int(is_dev.sum()),
                         "dev_ids_shared_with_other_language": float(df.loc[is_dev, "id"].isin(others).mean())})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("wrote", out, "| dev ids file", ids_file, "| total dev ids", len(dev_ids))
