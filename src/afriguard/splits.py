"""Grouped splits: items that share an id across languages (parallel translations) stay on the same side."""
import numpy as np


def grouped_dev_ids(ids_by_lang, frac, seed):
    rng = np.random.default_rng(seed)
    all_ids = sorted(set().union(*ids_by_lang.values()))
    pick = rng.random(len(all_ids)) < frac
    return {i for i, m in zip(all_ids, pick, strict=True) if m}
