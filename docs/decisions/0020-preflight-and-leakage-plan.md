# 0020 - Pre-flight audit, leakage check, Session C hedge

- Date: 2026-12-02. The v31/v41 patch of 2026-12-01 aborted on a substring assertion (PU_TEMPLATES contains U_TEMPLATES); the banks were added by a manual append (270b5c1); 85 tests pass.
- UNSAFE is 2 tokens (UN, SAFE) and SAFE 1 token under the 50Langs tokenizer; whether this explains the low unsafe share on uppercase continuations (pu1, pu5, r2: 0.30-0.38) is tested with per-token/per-char scoring from saved log-probs.
- v3 pilot Task B distortion: Violence predicted 319 times (gold 122), Crime 252 (gold 130), Hate recall 0.149 (v2 0.314); v2 over-predicts Politics (223 vs 121), Advice (178 vs 120).
- Definitions in q5, u3, p5 and r3 are paraphrases of the category names, not the paper's wording.
- Leakage: scripts/id_overlap.py measures whether ids repeat across languages (parallel items). If dev_in_other_train > 0.2, dev scores are inflated by translation siblings; build data/grouped (scripts/make_grouped_split.py) and run a pilot pair (random vs grouped split, same recipe) to measure the inflation.
- Session C: GPU0 bank v41, GPU1 bank v51 (class-name templates at 4x weight), both 50Langs, train split, 2 epochs, seed 42.
