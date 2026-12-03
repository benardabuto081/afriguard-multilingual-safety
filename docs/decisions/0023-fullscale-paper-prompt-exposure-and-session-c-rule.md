# 0023 - Full-scale paper-prompt exposure, scoring-rule mirror pair, Session C selection rule

- Date: 2026-12-03. Colab: predict_split.py reproduces the dev score of the soup (A 0.8998, B 0.6252 vs 0.6242 from eval_lbl).
- Full-scale soup (v2 bank only) on paper-style prompts (60 per language): lowercase continuations A p1 0.743, p3 0.727, p5 0.758, r1 0.765, r4 0.804 (mean 0.759 vs 0.891 on h1-h4; unsafe share 0.65-0.72; one collapsed language on p3); uppercase continuations r2 0.870, pu1 0.860 (unsafe share 0.39-0.40). Task B unaffected (0.614-0.634). Corrects the earlier pilot-based statement that such a model would be near chance on A.
- v41 pilot vs v3 (t1/h2/h4): A +0.002 [-0.006,+0.010], B +0.029 [+0.013,+0.048]; r1-r4: A +0.006 [-0.006,+0.018], B +0.033 [+0.016,+0.055].
- Scoring rules on the v41 pilot: per-char collapses lowercase templates (r1 0.369, unsafe share 0.975; r4 0.645); per-token collapses uppercase ones (r2 0.317, pu3 0.366, pu5 0.639, pu1 0.730); sum is stable (0.84-0.89).
- Template ensembles (soup): all five h templates A 0.9006 / B 0.6269 vs best single 0.9006 / 0.6246; no gain, not deployable.
- Session C selection rule (v41 vs v51, 50Langs, train split, 2 epochs, seed 42): S = mean(A_h, B_h, A_r, B_r), h = h1-h4 (full dev), r = r1-r4 (60 per language). Floors: B_h >= 0.595, A_r >= 0.86, no language with >= 95% one-label predictions on any template under sum scoring. Both pass: higher S wins; |dS| < 0.01: v41. Neither passes: redesign before refitting.
- Next: refit on train+dev with the chosen bank, two seeds in parallel, weight-delta average (soup); needs --splits train dev verified.

## Amendment (2026-12-04, before any Session C result)
- Floors changed from B_h >= 0.595, A_r >= 0.86 to B_h >= 0.59, A_r >= 0.84 (the v41 pilot scored A_r 0.867; the standard error of a template mean at 60 items per language is about 0.015). Collapse rule and tie rule unchanged. scripts/session_c_select.py applies the rule mechanically; dry run on the v2-bank soup is expected to fail A_r (about 0.81 on r1, r2, r4).
- Kaggle quota panel: "28:46 / 30 hrs" is hours used; resets Sat 2026-12-05 03:00 EAT. Session C launches after the reset; Session D (refit) follows with the selected bank (--splits train dev, seeds 42 and 43 in parallel).
