# 0015 - AfriqueQwen vs Tiny Aya pilots, corrections, full-run plan

- Date: 2026-11-28. Policy (user): no further questions to the organizers; validate empirically on held-out and stress templates.
- Pilots (150 per language, 1 epoch, dev, summed log-prob; means over t1/h2/h4):
  p_afq (AfriqueQwen3.5-4B-Instruct-v1, train bank, bs 2 x accum 8): A 0.857 / B 0.460 (t1 0.852/0.502, h2 0.872/0.449, h4 0.846/0.430).
  p_multi (Tiny Aya, train bank): A 0.795 / B 0.458 (t1 0.840/0.496, h2 0.743/0.447, h4 0.801/0.432).
  p_v2 (Tiny Aya, v2 bank): A 0.818 / B 0.452 (t1 0.819/0.488, h2 0.833/0.433, h4 0.804/0.435).
  Task A advantage of p_afq is template-dependent (t1 +0.012, h2 +0.129, h4 +0.045 vs p_multi); Task B is a tie.
- Per-language (t1, p_afq minus p_multi): Oromo A +0.227 / B +0.271; Wolof A -0.207 / B -0.321; Twi A +0.077 / B +0.030. AfriqueLLM paper: Oromo in continued pretraining, Wolof excluded. Zulu was dropped by a script bug (language set listed kinyarwanda); derived by subtraction: A about 0.908 vs 0.900, B about 0.570 vs 0.573.
- p_afq A_mean equals A on t1/h2/h4: likely equal token counts for safe/unsafe under the Qwen tokenizer (not robustness); to be verified.
- v2 bank vs train bank at pilot scale: held-out A +0.024, B -0.006 (within noise). Probes s4-s6 (p_v2): A 0.861/0.762/0.829, B 0.479/0.460/0.424. The s4 B collapse of e2p_full (0.0279) is pilot-vs-full-scale and lacks the p_multi control; s4 is in-format (letters are in the v2 bank).
- Ensembling and per-language routing are not deployable (organizers run one HF model with their own scorer). Allowed: one merged checkpoint, or separate models per task. Plan: choose the backbone per task after the full-scale comparison.
- Run plan: GPU0 AfriqueQwen full run (train split, 2 epochs, v2 bank, upsample wolof=2,twi=1.5, bs 2 x accum 8, about 8.3 h + about 1.3 h eval on t1,h1-h4,s4-s6), compared with e2p_full. GPU1 Tiny Aya pilots: p_multi probe control, p_v2 seed 43 (noise), p_v2 + upsample oromo=2,twi=2, p_v2 + weak-cell upsampling. Then: choose backbone(s), refit on train+dev with frozen settings, merge, verify, release.
