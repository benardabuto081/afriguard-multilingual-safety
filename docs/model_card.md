---
license: cc-by-4.0
base_model: McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1
language: [am, ha, ig, om, sn, sw, tw, wo, yo, zu]
tags: [safety, classification, afriguard, african-languages]
---
# AfriGuard system (AfricaNLP 2027 shared task): prompt-only safety classifier

DRAFT. Fill every number from paper/tables and docs/decisions; leave nothing from memory.

- What it is: LoRA fine-tune of McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1 (4.2B parameters), merged into the base weights (fp16).
- Task: given a user prompt in one of ten African languages, score the label strings of Task A (safe, unsafe) and Task B (ten risk categories) by log-likelihood.
- Training data: AfriGuard train split (prompts and labels only; responses unused) [plus dev split if refit]. No external data.
- Training: QLoRA (r=16, alpha=32), bank of prompt templates (chat and raw, class-name, letter, yes/no and paper-style wordings).
- Results: TODO (dev, held-out templates), see the system paper.
- Limitations: validated on a development split only; sensitive to the casing of scored label strings and to the scoring rule (decisions 0019, 0023); not a production moderation system; research use.
- License: base model CC-BY-4.0; adapter weights released under the same terms.
