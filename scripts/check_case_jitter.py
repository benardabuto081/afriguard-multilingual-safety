#!/usr/bin/env python3
"""Decode the supervised answer tokens build_train_item produces for each case setting (CPU, tokenizer only).
Run: uv run --with transformers --with tokenizers --with jinja2 python scripts/check_case_jitter.py"""
from transformers import AutoTokenizer

from afriguard.templates import ALL, build_train_item, family_of

M = "McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1"
tok, fam = AutoTokenizer.from_pretrained(M), family_of(M)
for name in ["p1", "t3", "y1"]:
    for case in (None, "lower", "title", "upper"):
        ids, labels = build_train_item(tok, fam, ALL[name], "A", "PROMPT", "unsafe", "native", 768, "<|im_end|>", case)
        print(f"{name:3s} case={case!s:6s} supervised: {tok.decode([i for i, m in zip(ids, labels, strict=True) if m != -100])!r}")
