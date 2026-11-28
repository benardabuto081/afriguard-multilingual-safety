#!/usr/bin/env python3
"""Periodically upload run folders (adapter, resume state, logs, eval results) to a private Hub repo so a dead
session can be resumed. A file caught mid-write is simply replaced on the next cycle."""
import argparse
import os
import time

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--repo", default="Abuto/afriguard-e2-ckpt-backup")
ap.add_argument("--every", type=float, default=60.0, help="minutes between uploads")
ap.add_argument("--once", action="store_true")
a = ap.parse_args()
api = HfApi(token=os.environ["HF_TOKEN"])
while True:
    if not a.once:
        time.sleep(a.every * 60)
    for r in a.runs:
        if not os.path.isdir(r):
            continue
        try:
            api.upload_folder(folder_path=r, path_in_repo=f"ckpt/{os.path.basename(r.rstrip('/'))}", repo_id=a.repo,
                              repo_type="model", ignore_patterns=["**/adapter_epoch*/**", "**/*.lock/**"])
            print(time.strftime("%H:%M"), "uploaded", r, flush=True)
        except Exception as e:  # noqa: BLE001
            print(time.strftime("%H:%M"), "upload failed", r, repr(e)[:200], flush=True)
    if a.once:
        break
