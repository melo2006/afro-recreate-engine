#!/usr/bin/env python3
"""Bake the ACE-Step 1.5 weights into the image — build time only.

Downloads into <project>/checkpoints, mirroring exactly what
acestep.model_downloader produces on a normal install:

  ACE-Step/Ace-Step1.5        -> checkpoints/            (main repo:
                                  acestep-v15-turbo, vae,
                                  Qwen3-Embedding-0.6B; the bundled
                                  1.7B LM is skipped — the cover lane
                                  uses the smaller 0.6B LM below)
  ACE-Step/acestep-v15-sft    -> checkpoints/acestep-v15-sft/
  ACE-Step/acestep-5Hz-lm-0.6B-> checkpoints/acestep-5Hz-lm-0.6B/

This runs inside the GitHub Actions image build. A cold RunPod
worker downloads nothing at job time; nothing ever downloads on
Ron's phone or on the Muse VM.
"""
import os
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(os.environ.get("ACESTEP_PROJECT_ROOT", "/opt/acestep"))
CKPT = ROOT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id="ACE-Step/Ace-Step1.5",
    local_dir=str(CKPT),
    ignore_patterns=["acestep-5Hz-lm-1.7B/*"],
)
snapshot_download(
    repo_id="ACE-Step/acestep-v15-sft",
    local_dir=str(CKPT / "acestep-v15-sft"),
)
snapshot_download(
    repo_id="ACE-Step/acestep-5Hz-lm-0.6B",
    local_dir=str(CKPT / "acestep-5Hz-lm-0.6B"),
)

for name in ("acestep-v15-turbo", "acestep-v15-sft",
             "acestep-5Hz-lm-0.6B", "vae", "Qwen3-Embedding-0.6B"):
    p = CKPT / name
    assert p.is_dir(), f"missing baked checkpoint {name}"
    print("baked:", name)
print("bake complete")
