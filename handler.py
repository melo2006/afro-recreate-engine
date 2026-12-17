#!/usr/bin/env python3
"""Afro Re-Creation Engine — RunPod Serverless handler.

This is the RE-CREATION lane of Ron's remix app (built Dec 17, 2026
after Ron rejected the DJ-overlay mashup): a song goes in, and an AI
model REBUILDS it — new beat, new drums, new instruments — in a
prompted style, while the melody, song form and vocal performance
stay recognisable. It is what Tooni.ai did to Ron's "Sway" example,
done with the open-source ACE-Step 1.5 `cover` task.

Job input:

    {
      "audio_b64":   "…",          # source song (MP3/WAV bytes, base64)
      "filename":    "song.mp3",
      "caption":     "upbeat EDM dance remix, four-on-the-floor …",
      "lyrics":      "[Verse]\n…", # optional — anchors the vocal
      "bpm":         128,          # optional target tempo metadata
      "keyscale":    "F minor",    # optional target key metadata
      "audio_cover_strength": 0.55,  # 0.2 loose … 0.7 faithful (cover)
      "inference_steps": 48,       # sft default; turbo uses 8
      "guidance_scale": 7.0,       # sft/base only (turbo ignores CFG)
      "shift":       1.0,          # sft default; turbo wants 3.0
      "seed":        42,
      "dit_model":   "acestep-v15-sft"   # or "acestep-v15-turbo"
    }

Job output:

    {
      "audio_base64": "…",   # recreated track, MP3 192 kbps
      "format": "mp3", "bytes": …, "duration_s": …,
      "model": …, "params": {…}, "elapsed_s": …
    }

All model weights are baked into the image at build time (see
Dockerfile) — a cold worker downloads NOTHING at job time, and
nothing is ever downloaded on Ron's phone or on the Muse VM.
"""

import base64
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("ACESTEP_PROJECT_ROOT", "/opt/acestep"))
CHECKPOINTS = PROJECT_ROOT / "checkpoints"
DEFAULT_DIT = os.environ.get("RECREATE_DIT_MODEL", "acestep-v15-sft")
LM_MODEL = os.environ.get("RECREATE_LM_MODEL", "acestep-5Hz-lm-0.6B")
WORK_ROOT = Path(os.environ.get("RECREATE_WORK", "/tmp/recreate"))

_handlers = {}  # dit_model name -> (dit_handler, llm_handler)


def run(cmd, timeout=None):
    proc = subprocess.run(cmd, timeout=timeout, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def ffprobe_duration(path):
    rc, out, _ = run(["ffprobe", "-v", "error", "-show_entries",
                      "format=duration", "-of",
                      "default=noprint_wrappers=1:nokey=1", str(path)])
    if rc != 0:
        return None
    try:
        return float(out.strip())
    except ValueError:
        return None


def get_handlers(dit_model):
    """Lazily initialise (and cache) the ACE-Step handlers per DiT model."""
    if dit_model in _handlers:
        return _handlers[dit_model]
    from acestep.handler import AceStepHandler
    from acestep.llm_inference import LLMHandler

    dit = AceStepHandler()
    dit.initialize_service(project_root=str(PROJECT_ROOT),
                         config_path=dit_model, device="cuda")
    llm = LLMHandler()
    try:
        # The LM is a planner for text-to-music; the cover task skips it
        # by default (thinking=False). Initialise it anyway (small 0.6B,
        # PyTorch backend — no vLLM in the serverless image) so any code
        # path that touches it finds a live handler.
        llm.initialize(checkpoint_dir=str(CHECKPOINTS),
                       lm_model_path=LM_MODEL, backend="pt", device="cuda")
    except Exception as exc:  # noqa: BLE001 — cover must not die on LM
        print(f"LM init failed, continuing without it: {exc}")
        llm = LLMHandler()
    _handlers[dit_model] = (dit, llm)
    return _handlers[dit_model]


def build_params(job_input, src_path):
    """Build a GenerationParams, setting only fields the installed
    ACE-Step version actually has (its schema has shifted between
    releases — introspect instead of guessing)."""
    from acestep.inference import GenerationParams

    dit_model = job_input.get("dit_model", DEFAULT_DIT)
    is_turbo = "turbo" in dit_model
    desired = {
        "task_type": "cover",
        "src_audio": str(src_path),
        "caption": job_input.get("caption", ""),
        "lyrics": job_input.get("lyrics", ""),
        "instrumental": False,
        "vocal_language": job_input.get("vocal_language", "en"),
        "bpm": job_input.get("bpm"),
        "keyscale": job_input.get("keyscale", ""),
        "timesignature": job_input.get("timesignature", "4"),
        "duration": -1.0,  # cover follows the source song's length
        "audio_cover_strength": float(
            job_input.get("audio_cover_strength", 0.55)),
        "inference_steps": int(job_input.get(
            "inference_steps", 8 if is_turbo else 48)),
        "guidance_scale": float(job_input.get(
            "guidance_scale", 1.0 if is_turbo else 7.0)),
        "shift": float(job_input.get("shift", 3.0 if is_turbo else 1.0)),
        "seed": int(job_input.get("seed", 42)),
        # Cover skips the LM planner by design; keep every CoT path off
        # so the job never depends on the LM.
        "thinking": False,
        "use_cot_metas": False,
        "use_cot_caption": False,
        "use_cot_lyrics": False,
        "use_cot_language": False,
    }
    fields = {f.name for f in dataclasses.fields(GenerationParams)}
    applied = {k: v for k, v in desired.items() if k in fields}
    return GenerationParams(**applied), applied


def handler(job):
    started = time.time()
    job_input = job.get("input") or {}
    audio_b64 = job_input.get("audio_b64") or job_input.get("audio_base64")
    if not audio_b64:
        return {"error": "no audio: send audio_b64 (the source song)"}
    if not job_input.get("caption"):
        return {"error": "no caption: describe the target style"}

    dit_model = job_input.get("dit_model", DEFAULT_DIT)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="recreate-", dir=str(WORK_ROOT)))
    filename = job_input.get("filename", "source.mp3")
    src = workdir / filename
    src.write_bytes(base64.b64decode(audio_b64))

    from acestep.inference import GenerationConfig, generate_music

    dit, llm = get_handlers(dit_model)
    params, applied = build_params(job_input, src)
    seed = int(job_input.get("seed", 42))
    config = GenerationConfig(batch_size=1, audio_format="wav",
                              use_random_seed=False, seeds=[seed])
    out_dir = workdir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    result = generate_music(dit, llm, params, config, save_dir=str(out_dir))
    if not result.success or not result.audios:
        return {"error": f"generation failed: {result.error}",
                "status_message": getattr(result, "status_message", "")}

    gen_path = Path(result.audios[0]["path"])
    mp3 = workdir / "recreated.mp3"
    rc, _, err = run(["ffmpeg", "-y", "-v", "error", "-i", str(gen_path),
                      "-ac", "2", "-ar", "44100", "-b:a", "192k", str(mp3)],
                     timeout=600)
    if rc != 0:
        return {"error": f"mp3 encode failed (rc={rc}): {err[-400:]}"}
    data = mp3.read_bytes()
    return {
        "audio_base64": base64.b64encode(data).decode("ascii"),
        "format": "mp3",
        "bytes": len(data),
        "duration_s": ffprobe_duration(mp3),
        "model": dit_model,
        "lm_model": LM_MODEL,
        "params": {k: v for k, v in applied.items() if k != "lyrics"},
        "lyrics_supplied": bool(job_input.get("lyrics")),
        "elapsed_s": round(time.time() - started, 2),
    }


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        # Build-time smoke test: imports, schema fields, baked weights.
        import dataclasses as _dc
        from acestep.inference import GenerationConfig, GenerationParams
        names = {f.name for f in _dc.fields(GenerationParams)}
        for needed in ("task_type", "src_audio", "caption",
                       "audio_cover_strength"):
            assert needed in names, f"GenerationParams lacks {needed}"
        assert (CHECKPOINTS / "vae").is_dir(), "vae checkpoint missing"
        assert (CHECKPOINTS / "Qwen3-Embedding-0.6B").is_dir(), \
            "text encoder checkpoint missing"
        for model in ("acestep-v15-turbo", "acestep-v15-sft", LM_MODEL):
            assert (CHECKPOINTS / model).is_dir(), f"{model} not baked in"
        import shutil
        for tool in ("ffmpeg", "ffprobe"):
            assert shutil.which(tool), f"missing tool {tool}"
        print("selftest ok:", json.dumps(sorted(names)))
    else:
        import runpod
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        runpod.serverless.start({"handler": handler})
