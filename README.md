# Afro Re-Creation Engine

RunPod Serverless worker for the **re-creation lane** of Ron's Afro
Beats / mashup app: send a song + a style prompt, get back the same
song **rebuilt by AI** — new beat, new drums, new instruments — with
the melody, song form and vocal performance still recognisable.
Powered by the open-source [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5)
`cover` task (MIT).

This lane exists because the DJ-overlay mashup (layering two original
recordings) was the wrong product. Re-creation is what tools like
Tooni.ai do: the song is regenerated, not remixed.

## Job contract

Input (`input` object):

| field | notes |
|---|---|
| `audio_b64` | source song, base64 (MP3/WAV) — required |
| `caption` | target style description — required |
| `lyrics` | optional; original lyrics anchor the vocal |
| `bpm`, `keyscale` | optional target metadata |
| `audio_cover_strength` | 0.2 loose re-imagining … 0.7 faithful; default 0.55 |
| `inference_steps` | default 48 (sft) / 8 (turbo) |
| `guidance_scale` | default 7.0 (sft); turbo ignores CFG |
| `shift` | default 1.0 (sft) / 3.0 (turbo) |
| `seed` | default 42 |
| `dit_model` | `acestep-v15-sft` (default) or `acestep-v15-turbo` |

Output: `audio_base64` (MP3, 192 kbps, 44.1 kHz stereo) + metadata
(model, params actually applied, duration, elapsed seconds).

## Weights & downloads

All weights (ACE-Step v15 turbo + sft DiT, 5Hz LM 0.6B, VAE, Qwen3
text encoder) are baked into the image during the GitHub Actions
build (`bake_models.py`). A cold worker downloads nothing at job
time; nothing downloads on the user's phone or local machine either.

## Endpoint

RunPod Serverless, GPU `AMPERE_24`, workersMin 0 (scale-to-zero,
$0 idle), workersMax 3 — same pattern as the `afro-remix-engine`
stem-separation lane.
