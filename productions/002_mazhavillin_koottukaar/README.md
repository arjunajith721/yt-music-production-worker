# Production 002 - Mazhavillin Koottukaar (മഴവില്ലിൻ കൂട്ടുകാർ)

3-minute Malayalam children's nursery rhyme music video.

**Status: PREPARED, NOT SUBMITTED.** No music was generated, nothing was
rendered and nothing was uploaded yet. The ACE-Step models are not downloaded
and the submission gateway/API key are not available from the development
session. This package contains the exact, validated request so it can be
reviewed and submitted from the deployed worker.

## Files

| File | Purpose |
| --- | --- |
| `lyrics.txt` | Exact supplied Malayalam lyrics with the supplied section timeline (title heading and decorative emoji excluded) |
| `music_prompt.txt` | Style, mood, instruments, vocal direction and production notes |
| `job.json` | Exact API payload, validated against `app.schemas.JobRequest` |

## Submission (PowerShell)

The gateway host and API key are deployment secrets - never commit them.

```powershell
$base = "https://<your-salad-gateway-host>"
$key  = $env:YT_WORKER_API_KEY

$body  = Get-Content -Raw -Encoding UTF8 .\productions\002_mazhavillin_koottukaar\job.json
$bytes = [System.Text.Encoding]::UTF8.GetBytes($body)

$job = Invoke-RestMethod -Method Post -Uri "$base/jobs" `
  -Headers @{ "X-API-Key" = $key } `
  -ContentType "application/json; charset=utf-8" `
  -Body $bytes

$job | ConvertTo-Json -Depth 5
```

Poll status and fetch the result (artifacts include per-file SHA-256):

```powershell
Invoke-RestMethod -Uri "$base/jobs/$($job.job_id)" -Headers @{ "X-API-Key" = $key } | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri "$base/jobs/$($job.job_id)/result" -Headers @{ "X-API-Key" = $key } | ConvertTo-Json -Depth 6
```

Do **not** set `MOCK_MODE=true` for this production.

## Request summary (`job.json`)

| Field | Value |
| --- | --- |
| `title` | Mazhavillin Koottukaar – മഴവില്ലിൻ കൂട്ടുകാർ |
| `language` | `ml` |
| `duration_seconds` | `180` (API maximum; ACE-Step supports up to 600) |
| `genre` | Malayalam children's nursery rhyme, Indian folk-inspired acoustic pop |
| `generate_lyrics` | `false` (exact supplied lyrics only) |
| `resolution` / `fps` | `1080p` / `30` (4K via the upscale option) |
| `shots` | `24` |
| `use_wan` | `false` (no heavy video model concurrent with ACE-Step) |
| `monetized` | `false` (no commercial-use claim) |
| `seed` | `2026` |
| `subtitles` | `true` |

## Compatibility inspection

- **Duration:** `JobRequest` allows 30-180 s, and this job uses exactly 180 s.
  ACE-Step supports 10-600 s. The music stage probes the generated WAV and
  **fails the job** if it is more than 2 s shorter than requested instead of
  silently shortening it.
- **GPU:** RTX 5090, 32 GB. ACE-Step's XL (4B) tier needs >=20 GB without
  offload; the recommended configuration for the XL variants is:
  `ACE_STEP_CONFIG=acestep-v15-xl-turbo`, `ACE_STEP_LM_MODEL=acestep-5Hz-lm-1.7B`,
  `ACE_STEP_SHIFT=3.0`, `ACE_STEP_OFFLOAD_TO_CPU=false`. If VRAM peaks near
  32 GB, enable CPU offload or use the 0.6B LM.
- **PyTorch:** the RTX 5090 is Blackwell and needs CUDA 12.8 wheels. ACE-Step
  currently pins `torch==2.10.0+cu128` on Linux x86_64.
- **Blender:** Blender 5.3 is supported by the worker; Eevee is the default
  engine.
- **Pipeline capabilities:** the current Blender stage supports a scene,
  environment assets, one character FBX with a Mixamo animation, camera
  presets, lighting and per-shot checkpointed rendering. Four characters with
  locked identity, lip-sync and per-character interactions are **not** in the
  current pipeline - see "Video plan and gap".

## Models and licensing

Official ACE-Step 1.5 sources (verified):

| Component | Repository | Size |
| --- | --- | --- |
| Main bundle (2B turbo, LM 1.7B, text encoder, VAE) | `ACE-Step/Ace-Step1.5` | 10.1 GB |
| XL Turbo DiT | `ACE-Step/acestep-v15-xl-turbo` | 20.0 GB |
| XL SFT DiT | `ACE-Step/acestep-v15-xl-sft` | 20.0 GB |

All official ACE-Step 1.5 repositories declare the **MIT** license. ACE-Step's
model cards state that generated music can be used commercially, but that is
the vendor's statement: this job keeps `monetized: false` and the platform
refuses monetized jobs until the operator independently verifies the licenses
(`MODEL_LICENSES_ACCEPTED` + `COMMERCIAL_USE_ALLOWED`). The four characters are
original procedural designs - do not import third-party characters.

## VRAM and time estimates

These are estimates only - the wrapper records the real numbers
(`generation_seconds`, `peak_vram_*_mb`, `model_load_seconds`) in
`music_meta.json` on the first run.

| Work | Estimate |
| --- | --- |
| Music (XL Turbo, 8 steps, 180 s) | ~18.8 GB DiT + ~4 GB LM/VAE -> ~23-28 GB VRAM; several minutes |
| Video render (24 shots, 5 400 frames, Eevee 1080p) | 1-5 h depending on scene complexity |
| Native 4K render | ~4x pixels -> 6-20 h (why we upscale instead) |
| 4K Lanczos upscale | minutes (FFmpeg, CPU/GPU encode) |

## Video plan and gap

Characters requested: baby elephant, baby bunny, yellow duckling, baby bear -
original designs, consistent across scenes, with dancing, walking, jumping,
waving and lip-sync, plus flowers, butterflies, rainbow, pond and magical
effects.

Current pipeline reality:

- `blender/build_scene.py` builds a generic stage (ground, lights, camera rig,
  title, optional environment + one FBX character with a Mixamo animation).
- There is no lip-sync, no four-character casting, no identity-locking asset
  system and no character interaction choreography yet.
- Closing this gap needs modelled/rigged original characters, viseme shape
  keys, LRC/word timings from the music stage, and shot choreography - a
  separate implementation task. It is **not** claimed as done here.

Recommended path: produce the song first (`job.json`), verify Malayalam
pronunciation and timing, then build the character animation scenes against the
final audio and render them shot by shot (the worker checkpoints each shot).

## 4K output

The job renders at 1080p. Set `UPSCALE_FINAL_TO_4K=true` in the worker
environment to publish `final_4k.mp4` (Lanczos 3840x2160, H.264 CRF 18) in
addition to `final.mp4`. Native 4K remains available with `"resolution": "4k"`.

## Expected artifacts (R2, `jobs/<job_id>/`)

- `artifacts/music.wav` - stereo WAV (48 kHz when the model returns it)
- `artifacts/music.mp3` - 192 kbps preview
- `artifacts/music_meta.json` - prompt, model/variant, inference settings,
  sample rate, generation time, peak VRAM, SHA-256
- `artifacts/final.mp4` and `artifacts/final_4k.mp4` (upscale enabled)
- `artifacts/thumbnail.jpg`, `artifacts/lyrics.srt`, `artifacts/metadata.json`
- `checkpoint.json`, `work/scene.json`, `work/scene.blend`, `work/shots/*.mp4`,
  `work/music.wav`, `work/music.mp3`

Every published artifact carries a SHA-256 in the `/result` response.

## Pre-submission checklist

- [ ] ACE-Step installed on the worker; cu128 torch on the RTX 5090
- [ ] Main bundle + XL Turbo downloaded to `/data/models/ace-step/checkpoints`
- [ ] `ACE_STEP_*` env configured (see `docs/ACE_STEP_PRODUCTION.md`)
- [ ] `MOCK_MODE=false`, `GPU_MODEL_SLOTS=1`, `RELEASE_MODELS_AFTER_STAGE=true`
- [ ] `UPSCALE_FINAL_TO_4K=true` if a 4K deliverable is wanted
- [ ] Gateway host + API key available
- [ ] Review the pronunciation of the first generated track before rendering
- [ ] Review the character-animation scope (currently a pipeline gap)

## Blockers

1. No ACE-Step installation or model weights in this development session;
   multi-GB downloads were deliberately deferred until review.
2. No Salad gateway URL/API key in this session, so the job cannot be submitted
   from here.
3. Four-character animation, lip-sync and identity locking are not implemented
   in the current Blender pipeline.
