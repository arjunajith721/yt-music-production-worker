# ACE-Step 1.5 production runbook

This document covers the first **real** AI music generation with ACE-Step 1.5 on
the RTX 5090 worker. Everything here is grounded in the official ACE-Step 1.5
repository and model cards - no invented model names or loading APIs.

Verified sources (Dec 2026):

- GitHub: <https://github.com/ACE-Step/ACE-Step-1.5> - MIT license
  (`pyproject.toml`: `license = {text = "MIT"}`)
- Hugging Face: <https://huggingface.co/ACE-Step/Ace-Step1.5> and the
  `ACE-Step/acestep-v15-*` / `ACE-Step/acestep-5Hz-lm-*` repositories - all
  report `license: mit`
- Inference API: `docs/en/INFERENCE.md` (`AceStepHandler`, `LLMHandler`,
  `GenerationParams`, `GenerationConfig`, `generate_music`)
- Installation / model download: `docs/en/INSTALL.md`

## 1. Current implementation status

The integration is **real, not a placeholder adapter**, but it has not been run
against real weights yet (the model download was intentionally deferred):

- `app/pipeline/music.py` (`ACEStepMusicGenerator`) launches the wrapper as a
  subprocess, records wall time, SHA-256 and the wrapper's metadata sidecar.
- `scripts/ace_step_generate.py` calls the official Python API:
  `AceStepHandler.initialize_service(project_root=..., config_path=...,
  device=..., offload_to_cpu=..., quantization=...)`,
  `LLMHandler.initialize(checkpoint_dir=..., lm_model_path=..., backend=...,
  device=...)` and `generate_music(dit_handler, llm_handler,
  GenerationParams(...), GenerationConfig(...), save_dir=...)`.
- There is **no silent mock fallback**: failures exit non-zero and the job is
  marked `failed` with the real error and log tail. `MOCK_MODE=true` is the only
  way to get placeholder audio, and every mock artifact is labelled.

## 2. How `ACE_STEP_MODEL_ID` is consumed

```
ACE_STEP_MODEL_ID (env)
  -> Settings.ace_step_model_id
  -> ACEStepMusicGenerator adds "--model-id <value>" to the wrapper command
  -> scripts/ace_step_generate.py ensure_checkpoint():
       if $ACE_STEP_CHECKPOINT_DIR/$ACE_STEP_CONFIG is missing
       -> huggingface_hub.snapshot_download(repo_id=<value>, local_dir=<checkpoint>)
```

It is **not** used by the GPU slot manager. The GPU manager only enforces the
exclusive model slot (`GPU_MODEL_SLOTS`, `GPU_MEMORY_LIMIT_MB`,
`ACE_STEP_VRAM_MB`). The HF repo you set must be the DiT variant repository
(for example `ACE-Step/acestep-v15-xl-turbo`), because it is downloaded into the
variant checkpoint directory.

## 3. Exact environment variables

### Worker / pipeline

| Variable | Value for the first run | Meaning |
| --- | --- | --- |
| `ACE_STEP_MODEL_ID` | `ACE-Step/acestep-v15-xl-turbo` | HF repo of the DiT variant (auto-download if missing) |
| `ACE_STEP_COMMAND` | empty | Custom wrapper command; empty runs the bundled wrapper |
| `ACE_STEP_PROJECT_ROOT` | `/data/models/ace-step` | ACE-Step root (default `$MODELS_DIR/ace-step`) |
| `ACE_STEP_CHECKPOINT_DIR` | `/data/models/ace-step/checkpoints` | Where checkpoints live |
| `ACE_STEP_CONFIG` | `acestep-v15-xl-turbo` | Checkpoint name handed to `initialize_service` |
| `ACE_STEP_LM_MODEL` | `acestep-5Hz-lm-1.7B` | LM planner (0.6B / 1.7B / 4B) |
| `ACE_STEP_DEVICE` | `cuda` | Torch device |
| `ACE_STEP_BACKEND` | `vllm` | LM backend (`vllm` or `pt`) |
| `ACE_STEP_OFFLOAD_TO_CPU` | `false` | Enable if you hit OOM |
| `ACE_STEP_QUANTIZATION` | empty | e.g. `int8_weight_only` on smaller GPUs |
| `ACE_STEP_INFERENCE_STEPS` | empty | Model default: 8 (turbo), 50 (sft) |
| `ACE_STEP_GUIDANCE_SCALE` | empty | CFG, used by SFT/base |
| `ACE_STEP_SHIFT` | `3.0` | Recommended for turbo models |
| `ACE_STEP_BATCH_SIZE` | `1` | Keep at 1 for a 90 s track on one GPU |
| `ACE_STEP_VRAM_MB` | `28000` | Declared estimate for the GPU slot (RTX 5090 has 32 GB) |
| `GPU_MODEL_SLOTS` | `1` | One heavy model resident |
| `RELEASE_MODELS_AFTER_STAGE` | `true` | Unload ACE-Step before Blender/Wan |
| `MODELS_DIR` | `/data/models` | Persistent model cache |
| `HF_HOME` | `/data/huggingface` | HF download cache |

### SaladCloud environment for the XL Turbo benchmark

```env
ACE_STEP_MODEL_ID=ACE-Step/acestep-v15-xl-turbo
ACE_STEP_CONFIG=acestep-v15-xl-turbo
ACE_STEP_LM_MODEL=acestep-5Hz-lm-1.7B
ACE_STEP_BACKEND=vllm
ACE_STEP_DEVICE=cuda
ACE_STEP_OFFLOAD_TO_CPU=false
ACE_STEP_SHIFT=3.0
ACE_STEP_BATCH_SIZE=1
ACE_STEP_VRAM_MB=28000
GPU_MODEL_SLOTS=1
RELEASE_MODELS_AFTER_STAGE=true
MODELS_DIR=/data/models
HF_HOME=/data/huggingface
```

For the XL SFT comparison change `ACE_STEP_MODEL_ID`/`ACE_STEP_CONFIG` to
`acestep-v15-xl-sft`, leave `ACE_STEP_INFERENCE_STEPS`/`ACE_STEP_GUIDANCE_SCALE`
empty (model defaults: 50 steps with CFG) and restart the container.

### ACE-Step's own environment (when running its CLI)

ACE-Step also reads its own `.env`: `ACESTEP_CHECKPOINTS_DIR`,
`ACESTEP_CONFIG_PATH`, `ACESTEP_LM_MODEL_PATH`, `ACESTEP_LM_BACKEND`,
`ACESTEP_INIT_LLM`, `ACESTEP_DOWNLOAD_SOURCE`. These are ACE-Step variables, not
worker variables.

## 4. Model download procedure

Do this on the GPU host / in the container (persistent volume mounted at
`/data`), never during the Docker image build.

Official CLI (inside the ACE-Step repository environment):

```bash
cd /opt/ACE-Step-1.5
export ACESTEP_CHECKPOINTS_DIR=/data/models/ace-step/checkpoints
uv run acestep-download                              # main bundle: turbo, LM 1.7B, VAE, text encoder
uv run acestep-download --model acestep-v15-xl-turbo  # XL Turbo (benchmark first)
uv run acestep-download --model acestep-v15-xl-sft    # XL SFT (quality comparison)
# optional: uv run acestep-download --model acestep-5Hz-lm-4B
```

Manual equivalent:

```bash
export HF_HOME=/data/huggingface
huggingface-cli download ACE-Step/Ace-Step1.5 --local-dir /data/models/ace-step/checkpoints
huggingface-cli download ACE-Step/acestep-v15-xl-turbo \
  --local-dir /data/models/ace-step/checkpoints/acestep-v15-xl-turbo
huggingface-cli download ACE-Step/acestep-v15-xl-sft \
  --local-dir /data/models/ace-step/checkpoints/acestep-v15-xl-sft
```

If `ACE_STEP_MODEL_ID` is set, the worker wrapper downloads a missing DiT
variant automatically into `$ACE_STEP_CHECKPOINT_DIR/$ACE_STEP_CONFIG`. The main
bundle (VAE, text encoder, LM) must be downloaded once with the commands above;
the wrapper fails with that exact instruction if shared components are missing.

## 5. Storage requirements

Measured from the Hugging Face API metadata (file sizes only):

| Component | Size |
| --- | --- |
| Main bundle `Ace-Step1.5` (2B turbo + LM 1.7B + text encoder + VAE) | 10.1 GB |
| `acestep-v15-xl-turbo` | 20.0 GB |
| `acestep-v15-xl-sft` | 20.0 GB |
| `acestep-5Hz-lm-0.6B` (optional) | 1.4 GB |
| `acestep-5Hz-lm-4B` (optional) | 8.4 GB |

Both XL variants + main bundle ≈ **50 GB**; provision **80-100 GB** on the
persistent volume to leave room for the HF cache, job work dirs, rendered shots
and artifacts. Cloudflare R2 stores final artifacts, not model weights.

## 6. RTX 5090 (32 GB) plan

1. **XL Turbo benchmark:** `acestep-v15-xl-turbo`, 8 steps, `ACE_STEP_SHIFT=3.0`,
   LM 1.7B, no offload. The wrapper records `generation_seconds`,
   `model_load_seconds`, `peak_vram_allocated_mb`/`peak_vram_reserved_mb` and
   `sample_rate` in `<music.wav>.meta.json`; the worker copies them into
   `music_meta.json`.
2. **XL SFT quality pass:** switch to `acestep-v15-xl-sft`, 50 steps + CFG.
3. If VRAM peaks near 32 GB or you see OOM: set
   `ACE_STEP_OFFLOAD_TO_CPU=true` or switch the LM to `acestep-5Hz-lm-0.6B`.
4. Wan video stays disabled (`use_wan: false`); `GPU_MODEL_SLOTS=1` guarantees
   ACE-Step is unloaded before Blender rendering.

Note: the RTX 5090 is Blackwell and needs CUDA 12.8 wheels. ACE-Step currently
pins `torch==2.10.0+cu128` for Linux x86_64, which is compatible. Do not install
an older CPU/CUDA 12.4 torch into ACE-Step's environment.

## 7. First real job

```bash
curl -s -X POST "http://<salad-gateway-host>:8000/jobs" \
  -H "X-API-Key: <API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Moonlight over Kerala",
    "prompt": "warm cinematic Malayalam pop, strings, soft percussion, emotional female vocal",
    "genre": "melodic pop",
    "language": "ml",
    "duration_seconds": 75,
    "generate_lyrics": true,
    "resolution": "1080p",
    "fps": 30,
    "seed": 42,
    "subtitles": true,
    "use_wan": false,
    "shots": 6
  }'
```

Poll `GET /jobs/{job_id}` (auth required) and then
`GET /jobs/{job_id}/result`.

## 8. Expected output artifacts

In object storage under `jobs/<job_id>/artifacts/`:

- `music.wav` - 48 kHz stereo WAV from ACE-Step
- `music.mp3` - 192 kbps compressed preview
- `music_meta.json` - prompt, model/variant, inference settings, sample rate,
  generation time, peak VRAM, SHA-256 of WAV/MP3/lyrics
- `final.mp4` - assembled video
- `thumbnail.jpg`
- `lyrics.srt`
- `metadata.json` - job + music metadata

Plus `jobs/<job_id>/checkpoint.json` and the per-stage intermediates under
`jobs/<job_id>/work/` (`scene.json`, `scene.blend`, shot clips, ...).

## 9. Deployment checklist

- [ ] Install ACE-Step on the worker (own environment recommended) and make it
      importable by the wrapper - or set `ACE_STEP_COMMAND`.
- [ ] Ensure the ACE-Step environment uses the cu128 torch build (RTX 5090).
- [ ] Mount the persistent volume at `/data` and set `MODELS_DIR`/`HF_HOME`.
- [ ] Download the main bundle and `acestep-v15-xl-turbo`.
- [ ] Configure the env variables from section 3.
- [ ] Keep `MOCK_MODE=false`, `GPU_MODEL_SLOTS=1`,
      `RELEASE_MODELS_AFTER_STAGE=true`.
- [ ] `GET /health` is 200 without a key; `/gpu` shows the RTX 5090 with a key.
- [ ] Submit the job and watch the logs (`ace_step.log` per job).
- [ ] Inspect `music_meta.json` for sample rate, hashes, time and VRAM.
- [ ] Verify artifacts in R2 with the SHA-256 values.
- [ ] Only enable `MODEL_LICENSES_ACCEPTED`/`COMMERCIAL_USE_ALLOWED` after
      independently verifying model and component licenses for monetization.

## 10. Remaining blockers

1. **ACE-Step is not installed in the worker image.** It is a runtime
   integration; installing it (or pointing `ACE_STEP_COMMAND` at its env) is a
   deployment step.
2. **Models are not downloaded yet** - deliberately, per the review
   requirement. No real inference has run.
3. **Real inference is unverified.** The adapter follows the official API, but
   the first real run may reveal version-specific handler differences; the
   wrapper fails loudly with the ACE-Step version hint instead of faking output.
4. **vLLM on Blackwell** may need a recent build; fall back to
   `ACE_STEP_BACKEND=pt` if LM initialization fails.
5. **Licensing:** the official repositories declare MIT. ACE-Step's model
   cards also state the generated music can be used commercially, but that is
   the vendor's statement - verify it (and any asset licenses) before enabling
   monetized jobs.
