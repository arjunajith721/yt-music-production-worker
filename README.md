# yt-music-production-worker

A production-oriented GPU worker platform that turns a small job request into a
complete 1–2 minute YouTube music video:

1. **Music** – AI music generation with [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5)
   (Malayalam / Hindi / English vocals, configurable language and genre).
2. **Scene** – a 3D scene is prepared for **Blender 5.3** (headless, Eevee):
   reusable environments, FBX characters, Mixamo animations, camera paths,
   lighting and 1080p/4K output.
3. **Optional AI video** – **Wan 2.2** generates an intro clip when `use_wan`
   is enabled.
4. **Assembly** – **FFmpeg** concatenates shots, muxes the music, builds SRT
   subtitles and encodes the final MP4 + thumbnail.

It runs as a FastAPI worker API and is packaged for [SaladCloud](https://salad.com)
GPU containers (Linux/AMD64), with a Redis-backed queue for scaling out.

> **Honesty first:** GPU models are never faked. If ACE-Step, Wan or Blender is
> missing or fails, the job fails with the real error and log tail. `MOCK_MODE`
> exists for development/CI and every artifact it produces is explicitly marked
> `mock: true` in the API and in `metadata.json`.

---

## Features

- FastAPI worker API: `GET /health`, `GET /gpu`, `POST /jobs`,
  `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `GET /jobs/{id}/result`
  (+ authenticated artifact download).
- Job states: `queued → downloading → generating_music → preparing_scene →
  rendering → assembling → completed` (or `failed` / `cancelled`).
- Redis-backed job queue **or** in-process queue for a single container.
- GPU detection (NVML / torch fallback), one heavy model at a time by default,
  explicit VRAM release between stages, configurable model slots and memory cap.
- Per-shot rendering with checkpointing and resume after a crash or retry:
  finished shots are stored in object storage and skipped on the next attempt.
- Automatic stage retries and job retries, hard job timeouts, structured JSON logs.
- Persistent object storage: local volume or any S3-compatible store.
- API key authentication, strict request validation, SSRF guarded asset
  downloads, size limits and path-traversal safe storage keys.
- Multi-stage Docker image with headless Blender 5.3, FFmpeg, Noto fonts
  (Malayalam subtitles) and GitHub Actions publishing to GHCR.
- 70+ automated tests that run without a GPU.

---

## Architecture

```
                     ┌───────────────────────────────────────────────┐
  client ──API key──▶│ FastAPI (app.main)                            │
                     │  /health  /gpu  /jobs ...                     │
                     └───────────────┬───────────────────────────────┘
                                     │ JobService
                     ┌───────────────▼───────────────┐
                     │ Job store (Redis or memory)   │
                     └───────────────┬───────────────┘
                                     │ enqueue
                     ┌───────────────▼───────────────┐
                     │ JobQueue (Redis list or       │
                     │ in-process asyncio queue)     │
                     └───────────────┬───────────────┘
                     ┌───────────────▼───────────────┐        ┌──────────────────┐
                     │ Worker (1 per GPU by default) │───────▶│ Object storage   │
                     └───────────────┬───────────────┘        │ local / S3       │
                                     │                        └──────────────────┘
                     ┌───────────────▼───────────────┐
                     │ MusicVideoPipeline           │
                     │ download → music → scene →   │
                     │ (wan) → render → assemble    │
                     └───────┬───────────┬───────────┘
                             │           │
                 ┌───────────▼──┐   ┌────▼─────────────┐
                 │ GPUModelMgr  │   │ Blender 5.3      │
                 │ 1 heavy model│   │ (headless Eevee) │
                 │ ACE-Step/Wan │   └──────────────────┘
                 └──────────────┘   FFmpeg (CPU, concurrent)
```

Everything except the model inference itself is ordinary asyncio: FFmpeg
assembly, downloads and storage copies run concurrently with other work, and
the GPU slot manager serialises heavy model loads.

---

## Quick start (no GPU, mock mode)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
# set MOCK_MODE=true and API_KEY=dev-key in .env (or export them)

uvicorn app.main:create_app --factory --port 8000
# API docs: http://localhost:8000/docs
```

Create a job:

```bash
curl -s -X POST http://localhost:8000/jobs \
  -H "X-API-Key: dev-key" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Moonlight over Kerala",
    "genre": "melodic pop",
    "language": "ml",
    "duration_seconds": 90,
    "generate_lyrics": true,
    "resolution": "1080p",
    "shots": 8,
    "subtitles": true
  }'
```

Poll it:

```bash
curl -s http://localhost:8000/jobs/<job_id> -H "X-API-Key: dev-key"
curl -s http://localhost:8000/jobs/<job_id>/result -H "X-API-Key: dev-key"
```

`API_KEY` must be set (it is required when `APP_ENV=production`). If it is empty
in development, authentication is disabled with a warning.

---

## API

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| GET | `/health` | no | Liveness + service/gpu/queue summary |
| GET | `/gpu` | yes | GPU devices, loaded models, limits, CPU/RAM |
| POST | `/jobs` | yes | Create a job (202) |
| GET | `/jobs/{job_id}` | yes | Job record / progress |
| POST | `/jobs/{job_id}/cancel` | yes | Cooperative cancellation |
| GET | `/jobs/{job_id}/result` | yes | 409 until completed, then artifacts + metadata |
| GET | `/jobs/{job_id}/artifacts/{filename}` | yes | Download an artifact (local backend) |

Authentication: `X-API-Key: <API_KEY>` or `Authorization: Bearer <API_KEY>`.

### Job request

```jsonc
{
  "title": "Moonlight over Kerala",      // required, 1-200 chars
  "prompt": "warm cinematic intro",       // extra music direction
  "genre": "melodic pop",
  "language": "ml",                      // ISO-ish code, e.g. ml, hi, en-US
  "duration_seconds": 90,                 // 30-180 (1-2 minute videos)
  "lyrics": "optional lyrics text",
  "generate_lyrics": false,               // template lyrics when none given
  "resolution": "1080p",                  // 1080p | 4k
  "fps": 30,
  "seed": 42,
  "subtitles": true,
  "use_wan": false,                       // optional Wan 2.2 intro clip
  "monetized": false,                     // gated by the license settings
  "shots": 8,                            // optional, capped by MAX_SHOTS
  "assets": [                             // downloaded before generation
    {"kind": "character_fbx", "url": "https://.../hero.fbx", "filename": "hero.fbx"},
    {"kind": "animation_fbx", "url": "https://.../dance.fbx"},
    {"kind": "environment_blend", "url": "https://.../stage.blend"}
  ]
}
```

Asset kinds: `character_fbx`, `animation_fbx`, `environment_blend`,
`environment_fbx`, `texture`, `reference_audio`, `lyrics`.

Input URLs are fetched with redirect re-validation, a maximum size
(`MAX_ASSET_BYTES`) and SSRF protection (private/link-local/loopback addresses
are refused unless `ALLOW_PRIVATE_ASSET_HOSTS=true` for local development).

---

## Pipeline and job states

| Stage | Job state | What happens |
| --- | --- | --- |
| `download` | `downloading` | Input assets are downloaded and stored |
| `music` | `generating_music` | Lyrics resolved, ACE-Step generates `music.wav` (GPU slot) |
| `scene` | `preparing_scene` | Shot list + camera/light manifest, Blender scene built |
| `ai_video` | `rendering` | Optional Wan 2.2 intro clip (GPU slot) |
| `render` | `rendering` | Every shot rendered independently and checkpointed |
| `assemble` | `assembling` | FFmpeg concat + audio + subtitles + thumbnail |

After every stage a `checkpoint.json` is written locally **and** to object
storage. After every shot the shot file is uploaded and recorded. A retry or a
restarted worker restores the checkpoint and continues from the first missing
shot instead of rendering everything again.

A failed job is retried by the worker up to `MAX_JOB_ATTEMPTS`; stage retries are
controlled by `STAGE_MAX_ATTEMPTS`. `JOB_TIMEOUT_SECONDS` caps each attempt.
Cancellation is cooperative: the worker checks the cancel flag between stages
and shots.

---

## Configuration

All settings are environment variables (see [`.env.example`](.env.example) for
the complete documented list). The most important ones:

| Variable | Default | Description |
| --- | --- | --- |
| `APP_ENV` | `development` | `production` requires `API_KEY` |
| `API_KEY` | – | API key for `/jobs` and `/gpu` (never commit a real key) |
| `HOST` / `PORT` | `::` / `8000` | Listen address - IPv6 wildcard for SaladCloud |
| `DATA_DIR` | `./data` | Work dirs, checkpoints, artifacts and model cache |
| `STORAGE_BACKEND` | `local` | `local` or `s3` (S3-compatible; R2 supported) |
| `S3_BUCKET` | – | Bucket name (required for `s3`) |
| `S3_ENDPOINT_URL` | – | Custom endpoint, e.g. `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` |
| `S3_REGION` | `us-east-1` | Use `auto` for Cloudflare R2 |
| `S3_ACCESS_KEY_ID` / `S3_SECRET_ACCESS_KEY` | – | Credentials (required with a custom endpoint) |
| `REDIS_URL` | – | Empty = in-process queue; set for a shared queue |
| `WORKER_MODE` | `embedded` | `embedded`, `standalone`, `disabled` |
| `WORKER_CONCURRENCY` | `1` | Keep at 1 on one GPU |
| `GPU_ENABLED` | `true` | Detect and manage GPUs |
| `GPU_MODEL_SLOTS` | `1` | Heavy models resident at once |
| `GPU_MEMORY_LIMIT_MB` | `0` | 0 = no explicit cap |
| `RELEASE_MODELS_AFTER_STAGE` | `true` | Unload + empty CUDA cache between stages |
| `MOCK_MODE` | `false` | Clearly-labelled placeholder media, no GPU |
| `AUTO_MOCK_WITHOUT_GPU` | `false` | Auto mock when no GPU is detected |
| `ACE_STEP_MODEL_ID` / `ACE_STEP_COMMAND` | – | Music model / custom command |
| `ACE_STEP_VRAM_MB` | `0` | Declared VRAM estimate for the slot manager |
| `WAN_MODEL_ID` / `WAN_COMMAND` / `WAN_VRAM_MB` | – | Wan video generation |
| `ALLOW_WAN` | `true` | Refuse `use_wan` jobs when false |
| `BLENDER_BIN` / `FFMPEG_BIN` | `blender` / `ffmpeg` | Executables |
| `MODELS_DIR` | `$DATA_DIR/models` | Persistent weight cache |
| `HF_HOME` | `$MODELS_DIR/huggingface` | Hugging Face cache for runtime model downloads |
| `MAX_ASSET_BYTES` | 2 GiB | Per-asset download limit |
| `MODEL_LICENSES_ACCEPTED` / `COMMERCIAL_USE_ALLOWED` | `false` | Monetization gate |

---

## Models, weights and licenses

No model weights are baked into the Docker image. They are downloaded at
runtime (first use or explicitly) and cached under `MODELS_DIR`, which should be
persistent storage so restarts don't re-download tens of GB. Set `HF_HOME` to
control the Hugging Face cache separately (default
`$MODELS_DIR/huggingface`); both must point at a persistent volume - an S3/R2
bucket is **not** suitable as a Hugging Face cache because it needs random
file access.

```bash
# download into $HF_HOME (requires --yes after reading licenses)
python scripts/download_models.py --model all --yes
```

- **ACE-Step 1.5** – `scripts/ace_step_generate.py` uses the official inference
  API (`acestep.handler.AceStepHandler`, `acestep.llm_inference.LLMHandler`,
  `acestep.inference.generate_music`). Official repositories are
  [`ACE-Step/Ace-Step1.5`](https://huggingface.co/ACE-Step/Ace-Step1.5) (main
  bundle) and the `ACE-Step/acestep-v15-xl-*` variants - all declare the MIT
  license. The wrapper records model/variant, inference settings, sample rate,
  generation time and peak VRAM in a metadata sidecar; the worker adds SHA-256
  hashes and creates a 192 kbps MP3 preview. See the
  [ACE-Step production runbook](docs/ACE_STEP_PRODUCTION.md) for the RTX 5090
  model plan, download commands and storage estimates.
- **Wan 2.2** – `scripts/wan_generate.py` loads the checkpoint through
  Hugging Face `diffusers`. Set `WAN_MODEL_ID` to a diffusers-format Wan 2.2
  checkpoint.
- **Blender 5.3** – installed in the image from the official tarball
  (`INSTALL_BLENDER=true`), or mount your own and set `BLENDER_BIN`.
- **FFmpeg** – installed from Debian packages.

> **License check before monetization.** Each model has its own license and
> commercial-use terms (ACE-Step, Wan, Blender, and any character/environment
> assets you upload). Verify them for your use case. Monetized jobs are
> **refused** unless the operator sets `MODEL_LICENSES_ACCEPTED=true` **and**
> `COMMERCIAL_USE_ALLOWED=true` after doing that verification. Uploaded assets
> (FBX characters, Mixamo animations, environments) are your responsibility too.

---

## SaladCloud deployment

The image is published to:

```
ghcr.io/arjunajith721/yt-music-production-worker:latest
```

Typical SaladCloud container group configuration:

| Setting | Value |
| --- | --- |
| Image | `ghcr.io/arjunajith721/yt-music-production-worker:latest` |
| Port | `8000` (HTTP, expose through the container gateway) |
| Bind address | `::` (IPv6 wildcard) - required by the Salad gateway; set `HOST=0.0.0.0` for IPv4-only |
| Health check | `GET /health` on `http://[::1]:8000/health` |
| GPU | 1 × NVIDIA GPU (24 GB class recommended; ACE-Step can run with less using offload/quantization) |
| vCPU / RAM | 4 vCPU / 16 GB RAM minimum for Blender + FFmpeg |
| Storage | Persistent volume mounted at `/data` (or S3-compatible object storage) |

Environment for a single-worker deployment:

```env
APP_ENV=production
API_KEY=<long random secret>
DATA_DIR=/data
HOST=::
PORT=8000
WORKER_MODE=embedded
MOCK_MODE=false
MODELS_DIR=/data/models
HF_HOME=/data/huggingface
# Optional: Cloudflare R2 (or any S3-compatible storage)
STORAGE_BACKEND=s3
S3_BUCKET=<r2 bucket>
S3_ENDPOINT_URL=https://<ACCOUNT_ID>.r2.cloudflarestorage.com
S3_REGION=auto
S3_ACCESS_KEY_ID=<from an R2 API token>
S3_SECRET_ACCESS_KEY=<from an R2 API token>
ACE_STEP_MODEL_ID=<verified ACE-Step checkpoint>
WAN_MODEL_ID=<verified Wan 2.2 checkpoint>   # only if use_wan is needed
```

Notes:

- **IPv6 / Container Gateway:** SaladCloud's Container Gateway connects to the
  container over IPv6. The server therefore binds `::` (`HOST=::`) and the
  Docker health check probes `http://[::1]:8000/health`. Uvicorn/asyncio
  creates an IPv6-only socket for `::`, so IPv4 clients are not served by this
  default: use `HOST=0.0.0.0` if you need IPv4-only access (for example plain
  local Docker without IPv6). A `503` from the gateway usually means nothing is
  listening on the IPv6 address or the health check is failing - check
  `docker logs` for `Uvicorn running on http://[::]:8000` and the health
  endpoint.
- The container runs as UID 1000 (`worker`). Make sure the mounted volume is
  writable by that user, or run the container as root / chown the volume.
- With `REDIS_URL` set, you can run the API and one or more worker containers
  separately (`WORKER_MODE=standalone` in workers). Jobs are claimed atomically,
  so several SaladCloud workers can share a queue; keep one GPU-heavy job per
  GPU (`WORKER_CONCURRENCY=1`).
- **Salad Kelpie:** Kelpie is SaladCloud's job queue product, but its API is not
  stable across versions. This project therefore ships a verified Redis queue
  interface; to use Kelpie, implement the `JobQueue` protocol in
  `app/queue.py` for the Kelpie version you deploy (the rest of the worker is
  unchanged).
- SaladCloud's GPU model catalogue and persistent storage offering change over
  time; check the current Salad documentation for available GPUs, storage
  mounts and whether the container gateway is enabled for your group.
- Scale-out guidance: API replicas can scale freely, workers are GPU-bound.
  Each worker loads at most one heavy model at a time by default.

### Build and publish

Locally:

```bash
docker build -t yt-music-production-worker .
docker run --gpus all -p 8000:8000 -v /srv/yt-data:/data \
  -e API_KEY=change-me -e MOCK_MODE=true yt-music-production-worker
```

CI (`.github/workflows/publish.yml`) runs the tests, builds `linux/amd64` and
pushes to GHCR using `GITHUB_TOKEN` with `packages: write`. The image carries the
`org.opencontainers.image.source` label pointing at this repository.

Build args:

| Arg | Default | Purpose |
| --- | --- | --- |
| `INSTALL_BLENDER` | `true` | Download headless Blender 5.3 |
| `BLENDER_VERSION` | `5.3.0` | Blender version |
| `BLENDER_SHA256` | pinned | Tarball checksum |
| `INSTALL_GPU_DEPS` | `false` | Install `requirements-gpu.txt` (torch, diffusers, ...) |

---

## Storage layout

```
$DATA_DIR/
├── models/                  # runtime weight cache (HF_HOME recommended here)
├── objects/                 # local object storage backend
│   └── jobs/<job_id>/
│       ├── checkpoint.json
│       ├── work/            # music.wav, scene.json, shots/shot_0000.mp4 ...
│       └── artifacts/       # final.mp4, thumbnail.jpg, lyrics.srt, metadata.json, music.wav
└── work/jobs/<job_id>/       # per-job scratch space + checkpoint.json
```

With `STORAGE_BACKEND=s3`, `objects/` lives in the bucket and the scratch
directory stays on local disk. Checkpoints and per-shot outputs are mirrored to
object storage, so a worker restart on a fresh disk can resume.

### Cloudflare R2 (or any S3-compatible store)

Set these in the container environment (SaladCloud container group → Environment
variables). Never commit real credentials.

| Variable | R2 value | Meaning |
| --- | --- | --- |
| `STORAGE_BACKEND` | `s3` | Enables the S3-compatible backend |
| `S3_BUCKET` | your bucket | Destination bucket |
| `S3_ENDPOINT_URL` | `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` | R2 S3 endpoint |
| `S3_REGION` | `auto` | R2 requires `auto` |
| `S3_ACCESS_KEY_ID` | token key id | R2 API token access key |
| `S3_SECRET_ACCESS_KEY` | token secret | R2 API token secret |
| `DATA_DIR` | `/data` | Local scratch, checkpoints and model cache |
| `MODELS_DIR` / `HF_HOME` | `/data/models` / `/data/huggingface` | Persistent weight cache |

Setup:

1. Cloudflare dashboard → **R2** → create a bucket.
2. **Manage R2 API Tokens** → create a token with **Object Read & Write**
   (scope it to that bucket).
3. Note the Access Key ID, Secret Access Key and your Account ID.
4. Add the variables above to the SaladCloud container group and restart it.
5. `GET /health` should now report `"storage_backend": "s3"`. The queue remains
   `memory` unless you also set `REDIS_URL`.

Startup validation refuses to boot with a clear error when
`STORAGE_BACKEND=s3` is missing `S3_BUCKET`/`S3_REGION`, or when a custom
`S3_ENDPOINT_URL` is configured without `S3_ACCESS_KEY_ID` and
`S3_SECRET_ACCESS_KEY`.

What is persisted to object storage:

- `jobs/<id>/checkpoint.json` after every stage and every rendered shot
- `jobs/<id>/work/`: input assets, `music.wav`, lyrics, `scene.json`,
  `scene.blend` (Blender project), shot clips and the optional Wan intro
- `jobs/<id>/artifacts/`: `final.mp4`, `thumbnail.jpg`, `lyrics.srt`,
  `metadata.json`, `music.wav`

### R2 connectivity smoke test

After configuring the variables, verify connectivity without touching
production data:

```bash
python scripts/r2_smoke.py
```

It uploads one tiny random probe object under `smoke-tests/<uuid>/probe.bin`,
downloads it, verifies its SHA-256 and deletes it again (also when the check
fails). It prints only the key, size, hash and status flags - never access keys
or secrets - and exits non-zero on failure. There is deliberately **no HTTP
endpoint** for this.

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite uses `MOCK_MODE`, an in-memory queue and local storage; no GPU, Redis,
R2 or Blender is required. It covers the health endpoint, auth, job lifecycle,
validation, safe paths, SSRF checks, storage, GPU slot exclusivity, lyrics/SRT,
checkpoints, an end-to-end mock pipeline, checkpoint resume after a shot failure
and the S3-compatible backend (fake R2 client, including pipeline uploads).

```bash
ruff check app tests scripts blender
```

---

## Security notes

- API key auth (constant-time comparison), required in production.
- Request bodies are validated with strict Pydantic models (`extra="forbid"`).
- Asset downloads re-validate every redirect and refuse private/loopback/
  link-local targets by default (SSRF).
- Storage keys are validated and joined with a containment check; artifact
  names are sanitised before lookup.
- No secrets are committed; `.env` is git-ignored. Model and storage credentials
  come from the environment.
- The Docker container runs as a non-root user.

---

## Project layout

```
app/
  main.py            FastAPI factory / entrypoint
  runtime.py         service wiring (storage, queue, jobs, GPU, worker)
  config.py          pydantic-settings configuration
  schemas.py         API and domain models
  auth.py            API key dependency
  jobs.py            job persistence (Redis / memory) and lifecycle
  queue.py           job queue (Redis list / asyncio)
  gpu.py             GPU detection + exclusive model slots
  storage.py         local / S3 object storage with safe keys
  worker.py          queue consumer with timeout + retries
  worker_entry.py    standalone worker entrypoint
  api/routes.py      HTTP endpoints
  pipeline/
    orchestrator.py  stage sequencing, retries, checkpoint recovery
    stages.py        download, music, scene, wan, render, assemble
    music.py         ACE-Step adapter + mock
    video.py         Wan 2.2 adapter + mock
    blender_runner.py
    assets.py        safe asset downloads
    lyrics.py        lyrics templates + SRT
    media.py         subprocess / FFmpeg helpers
    mock_media.py    stdlib WAV/PNG placeholders
    checkpoint.py
blender/             headless scene builder + shot renderer
scripts/             ACE-Step / Wan wrappers, model downloader
tests/
Dockerfile
.github/workflows/publish.yml
```

---

## Known limitations

- The real ACE-Step / Wan integrations require the corresponding packages,
  checkpoints and a CUDA GPU; they are exercised through the mock backend and
  through wrappers that fail loudly when unavailable. Model APIs evolve – the
  wrapper scripts are the place to adjust to the installed version.
- Blender rendering requires Blender 5.3 in the runtime (`BLENDER_BIN`); the
  Blender Python scripts are only executed in a real Blender environment.
- Cancellation is cooperative (between stages/shots), not an instant kill of a
  running inference process.
- Subtitles are distributed evenly over the track; word-level alignment is a
  natural next step.
