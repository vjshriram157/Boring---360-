# Boring360 on Modal: a guide for the team

The server runs on [Modal](https://modal.com) (serverless Python). This page covers how it fits
together, how to deploy it safely, and how to check a scan. Some older sections of the README
still describe the earlier Hugin-only pipeline; where they disagree, this page and the code win.

## How a scan flows

1. The phone app (`mobile/`, Expo / React Native) takes 34 guided photos and uploads them
   with each photo's gyro pose.
2. **`web`** (Flask, `app.py`) receives the upload. It never stitches. It creates a job and spawns
   one **`StitchWorker`** call per job, so a redeploy can't kill a scan in progress.
3. **`StitchWorker`** (CPU: 4 cores, 8 GiB) runs our stitcher, `ai_stitcher/`, which does:
   - feature matching and rotation-only alignment;
   - the spherical warp and seams;
   - the blend;
   - filling any holes with LaMa;
   - repainting the floor where the photographer sat;
   - adding the nadir logo.

   If the sphere is left with gaps too large to fill, or the stitcher fails, the job falls back
   to Hugin (`_run_stitch_job` in `app.py`).
4. **`GpuWorker`** (one T4) does only the GPU work: ALIKED + LightGlue feature matching (LoFTR
   for weakly linked frames). The GPU is billed for seconds per scan.
5. The app polls `/status/<job_id>` and downloads the result from `/outputs/...`.

Storage on Modal:
- **Outputs:** the volume `boring360-outputs` (panoramas, plus the last 20 scans' input photos
  under `inputs/<job_id>`).
- **Job records:** the dict `boring360-jobs` holds each job's status, stats and cost.

## Code map

| Path | What it is |
|---|---|
| `modal_app.py` | **Production** app `boring360`: image, containers, limits, settings (env vars) |
| `modal_app_staging.py` | **Staging** app `boring360-v2-test`: same design, its own volume and dict |
| `app.py` | Flask server: upload, jobs, status, cost estimate, share links, sign-in check |
| `ai_stitcher/` | The stitcher (`engine.py` drives it; `tests/test_engine.py` covers the geometry) |
| `share_render.py`, `templates/` | Shared 360° links and their web viewer |
| `scripts/warm_gpu.py` | Run after every deploy (see below) |
| `scripts/pull_staging_job.py`, `scripts/replay_staging_job.py` | Fetch or re-run a staging scan |
| `mobile/src/services/api.ts` | The server address the app uses (`EXPO_PUBLIC_SERVER_URL`) |

## One-time setup

```bash
python -m venv venv && venv/bin/pip install modal   # Windows: venv\Scripts\pip install modal
python -m modal token new                           # sign in to the Boring360 Modal workspace
```

## Deploying (always staging first)

```bash
python -m ai_stitcher.tests.test_engine           # must print "ai_stitcher geometry test passed"
python -m modal deploy modal_app_staging.py        # 1. staging
python scripts/warm_gpu.py boring360-v2-test
#    scan on a staging build, check the output, then:
python -m modal deploy modal_app.py                # 2. production
python scripts/warm_gpu.py boring360               # 3. ALWAYS warm production right after
```

**Why warm:**
- The first GPU start after a deploy builds a memory snapshot, which takes 70–110 s.
- Without warming, a real user's scan pays for that start: ₹1.9 instead of ₹0.7, and a long wait.
- `warm_gpu.py` starts the worker twice; expect roughly 70 s, then under 15 s.

Deploys don't interrupt running scans. Rolling back means checking out the previous commit and
deploying again.

## Checking a scan

```python
import modal
job = modal.Dict.from_name("boring360-jobs").get("<job_id>")
r = job["result"]
r["telemetry"]["cost"]["total_inr"]      # cost of this scan
r["telemetry"]["stages_ms"]              # time per stage
r["pipeline"]["ai_stitcher"]             # alignment, seams, coverage, floor-fill stats
```

```bash
python -m modal volume get boring360-outputs outputs/pano_<job_id>.jpg .   # the panorama
python -m modal volume get boring360-outputs inputs/<job_id> .             # its input photos
```

Server logs are on the Modal dashboard: Apps → `boring360` → the function → Logs.

## Settings

Settings are env vars in the `.env({...})` block of `modal_app.py`. Change them there and deploy.

| Variable | Now | Meaning |
|---|---|---|
| `BORING360_STITCH_ENGINE`, `BORING360_STITCH_ENGINE_4K` | `ai` | Use `ai_stitcher` (Hugin is only the fallback) |
| `BORING360_AUTH_MODE` | `optional` | `required` = only signed-in users can scan |
| `BORING360_FIREBASE_PROJECT_ID` | `boring-360` | Firebase project for sign-in tokens |
| `BORING360_DAILY_SCAN_LIMIT` | `0` (off) | Scans per user per day; planned `10` after launch |
| `BORING360_KEEP_INPUTS`, `BORING360_KEEP_INPUTS_MAX` | `1`, `20` | Keep the last 20 scans' photos for debugging |
| `BORING360_LOFTR_POLICY` | `weak` | Run the slow LoFTR matcher only for weakly linked frames |

Stitcher tuning lives in `ai_stitcher/*.py` as `BORING360_AI_*` env defaults, each with a comment
saying why it has its current value.

## Cost

Each job records an estimate in `telemetry.cost`. `app.py` (`estimate_job_cost`) computes it:
- **CPU:** stitch time × (cores + memory), at Modal's rates.
- **GPU:** T4 seconds.
- **Conversion:** at 88 INR per USD.

| | |
|---|---|
| **Typical scan** | **₹0.7–0.8**, 55–80 s |
| **Target** | ₹0.5–1 per scan, at most ₹1.5 |
| **Upload time** | Doesn't count: the timer starts after upload, so slow phone internet doesn't raise the cost |

Spend guards (in `modal_app.py`):
- **Container caps:** at most 5 stitch, 2 GPU and 2 web containers, about $2.9 an hour at worst.
- **Timeouts:** 480 s per stitch and 180 s per GPU call.
- **Workspace spending limit on Modal:** when the credits run out, the server stops. It doesn't
  overcharge.

## Rules

- **Never commit secrets:** `.env*`, `mobile/credentials.json`, keystores, `google-services.json`.
  The repo has none, and `.gitignore` covers them.
- **Staging before production**, and warm the GPU after every production deploy.
- **A scan that looks wrong:** pull its stats and input photos as above. Then copy the inputs to
  the staging volume and replay them there with `scripts/replay_staging_job.py`. Replay is off on
  production.
