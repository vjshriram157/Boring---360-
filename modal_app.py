"""
Boring360 PRODUCTION deployment (`boring360`).

Same architecture as the staging app in `modal_app_staging.py` (web + durable StitchWorker + T4
GpuWorker); only the app name, volume and job dict differ. The last 20 captures' inputs are
archived (BORING360_KEEP_INPUTS) but /replay is off here (BORING360_REPLAY=0): to re-run a
production capture, copy inputs/<job_id> to the staging volume and replay it there.
Validate changes on staging first.

Deploy:  python -m modal deploy modal_app.py
"""

import os
import sys
from pathlib import Path

import modal

APP_NAME = "boring360"
GPU_KIND = os.environ.get("BORING360_GPU_KIND", "T4")
LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"  # pinned for reproducible builds
ROOT_DIR = Path(__file__).resolve().parent
MODAL_STORAGE_ROOT = "/data/boring360"

STITCH_CPU_CORES = 4.0
STITCH_MEMORY_MB = 8192
GPU_CPU_CORES = 2.0
GPU_MEMORY_MB = 8192
GPU_SCALEDOWN_SEC = 15
STITCH_SCALEDOWN_SEC = 2

# Spend guards (same as staging). Container caps bound the burn rate: even if flooded, at most 5
# stitch workers (4 CPU / 8 GiB), 2 T4 workers and 2 web containers run at once: $1.27 + $1.40 +
# $0.25 = about $2.9/hour at Modal's Dec 2026 rates. Jobs beyond the cap wait in Modal's queue.
# Timeouts bound one job: the slowest production job on record took 282 s (4K, Hugin) and the
# longest GPU call 64 s. A failed stitch is caught in app._run_stitch_job and never retried;
# Modal's single retry only covers a crashed or timed-out container.
STITCH_MAX_CONTAINERS = 5
GPU_MAX_CONTAINERS = 2
WEB_MAX_CONTAINERS = 2
STITCH_TIMEOUT_SEC = 480
GPU_TIMEOUT_SEC = 180

app = modal.App(APP_NAME)

outputs_volume = modal.Volume.from_name("boring360-outputs", create_if_missing=True)
jobs_dict = modal.Dict.from_name("boring360-jobs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "hugin-tools",
        "enblend",
        "libgl1",
        "libglib2.0-0",
        "git",
        "ffmpeg",  # shared-link pan videos (H.264 via libx264)
    )
    .pip_install(
        "Flask>=3.1.0",
        "flask-cors>=6.0.0",
        "numpy>=2.0.0",
        "opencv-python-headless>=4.11.0",
        "Pillow>=11.0.0",
        "Werkzeug>=3.1.0",
        "torch>=2.4.0",
        "torchvision>=0.19.0",
        "ultralytics>=8.3.0",
        "onnxruntime>=1.19.0",
        "google-genai>=1.0.0",
        "kornia>=0.7.0",
        "scipy>=1.14",
    )
    .run_commands(
        "pip install --no-deps simple-lama-inpainting fire",
        f"pip install --no-deps git+https://github.com/cvg/LightGlue.git@{LIGHTGLUE_COMMIT}",
        "mkdir -p /app/weights /app/weights/torch /app/uploads /app/outputs",
        (
            "python -c \"import urllib.request; "
            "urllib.request.urlretrieve("
            "'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth', "
            "'/app/weights/RealESRGAN_x2plus.pth')\""
        ),
        "cd /app/weights && YOLO_CONFIG_DIR=/tmp/Ultralytics python -c \"from ultralytics import YOLO; YOLO('yolov8n-seg.pt')\"",
        "TORCH_HOME=/app/weights/torch python -c \"from simple_lama_inpainting import SimpleLama; SimpleLama()\"",
        "TORCH_HOME=/app/weights/torch python -c \"from lightglue import SuperPoint, LightGlue; "
        "SuperPoint(max_num_keypoints=2048); LightGlue(features='superpoint')\"",
        # ai_stitcher engine weights: ALIKED (BSD-3) + LightGlue-aliked (Apache-2.0) + LoFTR
        # indoor_new (see LICENSES/THIRD_PARTY_NOTICES.md for the ScanNet caveat)
        "TORCH_HOME=/app/weights/torch python -c \"from lightglue import ALIKED, LightGlue; "
        "ALIKED(max_num_keypoints=2048); LightGlue(features='aliked'); "
        "from kornia.feature import LoFTR; LoFTR(pretrained='indoor_new')\"",
    )
    .env(
        {
            "TORCH_HOME": "/app/weights/torch",
            "YOLO_CONFIG_DIR": "/tmp/Ultralytics",
            "BORING360_LAZY_AI": "1",
            "BORING360_GPU_KIND": GPU_KIND,
            "BORING360_GPU_SCALEDOWN_SEC": str(GPU_SCALEDOWN_SEC),
            "BORING360_STITCH_SCALEDOWN_SEC": str(STITCH_SCALEDOWN_SEC),
            "BORING360_WEB_CPU_CORES": str(STITCH_CPU_CORES),
            "BORING360_WEB_MEM_GIB": str(STITCH_MEMORY_MB / 1024),
            "BORING360_GPU_CPU_CORES": str(GPU_CPU_CORES),
            "BORING360_GPU_MEM_GIB": str(GPU_MEMORY_MB / 1024),
            "AI_ENHANCE_TIMEOUT_SEC": "120",
            # 4K jobs use the in-house engine (native 4096x2048, no RealESRGAN). Re-enabled
            # 2026-12-03 after job 56b8b0ff4994 (4.3% black holes): focal scale is now bounded and
            # any sphere under 99.5% coverage (or any other ai_stitcher failure) falls back to
            # Hugin inside _run_stitch_job. Since 2026-12-06 (Lab promoted to the main app) 2.5K
            # also runs on it, as on staging: Hugin's 2.5K ghosted sofas/glass/tiles.
            "BORING360_STITCH_ENGINE": "ai",
            "BORING360_STITCH_ENGINE_4K": "ai",
            # keep the last 20 captures' frames + poses (job 497f693dddf2 fell back to Hugin and
            # could not be re-run); the public /replay route stays off in production
            "BORING360_KEEP_INPUTS": "1",
            "BORING360_KEEP_INPUTS_MAX": "20",
            "BORING360_REPLAY": "0",
            # LoFTR only where LightGlue left a frame poorly linked (see matching.py); validated on
            # staging 2026-12-06: 4K under INR 1/job with the same output as policy "all"
            "BORING360_LOFTR_POLICY": "weak",
            # queue position / wait estimate shown in the app (one stitch per worker container)
            "BORING360_STITCH_SLOTS": str(STITCH_MAX_CONTAINERS),
            # Sign-in check (app.py): "optional" until every tester runs the build that sends the
            # Firebase token, then "required". Daily limit 0 = off for employee testing; 10 after launch.
            "BORING360_AUTH_MODE": "optional",
            "BORING360_FIREBASE_PROJECT_ID": "boring-360",
            "BORING360_DAILY_SCAN_LIMIT": "0",
        }
    )
    .add_local_file(ROOT_DIR / "app.py", "/app/app.py")
    .add_local_file(ROOT_DIR / "ai_enhancer.py", "/app/ai_enhancer.py")
    .add_local_file(ROOT_DIR / "deep_matcher.py", "/app/deep_matcher.py")
    .add_local_file(ROOT_DIR / "share_render.py", "/app/share_render.py")
    .add_local_dir(ROOT_DIR / "ai_stitcher", "/app/ai_stitcher",
                   ignore=["bench_data", "bench_results", "**/__pycache__"])
    .add_local_dir(ROOT_DIR / "templates", "/app/templates")
)


def _use_shared_storage_env() -> None:
    os.environ["BORING360_STORAGE_ROOT"] = MODAL_STORAGE_ROOT
    os.environ["BORING360_OUTPUT_DIR"] = f"{MODAL_STORAGE_ROOT}/outputs"
    os.environ["BORING360_UPLOAD_DIR"] = f"{MODAL_STORAGE_ROOT}/uploads"
    os.environ["BORING360_SESSION_DIR"] = f"{MODAL_STORAGE_ROOT}/sessions"
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")


@app.cls(
    image=image,
    gpu=GPU_KIND,
    cpu=GPU_CPU_CORES,
    memory=GPU_MEMORY_MB,
    scaledown_window=GPU_SCALEDOWN_SEC,
    timeout=GPU_TIMEOUT_SEC,
    max_containers=GPU_MAX_CONTAINERS,
    enable_memory_snapshot=True,
)
class GpuWorker:
    @modal.enter(snap=True)
    def load_weights(self) -> None:
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        import ai_enhancer
        import deep_matcher
        from ai_stitcher import matching as ai_matching

        deep_matcher.load_models(device="cpu")
        ai_matching.load_models(device="cpu")
        self.enhancer = ai_enhancer.RealESRGANEnhancer(Path("/app"))
        if not self.enhancer.load_cpu():
            raise RuntimeError("RealESRGAN weights failed to load.")

    @modal.enter(snap=False)
    def to_gpu(self) -> None:
        import deep_matcher
        from ai_stitcher import matching as ai_matching

        deep_matcher.move_models("cuda")
        ai_matching.move_models("cuda")
        if not self.enhancer.move_to_cuda():
            raise RuntimeError("RealESRGAN could not be moved to CUDA.")

    @modal.method()
    def match_frames(self, images: list[bytes], pairs: list[tuple[int, int]]) -> dict:
        import deep_matcher

        return deep_matcher.match_frames(images, [tuple(p) for p in pairs])

    @modal.method()
    def warm(self) -> str:
        """Called once right after every deploy (scripts/warm_gpu.py): the first start of a new
        deploy builds the memory snapshot and took 67-110 s, billed to whichever user scanned
        first (prod 85960cbf29bb: 1.92 INR vs 0.7 for a normal cold start)."""
        return "ok"

    @modal.method()
    def match_frames_ai(self, images: list[bytes], pairs: list[tuple[int, int]]):
        """ai_stitcher engine: ALIKED+LightGlue with LoFTR fallback (returns a MatchReport)."""
        import cv2
        import numpy as np
        from ai_stitcher import matching as ai_matching

        decoded = [cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR) for b in images]
        return ai_matching.match_deep(decoded, [tuple(p) for p in pairs], device="cuda")

    @modal.method()
    def enhance(self, png_bytes: bytes, is_full_360: bool, target_width: int, quality_mode: str):
        import cv2
        import numpy as np

        bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode panorama bytes.")
        out, meta = self.enhancer.enhance_bgr(
            bgr,
            is_full_360=is_full_360,
            outscale=2,
            tile_size=512,
            tile_pad=16,
            timeout_sec=120,
            ai_quality=quality_mode,
            target_width=target_width,
        )
        ok, buf = cv2.imencode(".png", out, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        if not ok:
            raise RuntimeError("Could not encode enhanced panorama.")
        return buf.tobytes(), meta


@app.cls(
    image=image,
    cpu=STITCH_CPU_CORES,
    memory=STITCH_MEMORY_MB,
    timeout=STITCH_TIMEOUT_SEC,
    max_containers=STITCH_MAX_CONTAINERS,
    scaledown_window=STITCH_SCALEDOWN_SEC,
    retries=modal.Retries(max_retries=1, initial_delay=2.0),
    volumes={MODAL_STORAGE_ROOT: outputs_volume},
    enable_memory_snapshot=True,
)
class StitchWorker:
    @modal.enter(snap=True)
    def preload(self) -> None:
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        import app as app_module

        app_module._get_lama_model()
        app_module._get_yolo_seg_model()
        self.app_module = app_module

    @modal.enter(snap=False)
    def connect(self) -> None:
        _use_shared_storage_env()
        self.app_module.configure_modal_persistence(jobs_dict=jobs_dict, storage_volume=outputs_volume)
        gpu = GpuWorker()
        self.app_module.configure_gpu_worker(gpu)
        import ai_stitcher

        ai_stitcher.configure_remote_matcher(lambda images, pairs: gpu.match_frames_ai.remote(images, pairs))

    @modal.method()
    def run(self, job_args: list) -> None:
        self.app_module._reload_modal_storage()
        try:
            self.app_module._run_stitch_job(*job_args)
        finally:
            self.app_module._commit_modal_storage()


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    scaledown_window=120,
    timeout=900,
    max_containers=WEB_MAX_CONTAINERS,
    volumes={MODAL_STORAGE_ROOT: outputs_volume},
)
@modal.concurrent(max_inputs=32)
@modal.wsgi_app()
def web():
    _use_shared_storage_env()

    import app as app_module

    app_module.configure_modal_persistence(
        jobs_dict=jobs_dict,
        storage_volume=outputs_volume,
    )
    app_module.configure_gpu_worker(GpuWorker())
    app_module.configure_job_launcher(lambda *args: StitchWorker().run.spawn(list(args)))
    return app_module.app
