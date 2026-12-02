"""
Boring360 v2 STAGING deployment (`boring360-v2-test`).

Kept separate from the production `modal_app.py` (`boring360`): its own app name, volume and job
dict, so staging traffic never touches production data.

Architecture (cost): the Flask web container runs Hugin / OpenCV on CPU, and only the two
GPU-heavy steps (SuperPoint+LightGlue matching, FP16 RealESRGAN) are sent to a small T4 worker
class, so the GPU is billed for seconds per sphere rather than the whole job.

Deploy:  modal deploy modal_app_staging.py
"""

import os
import sys
from pathlib import Path

import modal

APP_NAME = "boring360-v2-test"
GPU_KIND = os.environ.get("BORING360_GPU_KIND", "T4")
ROOT_DIR = Path(__file__).resolve().parent
MODAL_STORAGE_ROOT = "/data/boring360"
WEB_CPU_CORES = 4.0
WEB_MEMORY_MB = 8192
GPU_CPU_CORES = 2.0
GPU_MEMORY_MB = 8192

app = modal.App(APP_NAME)

outputs_volume = modal.Volume.from_name("boring360-v2-test-outputs", create_if_missing=True)
jobs_dict = modal.Dict.from_name("boring360-v2-test-jobs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "hugin-tools",
        "enblend",
        "libgl1",
        "libglib2.0-0",
        "git",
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
    )
    .run_commands(
        "pip install --no-deps simple-lama-inpainting fire",
        "pip install --no-deps git+https://github.com/cvg/LightGlue.git",
        "mkdir -p /app/weights /app/weights/torch /app/uploads /app/outputs",
        (
            "python -c \"import urllib.request; "
            "urllib.request.urlretrieve("
            "'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth', "
            "'/app/weights/RealESRGAN_x2plus.pth')\""
        ),
        "cd /app/weights && YOLO_CONFIG_DIR=/tmp/Ultralytics python -c \"from ultralytics import YOLO; YOLO('yolov8n-seg.pt')\"",
        "TORCH_HOME=/app/weights/torch python -c \"from simple_lama_inpainting import SimpleLama; SimpleLama()\"",
        # Bake SuperPoint + LightGlue weights into the image so cold starts never download them
        "TORCH_HOME=/app/weights/torch python -c \"from lightglue import SuperPoint, LightGlue; "
        "SuperPoint(max_num_keypoints=2048); LightGlue(features='superpoint')\"",
    )
    .env({"TORCH_HOME": "/app/weights/torch", "YOLO_CONFIG_DIR": "/tmp/Ultralytics"})
    .add_local_file(ROOT_DIR / "app.py", "/app/app.py")
    .add_local_file(ROOT_DIR / "ai_enhancer.py", "/app/ai_enhancer.py")
    .add_local_file(ROOT_DIR / "deep_matcher.py", "/app/deep_matcher.py")
    .add_local_dir(ROOT_DIR / "templates", "/app/templates")
)


@app.cls(
    image=image,
    gpu=GPU_KIND,
    cpu=GPU_CPU_CORES,
    memory=GPU_MEMORY_MB,
    scaledown_window=60,
    timeout=300,
)
class GpuWorker:
    @modal.enter()
    def load(self) -> None:
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        import ai_enhancer
        import deep_matcher

        deep_matcher.load_models()
        self.enhancer = ai_enhancer.RealESRGANEnhancer(Path("/app"))
        if not self.enhancer.initialize():
            raise RuntimeError("RealESRGAN failed to initialize on the GPU worker.")

    @modal.method()
    def match_frames(self, images: list[bytes], pairs: list[tuple[int, int]]) -> dict:
        import deep_matcher

        return deep_matcher.match_frames(images, [tuple(p) for p in pairs])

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


@app.function(
    image=image,
    cpu=WEB_CPU_CORES,
    memory=WEB_MEMORY_MB,
    scaledown_window=120,
    timeout=900,
    volumes={MODAL_STORAGE_ROOT: outputs_volume},
)
@modal.concurrent(max_inputs=32)
@modal.wsgi_app()
def web():
    os.environ["BORING360_STORAGE_ROOT"] = MODAL_STORAGE_ROOT
    os.environ["BORING360_OUTPUT_DIR"] = f"{MODAL_STORAGE_ROOT}/outputs"
    os.environ["BORING360_UPLOAD_DIR"] = f"{MODAL_STORAGE_ROOT}/uploads"
    os.environ["BORING360_SESSION_DIR"] = f"{MODAL_STORAGE_ROOT}/sessions"
    os.environ["BORING360_LAZY_AI"] = "1"
    os.environ["BORING360_GPU_KIND"] = GPU_KIND
    os.environ["BORING360_WEB_CPU_CORES"] = str(WEB_CPU_CORES)
    os.environ["BORING360_WEB_MEM_GIB"] = str(WEB_MEMORY_MB / 1024)
    os.environ["BORING360_GPU_CPU_CORES"] = str(GPU_CPU_CORES)
    os.environ["BORING360_GPU_MEM_GIB"] = str(GPU_MEMORY_MB / 1024)
    os.environ["AI_ENHANCE_TIMEOUT_SEC"] = "120"

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    import app as app_module

    app_module.configure_modal_persistence(
        jobs_dict=jobs_dict,
        storage_volume=outputs_volume,
    )
    app_module.configure_gpu_worker(GpuWorker())
    return app_module.app
