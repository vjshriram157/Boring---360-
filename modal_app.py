import os
import sys
from pathlib import Path

import modal

APP_NAME = "boring360"
ROOT_DIR = Path(__file__).resolve().parent
MODAL_STORAGE_ROOT = "/data/boring360"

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
    )
    .run_commands(
        "pip install --no-deps simple-lama-inpainting fire",
        "mkdir -p /app/weights /app/weights/torch /app/uploads /app/outputs",
        (
            "python -c \"import urllib.request; "
            "urllib.request.urlretrieve("
            "'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth', "
            "'/app/weights/RealESRGAN_x2plus.pth')\""
        ),
        "cd /app/weights && YOLO_CONFIG_DIR=/tmp/Ultralytics python -c \"from ultralytics import YOLO; YOLO('yolov8n-seg.pt')\"",
        "TORCH_HOME=/app/weights/torch python -c \"from simple_lama_inpainting import SimpleLama; SimpleLama()\"",
    )
    .add_local_file(ROOT_DIR / "app.py", "/app/app.py")
    .add_local_file(ROOT_DIR / "ai_enhancer.py", "/app/ai_enhancer.py")
    .add_local_dir(ROOT_DIR / "templates", "/app/templates")
)


@app.function(
    image=image,
    cpu=8.0,
    memory=8192,
    scaledown_window=300,
    timeout=900,
    volumes={
        MODAL_STORAGE_ROOT: outputs_volume,
    },
)
@modal.concurrent(max_inputs=32)
@modal.wsgi_app()
def web():
    os.environ["BORING360_STORAGE_ROOT"] = MODAL_STORAGE_ROOT
    os.environ["BORING360_OUTPUT_DIR"] = f"{MODAL_STORAGE_ROOT}/outputs"
    os.environ["BORING360_UPLOAD_DIR"] = f"{MODAL_STORAGE_ROOT}/uploads"
    os.environ["BORING360_SESSION_DIR"] = f"{MODAL_STORAGE_ROOT}/sessions"
    os.environ["AI_TARGET_OUTPUT_WIDTH"] = "4096"
    os.environ["AI_ENHANCE_TIMEOUT_SEC"] = "360"
    os.environ.setdefault("TORCH_HOME", "/app/weights/torch")
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    import app as app_module

    app_module.configure_modal_persistence(
        jobs_dict=jobs_dict,
        storage_volume=outputs_volume,
    )
    return app_module.app
