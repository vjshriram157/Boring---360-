import os
import sys
from pathlib import Path

import modal

APP_NAME = "boring360"
ROOT_DIR = Path(__file__).resolve().parent

app = modal.App(APP_NAME)

outputs_volume = modal.Volume.from_name("boring360-outputs", create_if_missing=True)
sessions_volume = modal.Volume.from_name("boring360-sessions", create_if_missing=True)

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
    max_containers=1,
    scaledown_window=60,
    timeout=900,
    volumes={
        "/data": outputs_volume,
        "/vol/sessions": sessions_volume,
    },
)
@modal.concurrent(max_inputs=32)
@modal.wsgi_app()
def web():
    import threading

    os.environ["BORING360_OUTPUT_DIR"] = "/data/outputs"
    os.environ["BORING360_UPLOAD_DIR"] = "/tmp/boring360_uploads"
    os.environ["BORING360_SESSION_DIR"] = "/vol/sessions"
    os.environ["AI_TARGET_OUTPUT_WIDTH"] = "4096"
    os.environ["AI_ENHANCE_TIMEOUT_SEC"] = "360"
    os.environ.setdefault("TORCH_HOME", "/app/weights/torch")
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from flask import request as flask_request
    from app import app as flask_app

    committed_jobs: set[str] = set()
    volume_lock = threading.Lock()
    commit_pending = threading.Event()

    def _background_session_commit():
        while True:
            commit_pending.wait()
            commit_pending.clear()
            with volume_lock:
                try:
                    sessions_volume.commit()
                except Exception:
                    pass

    commit_worker = threading.Thread(target=_background_session_commit, daemon=True)
    commit_worker.start()

    @flask_app.before_request
    def _ensure_session_volume_loaded():
        path = flask_request.path
        if path.startswith("/session/") and path != "/session/start":
            parts = path.split("/")
            if len(parts) >= 3 and parts[2]:
                session_path = os.path.join("/vol/sessions", parts[2])
                if not os.path.isdir(session_path):
                    with volume_lock:
                        try:
                            sessions_volume.reload()
                        except Exception:
                            pass

    @flask_app.after_request
    def _commit_completed_outputs(response):
        path = flask_request.path
        if path == "/session/start" and response.status_code < 300:
            with volume_lock:
                try:
                    sessions_volume.commit()
                except Exception:
                    pass
        elif path.startswith("/session/") and path.endswith("/frame") and response.status_code < 300:
            # Coalesced background commit avoids blocking concurrent single-frame uploads
            commit_pending.set()
        elif path.startswith("/session/") and path.endswith("/stitch") and response.status_code < 300:
            with volume_lock:
                try:
                    sessions_volume.commit()
                except Exception:
                    pass
        elif (
            (path.startswith("/stitch/status/") or path.startswith("/status/"))
            and response.status_code == 200
            and response.is_json
        ):
            data = response.get_json(silent=True) or {}
            job_id = data.get("job_id")
            if data.get("status") == "completed" and job_id and job_id not in committed_jobs:
                try:
                    outputs_volume.commit()
                    committed_jobs.add(str(job_id))
                except Exception:
                    pass
        return response

    return flask_app
