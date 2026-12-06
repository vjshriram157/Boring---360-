"""Run the 3-way stitching benchmark on Modal (CPU container and T4 container).

    modal run ai_stitcher/modal_bench.py                      # all captures in ai_stitcher/bench_data
    modal run ai_stitcher/modal_bench.py --captures 7e1017023e34

Ephemeral app (`boring360-stitch-bench`): nothing is deployed, nothing touches the staging volume
or job dict; captures are baked into the image from ai_stitcher/bench_data/. Containers match
production sizing (StitchWorker: 4 cores / 8 GiB; GPU runs: T4 + 4 cores / 8 GiB).

Runs per capture:
  cpu: legacy (cv2.Stitcher), current (Hugin + SuperPoint/LightGlue on CPU), ai (ALIKED/LightGlue/LoFTR on CPU)
  gpu: current (SuperPoint/LightGlue on T4), ai (ALIKED/LightGlue/LoFTR on T4)
Models are loaded before timing (production restores them from a memory snapshot); load time
is reported separately. Results land in ai_stitcher/bench_results/modal/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"  # same pin as modal_app_staging.py
CPU_CORES, MEM_MB = 4.0, 8192

app = modal.App("boring360-stitch-bench")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("hugin-tools", "enblend", "libgl1", "libglib2.0-0", "git")
    .pip_install(
        "Flask>=3.1.0", "flask-cors>=6.0.0", "numpy>=2.0.0", "opencv-python-headless>=4.11.0",
        "Pillow>=11.0.0", "Werkzeug>=3.1.0", "torch>=2.4.0", "torchvision>=0.19.0",
        "ultralytics>=8.3.0", "onnxruntime>=1.19.0", "google-genai>=1.0.0", "kornia>=0.7.0", "scipy>=1.14",
    )
    .run_commands(
        "pip install --no-deps simple-lama-inpainting fire",
        f"pip install --no-deps git+https://github.com/cvg/LightGlue.git@{LIGHTGLUE_COMMIT}",
        "mkdir -p /app/weights/torch /app/uploads /app/outputs",
        "cd /app/weights && YOLO_CONFIG_DIR=/tmp/Ultralytics python -c \"from ultralytics import YOLO; YOLO('yolov8n-seg.pt')\"",
        "TORCH_HOME=/app/weights/torch python -c \"from simple_lama_inpainting import SimpleLama; SimpleLama()\"",
        "TORCH_HOME=/app/weights/torch python -c \"from lightglue import SuperPoint, ALIKED, LightGlue; "
        "SuperPoint(max_num_keypoints=2048); LightGlue(features='superpoint'); "
        "ALIKED(max_num_keypoints=2048); LightGlue(features='aliked'); "
        "from kornia.feature import LoFTR; LoFTR(pretrained='indoor_new')\"",
    )
    .env({"TORCH_HOME": "/app/weights/torch", "YOLO_CONFIG_DIR": "/tmp/Ultralytics",
          "BORING360_WEB_CPU_CORES": str(CPU_CORES), "BORING360_WEB_MEM_GIB": str(MEM_MB / 1024)})
    .add_local_file(ROOT / "app.py", "/app/app.py")
    .add_local_file(ROOT / "ai_enhancer.py", "/app/ai_enhancer.py")
    .add_local_file(ROOT / "deep_matcher.py", "/app/deep_matcher.py")
    .add_local_file(ROOT / "share_render.py", "/app/share_render.py")
    .add_local_dir(ROOT / "templates", "/app/templates")
    .add_local_dir(HERE, "/app/ai_stitcher", ignore=["bench_results", "**/__pycache__"])
)


def _run(capture: str, engines: list[str], gpu: bool, out_w: int = 2560, env: dict | None = None) -> list[dict]:
    import os
    os.environ.update(env or {})  # before ai_stitcher is imported: its settings are read at import
    sys.path.insert(0, "/app")
    os.chdir("/app")
    t0 = time.perf_counter()
    import deep_matcher
    from ai_stitcher import bench
    from ai_stitcher import matching as ai_matching
    dev = "cuda" if gpu else "cpu"
    deep_matcher.load_models(device=dev)
    ai_matching.load_models(device=dev)
    import app as app_module
    app_module._get_lama_model()
    app_module._get_yolo_seg_model()
    load_s = time.perf_counter() - t0

    rate = bench.container_usd_per_s(CPU_CORES, MEM_MB / 1024, gpu)
    cap_dir = Path("/app/ai_stitcher/bench_data") / capture
    out = []
    for eng in engines:
        tag = f"{eng}_{'gpu' if gpu else 'cpu'}"
        path = Path(f"/tmp/{capture}_{tag}.jpg")
        rec = bench.run_engine(eng, cap_dir, path, matcher="deep", device=dev, out_w=out_w)
        wall = rec.get("stitch_wall_s", 0.0)
        rec.update(capture=capture, tag=tag, container=("T4 + " if gpu else "") + f"{CPU_CORES:g} vCPU / {MEM_MB // 1024} GiB",
                   model_load_s=round(load_s, 1), usd=round(wall * rate, 5), inr=round(wall * rate * bench.USD_TO_INR, 3))
        if path.exists():
            rec["jpeg"] = path.read_bytes()
        raw = path.with_name(path.stem + "_raw.jpg")
        if raw.exists():
            rec["jpeg_raw"] = raw.read_bytes()
        out.append(rec)
        print(capture, tag, rec.get("status"), wall, "s", rec.get("error", ""))
    return out


@app.function(image=image, cpu=CPU_CORES, memory=MEM_MB, timeout=3600)
def bench_cpu(capture: str, engines: list[str], out_w: int = 2560, env: dict | None = None) -> list[dict]:
    return _run(capture, engines, gpu=False, out_w=out_w, env=env)


@app.function(image=image, gpu="T4", cpu=CPU_CORES, memory=MEM_MB, timeout=3600)
def bench_gpu(capture: str, engines: list[str], out_w: int = 2560, env: dict | None = None) -> list[dict]:
    return _run(capture, engines, gpu=True, out_w=out_w, env=env)


@app.local_entrypoint()
def main(captures: str = "", cpu_engines: str = "legacy,current,ai", gpu_engines: str = "current,ai",
         out: str = "modal", out_w: int = 2560, env: str = "") -> None:
    """e.g. quick re-check on T4 only:
        modal run ai_stitcher/modal_bench.py "--cpu-engines=," --out modal_polish
    (Windows PowerShell 5.1 drops empty "" arguments, hence "=,")
    --env "BORING360_LOFTR_POLICY=weak,BORING360_X=1" sets engine env vars in the containers."""
    env_d = dict(kv.split("=", 1) for kv in env.split(",") if "=" in kv)
    names = [c for c in captures.split(",") if c] or sorted(
        p.name for p in (HERE / "bench_data").iterdir() if (p / "inputs.json").exists())
    cpu_list = [e for e in cpu_engines.split(",") if e]
    gpu_list = [e for e in gpu_engines.split(",") if e]
    calls = []
    for c in names:
        if cpu_list:
            calls.append(bench_cpu.spawn(c, cpu_list, out_w, env_d))
        if gpu_list:
            calls.append(bench_gpu.spawn(c, gpu_list, out_w, env_d))
    results = [r for call in calls for r in call.get()]
    out_root = HERE / "bench_results" / out
    for r in results:
        d = out_root / r["capture"]
        d.mkdir(parents=True, exist_ok=True)
        jpeg = r.pop("jpeg", None)
        if jpeg:
            (d / f"{r['tag']}.jpg").write_bytes(jpeg)
        jpeg_raw = r.pop("jpeg_raw", None)
        if jpeg_raw:
            (d / f"{r['tag']}_raw.jpg").write_bytes(jpeg_raw)
    (out_root / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"wrote {len(results)} runs to {out_root}")
