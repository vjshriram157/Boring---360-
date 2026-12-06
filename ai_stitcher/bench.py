"""3-way stitching benchmark: legacy cv2.Stitcher vs current Hugin+SuperPoint/LightGlue vs ai_stitcher.

Every engine gets the same archived capture (frames + inputs.json gyro poses), no pre-filter, and
the same post-steps: pad to a full 2:1 canvas (app.pad_equirectangular_canvas) and GPano XMP
(app.inject_gpano_xmp). No super-resolution, so the numbers compare stitching only.

Local (no torch needed for legacy / ai+sift):
    python -m ai_stitcher.bench --engines legacy,ai --matcher sift ai_stitcher/bench_data/357f18231505
On Modal CPU + T4 (all engines, deep matchers): see ai_stitcher/modal_bench.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_W = 2560  # production 2.5K preset

# Modal list prices (same defaults as app.py), USD/s
CPU_CORE_USD_S = 0.0000131
MEM_GIB_USD_S = 0.00000222
T4_USD_S = 0.000164
USD_TO_INR = 88.0  # app.py default


def container_usd_per_s(cores: float, mem_gib: float, gpu: bool) -> float:
    return cores * CPU_CORE_USD_S + mem_gib * MEM_GIB_USD_S + (T4_USD_S if gpu else 0.0)


def load_capture(capture_dir: Path) -> tuple[list[Path], list[float], list[tuple[float, float, float] | None]]:
    meta = json.loads((capture_dir / "inputs.json").read_text())
    paths = [capture_dir / n for n in meta["names"]]
    priors = [tuple(p) if p else None for p in meta["priors"]]
    return paths, [float(h) for h in meta["hfovs"]], priors


# ---------------------------------------------------------------------------- metrics
def wrap_seam_ratio(pano: np.ndarray) -> float:
    W = pano.shape[1]
    g = cv2.cvtColor(np.roll(pano, W // 2, axis=1), cv2.COLOR_BGR2GRAY).astype(np.float32)
    band = g[int(0.3 * g.shape[0]):int(0.7 * g.shape[0])]
    valid = band.max() > 0
    if not valid:
        return float("nan")
    d = lambda c: float(np.mean(np.abs(band[:, c] - band[:, c - 1])))
    base = float(np.median([d(W // 2 + k) for k in range(-12, 13) if abs(k) >= 3]))
    return round(d(W // 2) / max(base, 1e-6), 3)


def image_metrics(path: Path) -> dict:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    valid = img.max(axis=2) > 6
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    band = slice(int(0.25 * h), int(0.75 * h))
    lap = cv2.Laplacian(gray[band], cv2.CV_32F)
    v = valid[band]
    return {
        "width": w, "height": h, "aspect": round(w / h, 4),
        "coverage_pct": round(100 * float(valid.mean()), 2),
        "horizon_band_coverage_pct": round(100 * float(v.mean()), 2),
        "sharpness_lapvar": round(float(lap[v].var()), 1) if v.any() else 0.0,
        "wrap_seam_ratio": wrap_seam_ratio(img),
    }


# ---------------------------------------------------------------------------- engines
def _app():
    import app as app_module  # heavy import; only when legacy/current are requested
    return app_module


def run_engine(engine: str, capture_dir: Path, out_path: Path, *, matcher: str = "deep", device: str = "auto",
               finish: bool = True, out_w: int = OUT_W) -> dict:
    """Stitch one capture with one engine. `stitch_wall_s` is the stitch alone; with `finish`, the
    deep engines then get production's 2.5K detail pass (timed separately) so the reported
    image metrics are what a user receives; `metrics_raw` keeps the pre-finish numbers."""
    paths, hfovs, priors = load_capture(capture_dir)
    rec: dict = {"engine": engine, "frames": len(paths)}
    t0 = time.perf_counter()
    try:
        if engine == "ai":
            from ai_stitcher import engine as ai
            timer = ai._Timer()
            stats: dict = {}
            w, h, haov, vaov, full, _ = ai.stitch(paths, hfovs, priors, out_path, out_w=out_w,
                                                 matcher=matcher, device=device, timer=timer, stats=stats)
            rec.update(stages_ms=timer.stages_ms, details=stats)
        elif engine == "legacy":
            app = _app()
            timer = app.StageTimer()
            with timer.stage("opencv_stitcher"):
                w, h, haov, vaov, full, _ = app.stitch_with_opencv(paths, out_path)
            rec.update(stages_ms=timer.stages_ms)
        elif engine == "current":
            app = _app()
            timer = app.StageTimer()
            stats = {}
            with tempfile.TemporaryDirectory() as td:
                job = Path(td)
                names = []
                for p in paths:
                    shutil.copy2(p, job / p.name)
                    names.append(p.name)
                w, h, haov, vaov, full, _ = app.stitch_with_hugin(
                    names, hfovs, priors, job, out_path, timer=timer, pipeline_stats=stats,
                    canvas_cap_w=out_w, native_canvas=True)
            rec.update(stages_ms=dict(timer.stages_ms), gpu_seconds=round(timer.gpu_seconds, 2),
                       details={k: v for k, v in stats.items() if isinstance(v, (int, float, str, dict, list))})
        else:
            raise ValueError(engine)
        rec["stitch_wall_s"] = round(time.perf_counter() - t0, 2)
        if engine != "ai":
            app = _app()
            w, h, haov, vaov = app.pad_equirectangular_canvas(out_path, is_full_360=full, haov=haov, vaov=vaov)
        if engine in ("current", "ai") and finish:
            # what production does next for both deep engines at 2.5K (app._run_stitch_job,
            # native_output): CLAHE + luminance unsharp detail pass and the final 4:4:4 JPEG
            rec["metrics_raw"] = image_metrics(out_path)
            shutil.copy2(out_path, out_path.with_name(out_path.stem + "_raw.jpg"))  # pre-finish copy for A/B
            try:
                t1 = time.perf_counter()
                if out_w in _RES_KEYS:
                    w, h, _, meta = _app().apply_post_stitch_enhancement(
                        out_path, is_full_360=full, width=w, height=h, resolution=_res_key(out_w), native_output=True)
                    model = meta.get("ai_model")
                else:
                    # experimental widths (e.g. 8K): no production preset exists, and the preset path
                    # would resize to 2.5K. Apply the same detail pass + 4:4:4 JPEG at native size.
                    import cv2
                    from PIL import Image
                    app = _app()
                    bgr = app.apply_luminance_detail_pass(cv2.imread(str(out_path)))
                    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                        str(out_path), format="JPEG", quality=app.FINAL_JPEG_QUALITY, subsampling=0, optimize=True)
                    h, w = bgr.shape[:2]
                    model = f"native-{w}+luma-detail (bench only)"
                rec["finish"] = {"model": model, "ms": int((time.perf_counter() - t1) * 1000)}
            except Exception as exc:
                rec["finish"] = f"skipped: {type(exc).__name__}: {exc}"
        rec["gpano"] = _app_gpano(out_path, w, h, haov, vaov, full)
        rec.update(status="ok", is_full_360=bool(full), haov=round(float(haov), 1), vaov=round(float(vaov), 1),
                   metrics=image_metrics(out_path))
    except Exception as exc:
        rec.update(status="error", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-2000:],
                   stitch_wall_s=round(time.perf_counter() - t0, 2))
    return rec


_RES_KEYS = {2048: "2k", 2560: "2.5k", 4096: "4k"}


def _res_key(out_w: int) -> str:
    return _RES_KEYS.get(out_w, "2.5k")


def _app_gpano(path: Path, w: int, h: int, haov: float, vaov: float, full: bool) -> dict | str:
    """Reuse app.inject_gpano_xmp. app.py imports torch at module level, so on a machine where
    torch cannot load (this dev PC) the step is reported as skipped rather than faked."""
    try:
        return _app().inject_gpano_xmp(path, w, h, haov, vaov, full)
    except Exception as exc:
        return f"skipped: app.py not importable here ({type(exc).__name__})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="+")
    ap.add_argument("--engines", default="legacy,ai")
    ap.add_argument("--matcher", default="deep", choices=["deep", "sift"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-w", type=int, default=OUT_W, help="2560 (2.5K) or 4096 (4K)")
    ap.add_argument("--out", default=str(ROOT / "ai_stitcher" / "bench_results" / "local"))
    args = ap.parse_args()
    out_root = Path(args.out)
    results = []
    for cap in map(Path, args.captures):
        d = out_root / cap.name
        d.mkdir(parents=True, exist_ok=True)
        for eng in args.engines.split(","):
            tag = f"{eng}_{args.matcher}" if eng == "ai" else eng
            rec = run_engine(eng, cap, d / f"{tag}.jpg", matcher=args.matcher, device=args.device, out_w=args.out_w)
            rec.update(capture=cap.name, tag=tag, container="local")
            print(json.dumps({k: rec.get(k) for k in ("capture", "tag", "status", "stitch_wall_s", "stages_ms", "metrics", "error")}, default=str))
            results.append(rec)
    (out_root / "results.json").write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
