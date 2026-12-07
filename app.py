import glob
import hashlib
import hmac
import importlib.util
import json
import logging
import math
import os
import re
import secrets
import shutil
import statistics
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from PIL import ExifTags, Image, ImageOps
from werkzeug.utils import secure_filename

from ai_enhancer import (
    AI_MODEL_NAME,
    MAX_FINAL_OUTPUT_WIDTH,
    RealESRGANEnhancer,
)
from ai_enhancer import _apply_luminance_detail_and_clahe as apply_luminance_detail_pass
import share_render

BASE_DIR = Path(__file__).resolve().parent
STORAGE_ROOT = Path(os.environ.get("BORING360_STORAGE_ROOT", str(BASE_DIR)))
UPLOAD_ROOT = Path(os.environ.get("BORING360_UPLOAD_DIR", str(STORAGE_ROOT / "uploads")))
OUTPUT_ROOT = Path(os.environ.get("BORING360_OUTPUT_DIR", str(STORAGE_ROOT / "outputs")))
SESSION_ROOT = Path(os.environ.get("BORING360_SESSION_DIR", str(STORAGE_ROOT / "sessions")))
HUGIN_BIN_DIR = Path(r"C:\Program Files\Hugin\bin")

UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
SESSION_ROOT.mkdir(parents=True, exist_ok=True)
SESSION_RETENTION_SEC = 3600.0
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
# Long-edge cap for uploaded frames. 2560 keeps the app's 1600px (2.5K) / 1920px (4K) wide
# portrait uploads (2133 / 2560 tall) at full detail instead of re-downscaling them to 2048.
MAX_INPUT_EDGE_PX = int(os.environ.get("BORING360_MAX_INPUT_EDGE_PX", "2560"))
MAX_OUTPUT_CANVAS_WIDTH = 2048
FINAL_JPEG_QUALITY = 95

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("boring360")

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # 512 MB max upload

ENHANCER = RealESRGANEnhancer(BASE_DIR)
if os.environ.get("BORING360_LAZY_AI") != "1":
    # Skipped on the v2 Modal web container, where RealESRGAN runs on the GPU worker instead.
    ENHANCER.initialize()

STITCH_JOBS: dict[str, dict[str, Any]] = {}
STITCH_JOBS_LOCK = threading.Lock()
# Finished (completed/failed) job records are kept this long, so an app that was closed, killed or
# reinstalled can still pick up its scan days later. Was 1 h (15 min after the first poll) until
# 2026-12-07, when a reinstall 20 min after a scan showed "Stitch job not found or expired".
STITCH_JOB_TTL_SEC = float(os.environ.get("BORING360_JOB_TTL_SEC", str(7 * 24 * 3600)))
STITCH_RETRIEVED_GRACE_SEC = STITCH_JOB_TTL_SEC
STITCH_JOB_STALE_SEC = float(os.environ.get("BORING360_JOB_STALE_SEC", "960"))
# A queued job has no worker yet, so it sends no progress: it may wait this long in line (counted
# from created_at) before it is reported as failed. Must stay below the app's 45-minute poll limit.
STITCH_QUEUE_STALE_SEC = float(os.environ.get("BORING360_QUEUE_STALE_SEC", "2400"))
# Queue estimate: stitch jobs run one per worker container, at most STITCH_SLOTS at once
# (the Modal app's max_containers). Typical prod 4K job ~90 s end to end.
STITCH_SLOTS = max(1, int(os.environ.get("BORING360_STITCH_SLOTS", "5")))
STITCH_TYPICAL_JOB_SEC = float(os.environ.get("BORING360_TYPICAL_JOB_SEC", "90"))
_QUEUE_CACHE_SEC = 4.0
_QUEUE_CACHE: dict[str, Any] = {"at": 0.0, "queued": [], "running": 0}
_QUEUE_CACHE_LOCK = threading.Lock()

_MODAL_JOBS_DICT: Any = None
_MODAL_STORAGE_VOLUME: Any = None
_VOLUME_SYNC_LOCK = threading.Lock()


def configure_modal_persistence(
    jobs_dict: Any = None,
    storage_volume: Any = None,
) -> None:
    """
    Inject Modal shared persistence primitives (`modal.Dict` and `modal.Volume`) into the
    Flask backend. When left unset (local runs), in-memory dict + local disk storage are used.
    """
    global _MODAL_JOBS_DICT, _MODAL_STORAGE_VOLUME, STORAGE_ROOT, UPLOAD_ROOT, OUTPUT_ROOT, SESSION_ROOT
    _MODAL_JOBS_DICT = jobs_dict
    _MODAL_STORAGE_VOLUME = storage_volume
    STORAGE_ROOT = Path(os.environ.get("BORING360_STORAGE_ROOT", str(BASE_DIR)))
    UPLOAD_ROOT = Path(os.environ.get("BORING360_UPLOAD_DIR", str(STORAGE_ROOT / "uploads")))
    OUTPUT_ROOT = Path(os.environ.get("BORING360_OUTPUT_DIR", str(STORAGE_ROOT / "outputs")))
    SESSION_ROOT = Path(os.environ.get("BORING360_SESSION_DIR", str(STORAGE_ROOT / "sessions")))
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SESSION_ROOT.mkdir(parents=True, exist_ok=True)


def _commit_modal_storage() -> None:
    """Commit shared `/data/boring360` volume changes so any container replica sees them."""
    if _MODAL_STORAGE_VOLUME is None:
        return
    with _VOLUME_SYNC_LOCK:
        try:
            _MODAL_STORAGE_VOLUME.commit()
        except Exception as exc:
            logger.warning("Modal volume commit skipped: %s", exc)


def _reload_modal_storage() -> None:
    """Reload shared `/data/boring360` volume on a replica before reading remote files."""
    if _MODAL_STORAGE_VOLUME is None:
        return
    with _VOLUME_SYNC_LOCK:
        try:
            _MODAL_STORAGE_VOLUME.reload()
        except Exception as exc:
            logger.warning("Modal volume reload skipped: %s", exc)


def _persist_job_snapshot(target_job_id: str, snapshot: dict[str, Any]) -> None:
    if _MODAL_JOBS_DICT is None:
        return
    try:
        _MODAL_JOBS_DICT[target_job_id] = dict(snapshot)
    except Exception as exc:
        logger.warning("Failed persisting job %s to Modal Dict: %s", target_job_id, exc)


def _load_job_snapshot(target_job_id: str) -> dict[str, Any] | None:
    with STITCH_JOBS_LOCK:
        local_hit = STITCH_JOBS.get(target_job_id)
        local_copy = dict(local_hit) if local_hit is not None else None

    if _MODAL_JOBS_DICT is not None:
        try:
            remote_hit = _MODAL_JOBS_DICT.get(target_job_id)
            if isinstance(remote_hit, dict):
                with STITCH_JOBS_LOCK:
                    STITCH_JOBS[target_job_id] = dict(remote_hit)
                return dict(remote_hit)
        except Exception as exc:
            logger.warning("Failed reading job %s from Modal Dict: %s", target_job_id, exc)

    return local_copy


def _prune_expired_jobs_locked(now: float) -> None:
    """Remove expired terminal job records to keep in-memory state bounded."""
    expired = [
        jid
        for jid, data in STITCH_JOBS.items()
        if data.get("status") in {"completed", "failed"}
        and now >= float(data.get("expires_at", now + STITCH_JOB_TTL_SEC))
    ]
    for jid in expired:
        STITCH_JOBS.pop(jid, None)
        if _MODAL_JOBS_DICT is not None:
            try:
                _MODAL_JOBS_DICT.pop(jid, None)
            except Exception:
                pass


def _create_stitch_job(target_job_id: str, record: dict[str, Any]) -> None:
    now = time.time()
    snapshot = dict(record)
    with STITCH_JOBS_LOCK:
        _prune_expired_jobs_locked(now)
        STITCH_JOBS[target_job_id] = dict(snapshot)
    _persist_job_snapshot(target_job_id, snapshot)


def _update_stitch_job(target_job_id: str, **fields: Any) -> None:
    now = time.time()
    with STITCH_JOBS_LOCK:
        job = STITCH_JOBS.get(target_job_id)
        if job is None and _MODAL_JOBS_DICT is not None:
            try:
                remote = _MODAL_JOBS_DICT.get(target_job_id)
                if isinstance(remote, dict):
                    job = dict(remote)
            except Exception:
                job = None
        if job is None:
            return
        job.update(fields)
        job["updated_at"] = now
        STITCH_JOBS[target_job_id] = job
        snapshot = dict(job)
    _persist_job_snapshot(target_job_id, snapshot)


def resolve_hugin_tool(tool_name: str) -> str:
    """Resolve a Hugin CLI executable from PATH or the default Windows install dir."""
    found = shutil.which(tool_name)
    if found:
        return found
    candidate = HUGIN_BIN_DIR / f"{tool_name}.exe"
    if candidate.is_file():
        return str(candidate)
    return tool_name


def is_allowed_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def run_cli(cmd: list[str], cwd: Path, timeout: int = 300) -> subprocess.CompletedProcess:
    """Execute a CLI step cleanly without shell invocation."""
    logger.info("Running: %s (cwd=%s)", " ".join(cmd), cwd)
    result = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or f"exit code {result.returncode}"
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {detail}")
    return result


def _wrap_angle_deg(deg: float) -> float:
    """Wrap angle into (-180, 180] degrees."""
    wrapped = ((deg + 180.0) % 360.0 + 360.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def parse_sphere_target_prior(filename: str) -> tuple[float, float, float] | None:
    """
    Map Boring360 guided capture filenames (sphere_<targetId>.jpg) to Hugin priors (yaw, pitch, roll).
    Matches the 34-frame column-first portrait-FOV 2+10+10+10+2 layout (capture order is a 10-column
    vertical serpentine, but each target's own yaw/pitch is independent of capture order):
      - 2 zenith  (z-0..1)  at +72° pitch, 0°/180° yaw
      - 10 upper  (u-0..9)  at +35° pitch, 36° yaw steps (same columns as horizon)
      - 10 horizon(h-0..9)  at   0° pitch, 36° yaw steps
      - 10 lower  (l-0..9)  at -35° pitch, 36° yaw steps (same columns as horizon)
      - 2 nadir   (n-0..1)  at -72° pitch, 0°/180° yaw
    Verified Hugin sign: +pitch tilts up, -pitch tilts down.
    """
    stem = Path(filename).stem.lower()
    m = re.search(r"sphere_(h|u|l|z|n)-(\d+)", stem)
    if not m:
        return None
    row, idx = m.group(1), int(m.group(2))
    if row == "h":
        return (_wrap_angle_deg(idx * 36.0), 0.0, 0.0)
    if row == "u":
        return (_wrap_angle_deg(idx * 36.0), 35.0, 0.0)
    if row == "l":
        return (_wrap_angle_deg(idx * 36.0), -35.0, 0.0)
    if row == "z":
        return (_wrap_angle_deg(idx * 180.0), 72.0, 0.0)
    if row == "n":
        return (_wrap_angle_deg(idx * 180.0), -72.0, 0.0)
    return None


def _extract_pose_tuple(entry: Any) -> tuple[float, float, float] | None:
    """Extract (yaw, pitch, roll) degrees from a dict or sequence pose payload."""
    if isinstance(entry, dict) and ("yaw" in entry or "pitch" in entry or "roll" in entry):
        return (
            _wrap_angle_deg(float(entry.get("yaw", 0.0))),
            max(-90.0, min(90.0, float(entry.get("pitch", 0.0)))),
            _wrap_angle_deg(float(entry.get("roll", 0.0))),
        )
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return (
            _wrap_angle_deg(float(entry[0])),
            max(-90.0, min(90.0, float(entry[1]))),
            _wrap_angle_deg(float(entry[2])) if len(entry) >= 3 else 0.0,
        )
    return None


def parse_poses_form_priors(
    raw_poses: str | list[Any] | dict[str, Any] | None,
    filenames: list[str],
    raw_filenames: list[str] | None = None,
) -> list[tuple[float, float, float] | None]:
    """
    Resolve optional JSON `poses` (or legacy `angles`) metadata into per-frame (yaw, pitch, roll)
    priors, matching by filename/stem/target_id first, then positional index, and finally
    `sphere_<targetId>` naming. Returns None entries when omitted (e.g., gallery uploads).
    """
    parsed_payload: Any = None
    if isinstance(raw_poses, (list, dict)):
        parsed_payload = raw_poses
    elif isinstance(raw_poses, str) and raw_poses.strip():
        try:
            parsed_payload = json.loads(raw_poses)
        except Exception:
            parsed_payload = None

    by_key: dict[str, Any] = {}
    if isinstance(parsed_payload, list):
        for item in parsed_payload:
            if not isinstance(item, dict):
                continue
            fname_val = item.get("filename") or item.get("fileName") or item.get("name")
            if isinstance(fname_val, str) and fname_val.strip():
                base = Path(fname_val.strip()).name
                sec = secure_filename(base)
                by_key[fname_val.strip()] = item
                by_key[base] = item
                if sec:
                    by_key[sec] = item
                    by_key[Path(sec).stem.lower()] = item
                by_key[Path(base).stem.lower()] = item
            tid_val = item.get("target_id") or item.get("targetId")
            if isinstance(tid_val, str) and tid_val.strip():
                by_key[tid_val.strip().lower()] = item
                by_key[f"sphere_{tid_val.strip().lower()}"] = item

    priors: list[tuple[float, float, float] | None] = []
    for idx, fname in enumerate(filenames):
        raw_name = raw_filenames[idx] if raw_filenames and idx < len(raw_filenames) else fname
        stem_lower = Path(fname).stem.lower()
        raw_stem_lower = Path(raw_name).stem.lower()
        entry: Any = None

        if isinstance(parsed_payload, list):
            entry = (
                by_key.get(raw_name)
                or by_key.get(Path(raw_name).name)
                or by_key.get(fname)
                or by_key.get(stem_lower)
                or by_key.get(raw_stem_lower)
            )
            if entry is None and idx < len(parsed_payload):
                candidate = parsed_payload[idx]
                if isinstance(candidate, dict):
                    cand_name = candidate.get("filename") or candidate.get("fileName") or candidate.get("name")
                    # Only fall back to positional match when no conflicting filename was specified
                    if not cand_name:
                        entry = candidate
                else:
                    entry = candidate
        elif isinstance(parsed_payload, dict):
            entry = (
                parsed_payload.get(raw_name)
                or parsed_payload.get(fname)
                or parsed_payload.get(Path(fname).stem)
                or parsed_payload.get(str(idx))
            )

        prior = _extract_pose_tuple(entry)
        if prior is None:
            prior = parse_sphere_target_prior(fname) or parse_sphere_target_prior(raw_name)
        priors.append(prior)
    return priors


def parse_angles_form_priors(
    raw_angles: str | None, filenames: list[str]
) -> list[tuple[float, float, float] | None]:
    """Backward-compatible wrapper around `parse_poses_form_priors`."""
    return parse_poses_form_priors(raw_angles, filenames)


FULL_FRAME_DIAGONAL_MM = 43.267  # 36 x 24 mm


def hfov_from_focal35(fl35: float, width: int, height: int) -> float:
    """Horizontal FOV (deg) of an upright width x height image from its 35mm-equivalent focal
    length. The equivalence is defined on the diagonal, so the horizontal span is the full-frame
    diagonal scaled by width/diagonal (36 mm for 3:2 landscape, ~26 mm for 3:4 portrait)."""
    span_mm = FULL_FRAME_DIAGONAL_MM * width / math.hypot(width, height)
    hfov = 2.0 * math.degrees(math.atan(span_mm / (2.0 * fl35)))
    return round(max(35.0, min(115.0, hfov)), 1)


def estimate_hfov_from_pil(pil_img: Image.Image, width: int, height: int) -> float:
    """
    Estimate horizontal field of view (degrees) for upright post-EXIF dimensions.
    Defaults to 65.0° on portrait mobile captures when 35mm EXIF focal length is absent.
    """
    fl35: float | None = None
    try:
        exif = pil_img.getexif()
        if exif:
            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            raw_35 = tag_map.get("FocalLengthIn35mmFilm")
            if raw_35:
                val = float(raw_35)
                if 8.0 <= val <= 300.0:
                    fl35 = val
    except Exception:
        fl35 = None

    aspect = width / max(1.0, float(height))
    is_portrait = height > width
    if fl35 is not None:
        return hfov_from_focal35(fl35, width, height)

    # Calibrated mobile primary camera baseline (65.0° portrait, 68.0° landscape)
    if is_portrait:
        return round(max(55.0, min(74.0, 65.0 * (4.0 / 3.0) * aspect)), 1)
    return 68.0


def prepare_input_image(raw_path: Path, normalized_path: Path) -> float:
    """
    Bake EXIF orientation cleanly into upright pixels via ImageOps.exif_transpose(),
    cap oversized edges to MAX_INPUT_EDGE_PX, strip EXIF orientation tags, and return HFOV.
    """
    with Image.open(raw_path) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        w, h = rgb.size
        hfov = estimate_hfov_from_pil(img, w, h)

        if max(w, h) > MAX_INPUT_EDGE_PX:
            scale = MAX_INPUT_EDGE_PX / float(max(w, h))
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

        rgb.save(str(normalized_path), format="JPEG", quality=95, subsampling=0)
        return hfov


def parse_pto_panorama_line(pto_path: Path) -> dict[str, float | int | tuple[int, int, int, int] | None]:
    """Parse the `p` line from a Hugin .pto file to extract canvas size, HFOV, and crop rect."""
    text = pto_path.read_text(encoding="utf-8", errors="ignore")
    for line in text.splitlines():
        if line.startswith("p "):
            w_match = re.search(r"\bw(\d+)", line)
            h_match = re.search(r"\bh(\d+)", line)
            v_match = re.search(r"\bv([0-9]+(?:\.[0-9]+)?)", line)
            s_match = re.search(r"\bS(\d+),(\d+),(\d+),(\d+)", line)
            return {
                "width": int(w_match.group(1)) if w_match else 0,
                "height": int(h_match.group(1)) if h_match else 0,
                "hfov": float(v_match.group(1)) if v_match else 360.0,
                "crop": (
                    int(s_match.group(1)),
                    int(s_match.group(2)),
                    int(s_match.group(3)),
                    int(s_match.group(4)),
                )
                if s_match
                else None,
            }
    return {"width": 0, "height": 0, "hfov": 360.0, "crop": None}


def trim_black_borders(
    image_path: Path,
    is_full_360: bool,
    haov: float,
    vaov: float,
) -> tuple[int, int, float, float]:
    """
    Remove black scalloped outer border margins after blending and adjust (haov, vaov)
    proportionally so the 360° viewer maps the exact angular span without stretching.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        with Image.open(image_path) as pil_img:
            return pil_img.size[0], pil_img.size[1], haov, vaov

    orig_h, orig_w = img.shape[:2]
    if is_full_360:
        # Full 360x180 equirectangular spheres must retain their full 2:1 vertical latitude span
        # rather than cropping polar dome edges into a narrow horizontal ribbon.
        return orig_w, orig_h, 360.0, 180.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    valid_mask = gray > 10

    row_coverage = valid_mask.mean(axis=1)
    col_coverage = valid_mask.mean(axis=0)

    # For partial panoramas, trim outer rows/cols that are mostly black wedges.
    # For full 360° rings, never crop horizontally so 0° wraps cleanly to 360°.
    row_thresh = 0.80 if not is_full_360 else 0.70
    good_rows = np.where(row_coverage >= row_thresh)[0]
    if len(good_rows) >= max(32, int(orig_h * 0.35)):
        y0, y1 = int(good_rows[0]), int(good_rows[-1]) + 1
    else:
        any_rows = np.where(row_coverage > 0.05)[0]
        y0, y1 = (int(any_rows[0]), int(any_rows[-1]) + 1) if len(any_rows) else (0, orig_h)

    if is_full_360:
        x0, x1 = 0, orig_w
    else:
        # Compute column coverage within [y0:y1] so black top/bottom wedges don't skew col trim
        sub_valid = valid_mask[y0:y1, :]
        sub_col_cov = sub_valid.mean(axis=0)
        good_cols = np.where(sub_col_cov >= 0.80)[0]
        if len(good_cols) >= max(32, int(orig_w * 0.35)):
            x0, x1 = int(good_cols[0]), int(good_cols[-1]) + 1
        else:
            any_cols = np.where(col_coverage > 0.05)[0]
            x0, x1 = (int(any_cols[0]), int(any_cols[-1]) + 1) if len(any_cols) else (0, orig_w)

    cropped = img[y0:y1, x0:x1]
    new_h, new_w = cropped.shape[:2]

    if new_w < orig_w or new_h < orig_h:
        cv2.imwrite(str(image_path), cropped, [int(cv2.IMWRITE_JPEG_QUALITY), 94])

    next_haov = haov if is_full_360 else max(30.0, min(360.0, haov * (new_w / max(1, orig_w))))
    next_vaov = max(20.0, min(180.0, next_haov * (new_h / max(1, new_w))))
    return new_w, new_h, round(next_haov, 1), round(next_vaov, 1)


def pad_equirectangular_canvas(
    image_path: Path,
    is_full_360: bool,
    haov: float,
    vaov: float,
) -> tuple[int, int, float, float]:
    """
    Ensure full-360 panoramas have exact 2:1 equirectangular canvas proportions before AI upscaling.
    Partial-arc panoramas retain their trimmed framing and angular metadata.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        with Image.open(image_path) as pil_img:
            return pil_img.size[0], pil_img.size[1], haov, vaov

    h, w = img.shape[:2]
    if not is_full_360:
        return w, h, haov, vaov

    # Ensure even width for RealESRGAN pixel_unshuffle and exact 2:1 height = width // 2
    target_w = w - (w % 2)
    target_h = max(2, target_w // 2)
    if w != target_w:
        img = cv2.resize(img, (target_w, h), interpolation=cv2.INTER_AREA)

    if h < target_h:
        pad_total = target_h - h
        pad_top = pad_total // 2
        pad_bottom = pad_total - pad_top
        img = cv2.copyMakeBorder(
            img,
            pad_top,
            pad_bottom,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        cv2.imwrite(str(image_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        return target_w, target_h, 360.0, 180.0

    if h > target_h:
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(image_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
        return target_w, target_h, 360.0, 180.0

    return target_w, target_h, 360.0, 180.0


def apply_post_stitch_enhancement(
    output_path: Path,
    is_full_360: bool,
    width: int,
    height: int,
    ai_quality: str = "4k",
    resolution: str | None = None,
    timer: "StageTimer | None" = None,
    native_output: bool = False,
) -> tuple[int, int, bool, dict[str, object]]:
    """
    Run FP16 RealESRGAN_x2plus enhancement on the stitched panorama and save as 4:4:4 chroma JPEG
    (quality=95, subsampling=0). Full-360 output is exactly 2560x1280 by default, or 4096x2048
    with resolution="4k". Uses the Modal GPU worker when configured, else in-process inference.
    Falls back cleanly to the stitched output if AI inference raises or times out.
    """
    bgr = cv2.imread(str(output_path))
    if bgr is None:
        return width, height, False, {"ai_fallback_reason": "Unable to decode stitched panorama."}

    res_key = normalize_output_resolution(resolution if resolution is not None else ai_quality)
    target_w, target_h = OUTPUT_RESOLUTION_PRESETS[res_key]
    quality_mode = "4k" if res_key in HIGH_RES_KEYS else "2k"
    ai_enhanced = False
    ai_meta: dict[str, object] = {}

    if native_output:
        # 2.5K CPU path: the canvas was already rendered at the target size by nona, so only a
        # luminance-only CLAHE + unsharp detail pass runs (no GPU call, no upscaling).
        t0 = time.perf_counter()
        result_bgr = bgr
        h0, w0 = result_bgr.shape[:2]
        if is_full_360 and (w0, h0) != (target_w, target_h):
            interp = cv2.INTER_AREA if w0 > target_w else cv2.INTER_LANCZOS4
            result_bgr = cv2.resize(result_bgr, (target_w, target_h), interpolation=interp)
        elif not is_full_360 and w0 > target_w:
            result_bgr = cv2.resize(
                result_bgr, (target_w, max(32, int(round(h0 * target_w / w0)))), interpolation=cv2.INTER_AREA
            )
        result_bgr = apply_luminance_detail_pass(result_bgr)
        ai_meta = {
            "ai_quality": quality_mode,
            "ai_model": "native-2.5k+luma-detail",
            "ai_backend": "cpu",
            "ai_duration_ms": int(round((time.perf_counter() - t0) * 1000)),
        }
        out_h, out_w = result_bgr.shape[:2]
        ai_meta["output_resolution"] = res_key
        rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(
            str(output_path), format="JPEG", quality=FINAL_JPEG_QUALITY, subsampling=0, optimize=True
        )
        return out_w, out_h, False, ai_meta

    try:
        if _GPU_WORKER is not None:
            ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if not ok:
                raise RuntimeError("Could not encode panorama for GPU worker.")
            t0 = time.perf_counter()
            png_bytes, ai_meta = _GPU_WORKER.enhance.remote(buf.tobytes(), is_full_360, target_w, quality_mode)
            if timer is not None:
                timer.add_gpu_seconds(time.perf_counter() - t0)
            enhanced_bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if enhanced_bgr is None:
                raise RuntimeError("GPU worker returned an undecodable image.")
        else:
            enhanced_bgr, ai_meta = ENHANCER.enhance_bgr(
                bgr,
                is_full_360=is_full_360,
                outscale=2,
                tile_size=256,
                tile_pad=16,
                ai_quality=quality_mode,
                target_width=target_w,
            )
        result_bgr = enhanced_bgr
        ai_enhanced = True
    except Exception as exc:
        logger.warning("Post-stitch %s failed (%s); returning unenhanced stitch.", AI_MODEL_NAME, exc)
        result_bgr = bgr
        ai_meta = {"ai_quality": quality_mode, "ai_fallback_reason": str(exc)}

    out_h, out_w = result_bgr.shape[:2]
    if is_full_360:
        if (out_w, out_h) != (target_w, target_h):
            interp = cv2.INTER_AREA if out_w > target_w else cv2.INTER_CUBIC
            result_bgr = cv2.resize(result_bgr, (target_w, target_h), interpolation=interp)
            out_w, out_h = target_w, target_h
    elif out_w > target_w:
        ratio = target_w / float(out_w)
        out_w = target_w
        out_h = max(32, int(round(out_h * ratio)))
        result_bgr = cv2.resize(result_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    ai_meta["output_resolution"] = res_key
    # The super-resolution output is sharpened before its final downscale to the target width,
    # which softens it again; finish with a subtle luminance-only unsharp at the final size.
    result_bgr = _final_luma_unsharp(result_bgr)

    rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(
        str(output_path),
        format="JPEG",
        quality=FINAL_JPEG_QUALITY,
        subsampling=0,
        optimize=True,
    )

    return out_w, out_h, ai_enhanced, ai_meta


def _final_luma_unsharp(bgr: np.ndarray, sigma: float = 0.9, amount: float = 0.18) -> np.ndarray:
    """Subtle luminance-only unsharp mask (no chroma fringing) applied at the final output size."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0]
    blur = cv2.GaussianBlur(l_chan, (0, 0), sigmaX=sigma, sigmaY=sigma)
    lab[:, :, 0] = cv2.addWeighted(l_chan, 1.0 + amount, blur, -amount, 0)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


_PTO_FLOAT_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _rewrite_pto_variables(
    pto_path: Path,
    priors: list[tuple[float, float, float] | None] | None,
    opt_vars: list[str],
    lock_lens_distortion: bool = True,
) -> None:
    """Update PTO image orientations, optionally lock lens distortion (a=b=c=0), and set `v` variables."""
    lines = pto_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    img_idx = 0
    for line in lines:
        if line.startswith("i "):
            if lock_lens_distortion and img_idx == 0:
                line = re.sub(rf"(?<= )[abcde]{_PTO_FLOAT_PATTERN}", "", line)
                line = re.sub(r"\s+", " ", line).strip() + " a0 b0 c0 d0 e0"
            if priors is not None and img_idx < len(priors) and priors[img_idx] is not None:
                y, p, r = priors[img_idx]  # type: ignore[misc]
                line = re.sub(rf"(?<= )[ypr]{_PTO_FLOAT_PATTERN}", "", line)
                line = re.sub(r"\s+", " ", line).strip() + f" y{y:.2f} p{p:.2f} r{r:.2f}"
            img_idx += 1
        elif line.startswith("v "):
            continue
        out_lines.append(line)

    if opt_vars:
        out_lines.append("v " + " ".join(opt_vars))
    pto_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _parse_pto_image_angles(pto_path: Path) -> list[tuple[float, float, float]]:
    """Extract (yaw, pitch, roll) from each `i` line in a PTO project."""
    angles: list[tuple[float, float, float]] = []
    for line in pto_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("i "):
            my = re.search(rf" y({_PTO_FLOAT_PATTERN})", line)
            mp = re.search(rf" p({_PTO_FLOAT_PATTERN})", line)
            mr = re.search(rf" r({_PTO_FLOAT_PATTERN})", line)
            angles.append(
                (
                    float(my.group(1)) if my else 0.0,
                    float(mp.group(1)) if mp else 0.0,
                    float(mr.group(1)) if mr else 0.0,
                )
            )
    return angles


def _count_pto_control_point_links(pto_path: Path, num_images: int) -> list[int]:
    """Count control-point (`t0`) links touching each image index in the `.pto`."""
    counts = [0] * num_images
    for line in pto_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("c ") and " t0" in line:
            m = re.search(r"\bn(\d+)\s+N(\d+)", line)
            if m:
                ni, nj = int(m.group(1)), int(m.group(2))
                if 0 <= ni < num_images:
                    counts[ni] += 1
                if 0 <= nj < num_images:
                    counts[nj] += 1
    return counts


def _guard_pto_orientation_and_priors(
    pto_path: Path,
    priors: list[tuple[float, float, float] | None],
    pano_modify_bin: str,
    cwd: Path,
) -> None:
    """
    Prevent runaway outlier jumps from collapsing elevation rings or flipping the sphere upside down.

    A frame needs at least 6 `cpfind` control-point links before its Hugin-optimized pose is
    trusted over the raw sensor prior: with only 1-2 links (easy to get from false matches on
    repetitive surfaces like wardrobe panel lines), a single bad match pair can twist a frame
    15-25 deg away from its true orientation with nothing to outvote it. A well-linked frame can
    still drift up to 14 deg from its prior (typical indoor magnetometer/gyro drift) before it's
    considered diverged; anything under 6 links, or over 14 deg even with more links, snaps back.
    """
    angles = _parse_pto_image_angles(pto_path)
    bad_indices: set[int] = set()
    restore_priors: list[tuple[float, float, float] | None] = [None] * len(angles)
    link_counts = _count_pto_control_point_links(pto_path, len(angles))

    # Account for uniform global yaw shift across all frames before checking per-frame outlier jumps
    yaw_diffs = [
        _wrap_angle_deg(angles[i][0] - priors[i][0])
        for i in range(min(len(angles), len(priors)))
        if priors[i] is not None
    ]
    global_yaw_shift = statistics.median(yaw_diffs) if yaw_diffs else 0.0

    for idx, (oy, op, oroll) in enumerate(angles):
        prior = priors[idx] if idx < len(priors) else None
        if prior is None:
            continue
        py, pp, pr = prior
        yaw_err = abs(_wrap_angle_deg(oy - py - global_yaw_shift))
        pitch_err = abs(op - pp)
        roll_err = abs(_wrap_angle_deg(oroll - pr))
        is_well_linked = idx < len(link_counts) and link_counts[idx] >= 6
        if is_well_linked:
            diverged = yaw_err > 14.0 or pitch_err > 14.0 or roll_err > 14.0
        else:
            diverged = True
        if diverged:
            bad_indices.add(idx)
            restore_priors[idx] = (_wrap_angle_deg(py + global_yaw_shift), pp, pr)

    if bad_indices:
        logger.warning("Restoring %d diverged frame(s) %s to gyroscope priors.", len(bad_indices), sorted(bad_indices))
        lines = pto_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        cleaned: list[str] = []
        for line in lines:
            if line.startswith("c ") and " t0" in line:
                m = re.search(r"\bn(\d+)\s+N(\d+)", line)
                if m and (int(m.group(1)) in bad_indices or int(m.group(2)) in bad_indices):
                    continue
            cleaned.append(line)
        pto_path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        _rewrite_pto_variables(pto_path, restore_priors, [], lock_lens_distortion=False)
        angles = _parse_pto_image_angles(pto_path)

    # Check if upper-ring vs lower-ring pitch inverted or horizon rolled upside-down (~180 deg)
    upper_pitches = [angles[i][1] for i, pr in enumerate(priors) if i < len(angles) and pr and pr[1] >= 25.0]
    lower_pitches = [angles[i][1] for i, pr in enumerate(priors) if i < len(angles) and pr and pr[1] <= -25.0]
    horizon_rolls = [abs(_wrap_angle_deg(angles[i][2])) for i, pr in enumerate(priors) if i < len(angles) and pr and abs(pr[1]) <= 15.0]

    flipped_vertical = bool(upper_pitches and lower_pitches and statistics.mean(upper_pitches) < statistics.mean(lower_pitches))
    flipped_roll = bool(horizon_rolls and statistics.median(horizon_rolls) > 105.0)
    if not priors or all(p is None for p in priors):
        all_rolls = [abs(_wrap_angle_deg(r)) for _, _, r in angles]
        flipped_roll = bool(all_rolls and statistics.median(all_rolls) > 105.0)

    if flipped_vertical or flipped_roll:
        logger.warning("Detected inverted sphere orientation (vertical=%s, roll=%s); rotating 180° upright.", flipped_vertical, flipped_roll)
        run_cli(
            [pano_modify_bin, "--rotate=0,0,180", "-o", pto_path.name, pto_path.name],
            cwd=cwd,
        )


def _clamp_pto_roll_priors(
    pto_path: Path,
    priors: list[tuple[float, float, float] | None],
    max_roll_dev_deg: float = 3.0,
) -> int:
    """
    Keep non-polar frame roll angles tightly bounded within ±max_roll_dev_deg (3°)
    of the phone's captured gravity roll prior so close-room parallax never twists
    vertical doors, cabinets, or furniture legs diagonally.
    """
    lines = pto_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    img_idx = 0
    clamped_count = 0

    for line in lines:
        if line.startswith("i "):
            prior = priors[img_idx] if img_idx < len(priors) else None
            # Only enforce strict upright gravity roll on non-polar frames (|pitch| < 75°)
            if prior is not None and abs(prior[1]) < 75.0:
                mr = re.search(rf" r({_PTO_FLOAT_PATTERN})", line)
                if mr:
                    cur_roll = float(mr.group(1))
                    target_roll = prior[2]
                    diff = _wrap_angle_deg(cur_roll - target_roll)
                    if abs(diff) > max_roll_dev_deg:
                        bounded_roll = _wrap_angle_deg(
                            target_roll + max(-max_roll_dev_deg, min(max_roll_dev_deg, diff))
                        )
                        line = re.sub(rf"(?<= )r{_PTO_FLOAT_PATTERN}", "", line)
                        line = re.sub(r"\s+", " ", line).strip() + f" r{bounded_roll:.2f}"
                        clamped_count += 1
            img_idx += 1
        out_lines.append(line)

    if clamped_count > 0:
        pto_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return clamped_count


def _boost_vertical_line_cps(pto_path: Path, repeat_factor: int = 3) -> int:
    """
    Increase optimization weight of detected `t1` vertical line control points so straight
    doorways, frames, and furniture legs stay plumb against hundreds of `t0` tie points.
    """
    if repeat_factor <= 1:
        return 0
    lines = pto_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    t1_count = 0
    for line in lines:
        out_lines.append(line)
        if line.startswith("c ") and " t1" in line:
            t1_count += 1
            for _ in range(repeat_factor - 1):
                out_lines.append(line)
    if t1_count > 0:
        pto_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return t1_count


_YOLO_SEG_LOCK = threading.Lock()
_YOLO_SEG_MODEL: Any = None
_YOLO_SEG_FAILED: bool = False

_LAMA_LOCK = threading.Lock()
_LAMA_MODEL: Any = None
_LAMA_FAILED: bool = False

_TIFF_PRESERVE_TAG_IDS = (282, 283, 286, 287, 296)


def _get_yolo_seg_model() -> Any | None:
    """Lazily load YOLOv8n-seg for foreground object segmentation; returns None if unavailable."""
    global _YOLO_SEG_MODEL, _YOLO_SEG_FAILED
    if _YOLO_SEG_MODEL is not None:
        return _YOLO_SEG_MODEL
    if _YOLO_SEG_FAILED:
        return None
    with _YOLO_SEG_LOCK:
        if _YOLO_SEG_MODEL is not None:
            return _YOLO_SEG_MODEL
        if _YOLO_SEG_FAILED:
            return None
        try:
            from ultralytics import YOLO

            candidates = [
                BASE_DIR / "weights" / "yolov8n-seg.pt",
                Path("/app/weights/yolov8n-seg.pt"),
            ]
            weight_src = next((str(p) for p in candidates if p.is_file()), "yolov8n-seg.pt")
            _YOLO_SEG_MODEL = YOLO(weight_src)
            logger.info("Loaded YOLOv8n-seg object segmentation model from %s", weight_src)
            return _YOLO_SEG_MODEL
        except Exception as exc:
            _YOLO_SEG_FAILED = True
            logger.warning("YOLOv8n-seg unavailable; skipping object-ownership masking (%s).", exc)
            return None


def _get_lama_model() -> Any | None:
    """Lazily load SimpleLama for targeted seam healing; returns None if unavailable."""
    global _LAMA_MODEL, _LAMA_FAILED
    if _LAMA_MODEL is not None:
        return _LAMA_MODEL
    if _LAMA_FAILED:
        return None
    with _LAMA_LOCK:
        if _LAMA_MODEL is not None:
            return _LAMA_MODEL
        if _LAMA_FAILED:
            return None
        try:
            from simple_lama_inpainting import SimpleLama

            _LAMA_MODEL = SimpleLama()
            logger.info("Loaded SimpleLama inpainting model for targeted seam healing.")
            return _LAMA_MODEL
        except Exception as exc:
            _LAMA_FAILED = True
            logger.warning("SimpleLama unavailable; skipping targeted seam healing (%s).", exc)
            return None


def _lama_inpaint_crop(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """ai_stitcher gap filler: LaMa on one BGR crop (mask 255 = fill). Raises if LaMa is
    unavailable so the engine falls back to Telea."""
    lama = _get_lama_model()
    if lama is None:
        raise RuntimeError("LaMa unavailable")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out = np.array(lama(Image.fromarray(rgb), Image.fromarray(mask).convert("L")).convert("RGB"), dtype=np.uint8)
    if out.shape[:2] != bgr.shape[:2]:
        out = cv2.resize(out, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _read_remapped_tiff_with_offset(tif_path: Path) -> tuple[np.ndarray, int, int, dict[int, Any]]:
    """
    Load a `nona -m TIFF_m` warped RGBA TIFF together with its full-canvas `(offset_x, offset_y)`
    derived from TIFF XResolution/YResolution/XPosition/YPosition tags and preserved TIFF metadata.
    """
    with Image.open(tif_path) as im:
        tags = getattr(im, "tag_v2", {}) or {}
        x_res = float(tags.get(282, 150.0) or 150.0)
        y_res = float(tags.get(283, 150.0) or 150.0)
        ox = int(round(float(tags.get(286, 0.0) or 0.0) * x_res))
        oy = int(round(float(tags.get(287, 0.0) or 0.0) * y_res))
        preserved_tags = {k: tags[k] for k in _TIFF_PRESERVE_TAG_IDS if k in tags}
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
    return rgba, ox, oy, preserved_tags


def _direct_alpha_composite_remapped_tiffs(
    remapped_tifs: list[Path],
    canvas_w: int,
    canvas_h: int,
    is_full_360: bool,
) -> np.ndarray:
    """
    Last-resort compositing of `nona`-warped frames onto the equirectangular canvas, bypassing
    enblend's seam-finding entirely. Used only when every enblend flag combination hits
    "degenerate image/mask geometry". Overlaps are blended with a cubed, per-frame-normalized
    `cv2.distanceTransform` weight (each frame's confidence fades from 1.0 at its own center to
    0.0 at its valid-region edge, and the cube sharpens the crossover to sit near the overlap's
    midpoint rather than fading gradually across the whole overlap, which is what showed as
    ghosting when two frames weren't pixel-perfectly aligned).

    `nona` writes premultiplied-alpha TIFFs: RGB is darkened proportionally to alpha across a
    3-4px Lanczos anti-aliased edge fringe (true_rgb = stored_rgb * alpha/255). RGB is
    un-premultiplied (divided back out by its own alpha) before use, but that edge fringe
    (`alpha < 240`) is still never rendered at all - only the `alpha >= 240` core, eroded a
    further 4px, ever contributes a pixel. There is no second "render the fringe anyway" pass:
    any hairline gap this leaves is true alpha-zero void, which `inpaint_tiny_pinholes`/LaMa then
    heals cleanly, instead of baking in a dark, noisy edge color.

    Frames are blended in order, each gain-matched per R/G/B channel (clamped to [0.78, 1.28])
    against whatever is already on the canvas in its overlap region, so a ceiling shot's cool
    white balance, a wall shot's green cast, and a doorway shot's warm/magenta cast converge on a
    single consistent color instead of showing a visible step at the seam.
    """
    accum_rgb = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    accum_weight = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    accum_alpha = np.zeros((canvas_h, canvas_w), dtype=np.float32)

    erosion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # ~4px radius

    for tif_path in remapped_tifs:
        rgba, ox, oy, _ = _read_remapped_tiff_with_offset(tif_path)
        alpha = rgba[:, :, 3].astype(np.float32)
        core_mask = alpha >= 240
        if not np.any(core_mask):
            continue
        core_valid_full = cv2.erode(core_mask.astype(np.uint8), erosion_kernel, iterations=1) > 0
        if not np.any(core_valid_full):
            continue

        # Un-premultiply: stored RGB was darkened by alpha/255, so divide it back out.
        rgb_full = np.clip(
            rgba[:, :, :3].astype(np.float32) * (255.0 / np.maximum(alpha, 1.0))[..., None], 0, 255
        )

        h, w = core_valid_full.shape[:2]
        y0 = max(0, oy)
        y1 = min(canvas_h, oy + h)
        if y1 <= y0:
            continue
        ly0, ly1 = y0 - oy, y1 - oy

        if is_full_360:
            col_index = (np.arange(w, dtype=np.int64) + ox) % canvas_w
            local_core_valid = core_valid_full[ly0:ly1, :]
            local_rgb = rgb_full[ly0:ly1, :]
        else:
            x0 = max(0, ox)
            x1 = min(canvas_w, ox + w)
            if x1 <= x0:
                continue
            lx0, lx1 = x0 - ox, x1 - ox
            col_index = slice(x0, x1)
            local_core_valid = core_valid_full[ly0:ly1, lx0:lx1]
            local_rgb = rgb_full[ly0:ly1, lx0:lx1]

        if not np.any(local_core_valid):
            continue

        # Per-channel gain match against whatever is already blended in the overlap region.
        existing_weight = accum_weight[y0:y1, col_index]
        existing_rgb = accum_rgb[y0:y1, col_index]
        overlap = local_core_valid & (existing_weight > 1e-3)
        overlap_px = int(np.count_nonzero(overlap))
        if overlap_px >= 200:
            existing_overlap_rgb = existing_rgb[overlap] / existing_weight[overlap, None]
            new_overlap_rgb = local_rgb[overlap]
            existing_mean = existing_overlap_rgb.mean(axis=0)
            new_mean = np.maximum(new_overlap_rgb.mean(axis=0), 1.0)
            gain = np.clip(existing_mean / new_mean, 0.78, 1.28)
            local_rgb = np.clip(local_rgb * gain[None, None, :], 0, 255)

        dist = cv2.distanceTransform(local_core_valid.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        dist_max = float(dist.max())
        weight = (dist / dist_max) ** 3 if dist_max > 0 else dist

        accum_rgb[y0:y1, col_index] += local_rgb * weight[..., None]
        accum_weight[y0:y1, col_index] += weight
        accum_alpha[y0:y1, col_index] = np.maximum(
            accum_alpha[y0:y1, col_index], local_core_valid.astype(np.float32) * 255.0
        )

    safe_weight = np.maximum(accum_weight, 1e-6)[..., None]
    blended_rgb = np.clip(accum_rgb / safe_weight, 0, 255).astype(np.uint8)
    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    canvas[:, :, :3] = blended_rgb
    canvas[:, :, 3] = accum_alpha.astype(np.uint8)
    return canvas


def _write_remapped_tiff_preserving_tags(
    tif_path: Path,
    rgba: np.ndarray,
    preserved_tags: dict[int, Any],
) -> None:
    """Save an updated warped RGBA TIFF while strictly preserving `nona` crop offset tags."""
    save_kwargs: dict[str, Any] = {"format": "TIFF", "compression": "tiff_lzw"}
    if preserved_tags:
        save_kwargs["tiffinfo"] = preserved_tags
    Image.fromarray(rgba, mode="RGBA").save(str(tif_path), **save_kwargs)


def _extract_canvas_slice(
    canvas_mask: np.ndarray,
    ox: int,
    oy: int,
    w: int,
    h: int,
    is_full_360: bool,
) -> np.ndarray:
    """Extract the `(h, w)` region of a full-canvas boolean mask aligned to frame `(ox, oy)`."""
    ch, cw = canvas_mask.shape[:2]
    local = np.zeros((h, w), dtype=bool)
    y0 = max(0, oy)
    y1 = min(ch, oy + h)
    if y1 <= y0:
        return local
    ly0, ly1 = y0 - oy, y1 - oy
    if is_full_360:
        xs = (np.arange(w, dtype=np.int64) + ox) % cw
        local[ly0:ly1, :] = canvas_mask[y0:y1, xs]
    else:
        x0 = max(0, ox)
        x1 = min(cw, ox + w)
        if x1 > x0:
            local[ly0:ly1, (x0 - ox) : (x1 - ox)] = canvas_mask[y0:y1, x0:x1]
    return local


def _paint_local_mask_onto_canvas(
    canvas_mask: np.ndarray,
    local_mask: np.ndarray,
    ox: int,
    oy: int,
    is_full_360: bool,
) -> None:
    """OR a `(h, w)` boolean mask onto a full-canvas boolean mask at `(ox, oy)`."""
    ch, cw = canvas_mask.shape[:2]
    h, w = local_mask.shape[:2]
    y0 = max(0, oy)
    y1 = min(ch, oy + h)
    if y1 <= y0:
        return
    ly0, ly1 = y0 - oy, y1 - oy
    if is_full_360:
        xs = (np.arange(w, dtype=np.int64) + ox) % cw
        canvas_mask[y0:y1, xs] |= local_mask[ly0:ly1, :]
    else:
        x0 = max(0, ox)
        x1 = min(cw, ox + w)
        if x1 > x0:
            canvas_mask[y0:y1, x0:x1] |= local_mask[ly0:ly1, (x0 - ox) : (x1 - ox)]


def _dilate_canvas_mask_wrapped(
    canvas_mask: np.ndarray,
    radius_px: int,
    is_full_360: bool,
) -> np.ndarray:
    """Dilate a full-canvas boolean mask, wrapping horizontally across ±180° when full 360°."""
    ksize = max(3, radius_px * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    u8 = canvas_mask.astype(np.uint8)
    if is_full_360 and canvas_mask.shape[1] > radius_px * 2:
        padded = np.concatenate([u8[:, -radius_px:], u8, u8[:, :radius_px]], axis=1)
        dilated = cv2.dilate(padded, kernel, iterations=1)
        return dilated[:, radius_px:-radius_px] > 0
    return cv2.dilate(u8, kernel, iterations=1) > 0


def _canvas_mask_centroid(
    local_mask: np.ndarray,
    ox: int,
    oy: int,
    eff_w: int,
    is_full_360: bool,
) -> tuple[float, float]:
    """Compute wrap-aware `(cx, cy)` centroid on the equirectangular canvas."""
    ys, xs = np.nonzero(local_mask)
    if len(ys) == 0:
        return (float(ox), float(oy))
    cy = float(oy) + float(ys.mean())
    if is_full_360 and eff_w > 0:
        theta = (2.0 * math.pi) * (((xs.astype(np.float64) + float(ox)) % float(eff_w)) / float(eff_w))
        ang = math.atan2(float(np.sin(theta).mean()), float(np.cos(theta).mean()))
        if ang < 0.0:
            ang += 2.0 * math.pi
        cx = (ang / (2.0 * math.pi)) * float(eff_w)
    else:
        cx = float(ox) + float(xs.mean())
    return (cx, cy)


def _wrapped_centroid_distance(
    cx1: float,
    cy1: float,
    cx2: float,
    cy2: float,
    eff_w: int,
    is_full_360: bool,
) -> float:
    """Euclidean distance between two centroids with ±180° horizontal wrap-around."""
    dx = abs(cx1 - cx2)
    if is_full_360 and eff_w > 0:
        dx = min(dx, float(eff_w) - dx)
    dy = abs(cy1 - cy2)
    return math.hypot(dx, dy)


def _frame_spherical_distance_deg(
    yaw1_deg: float,
    pitch1_deg: float,
    yaw2_deg: float,
    pitch2_deg: float,
) -> float:
    """Great-circle angular distance in degrees between two (yaw, pitch) directions."""
    y1, p1 = math.radians(yaw1_deg), math.radians(pitch1_deg)
    y2, p2 = math.radians(yaw2_deg), math.radians(pitch2_deg)
    cos_ang = (
        math.sin(p1) * math.sin(p2)
        + math.cos(p1) * math.cos(p2) * math.cos(y1 - y2)
    )
    cos_ang = max(-1.0, min(1.0, cos_ang))
    return math.degrees(math.acos(cos_ang))


def _feather_loser_alpha(
    rgba: np.ndarray,
    subtract_local: np.ndarray,
    sigma: float = 12.0,
) -> None:
    """
    Zero out `subtract_local` in `rgba[:, :, 3]` and apply a Gaussian-feathered alpha falloff
    (sigma=12) outside the subtracted core so protected objects blend without hard box edges.
    """
    keep_mask = (~subtract_local).astype(np.float32) * 255.0
    feathered = cv2.GaussianBlur(keep_mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    feathered[subtract_local] = 0.0
    feathered_u8 = np.clip(feathered, 0.0, 255.0).astype(np.uint8)
    rgba[:, :, 3] = np.minimum(rgba[:, :, 3], feathered_u8)


def apply_exclusive_object_ownership_masks(
    remapped_tifs: list[Path],
    canvas_w: int,
    canvas_h: int,
    is_full_360: bool,
) -> int:
    """
    Detect foreground objects across `nona`-warped RGBA TIFFs (`remapped*.tif`), score each
    frame's object mask by completeness (valid area + distance from frame border), deduplicate
    same-class detections across overlapping frames (<= 75° apart) using BOTH wrapped IoU
    (>= 0.08) and wrap-aware centroid proximity (<= max(180, W // 18) px), keep 100% of each
    object in the single winning frame's alpha channel, and mask out overlapping/duplicate loser
    regions with a Gaussian-feathered alpha falloff (sigma=12) before `enblend`.
    """
    if len(remapped_tifs) < 2:
        return 0
    yolo_model = _get_yolo_seg_model()
    if yolo_model is None:
        return 0

    frames: list[dict[str, Any]] = []
    max_x, max_y = canvas_w, canvas_h
    for tif_path in remapped_tifs:
        rgba, ox, oy, tags = _read_remapped_tiff_with_offset(tif_path)
        h, w = rgba.shape[:2]
        max_x = max(max_x, ox + w)
        max_y = max(max_y, oy + h)
        valid = rgba[:, :, 3] > 128
        frames.append(
            {
                "path": tif_path,
                "rgba": rgba,
                "ox": ox,
                "oy": oy,
                "w": w,
                "h": h,
                "tags": tags,
                "valid": valid,
                "orig_valid_count": int(np.count_nonzero(valid)),
                "modified": False,
            }
        )

    eff_w = canvas_w if canvas_w > 0 else max_x
    eff_h = canvas_h if canvas_h > 0 else max_y
    if eff_w <= 0 or eff_h <= 0:
        return 0

    for frame in frames:
        center_x = (float(frame["ox"]) + 0.5 * float(frame["w"])) % float(eff_w)
        center_y = max(0.0, min(float(eff_h), float(frame["oy"]) + 0.5 * float(frame["h"])))
        frame["yaw_deg"] = (center_x / float(eff_w)) * 360.0 - 180.0
        frame["pitch_deg"] = 90.0 - (center_y / float(eff_h)) * 180.0

    prep_inputs: list[dict[str, Any]] = []
    for f_idx, frame in enumerate(frames):
        valid_count = frame["orig_valid_count"]
        if valid_count < 400:
            continue

        rgb = frame["rgba"][:, :, :3].copy()
        rgb[~frame["valid"]] = 114
        dist_map = cv2.distanceTransform(frame["valid"].astype(np.uint8), cv2.DIST_L2, 5)
        prep_inputs.append(
            {
                "f_idx": f_idx,
                "frame": frame,
                "rgb": rgb,
                "dist_map": dist_map,
                "valid_count": valid_count,
            }
        )

    candidates: list[dict[str, Any]] = []
    yolo_batch_size = 8
    for batch_start in range(0, len(prep_inputs), yolo_batch_size):
        chunk = prep_inputs[batch_start : batch_start + yolo_batch_size]
        batch_rgbs = [item["rgb"] for item in chunk]
        batch_results: list[Any] = []
        try:
            raw_results = yolo_model.predict(
                batch_rgbs,
                batch=len(batch_rgbs),
                conf=0.28,
                verbose=False,
                retina_masks=True,
            )
            batch_results = list(raw_results) if raw_results is not None else []
        except Exception as exc:
            logger.warning("Batched YOLO segmentation failed (%s); falling back per-frame.", exc)
            batch_results = []
            for item in chunk:
                try:
                    single = yolo_model.predict(
                        item["rgb"],
                        conf=0.28,
                        verbose=False,
                        retina_masks=True,
                    )
                    batch_results.append(single[0] if single else None)
                except Exception as inner_exc:
                    logger.warning(
                        "YOLO segmentation failed on %s: %s",
                        item["frame"]["path"].name,
                        inner_exc,
                    )
                    batch_results.append(None)

        for item, res in zip(chunk, batch_results):
            if res is None or res.masks is None or res.boxes is None:
                continue

            f_idx = item["f_idx"]
            frame = item["frame"]
            dist_map = item["dist_map"]
            valid_count = item["valid_count"]
            masks_data = res.masks.data.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy()
            fh, fw = frame["h"], frame["w"]

            for obj_idx in range(len(masks_data)):
                raw_m = masks_data[obj_idx]
                if raw_m.shape[0] != fh or raw_m.shape[1] != fw:
                    raw_m = cv2.resize(
                        raw_m.astype(np.float32), (fw, fh), interpolation=cv2.INTER_NEAREST
                    )
                local_mask = (raw_m > 0.5) & frame["valid"]
                area = int(np.count_nonzero(local_mask))
                if area < 120 or area > int(0.70 * valid_count):
                    continue

                mean_dist = float(dist_map[local_mask].mean())
                min_dist = float(dist_map[local_mask].min())
                completeness_score = (
                    float(area)
                    * (1.0 + 0.08 * mean_dist)
                    * (1.0 if min_dist >= 4.0 else 0.45)
                )
                cx, cy = _canvas_mask_centroid(
                    local_mask, frame["ox"], frame["oy"], eff_w, is_full_360
                )

                candidates.append(
                    {
                        "frame_idx": f_idx,
                        "cls_id": int(cls_ids[obj_idx]) if obj_idx < len(cls_ids) else -1,
                        "score": completeness_score,
                        "area": area,
                        "cx": cx,
                        "cy": cy,
                        "local_mask": local_mask,
                    }
                )

    if not candidates:
        return 0

    candidates.sort(key=lambda item: item["score"], reverse=True)
    claimed_canvas = np.zeros((eff_h, eff_w), dtype=bool)
    claimed_winners: list[dict[str, Any]] = []
    max_centroid_dist = max(180, eff_w // 18)
    masked_losers = 0
    clusters_handled = 0

    for cand in candidates:
        win_idx = cand["frame_idx"]
        win_frame = frames[win_idx]
        win_local = cand["local_mask"]
        if not np.any(win_local):
            continue

        # Paint candidate onto wrap-aware canvas so ±180° straddling masks match seamlessly
        cand_canvas = np.zeros((eff_h, eff_w), dtype=bool)
        _paint_local_mask_onto_canvas(
            cand_canvas,
            win_local,
            win_frame["ox"],
            win_frame["oy"],
            is_full_360,
        )

        # Check same-class duplicate against already-claimed winners (within 75° angular distance)
        # using both wrapped IoU (>= 0.08) and wrap-aware centroid proximity (<= max(180, W // 18))
        duplicate_of_winner = False
        for prev in claimed_winners:
            if prev["cls_id"] != cand["cls_id"] or cand["cls_id"] < 0:
                continue
            ang_dist = _frame_spherical_distance_deg(
                win_frame["yaw_deg"],
                win_frame["pitch_deg"],
                prev["yaw_deg"],
                prev["pitch_deg"],
            )
            if ang_dist > 75.0:
                continue
            inter_prev = int(np.count_nonzero(cand_canvas & prev["cand_canvas"]))
            union_prev = int(np.count_nonzero(cand_canvas | prev["cand_canvas"]))
            wrapped_iou = float(inter_prev) / float(max(1, union_prev))
            centroid_dist = _wrapped_centroid_distance(
                cand["cx"], cand["cy"], prev["cx"], prev["cy"], eff_w, is_full_360
            )
            if wrapped_iou >= 0.08 or centroid_dist <= float(max_centroid_dist):
                duplicate_of_winner = True
                break

        if duplicate_of_winner:
            if win_idx != prev["frame_idx"]:
                # Zero out parallax-shifted duplicate object in this losing frame with feathered edge
                dup_canvas = _dilate_canvas_mask_wrapped(
                    cand_canvas, radius_px=16, is_full_360=is_full_360
                )
                dup_local = (
                    _extract_canvas_slice(
                        dup_canvas,
                        win_frame["ox"],
                        win_frame["oy"],
                        win_frame["w"],
                        win_frame["h"],
                        is_full_360,
                    )
                    & win_frame["valid"]
                )
                if np.any(dup_local):
                    remaining = int(np.count_nonzero(win_frame["valid"] & (~dup_local)))
                    if remaining >= int(0.15 * max(1, win_frame["orig_valid_count"])):
                        _feather_loser_alpha(win_frame["rgba"], dup_local, sigma=12.0)
                        win_frame["valid"] &= ~dup_local
                        win_frame["modified"] = True
                        masked_losers += 1
            continue

        # Check wrap-aware intersection against already-claimed winners (any class)
        inter_area = int(np.count_nonzero(cand_canvas & claimed_canvas))
        overlap_ratio = float(inter_area) / float(max(1, cand["area"]))
        if overlap_ratio >= 0.22:
            continue

        # Build winner's valid canvas mask and wrap-dilate object mask by 24px within winner bounds
        win_valid_canvas = np.zeros((eff_h, eff_w), dtype=bool)
        _paint_local_mask_onto_canvas(
            win_valid_canvas,
            win_frame["valid"],
            win_frame["ox"],
            win_frame["oy"],
            is_full_360,
        )
        winner_canvas = _dilate_canvas_mask_wrapped(cand_canvas, radius_px=24, is_full_360=is_full_360) & win_valid_canvas

        # Ensure winner frame retains 100% of this object
        win_frame["rgba"][win_local, 3] = 255
        win_frame["valid"] |= win_local
        claimed_canvas |= winner_canvas
        claimed_winners.append(
            {
                "frame_idx": win_idx,
                "cls_id": cand["cls_id"],
                "cx": cand["cx"],
                "cy": cand["cy"],
                "yaw_deg": win_frame["yaw_deg"],
                "pitch_deg": win_frame["pitch_deg"],
                "cand_canvas": cand_canvas,
            }
        )

        did_mask_any = False
        for lose_idx, lose_frame in enumerate(frames):
            if lose_idx == win_idx:
                continue
            subtract_local = (
                _extract_canvas_slice(
                    winner_canvas,
                    lose_frame["ox"],
                    lose_frame["oy"],
                    lose_frame["w"],
                    lose_frame["h"],
                    is_full_360,
                )
                & lose_frame["valid"]
            )
            if not np.any(subtract_local):
                continue

            remaining = int(np.count_nonzero(lose_frame["valid"] & (~subtract_local)))
            if remaining < int(0.15 * max(1, lose_frame["orig_valid_count"])):
                continue

            _feather_loser_alpha(lose_frame["rgba"], subtract_local, sigma=12.0)
            lose_frame["valid"] &= ~subtract_local
            lose_frame["modified"] = True
            did_mask_any = True
            masked_losers += 1

        if did_mask_any:
            clusters_handled += 1

    for frame in frames:
        if frame["modified"]:
            _write_remapped_tiff_preserving_tags(frame["path"], frame["rgba"], frame["tags"])

    if clusters_handled > 0:
        logger.info(
            "Object ownership masking (24px wrap-aware, centroid dedup, sigma=12 feather): preserved %d foreground object(s); masked %d overlapping loser region(s).",
            clusters_handled,
            masked_losers,
        )
    return clusters_handled
    return clusters_handled


def align_overlaps_with_optical_flow(
    remapped_tifs: list[Path],
    canvas_w: int,
    canvas_h: int,
    is_full_360: bool,
    max_shift_px: float = 14.0,
) -> int:
    """
    Apply dense DIS optical-flow micro-alignment (`DISOPTICAL_FLOW_PRESET_MEDIUM`) inside
    overlap bands between `nona`-warped frames, smoothly warping border transitions via a
    28px feathered alpha ramp so architectural edges align cleanly before `enblend`.
    """
    if len(remapped_tifs) < 2 or canvas_w <= 0 or canvas_h <= 0:
        return 0
    if not hasattr(cv2, "DISOpticalFlow_create"):
        return 0

    frames: list[dict[str, Any]] = []
    for tif_path in remapped_tifs:
        rgba, ox, oy, tags = _read_remapped_tiff_with_offset(tif_path)
        valid = rgba[:, :, 3] > 128
        frames.append(
            {
                "path": tif_path,
                "rgba": rgba,
                "ox": ox,
                "oy": oy,
                "w": rgba.shape[1],
                "h": rgba.shape[0],
                "tags": tags,
                "valid": valid,
                "valid_count": int(np.count_nonzero(valid)),
            }
        )

    # Seed reference mosaic with the largest/most-central horizon frame
    anchor_idx = max(
        range(len(frames)),
        key=lambda i: (
            frames[i]["valid_count"]
            * (1.0 - 0.35 * abs((frames[i]["oy"] + frames[i]["h"] * 0.5) / max(1.0, float(canvas_h)) - 0.5))
        ),
    )

    ref_rgb = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    ref_valid = np.zeros((canvas_h, canvas_w), dtype=bool)

    def _commit_to_ref(f: dict[str, Any]) -> None:
        h, w = f["h"], f["w"]
        ox, oy = f["ox"], f["oy"]
        y0 = max(0, oy)
        y1 = min(canvas_h, oy + h)
        if y1 <= y0:
            return
        ly0, ly1 = y0 - oy, y1 - oy
        if is_full_360:
            xs = (np.arange(w, dtype=np.int64) + ox) % canvas_w
            loc_valid = f["valid"][ly0:ly1, :]
            sub_ref_v = ref_valid[y0:y1, xs]
            write_mask = loc_valid & (~sub_ref_v)
            if np.any(write_mask):
                sub_ref_rgb = ref_rgb[y0:y1, xs]
                sub_ref_rgb[write_mask] = f["rgba"][ly0:ly1, :, :3][write_mask]
                ref_rgb[y0:y1, xs] = sub_ref_rgb
                sub_ref_v[write_mask] = True
                ref_valid[y0:y1, xs] = sub_ref_v
        else:
            x0 = max(0, ox)
            x1 = min(canvas_w, ox + w)
            if x1 <= x0:
                return
            lx0, lx1 = x0 - ox, x1 - ox
            loc_valid = f["valid"][ly0:ly1, lx0:lx1]
            write_mask = loc_valid & (~ref_valid[y0:y1, x0:x1])
            if np.any(write_mask):
                sub_rgb = ref_rgb[y0:y1, x0:x1]
                sub_rgb[write_mask] = f["rgba"][ly0:ly1, lx0:lx1, :3][write_mask]
                ref_valid[y0:y1, x0:x1] |= write_mask

    _commit_to_ref(frames[anchor_idx])
    remaining = {i for i in range(len(frames)) if i != anchor_idx}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    erode_k = np.ones((5, 5), dtype=np.uint8)
    aligned_count = 0

    while remaining:
        best_idx = None
        best_overlap_count = -1
        best_ref_slice = None
        best_ref_valid_slice = None

        for idx in remaining:
            f = frames[idx]
            if f["valid_count"] < 600:
                best_idx = idx if best_idx is None else best_idx
                continue
            rv = _extract_canvas_slice(ref_valid, f["ox"], f["oy"], f["w"], f["h"], is_full_360)
            ov_count = int(np.count_nonzero(rv & f["valid"]))
            if ov_count > best_overlap_count:
                best_overlap_count = ov_count
                best_idx = idx
                best_ref_valid_slice = rv

        if best_idx is None:
            break
        remaining.remove(best_idx)
        f = frames[best_idx]

        if best_overlap_count < 800 or best_ref_valid_slice is None:
            _commit_to_ref(f)
            continue

        # Extract reference RGB patch matching frame `f` (wrap-aware when full 360°)
        h, w = f["h"], f["w"]
        ox, oy = f["ox"], f["oy"]
        ref_slice_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        y0 = max(0, oy)
        y1 = min(canvas_h, oy + h)
        if y1 > y0:
            ly0, ly1 = y0 - oy, y1 - oy
            if is_full_360:
                xs = (np.arange(w, dtype=np.int64) + ox) % canvas_w
                ref_slice_rgb[ly0:ly1, :] = ref_rgb[y0:y1, xs]
            else:
                x0 = max(0, ox)
                x1 = min(canvas_w, ox + w)
                if x1 > x0:
                    ref_slice_rgb[ly0:ly1, (x0 - ox) : (x1 - ox)] = ref_rgb[y0:y1, x0:x1]

        overlap = (cv2.erode(f["valid"].astype(np.uint8), erode_k, iterations=1) > 0) & best_ref_valid_slice
        ys, xs = np.where(overlap)
        if len(ys) < 600:
            _commit_to_ref(f)
            continue

        pad = 24
        by0 = max(0, int(ys.min()) - pad)
        by1 = min(h, int(ys.max()) + pad + 1)
        bx0 = max(0, int(xs.min()) - pad)
        bx1 = min(w, int(xs.max()) + pad + 1)
        if (by1 - by0) < 32 or (bx1 - bx0) < 32:
            _commit_to_ref(f)
            continue

        ov_crop = overlap[by0:by1, bx0:bx1]
        ref_gray = cv2.cvtColor(ref_slice_rgb[by0:by1, bx0:bx1], cv2.COLOR_RGB2GRAY).astype(np.float32)
        frm_gray = cv2.cvtColor(f["rgba"][by0:by1, bx0:bx1, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Normalize frame luminance to reference mean/std inside overlap so exposure doesn't bias flow
        ref_mean = float(ref_gray[ov_crop].mean())
        ref_std = max(5.0, float(ref_gray[ov_crop].std()))
        frm_mean = float(frm_gray[ov_crop].mean())
        frm_std = max(5.0, float(frm_gray[ov_crop].std()))
        frm_norm = np.clip((frm_gray - frm_mean) * (ref_std / frm_std) + ref_mean, 0, 255).astype(np.uint8)
        ref_u8 = np.clip(ref_gray, 0, 255).astype(np.uint8)
        frm_norm[~ov_crop] = ref_u8[~ov_crop]

        ch, cw = by1 - by0, bx1 - bx0
        try:
            # Compute DISOpticalFlow at 0.5x resolution on overlap band, then scale 2.0x for full-res cv2.remap
            if ch >= 32 and cw >= 32:
                dw = max(16, cw // 2)
                dh = max(16, ch // 2)
                ref_half = cv2.resize(ref_u8, (dw, dh), interpolation=cv2.INTER_AREA)
                frm_half = cv2.resize(frm_norm, (dw, dh), interpolation=cv2.INTER_AREA)
                flow_half = dis.calc(ref_half, frm_half, None)
                flow_half[:, :, 0] *= cw / float(dw)
                flow_half[:, :, 1] *= ch / float(dh)
                flow = cv2.resize(flow_half, (cw, ch), interpolation=cv2.INTER_LINEAR)
            else:
                flow = dis.calc(ref_u8, frm_norm, None)
        except Exception as exc:
            logger.warning("DIS optical flow skipped on %s: %s", f["path"].name, exc)
            _commit_to_ref(f)
            continue

        # Smooth & clamp flow field so architectural lines straighten cleanly without warping artifacts
        flow = np.clip(flow, -max_shift_px, max_shift_px)
        flow = cv2.GaussianBlur(flow, (21, 21), 6.0)
        flow = np.clip(flow, -max_shift_px, max_shift_px)

        # Feathered 28px ramp decaying from 1.0 inside overlap -> 0.0 into non-overlapping interior
        non_ov_dist = cv2.distanceTransform((~ov_crop).astype(np.uint8), cv2.DIST_L2, 5)
        ramp = np.clip(1.0 - (non_ov_dist / 28.0), 0.0, 1.0).astype(np.float32)
        flow *= ramp[..., None]

        grid_x, grid_y = np.meshgrid(np.arange(cw, dtype=np.float32), np.arange(ch, dtype=np.float32))
        map_x = grid_x + flow[:, :, 0]
        map_y = grid_y + flow[:, :, 1]

        crop_rgba = f["rgba"][by0:by1, bx0:bx1]
        warped_rgb = cv2.remap(
            crop_rgba[:, :, :3],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Keep original frame valid alpha boundary strictly intact so no holes are opened
        orig_alpha = crop_rgba[:, :, 3]
        f["rgba"][by0:by1, bx0:bx1, :3] = np.where(orig_alpha[..., None] > 0, warped_rgb, crop_rgba[:, :, :3])

        _write_remapped_tiff_preserving_tags(f["path"], f["rgba"], f["tags"])
        aligned_count += 1
        _commit_to_ref(f)

    if aligned_count > 0:
        logger.info("Optical-flow overlap micro-alignment refined %d warped frame(s).", aligned_count)
    return aligned_count


def compute_seam_defect_mask(
    remapped_tifs: list[Path],
    canvas_w: int,
    canvas_h: int,
    is_full_360: bool,
) -> np.ndarray | None:
    """
    Compare overlapping warped frame regions along Voronoi seam zones before blending to
    flag narrow high-gradient/structural disagreements (misaligned wall corners, tube lights).
    """
    if len(remapped_tifs) < 2 or canvas_w <= 0 or canvas_h <= 0:
        return None

    coverage = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    best_dist = np.full((canvas_h, canvas_w), -1.0, dtype=np.float32)
    second_dist = np.full((canvas_h, canvas_w), -1.0, dtype=np.float32)
    gx_min = np.full((canvas_h, canvas_w), np.inf, dtype=np.float32)
    gx_max = np.full((canvas_h, canvas_w), -np.inf, dtype=np.float32)
    gy_min = np.full((canvas_h, canvas_w), np.inf, dtype=np.float32)
    gy_max = np.full((canvas_h, canvas_w), -np.inf, dtype=np.float32)

    erode_kernel = np.ones((5, 5), dtype=np.uint8)

    for tif_path in remapped_tifs:
        rgba, ox, oy, _ = _read_remapped_tiff_with_offset(tif_path)
        h, w = rgba.shape[:2]
        valid = rgba[:, :, 3] > 128
        if not np.any(valid):
            continue

        eroded = cv2.erode(valid.astype(np.uint8), erode_kernel, iterations=1) > 0
        if not np.any(eroded):
            continue

        dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
        gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25

        y0 = max(0, oy)
        y1 = min(canvas_h, oy + h)
        if y1 <= y0:
            continue
        ly0, ly1 = y0 - oy, y1 - oy

        if is_full_360:
            xs = (np.arange(w, dtype=np.int64) + ox) % canvas_w
            loc_mask = eroded[ly0:ly1, :]
            ys_grid = np.arange(y0, y1, dtype=np.int64)[:, None]
            xs_grid = xs[None, :]
            mask_ys, mask_xs = np.where(loc_mask)
            cy = y0 + mask_ys
            cx = xs[mask_xs]
            d_vals = dist[ly0:ly1, :][mask_ys, mask_xs]
            gx_vals = gx[ly0:ly1, :][mask_ys, mask_xs]
            gy_vals = gy[ly0:ly1, :][mask_ys, mask_xs]
            del ys_grid, xs_grid
        else:
            x0 = max(0, ox)
            x1 = min(canvas_w, ox + w)
            if x1 <= x0:
                continue
            lx0, lx1 = x0 - ox, x1 - ox
            loc_mask = eroded[ly0:ly1, lx0:lx1]
            mask_ys, mask_xs = np.where(loc_mask)
            cy = y0 + mask_ys
            cx = x0 + mask_xs
            d_vals = dist[ly0:ly1, lx0:lx1][mask_ys, mask_xs]
            gx_vals = gx[ly0:ly1, lx0:lx1][mask_ys, mask_xs]
            gy_vals = gy[ly0:ly1, lx0:lx1][mask_ys, mask_xs]

        if len(cy) == 0:
            continue

        coverage[cy, cx] = np.minimum(255, coverage[cy, cx] + 1)

        prev_best = best_dist[cy, cx]
        prev_second = second_dist[cy, cx]
        is_new_best = d_vals > prev_best
        second_dist[cy, cx] = np.where(
            is_new_best,
            prev_best,
            np.maximum(prev_second, d_vals),
        )
        best_dist[cy, cx] = np.maximum(prev_best, d_vals)

        gx_min[cy, cx] = np.minimum(gx_min[cy, cx], gx_vals)
        gx_max[cy, cx] = np.maximum(gx_max[cy, cx], gx_vals)
        gy_min[cy, cx] = np.minimum(gy_min[cy, cx], gy_vals)
        gy_max[cy, cx] = np.maximum(gy_max[cy, cx], gy_vals)

    seam_zone = (coverage >= 2) & (second_dist >= 0.0) & ((best_dist - second_dist) <= 22.0)
    if not np.any(seam_zone):
        return None

    grad_diff = np.hypot(gx_max - gx_min, gy_max - gy_min)
    grad_peak = np.maximum(np.hypot(gx_max, gy_max), np.hypot(gx_min, gy_min))
    raw_defect = (
        seam_zone
        & (grad_diff > 52.0)
        & (grad_diff > 0.65 * np.maximum(grad_peak, 1.0))
    ).astype(np.uint8) * 255

    if int(cv2.countNonZero(raw_defect)) < 24:
        return None

    cleaned = cv2.morphologyEx(raw_defect, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    ribbon = cv2.dilate(cleaned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1)
    ribbon &= (seam_zone.astype(np.uint8) * 255)

    # Keep only meaningful seam-defect components and cap total area to <= 5% of canvas
    final_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ribbon, connectivity=8)
    total_area = 0
    max_area = int(0.05 * canvas_w * canvas_h)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        if total_area + area > max_area:
            continue
        final_mask[labels == lbl] = 255
        total_area += area

    return final_mask if total_area >= 24 else None


def heal_seams_with_lama(
    bgr: np.ndarray,
    seam_defect_mask: np.ndarray | None,
    is_full_360: bool = False,
) -> np.ndarray:
    """
    Run SimpleLama inpainting strictly on padded bounding-box crops around detected seam defects
    and unmapped black/transparent voids, compositing only the masked pixels back onto the
    panorama with a soft feathered boundary. Handles ±180° wraparound when `is_full_360=True`.
    """
    if seam_defect_mask is None:
        return bgr
    h, w = bgr.shape[:2]
    mask = seam_defect_mask
    if mask.shape[0] != h or mask.shape[1] != w:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if int(cv2.countNonZero(mask)) < 12:
        return bgr

    lama = _get_lama_model()
    if lama is None:
        # Clean classical fallback if SimpleLama is unavailable locally
        return cv2.inpaint(bgr, (mask > 127).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)

    # Shift horizontally by w//2 temporarily when full-360 defects straddle the x=0/x=w wrap edge
    rolled = False
    work_bgr = bgr
    work_mask = (mask > 127).astype(np.uint8)
    if is_full_360 and w >= 128 and (np.any(work_mask[:, 0]) or np.any(work_mask[:, -1])):
        shift = w // 2
        work_bgr = np.roll(bgr, shift, axis=1)
        work_mask = np.roll(work_mask, shift, axis=1)
        rolled = True
    else:
        work_bgr = bgr.copy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work_mask, connectivity=8)
    if num_labels <= 1:
        return bgr

    result_bgr = work_bgr.copy()
    healed_regions = 0

    large_region_px = int(0.12 * h * w)

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

        if area > large_region_px:
            # A single region this large (e.g. a genuine uncaptured void, never capped away by
            # detect_stitch_artifacts) isn't a good fit for LaMa's small-crop approach; classical
            # Telea inpainting handles a big gap more robustly and still guarantees it's healed
            # rather than left black.
            region_mask = (labels == lbl).astype(np.uint8) * 255
            result_bgr = cv2.inpaint(result_bgr, region_mask, 5, cv2.INPAINT_TELEA)
            healed_regions += 1
            continue

        pad = 72
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(w, bx + bw + pad)
        y1 = min(h, by + bh + pad)

        # Align crop width/height to multiples of 8 for LaMa FFC convolution blocks
        cw = x1 - x0
        ch = y1 - y0
        if cw < 64:
            extra = 64 - cw
            x0 = max(0, x0 - extra // 2)
            x1 = min(w, x0 + 64)
        if ch < 64:
            extra = 64 - ch
            y0 = max(0, y0 - extra // 2)
            y1 = min(h, y0 + 64)

        x1 = x0 + ((x1 - x0) // 8) * 8
        y1 = y0 + ((y1 - y0) // 8) * 8
        if (x1 - x0) < 16 or (y1 - y0) < 16:
            continue

        crop_rgb = cv2.cvtColor(result_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        crop_mask = ((labels[y0:y1, x0:x1] == lbl).astype(np.uint8)) * 255
        if int(cv2.countNonZero(crop_mask)) == 0:
            continue

        try:
            inpainted_pil = lama(Image.fromarray(crop_rgb), Image.fromarray(crop_mask).convert("L"))
            inpainted_rgb = np.array(inpainted_pil.convert("RGB"), dtype=np.uint8)
            if inpainted_rgb.shape[:2] != crop_rgb.shape[:2]:
                inpainted_rgb = cv2.resize(
                    inpainted_rgb,
                    (crop_rgb.shape[1], crop_rgb.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            inpainted_bgr = cv2.cvtColor(inpainted_rgb, cv2.COLOR_RGB2BGR)

            # Soft 3px feathered mask composite so surrounding pixels stay 100% unaltered
            alpha_f = cv2.GaussianBlur(crop_mask.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
            orig_f = result_bgr[y0:y1, x0:x1].astype(np.float32)
            healed_f = inpainted_bgr.astype(np.float32)
            result_bgr[y0:y1, x0:x1] = np.clip(
                orig_f * (1.0 - alpha_f) + healed_f * alpha_f, 0, 255
            ).astype(np.uint8)
            healed_regions += 1
        except Exception as exc:
            logger.warning("LaMa seam healing skipped for region %d: %s", lbl, exc)

    if rolled:
        result_bgr = np.roll(result_bgr, -(w // 2), axis=1)

    if healed_regions > 0:
        logger.info("LaMa healing repaired %d seam/void region(s).", healed_regions)
    return result_bgr


def _dilate_mask_wrap_aware(mask_bool: np.ndarray, kernel: np.ndarray, is_full_360: bool, pad: int) -> np.ndarray:
    """Dilate a boolean mask to a `uint8` 0/255 image, wrapping horizontally when full-360."""
    u8 = mask_bool.astype(np.uint8) * 255
    w = mask_bool.shape[1]
    if is_full_360 and w > pad * 2:
        padded = np.concatenate([u8[:, -pad:], u8, u8[:, :pad]], axis=1)
        return cv2.dilate(padded, kernel, iterations=1)[:, pad:-pad]
    return cv2.dilate(u8, kernel, iterations=1)


def _cap_mask_by_largest_regions(mask_u8: np.ndarray, max_area_px: int) -> tuple[np.ndarray, int]:
    """Keep only the largest connected components of `mask_u8` up to `max_area_px` total."""
    h, w = mask_u8.shape[:2]
    num_lbl, lbls, stats_cc, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if int(np.count_nonzero(mask_u8)) <= max_area_px:
        return mask_u8, max(0, num_lbl - 1)
    order = sorted(range(1, num_lbl), key=lambda lbl: stats_cc[lbl, cv2.CC_STAT_AREA], reverse=True)
    capped = np.zeros((h, w), dtype=bool)
    running = 0
    kept_regions = 0
    for lbl in order:
        area = int(stats_cc[lbl, cv2.CC_STAT_AREA])
        if running + area > max_area_px:
            continue
        capped |= lbls == lbl
        running += area
        kept_regions += 1
    return capped.astype(np.uint8) * 255, kept_regions


def detect_stitch_artifacts(
    bgr: np.ndarray,
    alpha: np.ndarray,
    is_full_360: bool,
    max_seam_area_fraction: float = 0.025,
    max_void_area_fraction: float = 0.12,
    include_seam_ridges: bool = True,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """
    Automatically detect post-stitch artifacts to drive AI self-healing, treating two signals
    independently so a strict cap on one can never silently drop the other:
      (a) genuine void/uncovered pixels (`alpha < 16`), including the extreme top/bottom 3% polar
          cap rows where a frame simply never reached. ALWAYS included 100% (dilated 4px for a
          clean blend into the surrounding pixels) - these are real holes, not a judgment call, so
          they are never capped away the way a heuristic detection is. Any single void region
          still over `max_void_area_fraction` (12%) of the canvas on its own is flagged in
          `stats["void_overflow_px"]` so `heal_seams_with_lama` can route that one region through
          classical `cv2.inpaint` (Telea) instead of LaMa, whose small-crop approach isn't well
          suited to a very large single gap - it is never dropped or skipped either way.
      (b) seam-tear/ghosting discontinuities: thin (<= 6px across), elongated ridges where local
          Sobel gradient magnitude spikes far above its own smoothed neighborhood average. A real
          architectural edge (door frame, furniture) is locally consistent with the gradient
          around it and/or too thick to pass the 6px cap; a hairline stitching seam or
          misaligned-frame ghost is both sharply discontinuous AND thin. This heuristic signal
          keeps its strict `max_seam_area_fraction` (2.5%) cap (largest regions first) so healthy
          building/wall structure is never smeared - but the cap only ever drops seam detections,
          never void pixels.
    A broader "smudge/blur patch" signal was tried and dropped: comparing local sharpness to its
    neighborhood flagged legitimately low-detail wall/doorway regions too, and LaMa then smeared
    green wall texture over them.
    Returns `(mask, stats)`; `mask` is `None` when nothing is detected, and `stats` is always a
    dict describing what was found (zero-valued when nothing was).
    """
    h, w = bgr.shape[:2]
    total_px = h * w
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # (a) void pixels, including the extreme polar cap rows - always healed in full, never capped
    void_mask = alpha < 16
    polar_rows = max(1, int(0.03 * h))
    void_mask[:polar_rows, :] |= alpha[:polar_rows, :] < 16
    void_mask[h - polar_rows :, :] |= alpha[h - polar_rows :, :] < 16
    void_px = int(np.count_nonzero(void_mask))

    void_dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))  # ~4px radius
    void_final_u8 = (
        _dilate_mask_wrap_aware(void_mask, void_dilate_k, is_full_360, pad=4) if void_px > 0 else np.zeros((h, w), dtype=np.uint8)
    )
    max_void_area_px = int(max_void_area_fraction * total_px)
    num_void_lbl, void_lbls, void_stats_cc, _ = cv2.connectedComponentsWithStats(void_final_u8, connectivity=8)
    void_overflow_px = 0
    for lbl in range(1, num_void_lbl):
        area = int(void_stats_cc[lbl, cv2.CC_STAT_AREA])
        if area > max_void_area_px:
            void_overflow_px += area
    void_regions = max(0, num_void_lbl - 1)

    # (b) seam-tear ridges: gradient magnitude spiking against its own smoothed neighborhood
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(sobel_x, sobel_y)
    local_avg_grad = cv2.GaussianBlur(grad_mag, (0, 0), sigmaX=21)
    seam_ridge = grad_mag > (local_avg_grad * 2.4 + 18.0)
    seam_u8 = cv2.morphologyEx(
        seam_ridge.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
    )
    seam_mask = np.zeros((h, w), dtype=bool)
    num_seam_lbl, seam_lbls, seam_stats, _ = cv2.connectedComponentsWithStats(seam_u8, connectivity=8)
    if not include_seam_ridges:
        # v2 pipeline: graph-cut seams + multi-band blending already handle seams; heal voids only.
        num_seam_lbl = 0
    for lbl in range(1, num_seam_lbl):
        area = int(seam_stats[lbl, cv2.CC_STAT_AREA])
        if area < 40:
            continue
        bw_ = int(seam_stats[lbl, cv2.CC_STAT_WIDTH])
        bh_ = int(seam_stats[lbl, cv2.CC_STAT_HEIGHT])
        elongation = max(bw_, bh_) / max(1, min(bw_, bh_))
        is_hairline_thin = min(bw_, bh_) <= 6
        if elongation >= 3.0 and is_hairline_thin:
            seam_mask |= seam_lbls == lbl
    seam_px = int(np.count_nonzero(seam_mask))

    seam_dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # ~3px radius
    seam_dilated = (
        _dilate_mask_wrap_aware(seam_mask, seam_dilate_k, is_full_360, pad=5) if seam_px > 0 else np.zeros((h, w), dtype=np.uint8)
    )
    max_seam_area_px = int(max_seam_area_fraction * total_px)
    seam_final_u8, seam_regions = _cap_mask_by_largest_regions(seam_dilated, max_seam_area_px)

    combined_u8 = cv2.bitwise_or(void_final_u8, seam_final_u8)
    if int(np.count_nonzero(combined_u8)) == 0:
        return None, {
            "regions_healed": 0,
            "repaired_area_pct": 0.0,
            "void_px": void_px,
            "seam_px": seam_px,
            "smudge_px": 0,
            "void_overflow_px": void_overflow_px,
        }

    repaired_px = int(np.count_nonzero(combined_u8))
    stats = {
        "regions_healed": void_regions + seam_regions,
        "repaired_area_pct": round(100.0 * repaired_px / max(1, total_px), 3),
        "void_px": void_px,
        "seam_px": seam_px,
        "smudge_px": 0,
        "void_overflow_px": void_overflow_px,
    }
    return combined_u8, stats


def _isolate_partial_panorama(rgba: np.ndarray) -> np.ndarray:
    """
    A partial (non-360) capture still sits on Hugin's full 360x180 canvas, mostly empty. Treating
    that empty space as "voids" made LaMa/Telea smear the few covered frames across the whole
    sphere. Instead: crop to the covered bounding box, and mark every uncovered region connected
    to that box's border as exterior (alpha 255, pure black) so it is never inpainted and
    `trim_black_borders` can cut the remaining black wedges. Only holes fully enclosed by real
    coverage stay as voids (alpha 0) for healing.
    """
    covered = rgba[:, :, 3] >= 16
    if not covered.any():
        return rgba
    rows = np.where(covered.any(axis=1))[0]
    cols = np.where(covered.any(axis=0))[0]
    out = rgba[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].copy()

    void = (out[:, :, 3] < 16).astype(np.uint8)
    n_lbl, labels = cv2.connectedComponents(void, connectivity=8)
    if n_lbl > 1:
        border = np.unique(
            np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
        )
        exterior = np.isin(labels, border[border > 0])
        out[exterior, :3] = 0
        out[exterior, 3] = 255
    return out


def inpaint_tiny_pinholes(
    stitched_tif_path: Path,
    output_jpg_path: Path,
    seam_defect_mask: np.ndarray | None = None,
    is_full_360: bool = False,
    voids_only: bool = False,
) -> tuple[int, int, dict[str, Any]]:
    """
    Convert enblend's RGBA TIFF to 4:4:4 JPEG, automatically detect post-stitch artifacts
    (`detect_stitch_artifacts`: voids, seam tears, smudges) and combine with any explicit
    `seam_defect_mask` for targeted LaMa inpainting so every gap and defect fills cleanly.
    Returns `(width, height, ai_healing_stats)`.
    """
    with Image.open(stitched_tif_path) as pil_img:
        rgba = np.array(pil_img.convert("RGBA"), dtype=np.uint8)

    if not is_full_360:
        rgba = _isolate_partial_panorama(rgba)

    h, w = rgba.shape[:2]
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = rgba[:, :, 3]

    artifact_mask, ai_healing_stats = detect_stitch_artifacts(
        bgr, alpha, is_full_360=is_full_360, include_seam_ridges=not voids_only
    )

    combined_mask: np.ndarray | None = None
    if seam_defect_mask is not None:
        sm = seam_defect_mask
        if sm.shape[0] != h or sm.shape[1] != w:
            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)
        combined_mask = (sm > 127).astype(np.uint8) * 255
    if artifact_mask is not None:
        if combined_mask is None:
            combined_mask = artifact_mask
        else:
            combined_mask = cv2.bitwise_or(combined_mask, artifact_mask)

    if combined_mask is not None:
        bgr = heal_seams_with_lama(bgr, combined_mask, is_full_360=is_full_360)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(
        str(output_jpg_path),
        format="JPEG",
        quality=FINAL_JPEG_QUALITY,
        subsampling=0,
        optimize=True,
    )
    return w, h, ai_healing_stats


# ---------------------------------------------------------------------------------------------
# v2 deterministic 2K pipeline: pre-filter -> LightGlue CPs -> graph-cut seams + multi-band
# blending -> void-only healing -> FP16 RealESRGAN -> GPano XMP, with per-stage cost telemetry.
# ---------------------------------------------------------------------------------------------

OUTPUT_RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "2.5k": (2560, 1280),
    "4k": (4096, 2048),
    "8k": (8192, 4096),
}
DEFAULT_OUTPUT_RESOLUTION = "2.5k"
# 8K is a staging (Lab) trial: modal_app_staging.py sets BORING360_ALLOW_8K=1. Elsewhere an 8K
# request is served as 4K. 8K always renders natively on ai_stitcher (c830_base on T4: 81 s,
# $0.019, 2.6-3.7x the 4K detail at equal zoom; ai_stitcher/README.md).
ALLOW_8K_OUTPUT = os.environ.get("BORING360_ALLOW_8K") == "1"
HIGH_RES_KEYS = ("4k", "8k")

# Modal list prices (USD per second). Override via env when Modal pricing changes.
MODAL_CPU_CORE_USD_PER_SEC = float(os.environ.get("MODAL_CPU_CORE_USD_PER_SEC", "0.0000131"))
MODAL_MEM_GIB_USD_PER_SEC = float(os.environ.get("MODAL_MEM_GIB_USD_PER_SEC", "0.00000222"))
MODAL_GPU_USD_PER_SEC = {
    "T4": float(os.environ.get("MODAL_T4_USD_PER_SEC", "0.000164")),
    "L4": float(os.environ.get("MODAL_L4_USD_PER_SEC", "0.000222")),
}
USD_TO_INR = float(os.environ.get("USD_TO_INR", "88.0"))
HUGIN_PHOTOMETRIC = os.environ.get("BORING360_HUGIN_PHOTOMETRIC") == "1"
# 2.5K renders natively on CPU (no GPU super-resolution). Set to "0" to use RealESRGAN for 2.5K.
NATIVE_2K_OUTPUT = os.environ.get("BORING360_NATIVE_2K", "1") != "0"
SEAM_COST_DEFAULT = os.environ.get("BORING360_SEAM_COST", "color")
# Stitch engine: "hugin" (default, current production pipeline) or "ai" (ai_stitcher/: ALIKED +
# LightGlue, LoFTR fallback, pure cv2.detail composition). Per-job override: options["engine"].
STITCH_ENGINE_DEFAULT = os.environ.get("BORING360_STITCH_ENGINE", "hugin")
# Engine for 4K jobs (defaults to the global engine). Production sets "ai": native 4096x2048 from
# source pixels in ~36s / Rs0.75 on T4 vs 75-97s / Rs1.5-2.0 for Hugin (ai_stitcher/README.md).
STITCH_ENGINE_4K_DEFAULT = os.environ.get("BORING360_STITCH_ENGINE_4K", STITCH_ENGINE_DEFAULT)
# Width the graph-cut seam finder works at. 0 = full canvas resolution (2560 for 2.5K, 2048 for
# the 4K pre-upscale canvas), so seams are routed around ring lights / monitor edges at the
# resolution they're rendered at; the old 1280px shortcut let seams cut through thin objects.
SEAM_WORK_WIDTH = int(os.environ.get("BORING360_SEAM_WORK_WIDTH", "1280"))
# Below this pitch the floor is owned by one frame at a time (no slicing of feet/chair base).
# Set to -90 to disable.
NADIR_OWNER_PITCH = float(os.environ.get("BORING360_NADIR_OWNER_PITCH", "-60"))
# Keep each job's input frames + gyro poses so captures can be replayed through pipeline
# changes without re-shooting. Oldest archives are pruned. On in staging and production.
KEEP_JOB_INPUTS = os.environ.get("BORING360_KEEP_INPUTS") == "1"
KEEP_JOB_INPUTS_MAX = int(os.environ.get("BORING360_KEEP_INPUTS_MAX", "20"))
# POST /replay/<job_id> is unauthenticated and spends a stitch, so it is a separate switch:
# on in staging (defaults to KEEP_INPUTS), off in production, whose archives are replayed by
# copying them to the staging volume.
REPLAY_ENABLED = os.environ.get("BORING360_REPLAY", "1" if KEEP_JOB_INPUTS else "0") == "1"


# nona interpolator (PTO `m` line `i`): 0 poly3/bicubic (Hugin default), 1 spline16, 2 spline36,
# 3 sinc256 (Lanczos-class windowed sinc, sharpest), 4 spline64, 7 sinc1024.
NONA_INTERPOLATOR = int(os.environ.get("BORING360_NONA_INTERP", "0"))
# Render 4K natively at 4096x2048 with nona instead of RealESRGAN-upscaling a 2048 canvas.
# Replay of 11a73b753fa1: native laplacian_var 6497 vs ESRGAN 1347 (ESRGAN smears fine detail)
# and Rs1.05 vs Rs1.56 (no T4 cold start). Set BORING360_NATIVE_4K=0 to restore the ESRGAN path.
NATIVE_4K_OUTPUT = os.environ.get("BORING360_NATIVE_4K", "1") != "0"


class _SkipOpenCvBlend(Exception):
    """Internal: route blending straight to enblend."""


def _set_pto_interpolator(pto_path: Path, interp: int) -> None:
    """Set nona's interpolator via the PTO `m` line (`i<n>`), adding the line if missing."""
    lines = pto_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith("m "):
            if re.search(r"(?<=\s)i\d+\b", line):
                lines[i] = re.sub(r"(?<=\s)i\d+\b", f"i{interp}", line)
            else:
                lines[i] = f"{line} i{interp}"
            break
    else:
        idx = next((k for k, l in enumerate(lines) if l.startswith("p ")), len(lines) - 1)
        lines.insert(idx + 1, f"m i{interp}")
    pto_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _input_archive_root() -> Path:
    return STORAGE_ROOT / "inputs"


def _archive_job_inputs(
    job_id: str,
    names: list[str],
    paths: list[Path],
    hfovs: list[float],
    priors: list[tuple[float, float, float] | None],
    ai_quality: str,
    resolution: str | None,
) -> None:
    try:
        root = _input_archive_root()
        dest = root / job_id
        dest.mkdir(parents=True, exist_ok=True)
        for name, path in zip(names, paths):
            shutil.copy2(path, dest / name)
        (dest / "inputs.json").write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "created_at": time.time(),
                    "names": names,
                    "hfovs": hfovs,
                    "priors": [list(p) if p is not None else None for p in priors],
                    "ai_quality": ai_quality,
                    "resolution": resolution,
                }
            ),
            encoding="utf-8",
        )
        archives = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for old in archives[:-KEEP_JOB_INPUTS_MAX]:
            shutil.rmtree(old, ignore_errors=True)
        _commit_modal_storage()
    except Exception as exc:
        logger.warning("Job %s input archiving skipped: %s", job_id, exc)
GPU_SCALEDOWN_SEC = float(os.environ.get("BORING360_GPU_SCALEDOWN_SEC", "2"))
STITCH_SCALEDOWN_SEC = float(os.environ.get("BORING360_STITCH_SCALEDOWN_SEC", "0"))
COST_BUDGET_INR = float(os.environ.get("COST_BUDGET_INR", "1.0"))
WEB_CPU_CORES = float(os.environ.get("BORING360_WEB_CPU_CORES", "8"))
WEB_MEM_GIB = float(os.environ.get("BORING360_WEB_MEM_GIB", "8"))
GPU_KIND = os.environ.get("BORING360_GPU_KIND", "T4")
GPU_WORKER_CPU_CORES = float(os.environ.get("BORING360_GPU_CPU_CORES", "2"))
GPU_WORKER_MEM_GIB = float(os.environ.get("BORING360_GPU_MEM_GIB", "8"))

# Optional Modal GPU worker (set by modal_app_staging.configure). When unset, everything runs
# in-process (local dev / CPU-only deployments) with identical outputs.
_GPU_WORKER: Any = None


def configure_gpu_worker(worker: Any) -> None:
    global _GPU_WORKER
    _GPU_WORKER = worker


# Optional durable job launcher (set by modal_app_staging). When set, stitch jobs are handed to
# a separately spawned Modal function call instead of an in-process daemon thread, so a web
# container scale-down or redeploy can no longer kill an in-flight stitch. Job state already
# lives in the shared modal.Dict and frames/outputs on the shared modal.Volume.
_JOB_LAUNCHER: Any = None


def configure_job_launcher(launcher: Any) -> None:
    global _JOB_LAUNCHER
    _JOB_LAUNCHER = launcher


def _launch_stitch_job(args: tuple[Any, ...]) -> str:
    """Start `_run_stitch_job(*args)` durably when configured, else on a daemon thread."""
    if _JOB_LAUNCHER is not None:
        _commit_modal_storage()  # frames must be visible to the worker container
        _JOB_LAUNCHER(*args)
        return "spawned"
    threading.Thread(target=_run_stitch_job, args=args, daemon=True).start()
    return "thread"


def normalize_output_resolution(raw: Any) -> str:
    value = str(raw or "").strip().lower().replace("×", "x")
    if value in {"8k", "8192", "8192x4096"}:
        return "8k" if ALLOW_8K_OUTPUT else "4k"
    if value in {"4k", "4096", "4096x2048", "uhd"}:
        return "4k"
    return DEFAULT_OUTPUT_RESOLUTION


class StageTimer:
    """Wall-clock timing per pipeline stage (ms), plus GPU seconds consumed by remote calls."""

    def __init__(self) -> None:
        self.start = time.perf_counter()
        self.stages_ms: dict[str, int] = {}
        self.gpu_seconds = 0.0
        self.gpu_calls = 0

    def stage(self, name: str) -> "_StageCtx":
        return _StageCtx(self, name)

    def add_gpu_seconds(self, seconds: float) -> None:
        self.gpu_seconds += max(0.0, float(seconds))
        self.gpu_calls += 1

    def total_ms(self) -> int:
        return int(round((time.perf_counter() - self.start) * 1000))


class _StageCtx:
    def __init__(self, timer: StageTimer, name: str) -> None:
        self.timer = timer
        self.name = name
        self.t0 = 0.0

    def __enter__(self) -> "_StageCtx":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        ms = int(round((time.perf_counter() - self.t0) * 1000))
        self.timer.stages_ms[self.name] = self.timer.stages_ms.get(self.name, 0) + ms


def estimate_job_cost(timer: StageTimer) -> dict[str, Any]:
    """
    Estimate per-sphere Modal spend: the CPU stitch container is billed for the whole job wall
    time, the GPU worker for the seconds its remote calls took (round-trip, including any cold
    start). `worst_case` additionally charges the GPU's idle keep-alive tail (scaledown window)
    after every call, i.e. the cost when no other job shares that warm GPU container.
    """
    wall_s = timer.total_ms() / 1000.0
    cpu_usd = wall_s * (WEB_CPU_CORES * MODAL_CPU_CORE_USD_PER_SEC + WEB_MEM_GIB * MODAL_MEM_GIB_USD_PER_SEC)
    gpu_rate = MODAL_GPU_USD_PER_SEC.get(GPU_KIND.upper(), MODAL_GPU_USD_PER_SEC["T4"])
    gpu_rate_total = gpu_rate + GPU_WORKER_CPU_CORES * MODAL_CPU_CORE_USD_PER_SEC + GPU_WORKER_MEM_GIB * MODAL_MEM_GIB_USD_PER_SEC
    gpu_usd = timer.gpu_seconds * gpu_rate_total
    idle_s = GPU_SCALEDOWN_SEC * timer.gpu_calls if _GPU_WORKER is not None else 0.0
    idle_usd = idle_s * gpu_rate_total
    # The stitch container's own keep-alive tail after the job finishes
    idle_usd += STITCH_SCALEDOWN_SEC * (
        WEB_CPU_CORES * MODAL_CPU_CORE_USD_PER_SEC + WEB_MEM_GIB * MODAL_MEM_GIB_USD_PER_SEC
    )
    total_usd = cpu_usd + gpu_usd
    total_inr = total_usd * USD_TO_INR
    worst_inr = (total_usd + idle_usd) * USD_TO_INR
    return {
        "wall_seconds": round(wall_s, 2),
        "gpu_seconds": round(timer.gpu_seconds, 2),
        "gpu_calls": timer.gpu_calls,
        "gpu_kind": GPU_KIND if _GPU_WORKER is not None else "none (in-process)",
        "cpu_usd": round(cpu_usd, 5),
        "gpu_usd": round(gpu_usd, 5),
        "total_usd": round(total_usd, 5),
        "total_inr": round(total_inr, 3),
        "gpu_idle_tail_seconds_max": round(idle_s, 1),
        "worst_case_inr": round(worst_inr, 3),
        "budget_inr": COST_BUDGET_INR,
        "within_budget": total_inr <= COST_BUDGET_INR,
        "within_budget_worst_case": worst_inr <= COST_BUDGET_INR,
        "usd_to_inr": USD_TO_INR,
    }


def _load_gray_small(path: Path, max_edge: int = 512) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = max_edge / float(max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def _global_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of two equally-sized grayscale images (Gaussian-window, Wang et al. constants)."""
    a_f = a.astype(np.float64)
    b_f = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a_f, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b_f, (11, 11), 1.5)
    var_a = cv2.GaussianBlur(a_f * a_f, (11, 11), 1.5) - mu_a * mu_a
    var_b = cv2.GaussianBlur(b_f * b_f, (11, 11), 1.5) - mu_b * mu_b
    cov = cv2.GaussianBlur(a_f * b_f, (11, 11), 1.5) - mu_a * mu_b
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(ssim_map.mean())


def _orb_overlap_fraction(gray_a: np.ndarray, gray_b: np.ndarray, orb: Any) -> float | None:
    """Fraction of frame B covered by frame A under an ORB+MAGSAC homography (None if unreliable)."""
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(kp_a) < 20 or len(kp_b) < 20:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(des_a, des_b)
    if len(matches) < 20:
        return None
    src = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0)
    if H is None or inliers is None or int(inliers.sum()) < 15 or inliers.mean() < 0.35:
        return None
    ha, wa = gray_a.shape[:2]
    hb, wb = gray_b.shape[:2]
    corners_a = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners_a, H).reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(warped.reshape(-1, 1, 2)):
        return None
    rect_b = np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]])
    inter_area, _ = cv2.intersectConvexConvex(warped, rect_b)
    return float(max(0.0, min(1.0, inter_area / float(wb * hb))))


def prefilter_frames(
    image_paths: list[Path],
    hfovs: list[float],
    priors: list[tuple[float, float, float] | None],
    redundancy_threshold: float = 0.88,
) -> tuple[list[int], dict[str, Any]]:
    """
    Drop motion-blurred and near-duplicate frames before stitching while preserving coverage.

    * Sharpness = variance of the Laplacian on a 512px grayscale copy. A frame is "blurry" when it
      falls below max(12, 35% of the capture's median sharpness). It is only dropped if another
      kept frame centred within half an HFOV of it covers the same view (gyro priors), so a blurry
      but unique view is never lost.
    * Redundancy = fraction of one frame covered by its neighbour under an ORB + USAC_MAGSAC
      homography (falls back to global SSIM only when gyro priors confirm the two frames point the
      same way). Above `redundancy_threshold` (88%) the less sharp frame of the pair is dropped.
    * At most 40% of frames are ever pruned, and at least 2 are always kept.
    Returns (kept_indices, report).
    """
    n = len(image_paths)
    report: dict[str, Any] = {"input_frames": n, "pruned": [], "kept_frames": n}
    if n <= 3:
        return list(range(n)), report

    grays = [_load_gray_small(p) for p in image_paths]
    sharpness = [
        float(cv2.Laplacian(g, cv2.CV_64F).var()) if g is not None else 0.0 for g in grays
    ]
    # Fine/coarse detail ratio: blur removes fine detail relative to coarse detail, whereas a
    # sharp plain wall is low at every scale. Separates "blurry" from merely "low texture".
    detail_ratio = [
        (s / max(1e-3, float(cv2.Laplacian(cv2.pyrDown(g), cv2.CV_64F).var()))) if g is not None else 0.0
        for s, g in zip(sharpness, grays)
    ]
    median_sharp = statistics.median(sharpness) if sharpness else 0.0
    median_ratio = statistics.median(detail_ratio) if detail_ratio else 0.0
    # Relative to this capture's own median, so plain-wall/floor captures aren't judged by a
    # textured room's standard. 25% (was 35%) keeps borderline-sharp frames that matter for
    # coverage (e.g. a desk frame at 34% of the median). Severe blur (<10% of median) may be
    # dropped with a looser coverage check; ordinary blur needs a close, sharp substitute.
    blur_threshold = max(12.0, 0.25 * median_sharp)
    severe_threshold = max(6.0, 0.10 * median_sharp)
    ratio_threshold = 0.6 * median_ratio

    def is_blurry(k: int) -> bool:
        return sharpness[k] < blur_threshold and detail_ratio[k] < ratio_threshold
    has_priors = sum(1 for p in priors if p is not None) >= max(2, int(0.7 * n))
    median_hfov = statistics.median(hfovs) if hfovs else 65.0

    def prior_dist(i: int, j: int) -> float | None:
        if priors[i] is None or priors[j] is None:
            return None
        return _frame_spherical_distance_deg(priors[i][0], priors[i][1], priors[j][0], priors[j][1])

    max_drops = int(0.4 * n)
    dropped: dict[int, str] = {}

    def can_drop() -> bool:
        return len(dropped) < max_drops and (n - len(dropped)) > 2

    # 1. Near-duplicates
    orb = cv2.ORB_create(nfeatures=600)
    candidate_pairs: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            d = prior_dist(i, j)
            if has_priors:
                if d is not None and d <= 0.35 * median_hfov:
                    candidate_pairs.append((i, j))
            elif j == i + 1:
                candidate_pairs.append((i, j))
    for i, j in candidate_pairs:
        if i in dropped or j in dropped or not can_drop():
            continue
        gi, gj = grays[i], grays[j]
        if gi is None or gj is None:
            continue
        overlap = _orb_overlap_fraction(gi, gj, orb)
        overlap_rev = _orb_overlap_fraction(gj, gi, orb) if overlap is not None else None
        redundancy: float | None = None
        method = "orb_homography"
        if overlap is not None and overlap_rev is not None:
            redundancy = min(overlap, overlap_rev)
        else:
            d = prior_dist(i, j)
            if d is not None and d <= 0.2 * median_hfov and gi.shape == gj.shape:
                redundancy = _global_ssim(gi, gj)
                method = "ssim"
        if redundancy is not None and redundancy > redundancy_threshold:
            loser = i if sharpness[i] < sharpness[j] else j
            keeper = j if loser == i else i
            dropped[loser] = f"near-duplicate of frame {keeper} ({method} {redundancy:.2f})"

    # 2. Motion blur (coverage-preserving)
    for idx in sorted(range(n), key=lambda k: sharpness[k]):
        if idx in dropped or not is_blurry(idx) or not can_drop():
            continue
        covered_by: int | None = None
        cover_radius = 0.5 if sharpness[idx] < severe_threshold else 0.35
        if has_priors:
            for other in range(n):
                if other == idx or other in dropped:
                    continue
                d = prior_dist(idx, other)
                if d is not None and d <= cover_radius * median_hfov and not is_blurry(other):
                    covered_by = other
                    break
        elif sharpness[idx] < 0.15 * median_sharp and n >= 8:
            prev_ok = idx - 1 >= 0 and (idx - 1) not in dropped
            next_ok = idx + 1 < n and (idx + 1) not in dropped
            if prev_ok and next_ok:
                covered_by = idx + 1
        if covered_by is not None:
            dropped[idx] = (
                f"motion blur (laplacian var {sharpness[idx]:.1f} < {blur_threshold:.1f}, "
                f"detail ratio {detail_ratio[idx]:.2f} < {ratio_threshold:.2f}); "
                f"coverage kept by frame {covered_by}"
            )

    kept = [i for i in range(n) if i not in dropped]
    pruned = [
        {
            "index": i,
            "file": image_paths[i].name,
            "sharpness": round(sharpness[i], 1),
            "detail_ratio": round(detail_ratio[i], 2),
            "reason": dropped[i],
        }
        for i in sorted(dropped)
    ]
    for entry in pruned:
        logger.info("Pre-filter pruned frame %d (%s): %s", entry["index"], entry["file"], entry["reason"])
    report.update(
        {
            "pruned": pruned,
            "kept_frames": len(kept),
            "median_sharpness": round(median_sharp, 1),
            "blur_threshold": round(blur_threshold, 1),
        }
    )
    return kept, report


def _select_match_pairs(
    priors: list[tuple[float, float, float] | None],
    hfovs: list[float],
    max_neighbors: int = 6,
) -> list[tuple[int, int]]:
    """
    Choose frame pairs worth matching. With gyro priors: each frame's nearest neighbours on the
    sphere within ~1.2 HFOV (covers the +/-36 deg pitch rings and the 0/360 deg yaw wrap, since
    distance is great-circle). Without priors: sequential i->i+1, i->i+2 plus the loop closure.
    """
    n = len(priors)
    pairs: set[tuple[int, int]] = set()
    has_priors = sum(1 for p in priors if p is not None) >= max(2, int(0.7 * n))
    median_hfov = statistics.median(hfovs) if hfovs else 65.0
    if has_priors:
        max_dist = min(85.0, max(50.0, 1.2 * median_hfov))
        for i in range(n):
            if priors[i] is None:
                continue
            dists = []
            for j in range(n):
                if j == i or priors[j] is None:
                    continue
                d = _frame_spherical_distance_deg(priors[i][0], priors[i][1], priors[j][0], priors[j][1])
                if d <= max_dist:
                    dists.append((d, j))
            for _, j in sorted(dists)[:max_neighbors]:
                pairs.add((min(i, j), max(i, j)))
        # Frames without priors still get sequential neighbours
        for i in range(n):
            if priors[i] is None:
                for j in (i - 1, i + 1):
                    if 0 <= j < n:
                        pairs.add((min(i, j), max(i, j)))
    else:
        for i in range(n):
            for step in (1, 2):
                j = i + step
                if j < n:
                    pairs.add((i, j))
        if n >= 4:
            pairs.add((0, n - 1))
    return sorted(pairs)


def _run_deep_matching(
    image_paths: list[Path],
    pairs: list[tuple[int, int]],
    timer: StageTimer | None,
) -> tuple[list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]], list[float], str]:
    """Run SuperPoint+LightGlue (remote GPU worker when configured), returning full-res coords."""
    import deep_matcher

    encoded: list[bytes] = []
    scales: list[float] = []
    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Unreadable frame {path.name}")
        h, w = img.shape[:2]
        scale = min(1.0, deep_matcher.MATCH_WORK_EDGE_PX / float(max(h, w)))
        if scale < 1.0:
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not ok:
            raise RuntimeError(f"Could not encode frame {path.name}")
        encoded.append(buf.tobytes())
        scales.append(scale)

    t0 = time.perf_counter()
    if _GPU_WORKER is not None:
        result = _GPU_WORKER.match_frames.remote(encoded, pairs)
        if timer is not None:
            timer.add_gpu_seconds(time.perf_counter() - t0)
    else:
        if not deep_matcher.is_available():
            raise RuntimeError("lightglue is not installed")
        result = deep_matcher.match_frames(encoded, pairs)

    rescaled = []
    for i, j, p0, p1, scores in result["pairs"]:
        rescaled.append((i, j, p0 / scales[i], p1 / scales[j], scores))
    return rescaled, scales, str(result.get("device", "?"))


def inject_lightglue_control_points(
    pto_path: Path,
    image_paths: list[Path],
    priors: list[tuple[float, float, float] | None],
    hfovs: list[float],
    timer: StageTimer | None = None,
    max_cps_per_pair: int = 40,
    min_inliers: int = 12,
) -> dict[str, Any]:
    """
    Match neighbouring frames with SuperPoint+LightGlue, reject outliers with a USAC_MAGSAC
    homography (valid for a rotating camera), and append the verified inliers to the `.pto` as
    `c` control-point lines (spatially thinned to `max_cps_per_pair` per pair).
    """
    pairs = _select_match_pairs(priors, hfovs)
    raw_pairs, _, device = _run_deep_matching(image_paths, pairs, timer)

    c_lines: list[str] = []
    linked_pairs = 0
    links_per_image = [0] * len(image_paths)
    for i, j, pts_i, pts_j, scores in raw_pairs:
        if len(pts_i) < min_inliers:
            continue
        H, inlier_mask = cv2.findHomography(
            pts_i.reshape(-1, 1, 2), pts_j.reshape(-1, 1, 2), cv2.USAC_MAGSAC, 3.0, confidence=0.999, maxIters=5000
        )
        if H is None or inlier_mask is None:
            continue
        inl = inlier_mask.ravel().astype(bool)
        if int(inl.sum()) < min_inliers:
            continue
        in_i, in_j, in_s = pts_i[inl], pts_j[inl], scores[inl]

        # Spatially thin: keep the best-scoring match per 8x8 grid cell over frame i, then top-N
        h_i = max(1.0, float(in_i[:, 1].max()) + 1.0)
        w_i = max(1.0, float(in_i[:, 0].max()) + 1.0)
        cell_best: dict[tuple[int, int], int] = {}
        for k in range(len(in_i)):
            cell = (int(in_i[k, 0] / w_i * 8), int(in_i[k, 1] / h_i * 8))
            if cell not in cell_best or in_s[k] > in_s[cell_best[cell]]:
                cell_best[cell] = k
        chosen = sorted(cell_best.values(), key=lambda k: -float(in_s[k]))[:max_cps_per_pair]
        for k in chosen:
            c_lines.append(
                f"c n{i} N{j} x{in_i[k, 0]:.3f} y{in_i[k, 1]:.3f} X{in_j[k, 0]:.3f} Y{in_j[k, 1]:.3f} t0"
            )
        links_per_image[i] += len(chosen)
        links_per_image[j] += len(chosen)
        linked_pairs += 1

    if c_lines:
        text = pto_path.read_text(encoding="utf-8", errors="ignore").rstrip("\n")
        pto_path.write_text(text + "\n" + "\n".join(c_lines) + "\n", encoding="utf-8")

    stats = {
        "pairs_considered": len(pairs),
        "pairs_linked": linked_pairs,
        "control_points": len(c_lines),
        "weakly_linked_frames": [k for k, c in enumerate(links_per_image) if c < 6],
        "device": device,
    }
    logger.info("LightGlue control points: %s", stats)
    return stats


def _extrapolate_outside_mask(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Fill pixels outside `mask` with a smooth extrapolation of the masked content (push-pull
    pyramid fill). The multi-band blender's low-frequency bands reach tens of pixels past each
    mask edge; with black padding that bleeds in as dark halos along frame boundaries.
    """
    valid = (mask > 0).astype(np.float32)
    if valid.all():
        return bgr
    img = bgr.astype(np.float32) * valid[..., None]
    levels = [(img, valid)]
    cur_img, cur_w = img, valid
    while min(cur_w.shape[:2]) > 8:
        cur_img = cv2.pyrDown(cur_img)
        cur_w = cv2.pyrDown(cur_w)
        levels.append((cur_img, cur_w))
    # Pull back up: at each level, holes take the normalized colour from the coarser level
    filled = levels[-1][0] / np.maximum(levels[-1][1], 1e-4)[..., None]
    for lvl_img, lvl_w in reversed(levels[:-1]):
        up = cv2.pyrUp(filled, dstsize=(lvl_img.shape[1], lvl_img.shape[0]))
        norm = lvl_img / np.maximum(lvl_w, 1e-4)[..., None]
        a = np.clip(lvl_w * 4.0, 0.0, 1.0)[..., None]
        filled = norm * a + up * (1.0 - a)
    out = bgr.astype(np.float32).copy()
    out[valid == 0] = filled[valid == 0]
    return np.clip(out, 0, 255)


def _topup_neighbour_subset(
    weak: list[int],
    priors: list[tuple[float, float, float] | None],
    n: int,
    max_yaw_deg: float = 60.0,
    max_pitch_deg: float = 45.0,
) -> list[int]:
    """Weakly linked frames plus their neighbours within +/-60 deg yaw and +/-45 deg pitch."""
    subset = set(weak)
    for w in weak:
        pw = priors[w] if w < len(priors) else None
        if pw is None:
            subset.update(k % n for k in (w - 2, w - 1, w + 1, w + 2))
            continue
        for j in range(n):
            pj = priors[j]
            if j == w or pj is None:
                continue
            pitch_ok = abs(pj[1] - pw[1]) <= max_pitch_deg
            # Near the poles yaw is meaningless, so pitch proximity alone decides
            near_pole = abs(pj[1]) >= 65.0 or abs(pw[1]) >= 65.0
            yaw_ok = near_pole or abs(_wrap_angle_deg(pj[0] - pw[0])) <= max_yaw_deg
            if pitch_ok and yaw_ok:
                subset.add(j)
    return sorted(subset)


def _resolve_pto_image_lines(i_lines: list[str]) -> list[str]:
    """Replace `name=K` lens links (e.g. `v=0`) with image K's explicit values."""
    tokens = [line.split() for line in i_lines]
    resolved: list[str] = []
    for toks in tokens:
        out: list[str] = []
        for tok in toks:
            m = re.fullmatch(r"([A-Za-z]+)=(\d+)", tok)
            if m and int(m.group(2)) < len(tokens):
                name = m.group(1)
                ref = next(
                    (t for t in tokens[int(m.group(2))] if re.fullmatch(rf"{name}{_PTO_FLOAT_PATTERN}", t)),
                    None,
                )
                out.append(ref if ref is not None else tok)
            else:
                out.append(tok)
        resolved.append(" ".join(out))
    return resolved


def _targeted_cpfind_topup(
    cpfind_bin: str,
    pto_path: Path,
    job_dir: Path,
    weak: list[int],
    priors: list[tuple[float, float, float] | None],
    n: int,
) -> dict[str, Any]:
    """
    Run cpfind on a sub-project containing only the weak frames and their neighbours, then
    append the control points that touch a weak frame back into the main project (re-indexed).
    """
    subset = _topup_neighbour_subset(weak, priors, n)
    lines = pto_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    i_lines = [ln for ln in lines if ln.startswith("i ")]
    header = [ln for ln in lines if ln.startswith(("p ", "m "))]
    resolved = _resolve_pto_image_lines(i_lines)
    sub_lines = header + [resolved[k] for k in subset]
    sub_in = job_dir / "topup_in.pto"
    sub_out = job_dir / "topup_out.pto"
    sub_in.write_text("\n".join(sub_lines) + "\n", encoding="utf-8")
    use_prealigned = all(priors[k] is not None for k in subset)
    run_cli(
        [
            cpfind_bin,
            *(["--prealigned"] if use_prealigned else []),
            "--ransaciter=2000",
            "--ransacdist=35",
            "--sieve1size=150",
            "-o",
            sub_out.name,
            sub_in.name,
        ],
        cwd=job_dir,
    )
    weak_set = set(weak)
    added: list[str] = []
    for ln in sub_out.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"c n(\d+) N(\d+) (.*)$", ln)
        if not m:
            continue
        a, b = subset[int(m.group(1))], subset[int(m.group(2))]
        if a in weak_set or b in weak_set:
            added.append(f"c n{a} N{b} {m.group(3)}")
    if added:
        text = pto_path.read_text(encoding="utf-8", errors="ignore").rstrip("\n")
        pto_path.write_text(text + "\n" + "\n".join(added) + "\n", encoding="utf-8")
    sub_in.unlink(missing_ok=True)
    sub_out.unlink(missing_ok=True)
    stats = {"weak_frames": weak, "subset_frames": len(subset), "control_points_added": len(added), "prealigned": use_prealigned}
    logger.info("Targeted cpfind top-up: %s", stats)
    return stats


def blend_remapped_with_seams(
    remapped_tifs: list[Path],
    canvas_w: int,
    canvas_h: int,
    is_full_360: bool,
    seam_cost: str = "color",
    seam_work_width: int = 1280,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Composite nona's remapped RGBA frames with OpenCV graph-cut seam finding + multi-band
    Laplacian blending, so seams route through low-difference regions (around furniture and door
    frames rather than through them).

    1. Each frame is un-premultiplied and only its solid core (alpha >= 240, eroded 2px) is used.
    2. Sequential per-channel RGB gain normalization ([0.78, 1.28]) against already-placed frames.
    3. Seams via GraphCutSeamFinder('COST_COLOR') at `seam_work_width`, falling back to
       DpSeamFinder('COLOR') then Voronoi.
    4. detail_MultiBandBlender on the full-resolution canvas.
    Full-360 wrap: OpenCV's blender does not wrap, so the canvas is rotated to put the cut at the
    column with the least multi-frame overlap; any frame crossing that cut is split into two
    pieces (views of the same pixels), and the blended result is rotated back. The cut therefore
    lands where (ideally) a single frame owns every row, so it is pixel-continuous.
    Returns (RGBA canvas, stats); uncovered pixels have alpha 0 for void healing.
    """
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    frames: list[tuple[np.ndarray, np.ndarray, int, int]] = []  # (bgr float32, core u8, x, y)
    soft_masks: list[np.ndarray] = []  # alpha >= 128: covered, but only used to fill no-core gaps
    for tif_path in remapped_tifs:
        rgba, ox, oy, _ = _read_remapped_tiff_with_offset(tif_path)
        alpha = rgba[:, :, 3].astype(np.float32)
        core = cv2.erode((alpha >= 240).astype(np.uint8), erode_k, iterations=1)
        if int(np.count_nonzero(core)) < 64:
            continue
        soft = (alpha >= 128).astype(np.uint8)
        rgb = np.clip(rgba[:, :, :3].astype(np.float32) * (255.0 / np.maximum(alpha, 1.0))[..., None], 0, 255)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        bgr[soft == 0] = 0
        h, w = core.shape
        if w > canvas_w:  # never wider than the canvas
            bgr, core, soft, w = bgr[:, :canvas_w], core[:, :canvas_w], soft[:, :canvas_w], canvas_w
        frames.append((bgr, core * 255, int(ox), int(oy)))
        soft_masks.append(soft * 255)
    if len(frames) < 2:
        raise RuntimeError("Fewer than 2 usable remapped frames for seam blending.")

    # 1b. Choose the wrap cut column (full 360 only): fewest rows covered by >= 2 frames
    cut = 0
    if is_full_360:
        cover = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        for _, mask, x, y in frames:
            h, w = mask.shape
            y0, y1 = max(0, y), min(canvas_h, y + h)
            if y1 <= y0:
                continue
            cols = (np.arange(w) + x) % canvas_w
            cover[y0:y1, cols] += (mask[y0 - y : y1 - y] > 0).astype(np.uint8)
        overlap_rows = (cover >= 2).sum(axis=0)
        cut = int(np.argmin(overlap_rows))
        del cover

    # Split frames into non-wrapping pieces on the rotated canvas. Pieces are views, so the
    # per-frame gain applied below propagates to every piece of that frame.
    pieces: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []  # (frame idx, bgr, mask, x, y)
    piece_soft: list[np.ndarray] = []
    for fi, (bgr, mask, x, y) in enumerate(frames):
        w = mask.shape[1]
        soft = soft_masks[fi]
        if is_full_360:
            sx = (x - cut) % canvas_w
            if sx + w <= canvas_w:
                pieces.append((fi, bgr, mask, sx, y))
                piece_soft.append(soft)
            else:
                split = canvas_w - sx
                pieces.append((fi, bgr[:, :split], mask[:, :split], sx, y))
                pieces.append((fi, bgr[:, split:], mask[:, split:], 0, y))
                piece_soft.extend([soft[:, :split], soft[:, split:]])
        else:
            pieces.append((fi, bgr, mask, x, y))
            piece_soft.append(soft)

    def _clip(px: int, py: int, pw: int, ph: int) -> tuple[int, int, int, int] | None:
        y0, y1 = max(0, py), min(canvas_h, py + ph)
        x0, x1 = max(0, px), min(canvas_w, px + pw)
        return (x0, y0, x1, y1) if (y1 > y0 and x1 > x0) else None

    # 2. Sequential per-channel gain normalization against a running reference canvas
    ref_sum = np.zeros((canvas_h, canvas_w, 3), dtype=np.float32)
    ref_cnt = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    gains_applied = 0
    order = sorted(range(len(frames)), key=lambda k: -int(np.count_nonzero(frames[k][1])))
    for fi in order:
        frame_pieces = [p for p in pieces if p[0] == fi]
        ref_acc, new_acc, n_ov = np.zeros(3), np.zeros(3), 0
        for _, pb, pm, px, py in frame_pieces:
            box = _clip(px, py, pm.shape[1], pm.shape[0])
            if box is None:
                continue
            x0, y0, x1, y1 = box
            lm = pm[y0 - py : y1 - py, x0 - px : x1 - px] > 0
            cnt = ref_cnt[y0:y1, x0:x1]
            ov = lm & (cnt > 0)
            k = int(np.count_nonzero(ov))
            if k:
                ref_acc += (ref_sum[y0:y1, x0:x1][ov] / cnt[ov][:, None]).sum(axis=0)
                new_acc += pb[y0 - py : y1 - py, x0 - px : x1 - px][ov].sum(axis=0)
                n_ov += k
        if n_ov >= 200:
            gain = np.clip((ref_acc / n_ov) / np.maximum(new_acc / n_ov, 1.0), 0.78, 1.28).astype(np.float32)
            fb = frames[fi][0]
            fb *= gain[None, None, :]
            np.clip(fb, 0, 255, out=fb)
            gains_applied += 1
        for _, pb, pm, px, py in frame_pieces:
            box = _clip(px, py, pm.shape[1], pm.shape[0])
            if box is None:
                continue
            x0, y0, x1, y1 = box
            lm = pm[y0 - py : y1 - py, x0 - px : x1 - px] > 0
            ref_sum[y0:y1, x0:x1][lm] += pb[y0 - py : y1 - py, x0 - px : x1 - px][lm]
            ref_cnt[y0:y1, x0:x1][lm] += 1.0
    del ref_sum, ref_cnt

    # 2b. Nadir ownership (full 360 only). The floor directly below the photographer holds their
    # feet, chair base and tripod/hand - objects within ~0.5m that shift between the downward
    # shots, so no seam can reconcile them and the graph cut slices them into fragments. Below
    # NADIR_OWNER_PITCH each pixel is given exclusively to ONE frame: the frame covering the most
    # of that zone owns everything it covers, the next-best fills only what remains, and so on.
    # Above the line frames still overlap the owner, so the seam into the floor stays graph-cut.
    nadir_stats: dict[str, Any] = {}
    if is_full_360 and NADIR_OWNER_PITCH > -90.0:
        y_cut = int(round(canvas_h * (90.0 - NADIR_OWNER_PITCH) / 180.0))
        zone_cover: dict[int, int] = {}
        for fi, _, pm, px, py in pieces:
            r0 = max(0, y_cut - py)
            if r0 < pm.shape[0]:
                zone_cover[fi] = zone_cover.get(fi, 0) + int(np.count_nonzero(pm[r0:]))
        ranked = [fi for fi, c in sorted(zone_cover.items(), key=lambda kv: -kv[1]) if c > 0]
        if len(ranked) >= 2:
            zone_h = canvas_h - y_cut
            owner = np.full((zone_h, canvas_w), -1, dtype=np.int32)
            rank_of = {fi: r for r, fi in enumerate(ranked)}
            for fi in ranked:  # best-covering frame claims first
                for pfi, _, pm, px, py in pieces:
                    if pfi != fi:
                        continue
                    box = _clip(px, py, pm.shape[1], pm.shape[0])
                    if box is None:
                        continue
                    x0, y0, x1, y1 = box
                    y0 = max(y0, y_cut)
                    if y1 <= y0:
                        continue
                    local = pm[y0 - py : y1 - py, x0 - px : x1 - px] > 0
                    region = owner[y0 - y_cut : y1 - y_cut, x0:x1]
                    region[(region < 0) & local] = fi
            removed = 0
            for pfi, _, pm, px, py in pieces:
                box = _clip(px, py, pm.shape[1], pm.shape[0])
                if box is None:
                    continue
                x0, y0, x1, y1 = box
                y0 = max(y0, y_cut)
                if y1 <= y0:
                    continue
                region = owner[y0 - y_cut : y1 - y_cut, x0:x1]
                local = pm[y0 - py : y1 - py, x0 - px : x1 - px]
                lose = (region >= 0) & (region != pfi) & (local > 0)
                k = int(np.count_nonzero(lose))
                if k:
                    local[lose] = 0  # pieces are views: the frame's own core mask is updated
                    removed += k
            nadir_stats = {
                "pitch_deg": NADIR_OWNER_PITCH,
                "owner_frame": ranked[0],
                "frames_in_zone": len(ranked),
                "owner_share": round(float(np.count_nonzero(owner == ranked[0])) / max(1, int(np.count_nonzero(owner >= 0))), 3),
                "overlap_px_removed": removed,
            }
            del owner, rank_of

    # 3. Seam finding (at full canvas resolution when seam_work_width <= 0)
    s = 1.0 if seam_work_width <= 0 else min(1.0, seam_work_width / float(canvas_w))
    small_imgs, small_masks, small_corners = [], [], []
    for _, bgr, mask, x, y in pieces:
        h, w = mask.shape
        sw, sh = max(2, int(round(w * s))), max(2, int(round(h * s)))
        small_imgs.append(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32))
        small_masks.append(cv2.UMat(cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)))
        small_corners.append((int(round(x * s)), int(round(y * s))))

    seam_used = None
    # COST_COLOR charges a seam for every pixel where the two frames disagree, so it pays to cross a
    # parallax-misaligned chair/table leg and routes around it. COST_COLOR_GRAD divides that by the
    # local gradient, which makes cuts *cheaper* along strong edges (thin legs, light rings) - it
    # is selectable per job (`seam_cost="color_grad"`) for A/B replays, not the default.
    gc_type = "COST_COLOR_GRAD" if seam_cost == "color_grad" else "COST_COLOR"
    finders: list[tuple[str, Any]] = [
        (f"gc_{seam_cost}", lambda: cv2.detail_GraphCutSeamFinder(gc_type, 10000.0, 1000.0)),
    ]
    finders.append(("dp_color", lambda: cv2.detail_DpSeamFinder("COLOR")))
    finders.append(("voronoi", lambda: cv2.detail.SeamFinder_createDefault(cv2.detail.SeamFinder_VORONOI_SEAM)))
    seam_masks_small = None
    for name, factory in finders:
        try:
            masks_in = [cv2.UMat(m.get()) for m in small_masks]
            seam_masks_small = factory().find(small_imgs, small_corners, masks_in)
            seam_used = name
            break
        except Exception as exc:
            logger.warning("Seam finder %s failed (%s); trying next.", name, exc)
    if seam_masks_small is None:
        raise RuntimeError("All OpenCV seam finders failed.")

    # 4a. Full-resolution seam masks. Upscaling low-res seams leaves thin no-owner gaps where one
    # frame's seam ends just before the neighbour's eroded core begins; those pixels ARE covered
    # by some frame, so hand each one to a frame that covers it instead of leaving a fake void.
    final_masks: list[np.ndarray] = []
    owned = np.zeros((canvas_h, canvas_w), dtype=bool)
    for (_, bgr, mask, x, y), sm in zip(pieces, seam_masks_small):
        sm_np = sm.get() if isinstance(sm, cv2.UMat) else sm
        h, w = mask.shape
        seam_full = cv2.resize(cv2.dilate(sm_np, None), (w, h), interpolation=cv2.INTER_LINEAR_EXACT)
        fm = cv2.bitwise_and(seam_full, mask)
        final_masks.append(fm)
        box = _clip(x, y, w, h)
        if box is not None:
            bx0, by0, bx1, by1 = box
            owned[by0:by1, bx0:bx1] |= fm[by0 - y : by1 - y, bx0 - x : bx1 - x] > 0
    # Pass 1 fills from solid cores; pass 2 from alpha >= 128 (e.g. the feathered bands that
    # object-ownership masking leaves on the losing frame, or a frame's outer edge where no other
    # frame reaches). Only alpha < 128 fringe pixels are never rendered.
    gap_px = 0
    for use_soft in (False, True):
        for idx, ((_, bgr, mask, x, y), fm) in enumerate(zip(pieces, final_masks)):
            h, w = mask.shape
            box = _clip(x, y, w, h)
            if box is None:
                continue
            bx0, by0, bx1, by1 = box
            src = piece_soft[idx] if use_soft else mask
            local_cov = src[by0 - y : by1 - y, bx0 - x : bx1 - x] > 0
            gap = local_cov & ~owned[by0:by1, bx0:bx1]
            k = int(np.count_nonzero(gap))
            if k:
                fm[by0 - y : by1 - y, bx0 - x : bx1 - x][gap] = 255
                owned[by0:by1, bx0:bx1] |= gap
                gap_px += k
    del owned

    # 4b. Multi-band blending at full resolution. Wide low-frequency bands (up to 2^8 px) let
    # residual exposure differences fade over a few hundred pixels instead of showing as patches.
    blend_width = math.sqrt(float(canvas_w * canvas_h)) * 0.15
    num_bands = int(max(1, min(8, math.ceil(math.log2(max(2.0, blend_width))) - 1)))
    blender = cv2.detail_MultiBandBlender()
    blender.setNumBands(num_bands)
    blender.prepare((0, 0, canvas_w, canvas_h))
    fed = 0
    for (_, bgr, mask, x, y), final_mask in zip(pieces, final_masks):
        h, w = mask.shape
        box = _clip(x, y, w, h)
        if box is None or int(np.count_nonzero(final_mask)) == 0:
            continue
        x0, y0, x1, y1 = box
        crop_mask = np.ascontiguousarray(final_mask[y0 - y : y1 - y, x0 - x : x1 - x])
        crop_img = _extrapolate_outside_mask(
            np.ascontiguousarray(bgr[y0 - y : y1 - y, x0 - x : x1 - x]), crop_mask
        ).astype(np.int16)
        blender.feed(crop_img, crop_mask, (x0, y0))
        fed += 1
    result, result_mask = blender.blend(None, None)
    result = result.astype(np.float32)
    result_mask = result_mask.astype(np.uint8)
    if is_full_360:
        # Level the wrap cut: the pixels either side of it come from the same frames, so any step
        # there is purely the low-frequency bands having been blended independently on each side.
        # Measure the per-row offset (vertically smoothed) and ramp it out over `ramp` columns.
        ramp = min(128, canvas_w // 8)
        left = result[:, -3:].mean(axis=1)
        right = result[:, :3].mean(axis=1)
        both = (result_mask[:, -3:].min(axis=1) > 0) & (result_mask[:, :3].min(axis=1) > 0)
        offset = np.where(both[:, None], right - left, 0.0).astype(np.float32)
        offset = cv2.GaussianBlur(offset[:, None, :], (1, 0), sigmaX=0.1, sigmaY=12)[:, 0, :]
        weights = np.linspace(0.5, 0.0, ramp, dtype=np.float32)
        result[:, :ramp] -= offset[:, None, :] * weights[None, :, None]
        result[:, -ramp:] += offset[:, None, :] * weights[::-1][None, :, None]
    result = np.clip(result, 0, 255).astype(np.uint8)
    if cut:
        result = np.roll(result, cut, axis=1)
        result_mask = np.roll(result_mask, cut, axis=1)

    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    canvas[:, :, :3] = result[:, :, ::-1]
    canvas[:, :, 3] = np.where(result_mask > 0, 255, 0).astype(np.uint8)
    stats = {
        "seam_finder": seam_used,
        "seam_work_width": int(round(canvas_w * s)),
        "nadir_ownership": nadir_stats or None,
        "blender": "multiband",
        "num_bands": num_bands,
        "frames_blended": len(frames),
        "pieces_fed": fed,
        "seam_gap_px_filled": gap_px,
        "wrap_cut_column": cut,
        "gain_normalized_frames": gains_applied,
    }
    return canvas, stats


NADIR_LOGO_ENABLED = os.environ.get("BORING360_NADIR_LOGO_ENABLED", "1") == "1"


def apply_nadir_patch(jpeg_path: Path, is_full_360: bool, vaov: float) -> dict:
    """Cover the floor under the photographer (feet/chair smear) with the round Boring360 logo.
    Runs after enhancement so the sharpening/CLAHE pass never touches the logo's colours."""
    if not is_full_360 or vaov < 179.0:
        return {"applied": False, "reason": "not a full sphere"}
    from ai_stitcher import nadir

    img = cv2.imread(str(jpeg_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"cannot read {jpeg_path}")
    info = nadir.apply_nadir_logo(img)
    if info.get("applied") and not cv2.imwrite(str(jpeg_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 94]):
        raise RuntimeError("failed to write panorama with nadir logo")
    return info


def inject_gpano_xmp(
    jpeg_path: Path,
    width: int,
    height: int,
    haov: float,
    vaov: float,
    is_full_360: bool,
) -> dict[str, int]:
    """
    Insert a Google Photo Sphere (GPano) XMP packet as an APP1 segment so Google Photos and other
    viewers open the JPEG as an interactive 360 deg panorama.
    """
    if is_full_360:
        full_w, full_h = width, height
    else:
        full_w = max(width, int(round(width * 360.0 / max(1.0, haov))))
        full_h = max(height, full_w // 2)
    left = (full_w - width) // 2 if not is_full_360 else 0
    top = (full_h - height) // 2 if not is_full_360 else 0
    gpano = {
        "FullPanoWidthPixels": full_w,
        "FullPanoHeightPixels": full_h,
        "CroppedAreaImageWidthPixels": width,
        "CroppedAreaImageHeightPixels": height,
        "CroppedAreaLeftPixels": left,
        "CroppedAreaTopPixels": top,
    }
    attrs = "\n".join(f'    GPano:{k}="{v}"' for k, v in gpano.items())
    xmp = (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"\n'
        '    GPano:UsePanoramaViewer="True"\n'
        '    GPano:ProjectionType="equirectangular"\n'
        '    GPano:PoseHeadingDegrees="0.0"\n'
        f"{attrs}/>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    ).encode("utf-8")
    payload = b"http://ns.adobe.com/xap/1.0/\x00" + xmp
    segment = b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload

    data = jpeg_path.read_bytes()
    if data[:2] != b"\xff\xd8":
        raise ValueError("Not a JPEG file")
    # Insert after SOI and any leading APP0 (JFIF) / existing non-XMP APPn segments
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] in (0xE0, 0xE1):
        seg_len = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if data[pos + 1] == 0xE1 and data[pos + 4 : pos + 4 + 29] == b"http://ns.adobe.com/xap/1.0/\x00":
            data = data[:pos] + data[pos + 2 + seg_len :]  # drop stale XMP
            continue
        pos += 2 + seg_len
    jpeg_path.write_bytes(data[:pos] + segment + data[pos:])
    return gpano


def stitch_with_hugin(
    image_filenames: list[str],
    estimated_hfovs: list[float],
    frame_priors: list[tuple[float, float, float] | None],
    job_dir: Path,
    output_path: Path,
    on_stage_update: Any = None,
    timer: StageTimer | None = None,
    pipeline_stats: dict[str, Any] | None = None,
    canvas_cap_w: int = MAX_OUTPUT_CANVAS_WIDTH,
    native_canvas: bool = False,
    seam_cost: str = "color",
    seam_work_width: int | None = None,
    blender: str = "opencv",
    nona_interp: int | None = None,
) -> tuple[int, int, float, float, bool, dict[str, Any]]:
    """
    Run calibrated Hugin equirectangular stitching with gyroscope priors, locked lens distortion
    (a=b=c=0), linefind vertical leveling, two-pass cpclean, and full 360x180 coverage when multi-row.

    v2: control points come from SuperPoint+LightGlue (MAGSAC-verified) with cpfind only as a
    top-up for weakly linked frames, and seams are routed by OpenCV graph-cut + multi-band
    blending (enblend / direct composite remain as fallbacks).
    """
    timer = timer or StageTimer()
    if pipeline_stats is None:
        pipeline_stats = {}
    pto_gen = resolve_hugin_tool("pto_gen")
    cpfind = resolve_hugin_tool("cpfind")
    cpclean = resolve_hugin_tool("cpclean")
    linefind = resolve_hugin_tool("linefind")
    autooptimiser = resolve_hugin_tool("autooptimiser")
    pano_modify = resolve_hugin_tool("pano_modify")
    nona = resolve_hugin_tool("nona")
    enblend = resolve_hugin_tool("enblend")

    median_hfov = round(statistics.median(estimated_hfovs), 1) if estimated_hfovs else 68.0
    pto_path = job_dir / "project.pto"

    # 1. Generate rectilinear project with calibrated mobile horizontal FOV
    run_cli(
        [pto_gen, "-p", "0", "-f", f"{median_hfov}", "-o", "project.pto", *image_filenames],
        cwd=job_dir,
    )

    valid_priors = [p for p in frame_priors if p is not None]
    has_strong_priors = len(valid_priors) >= max(2, int(len(image_filenames) * 0.7))

    # Pick an upright horizon anchor frame (closest to pitch=0, yaw=0) to avoid gauge drift
    anchor_idx = 0
    if valid_priors:
        best_score = float("inf")
        for idx, p in enumerate(frame_priors):
            if p is None:
                continue
            score = abs(p[1]) * 3.0 + abs(p[0])
            if score < best_score:
                best_score = score
                anchor_idx = idx

    non_anchor_pos_vars = [
        f"{ax}{k}" for k in range(len(image_filenames)) if k != anchor_idx for ax in ("y", "p", "r")
    ]
    non_anchor_yp_vars = [
        f"{ax}{k}" for k in range(len(image_filenames)) if k != anchor_idx for ax in ("y", "p")
    ]
    initial_vars = non_anchor_yp_vars if has_strong_priors else non_anchor_pos_vars
    if valid_priors:
        logger.info(
            "Seeding %d/%d initial pose(s) onto project.pto i-lines before cpfind.",
            len(valid_priors),
            len(image_filenames),
        )
    _rewrite_pto_variables(
        pto_path,
        frame_priors if valid_priors else None,
        initial_vars,
        lock_lens_distortion=True,
    )

    if callable(on_stage_update):
        on_stage_update("Matching features across frames...", 28)

    # 2a. Deep keypoint matching: SuperPoint + LightGlue, MAGSAC-verified, written as `c` lines.
    run_cpfind = True
    with timer.stage("deep_matching"):
        try:
            lg_stats = inject_lightglue_control_points(
                pto_path,
                [job_dir / name for name in image_filenames],
                frame_priors,
                estimated_hfovs,
                timer=timer,
            )
            pipeline_stats["matching"] = {"engine": "superpoint+lightglue", **lg_stats}
            run_cpfind = lg_stats["control_points"] == 0
            weak = list(lg_stats["weakly_linked_frames"])
            if weak and not run_cpfind:
                # Top up ONLY the weakly linked frames and their angular neighbours, never a
                # full cpfind pass over every frame (which cost ~50s + slower optimisation).
                with timer.stage("cpfind_targeted"):
                    try:
                        pipeline_stats["matching"]["cpfind_topup"] = _targeted_cpfind_topup(
                            cpfind, pto_path, job_dir, weak, frame_priors, len(image_filenames)
                        )
                    except Exception as exc:
                        logger.warning("Targeted cpfind top-up failed (%s); continuing.", exc)
                        pipeline_stats["matching"]["cpfind_topup"] = {"error": str(exc)}
        except Exception as exc:
            logger.warning("LightGlue matching unavailable (%s); using cpfind only.", exc)
            pipeline_stats["matching"] = {"engine": "cpfind", "lightglue_error": str(exc)}

    # 2b. Full cpfind on adjacent frames (--multirow): only when LightGlue is unavailable or found
    # nothing at all. --celeste (sky/cloud removal for outdoor
    # panoramas) is intentionally omitted: on indoor captures it misclassifies plain painted
    # ceilings as sky and discards them, starving the upper ring of control points.
    if run_cpfind:
        with timer.stage("cpfind"):
            run_cli(
                [
                    cpfind,
                    "--multirow",
                    "--ransaciter=2000",
                    "--ransacdist=35",
                    "--sieve1size=150",
                    "-o",
                    "project.pto",
                    "project.pto",
                ],
                cwd=job_dir,
            )

    # 3. Prune outlier control points on close indoor walls
    with timer.stage("cpclean"):
        run_cli([cpclean, "-n", "1.5", "-o", "project.pto", "project.pto"], cwd=job_dir)

    if callable(on_stage_update):
        on_stage_update("Optimizing 360° sphere alignment...", 40)
    t_optimise = time.perf_counter()

    # 4. Auto-align geometry, horizon (-l), and size (-s) without unconstrained lens shift
    # optimization. Hugin's photometric pass (-m) samples pixels from every image and was ~85% of
    # this stage's CPU time (25-30s per sphere on Modal); v2 exposure/white balance is instead
    # matched by the blender's per-channel gain normalization. Opt back in with
    # BORING360_HUGIN_PHOTOMETRIC=1 (e.g. for captures with very large exposure swings).
    ao_flags = ["-a", "-m", "-l", "-s"] if HUGIN_PHOTOMETRIC else ["-a", "-l", "-s"]
    run_cli([autooptimiser, "-q", *ao_flags, "-o", "project.pto", "project.pto"], cwd=job_dir)
    pipeline_stats["hugin_photometric"] = HUGIN_PHOTOMETRIC
    if valid_priors:
        _clamp_pto_roll_priors(pto_path, frame_priors, max_roll_dev_deg=3.0)

    # 5. Detect straight vertical architectural lines (`t1`) and plumb the sphere cleanly
    linefind_result = subprocess.run(
        [linefind, "-o", "project.pto", "project.pto"],
        cwd=str(job_dir),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if linefind_result.returncode == 0:
        t1_count = _boost_vertical_line_cps(pto_path, repeat_factor=4)
        if t1_count >= 2:
            # Keep the horizon anchor frame's y, p, r strictly locked while vertical t1 lines plumb connected frames
            plumb_vars = non_anchor_yp_vars if valid_priors else non_anchor_pos_vars
            _rewrite_pto_variables(pto_path, None, plumb_vars, lock_lens_distortion=True)
            plumb_cmd = [autooptimiser, "-n", "-l", "-o", "project.pto", "project.pto"]
            run_cli(plumb_cmd, cwd=job_dir)
            if valid_priors:
                _clamp_pto_roll_priors(pto_path, frame_priors, max_roll_dev_deg=3.0)
    else:
        logger.warning("linefind skipped: %s", (linefind_result.stderr or "").strip())

    # 6. Ensure multi-row elevation didn't collapse and sphere isn't upside-down
    _guard_pto_orientation_and_priors(pto_path, frame_priors, pano_modify, job_dir)
    if valid_priors:
        _clamp_pto_roll_priors(pto_path, frame_priors, max_roll_dev_deg=3.0)

    # Determine whether this capture covers full 360° or multi-row vertical sphere
    pitches_prior = [p[1] for p in valid_priors]
    pitch_span = (max(pitches_prior) - min(pitches_prior)) if pitches_prior else 0.0
    yaws_prior = sorted(p[0] for p in valid_priors if abs(p[1]) < 75.0)
    yaw_covered = 0.0
    if len(yaws_prior) >= 4:
        gaps = [yaws_prior[i + 1] - yaws_prior[i] for i in range(len(yaws_prior) - 1)]
        gaps.append((yaws_prior[0] + 360.0) - yaws_prior[-1])
        yaw_covered = 360.0 - max(gaps)

    run_cli(
        [
            pano_modify,
            "--projection=2",
            "--center",
            "--straighten",
            "--fov=AUTO",
            "--canvas=AUTO",
            "--crop=AUTO",
            "--output=project.pto",
            "project.pto",
        ],
        cwd=job_dir,
    )

    pto_meta = parse_pto_panorama_line(pto_path)
    raw_hfov = float(pto_meta["hfov"] or 180.0)
    is_full_360 = (
        raw_hfov >= 325.0
        or yaw_covered >= 285.0
        or (pitch_span >= 40.0 and len(image_filenames) >= 10)
        or len(image_filenames) >= 30
    )

    # 7. Lock equirectangular projection and keep the horizon straight before nona
    run_cli(
        [
            pano_modify,
            "--projection=2",
            "--fov=360x180",
            "--center",
            "--straighten",
            "--canvas=AUTO",
            "--output=project.pto",
            "project.pto",
        ],
        cwd=job_dir,
    )
    pto_meta = parse_pto_panorama_line(pto_path)

    canvas_w = int(pto_meta["width"] or 0)
    canvas_h = int(pto_meta["height"] or 0)
    # Full spheres rendered for native output (2.5K) get exactly that canvas, even when Hugin's
    # AUTO size is smaller, so no later resampling stage is needed. Otherwise cap the width.
    force_native = native_canvas and is_full_360 and canvas_h > 0 and canvas_w != canvas_cap_w
    if (canvas_w > canvas_cap_w and canvas_h > 0) or force_native:
        scaled_h = (
            canvas_cap_w // 2
            if is_full_360
            else max(64, int(round(canvas_h * (canvas_cap_w / canvas_w))))
        )
        run_cli(
            [
                pano_modify,
                f"--canvas={canvas_cap_w}x{scaled_h}",
                *([] if is_full_360 else ["--crop=AUTO"]),
                "--output=project.pto",
                "project.pto",
            ],
            cwd=job_dir,
        )
        pto_meta = parse_pto_panorama_line(pto_path)
        canvas_w = int(pto_meta["width"] or canvas_cap_w)
        canvas_h = int(pto_meta["height"] or scaled_h)
    pipeline_stats["canvas"] = {"width": canvas_w, "height": canvas_h, "native_output": bool(native_canvas)}

    if callable(on_stage_update):
        on_stage_update("Remapping spherical projections...", 52)

    timer.stages_ms["optimise_and_project"] = int(round((time.perf_counter() - t_optimise) * 1000))

    # 8. Remap images to multi-layer TIFFs via Hugin nona, with the chosen interpolator
    interp = NONA_INTERPOLATOR if nona_interp is None else int(nona_interp)
    _set_pto_interpolator(pto_path, interp)
    pipeline_stats["nona_interpolator"] = interp
    with timer.stage("nona_remap"):
        run_cli([nona, "-m", "TIFF_m", "-o", "remapped", "project.pto"], cwd=job_dir)

    remapped_tifs = sorted(Path(p) for p in glob.glob(str(job_dir / "remapped*.tif")))
    if not remapped_tifs:
        raise RuntimeError("nona produced no remapped TIFF files.")

    eff_canvas_w = canvas_w if canvas_w > 0 else MAX_OUTPUT_CANVAS_WIDTH
    eff_canvas_h = canvas_h if canvas_h > 0 else max(64, eff_canvas_w // 2)
    with timer.stage("object_ownership"):
        try:
            apply_exclusive_object_ownership_masks(
                remapped_tifs,
                canvas_w=eff_canvas_w,
                canvas_h=eff_canvas_h,
                is_full_360=is_full_360,
            )
        except Exception as exc:
            logger.warning("Object-ownership masking skipped: %s", exc)

    # Optical-flow rubber-sheet warping is intentionally disabled: dense 2D pixel warping bends
    # straight door frames, walls, and architectural lines into wavy curves on low-texture indoor
    # surfaces. Rigid spherical geometry from sensor-prior-locked Hugin already aligns edges at
    # sub-pixel accuracy; enblend's multi-band blending handles smooth exposure transitions.
    logger.info("Optical-flow warping disabled — using rigid spherical geometry only.")

    if callable(on_stage_update):
        on_stage_update("Blending seams...", 65)

    # 9. Clean multi-band blending with enblend into RGBA TIFF, with automatic flag fallback if
    # graphcut/fine-mask hits degenerate image/mask geometry errors.
    #
    # --levels=29 (and the retry's --levels=20) consistently triggered "input images too small for
    # coarse mask" -> "switching to fine mask" -> "fine mask combined with graphcut incompatible
    # with mask optimization" -> "defaulting to no optimization" -> eventual "degenerate image/mask
    # geometry" once the accumulated blend region got complex enough (reproducibly around the 22nd
    # image, across multiple different capture grids). Each per-frame remapped crop only covers a
    # narrow HFOV slice of the full 4096px-wide canvas, far too small to support that many pyramid
    # levels. Omitting --levels lets enblend pick a level count proportionate to actual image size.
    stitched_tif = job_dir / "stitched_enblend.tif"

    # An all-zero-alpha (or near-empty) remapped TIFF carries no real content and can make
    # enblend's mask geometry degenerate; drop any such frames before blending (they contribute
    # nothing lost, since they covered nothing).
    enblend_tifs: list[Path] = []
    for tif_path in remapped_tifs:
        try:
            rgba_chk, _, _, _ = _read_remapped_tiff_with_offset(tif_path)
            if np.count_nonzero(rgba_chk[:, :, 3] > 0) >= 64:
                enblend_tifs.append(tif_path)
            else:
                logger.warning("Dropping near-empty remapped TIFF %s before enblend.", tif_path.name)
        except Exception as exc:
            logger.warning("Could not inspect %s before enblend (%s); including it anyway.", tif_path.name, exc)
            enblend_tifs.append(tif_path)
    if len(enblend_tifs) < 2:
        enblend_tifs = list(remapped_tifs)
    remapped_names = [p.name for p in enblend_tifs]

    # 9a. Primary: OpenCV graph-cut seam routing + multi-band Laplacian blending.
    # blender="enblend" skips it and goes straight to `enblend --fine-mask` (full-resolution seam
    # masks) - note enblend has no nadir ownership or per-frame gain normalization.
    blend_stage_t0 = time.perf_counter()
    seam_blended = False
    if blender == "enblend":
        pipeline_stats["blending"] = {"blender": "enblend", "forced": True}
    try:
        if blender == "enblend":
            raise _SkipOpenCvBlend()
        canvas_rgba, blend_stats = blend_remapped_with_seams(
            enblend_tifs,
            canvas_w=eff_canvas_w,
            canvas_h=eff_canvas_h,
            is_full_360=is_full_360,
            seam_cost=seam_cost,
            seam_work_width=SEAM_WORK_WIDTH if seam_work_width is None else seam_work_width,
        )
        Image.fromarray(canvas_rgba, mode="RGBA").save(str(stitched_tif), format="TIFF")
        pipeline_stats["blending"] = blend_stats
        seam_blended = True
    except _SkipOpenCvBlend:
        pass
    except Exception as exc:
        logger.warning("OpenCV seam/multi-band blending failed (%s); falling back to enblend.", exc)
        pipeline_stats["blending"] = {"blender": "enblend", "opencv_error": str(exc)}

    wrap_flags = ["-w"] if is_full_360 else []
    enblend_attempts = (
        []
        if seam_blended
        else [
            [enblend, "--fine-mask", "--optimize", *wrap_flags, "-o", str(stitched_tif), *remapped_names],
            [enblend, "--primary-seam-generator=nft", *wrap_flags, "-o", str(stitched_tif), *remapped_names],
            [enblend, *wrap_flags, "-o", str(stitched_tif), *remapped_names],
        ]
    )
    last_enblend_err: Exception | None = None if seam_blended else RuntimeError("enblend not attempted")
    for attempt_idx, enblend_cmd in enumerate(enblend_attempts):
        try:
            stitched_tif.unlink(missing_ok=True)
            run_cli(enblend_cmd, cwd=job_dir)
            if stitched_tif.is_file() and stitched_tif.stat().st_size > 0:
                last_enblend_err = None
                break
        except Exception as exc:
            last_enblend_err = exc
            logger.warning(
                "enblend attempt %d/%d failed (%s); retrying with safer seam flags.",
                attempt_idx + 1,
                len(enblend_attempts),
                exc,
            )
    if last_enblend_err is not None:
        logger.warning(
            "All %d enblend attempts failed (%s); falling back to direct alpha compositing "
            "(hard seams, but keeps full sphere geometry).",
            len(enblend_attempts),
            last_enblend_err,
        )
        composited = _direct_alpha_composite_remapped_tiffs(
            remapped_tifs,
            canvas_w=eff_canvas_w,
            canvas_h=eff_canvas_h,
            is_full_360=is_full_360,
        )
        Image.fromarray(composited, mode="RGBA").save(str(stitched_tif), format="TIFF")
        pipeline_stats["blending"]["blender"] = "direct_alpha_composite"
    timer.stages_ms["seam_blending"] = int(round((time.perf_counter() - blend_stage_t0) * 1000))

    for tif_file in remapped_tifs:
        tif_file.unlink(missing_ok=True)

    if not stitched_tif.is_file() or stitched_tif.stat().st_size == 0:
        raise RuntimeError("Blending did not produce a valid stitched TIFF.")

    if callable(on_stage_update):
        on_stage_update("AI healing uncovered gaps...", 72)

    # LaMa (+ Telea for oversized regions) strictly on genuine uncovered voids (alpha < 16): seams
    # are already routed and blended, so heuristic seam-ridge repainting is disabled.
    with timer.stage("void_healing"):
        _, _, ai_healing_stats = inpaint_tiny_pinholes(
            stitched_tif,
            output_path,
            seam_defect_mask=None,
            is_full_360=is_full_360,
            voids_only=True,
        )
    stitched_tif.unlink(missing_ok=True)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Panorama blending did not produce a valid output image.")

    with Image.open(output_path) as out_img:
        out_w, out_h = out_img.size

    if is_full_360:
        est_haov = 360.0
        est_vaov = 180.0
    elif canvas_w > 0:
        est_haov = min(360.0, float(pto_meta["hfov"] or raw_hfov) * (out_w / float(canvas_w)))
        est_vaov = min(180.0, est_haov * (out_h / max(1.0, float(out_w))))
    else:
        est_haov = min(360.0, raw_hfov)
        est_vaov = min(180.0, est_haov * (out_h / max(1.0, float(out_w))))

    final_w, final_h, final_haov, final_vaov = trim_black_borders(
        output_path,
        is_full_360=is_full_360,
        haov=est_haov,
        vaov=est_vaov,
    )
    return final_w, final_h, final_haov, final_vaov, is_full_360, ai_healing_stats


def stitch_with_opencv(
    image_paths: list[Path],
    output_path: Path,
) -> tuple[int, int, float, float, bool, dict[str, Any]]:
    """Fallback stitching using OpenCV Stitcher_PANORAMA with horizontal wave correction."""
    images = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            with Image.open(img_path) as pil_img:
                rgb = pil_img.convert("RGB")
                img = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        images.append(img)

    if len(images) < 2:
        raise RuntimeError("At least 2 readable images are required for stitching.")

    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    stitcher.setPanoConfidenceThresh(0.65)
    stitcher.setWaveCorrection(True)
    if hasattr(stitcher, "setWaveCorrectKind") and hasattr(cv2.detail, "WAVE_CORRECT_HORIZ"):
        stitcher.setWaveCorrectKind(cv2.detail.WAVE_CORRECT_HORIZ)
    status, pano = stitcher.stitch(images)

    if status != cv2.Stitcher_OK or pano is None:
        status_messages = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "Need more overlapping images.",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "Homography estimation failed (insufficient overlap or texture).",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "Camera parameter adjustment failed.",
        }
        reason = status_messages.get(status, f"OpenCV stitcher error code {status}")
        raise RuntimeError(reason)

    ok = cv2.imwrite(str(output_path), pano, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    if not ok or not output_path.is_file():
        raise RuntimeError("Failed to save OpenCV stitched JPEG.")

    out_h, out_w = pano.shape[:2]
    est_haov = min(360.0, max(60.0, (out_w / max(1.0, float(out_h))) * 65.0))
    est_vaov = min(180.0, est_haov * (out_h / max(1.0, float(out_w))))
    is_full_360 = est_haov >= 330.0

    final_w, final_h, final_haov, final_vaov = trim_black_borders(
        output_path,
        is_full_360=is_full_360,
        haov=est_haov,
        vaov=est_vaov,
    )
    ai_healing_stats = {
        "regions_healed": 0,
        "repaired_area_pct": 0.0,
        "void_px": 0,
        "seam_px": 0,
        "smudge_px": 0,
    }
    return final_w, final_h, final_haov, final_vaov, is_full_360, ai_healing_stats


# ---------------------------------------------------------------------------------------------
# Sign-in check and daily scan limit (added 2026-12-07, before the 2026-12-12 launch)
#
# The routes that start paid work (uploads, stitching, replay, share-link creation) need a Firebase
# ID token from the app: `Authorization: Bearer <token>`. Guests (no Firebase account) cannot scan.
#   BORING360_AUTH_MODE   off      - no check (local runs; the default)
#                         optional - check a token when one is sent, log callers without one
#                         required - reject calls without a valid token (401)
#   BORING360_FIREBASE_PROJECT_ID  Firebase project the tokens must come from (boring-360)
#   BORING360_DAILY_SCAN_LIMIT     scans per user per IST day; 0 = no limit. Kept at 0 during
#                                  employee testing; set to 10 after launch.
# ---------------------------------------------------------------------------------------------
AUTH_MODE = os.environ.get("BORING360_AUTH_MODE", "off").strip().lower()
FIREBASE_PROJECT_ID = os.environ.get("BORING360_FIREBASE_PROJECT_ID", "").strip()
DAILY_SCAN_LIMIT = max(0, int(os.environ.get("BORING360_DAILY_SCAN_LIMIT", "0") or 0))
_IST_OFFSET_SEC = 5 * 3600 + 30 * 60
_AUTH_PROTECTED_ENDPOINTS = {
    "stitch",
    "session_start",
    "session_upload_frame",
    "session_start_stitch",
    "replay_job",
    "create_share",
}
_TOKEN_CACHE: dict[str, tuple[float, str]] = {}  # token -> (expires_at, uid); saves a cert fetch per frame
_TOKEN_CACHE_LOCK = threading.Lock()
_LOCAL_SCAN_COUNTS: dict[str, int] = {}  # local runs only; on Modal the counts live in the jobs Dict
_GOOGLE_AUTH_REQUEST: Any = None


def _verify_firebase_token(token: str) -> str | None:
    """Return the Firebase uid for a valid ID token of FIREBASE_PROJECT_ID, else None."""
    now = time.time()
    with _TOKEN_CACHE_LOCK:
        hit = _TOKEN_CACHE.get(token)
        if hit and hit[0] > now:
            return hit[1]
    global _GOOGLE_AUTH_REQUEST
    try:
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token

        if _GOOGLE_AUTH_REQUEST is None:
            _GOOGLE_AUTH_REQUEST = google_requests.Request()
        claims = google_id_token.verify_firebase_token(
            token, _GOOGLE_AUTH_REQUEST, audience=FIREBASE_PROJECT_ID, clock_skew_in_seconds=30
        )
    except Exception as exc:
        logger.info("Rejected Firebase token: %s", exc)
        return None
    if not claims or claims.get("iss") != f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}":
        return None
    uid = str(claims.get("sub") or claims.get("user_id") or "")
    if not uid:
        return None
    if (claims.get("firebase") or {}).get("sign_in_provider") == "anonymous":
        return None  # guests must sign in with Google or email to scan
    with _TOKEN_CACHE_LOCK:
        if len(_TOKEN_CACHE) > 5000:
            _TOKEN_CACHE.clear()
        _TOKEN_CACHE[token] = (min(float(claims.get("exp", now + 300)), now + 3000), uid)
    return uid


@app.before_request
def _require_sign_in():
    request.environ["boring360.uid"] = None
    if AUTH_MODE == "off" or request.method != "POST" or request.endpoint not in _AUTH_PROTECTED_ENDPOINTS:
        return None
    header = request.headers.get("Authorization", "")
    token = header[7:].strip() if header[:7].lower() == "bearer " else ""
    uid = _verify_firebase_token(token) if token and FIREBASE_PROJECT_ID else None
    if uid:
        request.environ["boring360.uid"] = uid
        return None
    if AUTH_MODE == "required":
        return (
            jsonify({"error": "Please sign in to scan. Your session may have expired; sign in again.", "code": "auth_required"}),
            401,
        )
    logger.info("Unauthenticated %s %s (auth mode %s)", request.method, request.path, AUTH_MODE)
    return None


def _scan_quota_key(uid: str) -> str:
    return "quota:" + uid + ":" + time.strftime("%Y-%m-%d", time.gmtime(time.time() + _IST_OFFSET_SEC))


def _scans_used_today(uid: str) -> int:
    key = _scan_quota_key(uid)
    try:
        if _MODAL_JOBS_DICT is not None:
            return int(_MODAL_JOBS_DICT.get(key, 0) or 0)
        with _TOKEN_CACHE_LOCK:
            return int(_LOCAL_SCAN_COUNTS.get(key, 0))
    except Exception as exc:
        logger.warning("Scan quota read failed for %s: %s", uid, exc)
        return 0


def _scan_quota_block() -> Any:
    """A 403 response when the signed-in caller used up today's scans, else None."""
    uid = request.environ.get("boring360.uid")
    if not uid or DAILY_SCAN_LIMIT <= 0:
        return None
    if _scans_used_today(uid) < DAILY_SCAN_LIMIT:
        return None
    return (
        jsonify(
            {
                "error": f"You have used all {DAILY_SCAN_LIMIT} scans for today. You can scan again tomorrow.",
                "code": "daily_limit",
            }
        ),
        403,
    )


def _count_scan() -> None:
    """Count one started scan for the signed-in caller (int values are skipped by the queue scan)."""
    uid = request.environ.get("boring360.uid")
    if not uid:
        return
    key = _scan_quota_key(uid)
    used = _scans_used_today(uid) + 1
    try:
        if _MODAL_JOBS_DICT is not None:
            _MODAL_JOBS_DICT[key] = used
        else:
            with _TOKEN_CACHE_LOCK:
                _LOCAL_SCAN_COUNTS[key] = used
    except Exception as exc:
        logger.warning("Scan quota write failed for %s: %s", uid, exc)
    logger.info("Scan %d today for user %s (limit %s)", used, uid, DAILY_SCAN_LIMIT or "off")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


def _importlib_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


@app.route("/health", methods=["GET"])
def health():
    tools = ["pto_gen", "cpfind", "cpclean", "autooptimiser", "pano_modify", "nona", "enblend"]
    hugin_tools = {t: os.path.isfile(resolve_hugin_tool(t)) for t in tools}
    ai_status = ENHANCER.status()
    return jsonify(
        {
            "status": "ok",
            "hugin_ready": all(hugin_tools.values()),
            "hugin_tools": hugin_tools,
            "opencv_version": cv2.__version__,
            "object_segmentation_ready": _importlib_available("ultralytics"),
            "lama_seam_healing_ready": _importlib_available("simple_lama_inpainting"),
            **ai_status,
            "pipeline_version": "v2-lightglue-multiband",
            "lightglue_local": _importlib_available("lightglue"),
            "gpu_worker": GPU_KIND if _GPU_WORKER is not None else None,
            "default_resolution": OUTPUT_RESOLUTION_PRESETS[DEFAULT_OUTPUT_RESOLUTION],
        }
    )


VIEWER_PREVIEW_MAX_WIDTH = 2048
VIEWER_PREVIEW_JPEG_QUALITY = 88


def write_viewer_preview(output_path: Path, job_id: str) -> dict[str, Any]:
    """Write `view_<job_id>.jpg` (<= 2048 px wide) next to the output; return its result fields."""
    bgr = cv2.imread(str(output_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return {}
    h, w = bgr.shape[:2]
    if w <= VIEWER_PREVIEW_MAX_WIDTH:
        return {}  # already viewer-sized: the app shows the original
    new_w = VIEWER_PREVIEW_MAX_WIDTH
    new_h = max(1, round(h * new_w / w))
    small = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    preview_name = f"view_{job_id}.jpg"
    preview_path = output_path.parent / preview_name
    tmp_path = output_path.parent / f"view_{job_id}.tmp.jpg"
    ok = cv2.imwrite(
        str(tmp_path),
        small,
        [int(cv2.IMWRITE_JPEG_QUALITY), VIEWER_PREVIEW_JPEG_QUALITY, int(cv2.IMWRITE_JPEG_OPTIMIZE), 1],
    )
    if not ok:
        tmp_path.unlink(missing_ok=True)
        return {}
    os.replace(tmp_path, preview_path)
    return {
        "preview_url": f"/outputs/{preview_name}",
        "preview_width": new_w,
        "preview_height": new_h,
        "preview_bytes": int(preview_path.stat().st_size),
    }


@app.route("/outputs/<path:filename>", methods=["GET"])
def serve_output(filename: str):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    target_path = (OUTPUT_ROOT / filename).resolve()
    try:
        target_path.relative_to(OUTPUT_ROOT.resolve())
    except ValueError:
        return jsonify({"error": "Invalid output filename."}), 400
    expected_bytes: int | None = None
    m = re.fullmatch(r"pano_([0-9a-f]{12})\.jpg", filename)
    if m:
        job = _load_job_snapshot(m.group(1))
        if job and job.get("status") == "completed":
            raw = job.get("output_bytes") or (job.get("result") or {}).get("output_bytes")
            expected_bytes = int(raw) if raw else None
    stale = expected_bytes is not None and (
        not target_path.is_file() or target_path.stat().st_size != expected_bytes
    )
    if not target_path.is_file() or stale:
        _reload_modal_storage()
    if not target_path.is_file():
        return jsonify({"error": "Panorama output not found."}), 404
    if expected_bytes is not None and target_path.stat().st_size != expected_bytes:
        # Still the stale copy after a reload: ask the client to retry rather than serve it.
        resp = jsonify({"error": "Panorama is still syncing; retry shortly."})
        resp.headers["Retry-After"] = "2"
        return resp, 503
    resp = send_from_directory(str(OUTPUT_ROOT), filename)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/result/<job_id>", methods=["GET"])
def stitch_result(job_id: str):
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        return jsonify({"error": "Invalid job ID."}), 400

    job = _load_job_snapshot(job_id)
    if job is not None:
        status = job.get("status")
        if status in {"queued", "stitching", "enhancing"}:
            return jsonify(job), 202
        if status == "failed":
            return jsonify({"error": job.get("error") or "Stitching failed.", "job_id": job_id}), 422
        if request.args.get("format") == "json":
            return jsonify(job.get("result") or job), 200

    filename = f"pano_{job_id}.jpg"
    if job and isinstance(job.get("filename"), str) and job["filename"].strip():
        filename = Path(job["filename"]).name

    target_path = OUTPUT_ROOT / filename
    if not target_path.is_file():
        _reload_modal_storage()
    if not target_path.is_file():
        return jsonify({"error": "Panorama result not found or expired.", "job_id": job_id}), 404

    return send_from_directory(str(OUTPUT_ROOT), filename, mimetype="image/jpeg")


def _run_stitch_job(
    job_id: str,
    job_dir: Path,
    saved_names: list[str],
    saved_paths: list[Path],
    estimated_hfovs: list[float],
    frame_priors: list[tuple[float, float, float] | None],
    output_filename: str,
    output_path: Path,
    ai_quality: str = "4k",
    resolution: str | None = None,
    options: dict[str, Any] | None = None,
) -> None:
    timer = StageTimer()
    pipeline_stats: dict[str, Any] = {}
    options = dict(options or {})
    if options:
        pipeline_stats["options"] = options
    try:
        # Durable workers may be retried after a crash: never redo a finished job, and only use
        # frames still on disk (pruned frames from an earlier attempt are already deleted).
        existing = _load_job_snapshot(job_id) or {}
        if existing.get("status") == "completed":
            logger.info("Job %s already completed; skipping duplicate run.", job_id)
            return
        present = [i for i, p in enumerate(saved_paths) if Path(p).is_file()]
        if len(present) < len(saved_paths):
            saved_names = [saved_names[i] for i in present]
            saved_paths = [saved_paths[i] for i in present]
            estimated_hfovs = [estimated_hfovs[i] for i in present]
            frame_priors = [frame_priors[i] for i in present]
        if len(saved_paths) < 2:
            raise RuntimeError("Fewer than 2 uploaded frames are available for this job.")

        if KEEP_JOB_INPUTS and not options.get("replay_of"):
            _archive_job_inputs(job_id, saved_names, saved_paths, estimated_hfovs, frame_priors, ai_quality, resolution)

        _update_stitch_job(
            job_id,
            status="stitching",
            progress=12,
            stage_label="Checking frame sharpness & overlap...",
        )

        # 0. Frame quality & duplicate pre-filter
        with timer.stage("prefilter"):
            try:
                kept, prefilter_report = prefilter_frames(saved_paths, estimated_hfovs, frame_priors)
            except Exception as exc:
                logger.warning("Job %s pre-filter skipped (%s).", job_id, exc)
                kept, prefilter_report = list(range(len(saved_paths))), {"error": str(exc)}
        pipeline_stats["prefilter"] = prefilter_report
        if len(kept) < len(saved_paths):
            for idx, path in enumerate(saved_paths):
                if idx not in kept:
                    path.unlink(missing_ok=True)
            saved_names = [saved_names[i] for i in kept]
            saved_paths = [saved_paths[i] for i in kept]
            estimated_hfovs = [estimated_hfovs[i] for i in kept]
            frame_priors = [frame_priors[i] for i in kept]

        _update_stitch_job(
            job_id,
            status="stitching",
            progress=18,
            stage_label="Initializing 360° sphere...",
        )

        engine = "hugin"
        hugin_error = None
        ai_error = None
        res_key = normalize_output_resolution(resolution if resolution is not None else ai_quality)
        if res_key == "8k":
            default_engine = "ai"
        elif res_key == "4k":
            default_engine = STITCH_ENGINE_4K_DEFAULT
        else:
            default_engine = STITCH_ENGINE_DEFAULT
        requested_engine = str(options.get("engine") or default_engine).strip().lower()
        # 2.5K: render the sphere natively at 2560x1280 on CPU (frames carry far more angular
        # detail than that), so the job's only GPU call is feature matching. 4K keeps the 2048px
        # canvas + FP16 RealESRGAN x2 on the GPU worker. 8K is always native (no 8K upscaler).
        if res_key == "8k":
            native_output = True
        elif res_key == "4k":
            native_output = bool(options.get("native_4k", NATIVE_4K_OUTPUT))
        else:
            native_output = NATIVE_2K_OUTPUT
        canvas_cap_w = OUTPUT_RESOLUTION_PRESETS[res_key][0] if native_output else MAX_OUTPUT_CANVAS_WIDTH

        # In-house engine (ai_stitcher/): ALIKED+LightGlue, LoFTR fallback, pure cv2.detail
        # composition, no YOLO / person detection. Opt-in; any failure falls through to Hugin.
        if requested_engine == "ai":
            _update_stitch_job(job_id, status="stitching", progress=28, stage_label="Matching features across frames...")
            try:
                import ai_stitcher

                ai_stitcher.configure_inpainter(_lama_inpaint_crop)
                width, height, haov, vaov, is_full_360, ai_healing_stats = ai_stitcher.stitch(
                    saved_paths,
                    estimated_hfovs,
                    frame_priors,
                    output_path,
                    out_w=canvas_cap_w,
                    timer=timer,
                    stats=pipeline_stats.setdefault("ai_stitcher", {}),
                )
                engine = "ai"
            except Exception as exc:
                ai_error = str(exc)
                logger.warning("Job %s ai_stitcher failed (%s). Falling back to Hugin.", job_id, ai_error)
                output_path.unlink(missing_ok=True)

        if engine != "ai":
            try:
                width, height, haov, vaov, is_full_360, ai_healing_stats = stitch_with_hugin(
                    saved_names,
                    estimated_hfovs,
                    frame_priors,
                    job_dir,
                    output_path,
                    on_stage_update=lambda lbl, pct: _update_stitch_job(
                        job_id,
                        status="stitching",
                        progress=pct,
                        stage_label=lbl,
                    ),
                    timer=timer,
                    pipeline_stats=pipeline_stats,
                    canvas_cap_w=canvas_cap_w,
                    native_canvas=native_output,
                    seam_cost=str(options.get("seam_cost") or SEAM_COST_DEFAULT),
                    seam_work_width=options.get("seam_work_width"),
                    blender=str(options.get("blender") or "opencv"),
                    nona_interp=options.get("nona_interp"),
                )
            except Exception as exc:
                hugin_error = str(exc)
                logger.warning("Job %s Hugin pipeline failed (%s). Falling back to OpenCV.", job_id, hugin_error)
                if output_path.exists():
                    output_path.unlink(missing_ok=True)
                engine = "opencv"
                _update_stitch_job(
                    job_id,
                    status="stitching",
                    progress=45,
                    stage_label="Aligning floor & furniture edges...",
                )
                with timer.stage("opencv_fallback_stitch"):
                    width, height, haov, vaov, is_full_360, ai_healing_stats = stitch_with_opencv(
                        saved_paths, output_path
                    )

        width, height, haov, vaov = pad_equirectangular_canvas(
            output_path,
            is_full_360=is_full_360,
            haov=haov,
            vaov=vaov,
        )

        _update_stitch_job(
            job_id,
            status="enhancing",
            progress=80,
            stage_label={"4k": "Enhancing 4K resolution...", "8k": "Enhancing 8K resolution..."}.get(
                res_key, "Enhancing 2.5K resolution..."
            ),
        )
        with timer.stage("super_resolution" if not native_output else "detail_pass"):
            width, height, ai_enhanced, ai_meta = apply_post_stitch_enhancement(
                output_path,
                is_full_360=is_full_360,
                width=width,
                height=height,
                ai_quality=ai_quality,
                resolution=res_key,
                timer=timer,
                # 8K never takes the RealESRGAN path, even after an OpenCV fallback stitch
                native_output=(native_output and engine in ("hugin", "ai")) or res_key == "8k",
            )

        if NADIR_LOGO_ENABLED and options.get("nadir_logo", True):
            with timer.stage("nadir_logo"):
                try:
                    pipeline_stats["nadir_logo"] = apply_nadir_patch(output_path, is_full_360, vaov)
                except Exception as exc:
                    logger.warning("Job %s nadir logo failed (%s).", job_id, exc)
                    pipeline_stats["nadir_logo"] = {"error": str(exc)}

        with timer.stage("gpano_xmp"):
            try:
                gpano = inject_gpano_xmp(output_path, width, height, haov, vaov, is_full_360)
                pipeline_stats["gpano_xmp"] = gpano
            except Exception as exc:
                logger.warning("Job %s GPano XMP injection failed (%s).", job_id, exc)
                pipeline_stats["gpano_xmp"] = {"error": str(exc)}

        # Small viewing copy (<= 2048 px wide) for the app's 360 viewer, which never shows more than
        # 2048 px anyway: ~4x less to download than the 2.5K/4K original, so the viewer opens fast on
        # slow mobile data. The original stays the file for Save / Share. Added 2026-12-07.
        preview_info: dict[str, Any] = {}
        with timer.stage("viewer_preview"):
            try:
                preview_info = write_viewer_preview(output_path, job_id)
            except Exception as exc:
                logger.warning("Job %s viewer preview failed (%s).", job_id, exc)

        _update_stitch_job(
            job_id,
            status="enhancing",
            progress=94,
            stage_label="Finalizing 360° sphere...",
        )

        healing_models: list[str] = []
        if ai_healing_stats.get("regions_healed", 0) > 0:
            healing_models.append("LaMa")
        if ai_enhanced:
            healing_models.append("RealESRGAN")
        ai_healing_summary = {
            "regions_healed": ai_healing_stats.get("regions_healed", 0),
            "repaired_area_pct": ai_healing_stats.get("repaired_area_pct", 0.0),
            "models": healing_models,
        }

        result_payload: dict[str, Any] = {
            "job_id": job_id,
            "engine": engine,
            "output_url": f"/outputs/{output_filename}",
            "filename": output_filename,
            "width": width,
            "height": height,
            "haov": haov,
            "vaov": vaov,
            "is_full_360": is_full_360,
            "ai_enhanced": ai_enhanced,
            "ai_model": AI_MODEL_NAME,
            "ai_quality": ai_quality,
            "ai_healing": ai_healing_summary,
            **ai_meta,
            "pipeline_version": "v2-lightglue-multiband",
            "pipeline": pipeline_stats,
            **preview_info,
        }
        if hugin_error:
            result_payload["fallback_reason"] = hugin_error
        if ai_error:
            result_payload["ai_engine_fallback_reason"] = ai_error
        result_payload["telemetry"] = {
            "stages_ms": dict(timer.stages_ms),
            "total_ms": timer.total_ms(),
            "cost": estimate_job_cost(timer),
        }
        logger.info("Job %s telemetry: %s", job_id, json.dumps(result_payload["telemetry"]))
        # Lets /outputs detect a stale copy: an earlier mid-pipeline volume commit can leave a web
        # replica holding the pre-upscale 2048px file, which it would otherwise keep serving.
        try:
            result_payload["output_bytes"] = int(output_path.stat().st_size)
        except OSError:
            pass

        done_ts = time.time()
        _commit_modal_storage()
        _update_stitch_job(
            job_id,
            status="completed",
            progress=100,
            stage_label="Ready",
            result=result_payload,
            expires_at=done_ts + STITCH_JOB_TTL_SEC,
            **{k: v for k, v in result_payload.items() if k != "job_id"},
        )
    except Exception as exc:
        logger.exception("Job %s failed across all engines.", job_id)
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        fail_ts = time.time()
        _update_stitch_job(
            job_id,
            status="failed",
            progress=100,
            stage_label="Stitching failed",
            error=f"Stitching failed: {exc}",
            expires_at=fail_ts + STITCH_JOB_TTL_SEC,
        )
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


@app.route("/stitch", methods=["POST"])
def stitch():
    quota_block = _scan_quota_block()
    if quota_block is not None:
        return quota_block
    files = request.files.getlist("images")
    valid_files = [f for f in files if f and f.filename and is_allowed_file(f.filename)]

    if len(valid_files) < 2:
        return (
            jsonify({"error": "Please upload at least 2 valid image files (JPG, PNG, TIFF, WebP)."}),
            400,
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = UPLOAD_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    output_filename = f"pano_{job_id}.jpg"
    output_path = OUTPUT_ROOT / output_filename

    saved_names: list[str] = []
    saved_paths: list[Path] = []
    estimated_hfovs: list[float] = []
    original_names: list[str] = []
    raw_names: list[str] = []

    try:
        for idx, file_storage in enumerate(valid_files):
            raw_filename = (file_storage.filename or "").strip() or f"image_{idx}.jpg"
            original_name = secure_filename(raw_filename) or f"image_{idx}.jpg"
            ext = Path(original_name).suffix.lower() or ".jpg"
            raw_path = job_dir / f"raw_{idx:03d}{ext}"
            file_storage.save(str(raw_path))

            norm_name = f"img_{idx:03d}.jpg"
            norm_path = job_dir / norm_name
            hfov = prepare_input_image(raw_path, norm_path)
            raw_path.unlink(missing_ok=True)

            raw_names.append(raw_filename)
            original_names.append(original_name)
            saved_names.append(norm_name)
            saved_paths.append(norm_path)
            estimated_hfovs.append(hfov)

        raw_poses = request.form.get("poses") or request.form.get("angles")
        frame_priors = parse_poses_form_priors(raw_poses, original_names, raw_names)
        ai_quality = "2k" if (request.form.get("ai_quality") or "").strip().lower() == "2k" else "4k"
        # Explicit `resolution` wins, then an explicit legacy `ai_quality`; default is 2.5K.
        raw_resolution = request.form.get("resolution") or request.form.get("ai_quality")
        resolution = normalize_output_resolution(raw_resolution)

        initial_label = "Preparing cloud studio..."
        now = time.time()
        _create_stitch_job(
            job_id,
            {
                "job_id": job_id,
                "status": "queued",
                "progress": 5,
                "stage_label": initial_label,
                "frame_count": len(saved_paths),
                "stitch_mode": request.form.get("stitch_mode") or "auto",
                "ai_quality": ai_quality,
                "created_at": now,
                "updated_at": now,
            },
        )
        _commit_modal_storage()

        _launch_stitch_job(
            (
                job_id,
                job_dir,
                saved_names,
                saved_paths,
                estimated_hfovs,
                frame_priors,
                output_filename,
                output_path,
                ai_quality,
                resolution,
            )
        )
        _count_scan()

        return (
            jsonify(
                {
                    "job_id": job_id,
                    "status": "queued",
                    "progress": 5,
                    "stage_label": initial_label,
                }
            ),
            202,
        )
    except Exception as exc:
        logger.exception("Job %s upload preparation failed.", job_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        return (
            jsonify(
                {
                    "error": f"Failed to queue stitch job: {exc}",
                    "job_id": job_id,
                }
            ),
            422,
        )


def _sanitize_session_id(raw_id: str) -> str | None:
    if not raw_id or not _SESSION_ID_RE.fullmatch(raw_id):
        return None
    return raw_id


def _parse_optional_float(raw_value: Any) -> float | None:
    if raw_value is None or raw_value == "":
        return None
    try:
        parsed = float(raw_value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _cleanup_expired_sessions(max_age_sec: float = SESSION_RETENTION_SEC) -> None:
    now = time.time()
    try:
        for entry in SESSION_ROOT.iterdir():
            if not entry.is_dir():
                continue
            try:
                mtime = entry.stat().st_mtime
                if now - mtime > max_age_sec:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


@app.route("/session/start", methods=["POST"])
def session_start():
    _cleanup_expired_sessions()
    payload = request.get_json(silent=True) or {}
    session_id = uuid.uuid4().hex[:16]
    session_dir = SESSION_ROOT / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    raw_quality = (payload.get("ai_quality") or request.form.get("ai_quality") or "").strip().lower()
    ai_quality = "2k" if raw_quality == "2k" else "4k"
    stitch_mode = (payload.get("stitch_mode") or request.form.get("stitch_mode") or "auto").strip() or "auto"
    total_frames = payload.get("total_frames") or request.form.get("total_frames")

    meta = {
        "session_id": session_id,
        "created_at": time.time(),
        "ai_quality": ai_quality,
        "stitch_mode": stitch_mode,
        "total_frames": int(total_frames) if str(total_frames or "").isdigit() else None,
    }
    (session_dir / "session_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _commit_modal_storage()
    logger.info("Started upload session %s (ai_quality=%s)", session_id, ai_quality)
    return jsonify({"ok": True, "session_id": session_id, "ai_quality": ai_quality}), 200


@app.route("/session/<session_id>/frame", methods=["POST"])
def session_upload_frame(session_id: str):
    safe_id = _sanitize_session_id(session_id)
    if safe_id is None:
        return jsonify({"error": "Invalid session ID."}), 400

    session_dir = SESSION_ROOT / safe_id
    if not session_dir.is_dir():
        _reload_modal_storage()
    if not session_dir.is_dir():
        return jsonify({"error": "Upload session not found or expired."}), 404

    file_storage = request.files.get("file") or request.files.get("image")
    if file_storage is None:
        return jsonify({"error": "No image file provided."}), 400

    filename = secure_filename(file_storage.filename or "") or "frame.jpg"
    if not is_allowed_file(filename):
        return jsonify({"error": "Unsupported frame file format."}), 400

    raw_index = request.form.get("index")
    try:
        frame_index = int(raw_index) if raw_index is not None else -1
    except (TypeError, ValueError):
        frame_index = -1
    if frame_index < 0 or frame_index >= 200:
        return jsonify({"error": "Invalid or missing frame index."}), 400

    ext = Path(filename).suffix.lower() or ".jpg"
    unique_suffix = uuid.uuid4().hex[:6]
    raw_path = session_dir / f"raw_{frame_index:03d}_{unique_suffix}{ext}"
    tmp_norm_path = session_dir / f"tmp_{frame_index:03d}_{unique_suffix}.jpg"
    final_norm_path = session_dir / f"frame_{frame_index:03d}.jpg"
    meta_path = session_dir / f"frame_{frame_index:03d}.json"

    try:
        file_storage.save(str(raw_path))
        hfov = prepare_input_image(raw_path, tmp_norm_path)
        os.replace(tmp_norm_path, final_norm_path)
        # The mobile app re-encodes frames before upload (EXIF lost), so it sends the capture's
        # EXIF focal length as form fields; without it the HFOV is the 65 deg default.
        hfov_source = "server_estimate"  # file EXIF if present, else the 65 deg default
        focal_35 = _parse_optional_float(request.form.get("focal_35mm"))
        focal_mm = _parse_optional_float(request.form.get("focal_mm"))
        if focal_35 is not None and 8.0 <= focal_35 <= 300.0:
            with Image.open(final_norm_path) as norm_img:
                hfov = hfov_from_focal35(focal_35, *norm_img.size)
            hfov_source = "app_exif"

        frame_meta = {
            "index": frame_index,
            "target_id": request.form.get("target_id") or None,
            "yaw": _parse_optional_float(request.form.get("yaw")),
            "pitch": _parse_optional_float(request.form.get("pitch")),
            "roll": _parse_optional_float(request.form.get("roll")),
            "hfov": float(hfov),
            "hfov_source": hfov_source,
            "focal_35mm": focal_35,
            "focal_mm": focal_mm,
            "saved_at": time.time(),
        }
        tmp_meta_path = session_dir / f"tmp_meta_{frame_index:03d}_{unique_suffix}.json"
        tmp_meta_path.write_text(json.dumps(frame_meta), encoding="utf-8")
        os.replace(tmp_meta_path, meta_path)
    except Exception as exc:
        logger.exception("Session %s frame %d upload failed.", safe_id, frame_index)
        return jsonify({"error": f"Failed to save frame {frame_index}: {exc}"}), 422
    finally:
        raw_path.unlink(missing_ok=True)
        tmp_norm_path.unlink(missing_ok=True)

    _commit_modal_storage()
    return (
        jsonify(
            {
                "ok": True,
                "session_id": safe_id,
                "index": frame_index,
                "hfov": round(float(hfov), 2),
            }
        ),
        200,
    )


@app.route("/session/<session_id>/stitch", methods=["POST"])
def session_start_stitch(session_id: str):
    safe_id = _sanitize_session_id(session_id)
    if safe_id is None:
        return jsonify({"error": "Invalid session ID."}), 400
    quota_block = _scan_quota_block()
    if quota_block is not None:
        return quota_block

    session_dir = SESSION_ROOT / safe_id
    if not session_dir.is_dir():
        _reload_modal_storage()
    if not session_dir.is_dir():
        return jsonify({"error": "Upload session not found or expired."}), 404

    indexed_frames: list[tuple[int, Path]] = []
    for path in session_dir.iterdir():
        if not path.is_file():
            continue
        match = re.fullmatch(r"frame_(\d{3})\.jpg", path.name)
        if match:
            indexed_frames.append((int(match.group(1)), path))
    indexed_frames.sort(key=lambda item: item[0])

    if len(indexed_frames) < 2:
        return (
            jsonify(
                {
                    "error": f"At least 2 uploaded frames are required to stitch (received {len(indexed_frames)})."
                }
            ),
            400,
        )

    session_meta: dict[str, Any] = {}
    session_meta_path = session_dir / "session_meta.json"
    if session_meta_path.is_file():
        try:
            session_meta = json.loads(session_meta_path.read_text(encoding="utf-8"))
        except Exception:
            session_meta = {}

    payload = request.get_json(silent=True) or {}
    raw_quality = (
        payload.get("ai_quality")
        or request.form.get("ai_quality")
        or session_meta.get("ai_quality")
        or ""
    )
    ai_quality = "2k" if str(raw_quality).strip().lower() == "2k" else "4k"
    raw_resolution = (
        payload.get("resolution")
        or request.form.get("resolution")
        or session_meta.get("resolution")
        or raw_quality
    )
    resolution = normalize_output_resolution(raw_resolution)
    stitch_mode = (
        payload.get("stitch_mode")
        or request.form.get("stitch_mode")
        or session_meta.get("stitch_mode")
        or "auto"
    )

    job_id = uuid.uuid4().hex[:12]
    job_dir = UPLOAD_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    output_filename = f"pano_{job_id}.jpg"
    output_path = OUTPUT_ROOT / output_filename

    saved_names: list[str] = []
    saved_paths: list[Path] = []
    estimated_hfovs: list[float] = []
    frame_priors: list[tuple[float, float, float] | None] = []
    match_keys: list[str] = []
    lens_sources: list[str] = []
    lens_f35: list[float] = []
    lens_fmm: list[float] = []

    raw_poses = (
        payload.get("poses")
        or request.form.get("poses")
        or payload.get("angles")
        or request.form.get("angles")
    )

    try:
        for seq_idx, (frame_idx, src_path) in enumerate(indexed_frames):
            norm_name = f"img_{seq_idx:03d}.jpg"
            dest_path = job_dir / norm_name
            shutil.copy2(src_path, dest_path)

            hfov = 60.0
            prior: tuple[float, float, float] | None = None
            target_key = src_path.name
            meta_path = session_dir / f"frame_{frame_idx:03d}.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    hfov_val = _parse_optional_float(meta.get("hfov"))
                    if hfov_val is not None and 20.0 <= hfov_val <= 140.0:
                        hfov = hfov_val
                    lens_sources.append(str(meta.get("hfov_source") or "unknown"))
                    for key, bucket in (("focal_35mm", lens_f35), ("focal_mm", lens_fmm)):
                        val = _parse_optional_float(meta.get(key))
                        if val is not None:
                            bucket.append(val)
                    target_id = meta.get("target_id")
                    if isinstance(target_id, str) and target_id.strip():
                        target_key = f"sphere_{target_id.strip()}.jpg"
                    yaw_val = _parse_optional_float(meta.get("yaw"))
                    pitch_val = _parse_optional_float(meta.get("pitch"))
                    roll_val = _parse_optional_float(meta.get("roll"))
                    if yaw_val is not None and pitch_val is not None:
                        prior = (
                            _wrap_angle_deg(yaw_val),
                            max(-90.0, min(90.0, pitch_val)),
                            _wrap_angle_deg(roll_val if roll_val is not None else 0.0),
                        )
                except Exception:
                    pass

            saved_names.append(norm_name)
            saved_paths.append(dest_path)
            estimated_hfovs.append(hfov)
            frame_priors.append(prior)
            match_keys.append(target_key)

        if raw_poses is not None:
            pose_priors = parse_poses_form_priors(raw_poses, match_keys)
            for idx, pose_prior in enumerate(pose_priors):
                if pose_prior is not None and frame_priors[idx] is None:
                    frame_priors[idx] = pose_prior

        shutil.rmtree(session_dir, ignore_errors=True)

        initial_label = "Preparing cloud studio..."
        now = time.time()
        _create_stitch_job(
            job_id,
            {
                "job_id": job_id,
                "status": "queued",
                "progress": 5,
                "stage_label": initial_label,
                "frame_count": len(saved_paths),
                "stitch_mode": str(stitch_mode or "auto"),
                "ai_quality": ai_quality,
                "created_at": now,
                "updated_at": now,
                "lens": {
                    "hfov_median": round(statistics.median(estimated_hfovs), 1) if estimated_hfovs else None,
                    "sources": {s: lens_sources.count(s) for s in sorted(set(lens_sources))},
                    "focal_35mm_median": round(statistics.median(lens_f35), 2) if lens_f35 else None,
                    "focal_mm_median": round(statistics.median(lens_fmm), 3) if lens_fmm else None,
                },
            },
        )
        _commit_modal_storage()

        _launch_stitch_job(
            (
                job_id,
                job_dir,
                saved_names,
                saved_paths,
                estimated_hfovs,
                frame_priors,
                output_filename,
                output_path,
                ai_quality,
                resolution,
            )
        )
        _count_scan()

        return (
            jsonify(
                {
                    "job_id": job_id,
                    "session_id": safe_id,
                    "status": "queued",
                    "progress": 5,
                    "stage_label": initial_label,
                    "frame_count": len(saved_paths),
                }
            ),
            202,
        )
    except Exception as exc:
        logger.exception("Session %s stitch preparation failed.", safe_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        if output_path.exists():
            output_path.unlink(missing_ok=True)
        return jsonify({"error": f"Failed to queue stitch job: {exc}", "job_id": job_id}), 422


@app.route("/replay/<source_job_id>", methods=["POST"])
def replay_job(source_job_id: str):
    """
    Staging only (BORING360_KEEP_INPUTS=1, BORING360_REPLAY on): re-run an archived capture
    through the current pipeline. JSON body may override `resolution`, `ai_quality` and `seam_cost`.
    """
    if not (KEEP_JOB_INPUTS and REPLAY_ENABLED):
        return jsonify({"error": "Replay is disabled on this deployment."}), 404
    if not _JOB_ID_RE.fullmatch(source_job_id or ""):
        return jsonify({"error": "Invalid job ID."}), 400
    src = _input_archive_root() / source_job_id
    if not (src / "inputs.json").is_file():
        _reload_modal_storage()
    if not (src / "inputs.json").is_file():
        return jsonify({"error": "No archived inputs for that job."}), 404

    meta = json.loads((src / "inputs.json").read_text(encoding="utf-8"))
    body = request.get_json(silent=True) or {}
    ai_quality = str(body.get("ai_quality") or meta.get("ai_quality") or "2k")
    raw_res = body.get("resolution") or meta.get("resolution") or ai_quality
    resolution = normalize_output_resolution(raw_res)
    options: dict[str, Any] = {"replay_of": source_job_id}
    if body.get("seam_cost") in {"color", "color_grad"}:
        options["seam_cost"] = body["seam_cost"]
    if "seam_work_width" in body:
        try:
            sww = int(body["seam_work_width"])
        except (TypeError, ValueError):
            return jsonify({"error": "seam_work_width must be an integer (0 = full resolution)."}), 400
        if sww != 0 and not 320 <= sww <= 8192:
            return jsonify({"error": "seam_work_width must be 0 or between 320 and 8192."}), 400
        options["seam_work_width"] = sww
    if body.get("blender") in {"opencv", "enblend"}:
        options["blender"] = body["blender"]
    if body.get("nona_interp") in {0, 1, 2, 3, 4, 7}:
        options["nona_interp"] = int(body["nona_interp"])
    if isinstance(body.get("native_4k"), bool):
        options["native_4k"] = body["native_4k"]
    if body.get("engine") in {"hugin", "ai"}:
        options["engine"] = body["engine"]

    job_id = uuid.uuid4().hex[:12]
    job_dir = UPLOAD_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = list(meta["names"])
    paths = [job_dir / n for n in names]
    for n, p in zip(names, paths):
        shutil.copy2(src / n, p)
    priors = [tuple(p) if p else None for p in meta.get("priors", [None] * len(names))]
    output_filename = f"pano_{job_id}.jpg"
    output_path = OUTPUT_ROOT / output_filename
    now = time.time()
    _create_stitch_job(
        job_id,
        {
            "job_id": job_id,
            "status": "queued",
            "progress": 5,
            "stage_label": "Replaying archived capture...",
            "frame_count": len(names),
            "ai_quality": ai_quality,
            "replay_of": source_job_id,
            "created_at": now,
            "updated_at": now,
        },
    )
    _launch_stitch_job(
        (job_id, job_dir, names, paths, list(meta["hfovs"]), priors, output_filename, output_path, ai_quality, resolution, options)
    )
    return jsonify({"job_id": job_id, "replay_of": source_job_id, "status": "queued", "options": options}), 202


def _queue_snapshot(now: float) -> tuple[list[tuple[float, str]], int]:
    """(queued jobs as (created_at, job_id) oldest first, number of running jobs), cached a few
    seconds per web container so many polling clients cost one Dict scan."""
    with _QUEUE_CACHE_LOCK:
        if now - float(_QUEUE_CACHE["at"]) < _QUEUE_CACHE_SEC:
            return list(_QUEUE_CACHE["queued"]), int(_QUEUE_CACHE["running"])
    queued: list[tuple[float, str]] = []
    running = 0
    try:
        if _MODAL_JOBS_DICT is not None:
            entries = list(_MODAL_JOBS_DICT.items())
        else:
            with STITCH_JOBS_LOCK:
                entries = [(k, dict(v)) for k, v in STITCH_JOBS.items()]
    except Exception as exc:
        logger.warning("Queue snapshot skipped: %s", exc)
        return [], 0
    for key, data in entries:
        if not isinstance(data, dict):
            continue
        status = data.get("status")
        try:
            created = float(data.get("created_at") or 0)
            updated = float(data.get("updated_at") or created)
        except (TypeError, ValueError):
            continue
        # Abandoned records (a worker that died long ago) must not hold places in the line.
        if status == "queued" and now - created <= STITCH_QUEUE_STALE_SEC:
            queued.append((created, str(data.get("job_id") or key)))
        elif status in {"stitching", "enhancing"} and now - updated <= STITCH_JOB_STALE_SEC:
            running += 1
    queued.sort()
    with _QUEUE_CACHE_LOCK:
        _QUEUE_CACHE.update(at=now, queued=list(queued), running=running)
    return queued, running


def _queue_info(job: dict[str, Any], now: float) -> dict[str, Any] | None:
    """Place in line and estimated minutes for a queued job, or None when a worker slot is free
    (the job is just starting). Estimate assumes STITCH_SLOTS parallel jobs of typical length."""
    queued, running = _queue_snapshot(now)
    job_id = str(job.get("job_id") or "")
    try:
        created = float(job.get("created_at") or now)
    except (TypeError, ValueError):
        created = now
    ahead = sum(1 for c, jid in queued if jid != job_id and (c, jid) < (created, job_id))
    # Jobs that must finish before this one gets a worker.
    must_finish = running + ahead - STITCH_SLOTS + 1
    if must_finish <= 0:
        return None
    rounds_to_start = math.ceil(must_finish / STITCH_SLOTS)
    eta_sec = (rounds_to_start + 1) * STITCH_TYPICAL_JOB_SEC  # wait for a slot, then its own run
    eta_min = max(1, math.ceil(eta_sec / 60))
    return {"queue_position": ahead + 1, "queue_eta_sec": int(eta_sec), "queue_eta_min": eta_min}


def _recover_job_from_output(job_id: str) -> dict[str, Any] | None:
    """
    Rebuild a "completed" record for a job whose record is gone but whose panorama file is still
    on disk (outputs are never deleted), so the app can still open and save the scan.
    """
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        return None
    filename = f"pano_{job_id}.jpg"
    output_path = OUTPUT_ROOT / filename
    if not output_path.is_file():
        _reload_modal_storage()
    if not output_path.is_file():
        return None
    try:
        with Image.open(output_path) as img:
            width, height = img.size
    except Exception:
        return None
    is_full_360 = abs(width - 2 * height) <= 2
    result: dict[str, Any] = {
        "job_id": job_id,
        "engine": "unknown",
        "output_url": f"/outputs/{filename}",
        "filename": filename,
        "width": width,
        "height": height,
        "haov": 360.0 if is_full_360 else None,
        "vaov": 180.0 if is_full_360 else None,
        "is_full_360": is_full_360,
        "output_bytes": int(output_path.stat().st_size),
        "recovered": True,
    }
    preview_path = OUTPUT_ROOT / f"view_{job_id}.jpg"
    if not preview_path.is_file() and width > VIEWER_PREVIEW_MAX_WIDTH:
        try:  # scans made before viewing copies existed: make one now (~0.3 s)
            write_viewer_preview(output_path, job_id)
            _commit_modal_storage()
        except Exception as exc:
            logger.warning("Job %s recovery preview failed (%s).", job_id, exc)
    if preview_path.is_file():
        try:
            with Image.open(preview_path) as img:
                pw, ph = img.size
            result.update(
                preview_url=f"/outputs/view_{job_id}.jpg",
                preview_width=pw,
                preview_height=ph,
                preview_bytes=int(preview_path.stat().st_size),
            )
        except Exception:
            pass
    now = time.time()
    record = {
        **{k: v for k, v in result.items() if k != "job_id"},
        "job_id": job_id,
        "status": "completed",
        "progress": 100,
        "stage_label": "Ready",
        "result": result,
        "created_at": output_path.stat().st_mtime,
        "updated_at": now,
        "expires_at": now + STITCH_JOB_TTL_SEC,
    }
    _create_stitch_job(job_id, record)
    logger.info("Recovered job %s from its output file (%dx%d).", job_id, width, height)
    return record


@app.route("/status/<job_id>", methods=["GET"])
@app.route("/stitch/status/<job_id>", methods=["GET"])
def stitch_status(job_id: str):
    now = time.time()
    job = _load_job_snapshot(job_id)
    if job is not None and job.get("status") in {"completed", "failed"}:
        exp = float(job.get("expires_at", now + STITCH_JOB_TTL_SEC))
        if now >= exp:
            with STITCH_JOBS_LOCK:
                STITCH_JOBS.pop(job_id, None)
            if _MODAL_JOBS_DICT is not None:
                try:
                    _MODAL_JOBS_DICT.pop(job_id, None)
                except Exception:
                    pass
            job = None

    if job is None:
        job = _recover_job_from_output(job_id)
    if job is None:
        return jsonify({"error": "Stitch job not found or expired.", "job_id": job_id}), 404

    # A job that stopped reporting progress (its worker died and exhausted retries) must not
    # spin forever on the client: report it as failed once it is clearly stale.
    # A queued job sends no progress until a worker picks it up, so it gets the (longer) queue
    # limit counted from creation; a running job gets the no-progress limit.
    status_now = job.get("status")
    if status_now in {"queued", "stitching", "enhancing"}:
        if status_now == "queued":
            age = now - float(job.get("created_at") or job.get("updated_at") or now)
            limit = STITCH_QUEUE_STALE_SEC
            stale_error = "The cloud studio is very busy and could not start your scan; please retry."
        else:
            age = now - float(job.get("updated_at") or job.get("created_at") or now)
            limit = STITCH_JOB_STALE_SEC
            stale_error = "Stitching worker stopped responding; please retry."
        if age > limit:
            _update_stitch_job(
                job_id,
                status="failed",
                progress=100,
                stage_label="Stitching failed",
                error=stale_error,
                expires_at=now + STITCH_JOB_TTL_SEC,
            )
            job = _load_job_snapshot(job_id) or job

    snapshot = dict(job)
    if snapshot.get("status") == "queued":
        info = _queue_info(snapshot, now)
        if info is not None:
            snapshot.update(info)
            # No words that older app builds map to a pipeline stage ("ai", "align", "stitch").
            snapshot["stage_label"] = f"In line: #{info['queue_position']} · about {info['queue_eta_min']} min"
    # Keep completed/failed metadata retained for at least STITCH_RETRIEVED_GRACE_SEC after polling
    if snapshot.get("status") in {"completed", "failed"}:
        new_expiry = min(
            float(snapshot.get("expires_at", now + STITCH_RETRIEVED_GRACE_SEC)),
            now + STITCH_RETRIEVED_GRACE_SEC,
        )
        if new_expiry != snapshot.get("expires_at"):
            _update_stitch_job(job_id, expires_at=new_expiry)
            snapshot["expires_at"] = new_expiry
    return jsonify(snapshot), 200


# =============================================================================================
# Shared 360° links: POST /share/<job_id> -> GET /v/<share_id> (viewer page with Open Graph tags)
#
# Messengers (WhatsApp first) recompress shared photos and strip the GPano XMP, so recipients see
# a flat image. A link instead opens a WebGL sphere in the phone browser, and its og:image gives a
# rich preview card. Each share lives in `<storage>/shares/<share_id>/` on the shared volume:
#   share.json  metadata (expiry, sha256 of the owner's revoke token, title, angles of view)
#   pano.jpg    a copy of the panorama, so a share outlives the job's output file
#   og.jpg      1200x630 preview card (< 300 KB)
#   pan_*.mp4   optional pan / tiny-planet videos rendered on request
# Ids are 128-bit random; links expire (default 30 days) and the owner can revoke them, which
# deletes the files and leaves a tombstone in the jobs Dict so stale replicas stop serving it.
# =============================================================================================

SHARE_DEFAULT_DAYS = 30
SHARE_MAX_DAYS = 365
SHARE_MAX_UPLOAD_BYTES = 40 * 1024 * 1024
_SHARE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_SHARE_ASSET_RE = re.compile(r"^(pano\.jpg|og\.jpg|pan_(portrait|landscape|square)_(pan|planet)\.mp4)$")
_SHARE_TOMBSTONE_PREFIX = "share-revoked:"
_SHARE_RENDER_LOCK = threading.Lock()
SHARE_DEFAULT_TITLE = "360° Room"
SHARE_DEFAULT_DESCRIPTION = "Tap to look around in 360°. Drag, pinch or move your phone to explore."


def _share_root() -> Path:
    return STORAGE_ROOT / "shares"


def _share_dir(share_id: str) -> Path:
    return _share_root() / share_id


def _hash_share_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _public_base_url() -> str:
    """Absolute origin for og:image / og:url (crawlers need absolute https URLs)."""
    configured = os.environ.get("BORING360_PUBLIC_BASE_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    host = (request.headers.get("X-Forwarded-Host") or request.host).split(",")[0].strip()
    proto = (request.headers.get("X-Forwarded-Proto") or request.scheme).split(",")[0].strip()
    hostname = host.split(":")[0].lower()
    is_local = (
        hostname in {"localhost", "127.0.0.1", "[::1]"}
        or hostname.startswith(("10.", "192.168.", "172."))
        or hostname.endswith((".local", ".localhost", ".test"))
    )
    if not is_local:
        proto = "https"  # Modal terminates TLS in front of the container
    return f"{proto}://{host}"


def _share_is_tombstoned(share_id: str) -> bool:
    if _MODAL_JOBS_DICT is None:
        return False
    try:
        return bool(_MODAL_JOBS_DICT.get(_SHARE_TOMBSTONE_PREFIX + share_id))
    except Exception:
        return False


def _delete_share_files(share_id: str) -> None:
    shutil.rmtree(_share_dir(share_id), ignore_errors=True)
    _commit_modal_storage()


def _read_share_meta(share_id: str) -> dict[str, Any] | None:
    meta_path = _share_dir(share_id) / "share.json"
    if not meta_path.is_file():
        _reload_modal_storage()
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def _load_active_share(share_id: str) -> dict[str, Any] | None:
    """The share's metadata, or None if unknown, revoked or expired (expired files are removed)."""
    if not _SHARE_ID_RE.fullmatch(share_id or "") or _share_is_tombstoned(share_id):
        return None
    meta = _read_share_meta(share_id)
    if meta is None or meta.get("revoked"):
        return None
    if time.time() >= float(meta.get("expires_at") or 0):
        _delete_share_files(share_id)
        return None
    return meta


def _write_share_meta(share_id: str, meta: dict[str, Any]) -> None:
    path = _share_dir(share_id) / "share.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2), "utf-8")
    tmp.replace(path)


def _prune_expired_shares(now: float, limit: int = 300) -> None:
    root = _share_root()
    if not root.is_dir():
        return
    removed = False
    for idx, entry in enumerate(root.iterdir()):
        if idx >= limit or not entry.is_dir():
            continue
        try:
            if entry.name.startswith(".tmp-"):
                expired = now - entry.stat().st_mtime > 3600
            else:
                meta = json.loads((entry / "share.json").read_text("utf-8"))
                expired = now >= float(meta.get("expires_at") or 0) or bool(meta.get("revoked"))
        except (OSError, ValueError):
            expired = now - entry.stat().st_mtime > 3600
        if expired:
            shutil.rmtree(entry, ignore_errors=True)
            removed = True
    if removed:
        _commit_modal_storage()


def _share_owner_ok(meta: dict[str, Any]) -> bool:
    token = request.headers.get("X-Share-Token") or ""
    if not token:
        body = request.get_json(silent=True) or {}
        token = str(body.get("revoke_token") or body.get("token") or "")
    expected = str(meta.get("token_sha256") or "")
    return bool(token and expected) and hmac.compare_digest(_hash_share_token(token), expected)


def _find_job_output(job_id: str) -> tuple[Path | None, dict[str, Any]]:
    job = _load_job_snapshot(job_id) or {}
    result = job.get("result") if isinstance(job.get("result"), dict) else {}
    filename = f"pano_{job_id}.jpg"
    for candidate in (result.get("filename"), job.get("filename")):
        if isinstance(candidate, str) and candidate.strip():
            filename = Path(candidate).name
            break
    path = OUTPUT_ROOT / filename
    if not path.is_file():
        _reload_modal_storage()
    return (path if path.is_file() else None), result


def _parse_float_field(raw: Any) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _share_urls(share_id: str, base: str) -> dict[str, str]:
    return {
        "url": f"{base}/v/{share_id}",
        "og_image_url": f"{base}/v/{share_id}/og.jpg",
        "image_url": f"{base}/v/{share_id}/pano.jpg",
    }


@app.route("/share/<job_id>", methods=["POST"])
def create_share(job_id: str):
    """
    Create an unguessable share link for a finished panorama.

    Body (JSON or form, all optional): expires_in_days (1-365, default 30), title, og_style
    ("wide" | "planet"), haov / vaov. If the job's output is no longer on the server, the client can
    attach the JPEG as multipart `file` (the 404 reply carries code "upload_required").
    The reply's `revoke_token` is shown only once; DELETE /share/<share_id> needs it.
    """
    if not _JOB_ID_RE.fullmatch(job_id or ""):
        return jsonify({"error": "Invalid job ID."}), 400
    payload: dict[str, Any] = dict(request.get_json(silent=True) or {}) or request.form.to_dict()

    try:
        days = int(float(payload.get("expires_in_days", SHARE_DEFAULT_DAYS)))
    except (TypeError, ValueError):
        days = SHARE_DEFAULT_DAYS
    days = max(1, min(SHARE_MAX_DAYS, days))
    title = re.sub(r"\s+", " ", str(payload.get("title") or "")).strip()[:80] or SHARE_DEFAULT_TITLE
    og_style = "planet" if payload.get("og_style") == "planet" else "wide"

    src_path, result = _find_job_output(job_id)
    upload = request.files.get("file")
    if src_path is None and (upload is None or not upload.filename):
        return jsonify({
            "error": "This panorama is no longer on the server. Upload it as 'file' to share it.",
            "code": "upload_required",
            "job_id": job_id,
        }), 404

    now = time.time()
    _prune_expired_shares(now)
    share_id = secrets.token_urlsafe(16)
    revoke_token = secrets.token_urlsafe(24)
    root = _share_root()
    root.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / f".tmp-{share_id}"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    pano_path = tmp_dir / "pano.jpg"
    try:
        if src_path is not None:
            shutil.copyfile(src_path, pano_path)
        else:
            assert upload is not None
            upload.save(str(pano_path))
            if pano_path.stat().st_size > SHARE_MAX_UPLOAD_BYTES:
                raise ValueError("The uploaded panorama is too large.")
        try:
            with Image.open(pano_path) as probe:
                fmt, (width, height) = probe.format, probe.size
        except Exception:
            raise ValueError("The panorama is not a readable image.")
        if fmt != "JPEG":
            raise ValueError("Only JPEG panoramas can be shared.")
        if not (256 <= width <= 16384 and 128 <= height <= 8192):
            raise ValueError("The panorama has an unsupported size.")

        haov, vaov = share_render.infer_fov(
            width,
            height,
            _parse_float_field(payload.get("haov")) or _parse_float_field(result.get("haov")),
            _parse_float_field(payload.get("vaov")) or _parse_float_field(result.get("vaov")),
        )
        pano = share_render.load_equirect(pano_path)
        (tmp_dir / "og.jpg").write_bytes(share_render.render_og_image(pano, haov, vaov, style=og_style))

        meta = {
            "share_id": share_id,
            "job_id": job_id,
            "created_at": now,
            "expires_at": now + days * 86400,
            "token_sha256": _hash_share_token(revoke_token),
            "title": title,
            "width": width,
            "height": height,
            "haov": haov,
            "vaov": vaov,
            "og_style": og_style,
            "videos": {},
        }
        (tmp_dir / "share.json").write_text(json.dumps(meta, indent=2), "utf-8")
        tmp_dir.rename(_share_dir(share_id))
    except ValueError as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return jsonify({"error": str(exc)}), 415
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.exception("Share creation failed for job %s", job_id)
        return jsonify({"error": f"Could not create the share link: {exc}"}), 500
    _commit_modal_storage()

    logger.info("Share %s… created for job %s (%d days)", share_id[:6], job_id, days)
    return jsonify({
        "share_id": share_id,
        "job_id": job_id,
        **_share_urls(share_id, _public_base_url()),
        "title": title,
        "expires_at": meta["expires_at"],
        "revoke_token": revoke_token,
    }), 201


@app.route("/share/<share_id>", methods=["DELETE"])
def revoke_share(share_id: str):
    """Revoke a link (owner only, `X-Share-Token` header): its files are deleted at once."""
    if not _SHARE_ID_RE.fullmatch(share_id or ""):
        return jsonify({"error": "Invalid share ID."}), 400
    if _share_is_tombstoned(share_id):
        return jsonify({"share_id": share_id, "revoked": True}), 200
    meta = _read_share_meta(share_id)
    if meta is None:
        return jsonify({"error": "Share link not found or already expired.", "share_id": share_id}), 404
    if not _share_owner_ok(meta):
        return jsonify({"error": "Not allowed to revoke this link."}), 403
    if _MODAL_JOBS_DICT is not None:
        try:
            _MODAL_JOBS_DICT[_SHARE_TOMBSTONE_PREFIX + share_id] = {"revoked_at": time.time()}
        except Exception as exc:
            logger.warning("Could not record share tombstone: %s", exc)
    _delete_share_files(share_id)
    logger.info("Share %s… revoked", share_id[:6])
    return jsonify({"share_id": share_id, "revoked": True}), 200


@app.route("/share/<share_id>/video", methods=["POST"])
def render_share_video(share_id: str):
    """
    Render (once, then cached) a 6-10 s H.264 MP4 of the shared panorama for WhatsApp Status,
    Instagram and chats. Owner only. Body: aspect portrait|landscape|square, style pan|planet,
    seconds 6-10.
    """
    meta = _load_active_share(share_id)
    if meta is None:
        return jsonify({"error": "Share link not found or expired."}), 404
    if not _share_owner_ok(meta):
        return jsonify({"error": "Not allowed to render a video for this link."}), 403
    body = request.get_json(silent=True) or {}
    aspect = body.get("aspect") if body.get("aspect") in share_render.VIDEO_SIZES else "portrait"
    style = "planet" if body.get("style") == "planet" else "pan"
    try:
        seconds = float(body.get("seconds", 8))
    except (TypeError, ValueError):
        seconds = 8.0
    name = f"pan_{aspect}_{style}.mp4"
    out_path = _share_dir(share_id) / name
    base = _public_base_url()

    with _SHARE_RENDER_LOCK:
        if not out_path.is_file():
            if not share_render.h264_encoder_available():
                return jsonify({"error": "Video rendering is not available on this server (ffmpeg missing)."}), 503
            started = time.time()
            try:
                pano = share_render.load_equirect(_share_dir(share_id) / "pano.jpg")
                info = share_render.render_pan_video(
                    pano, out_path, float(meta.get("haov") or 360), float(meta.get("vaov") or 180),
                    aspect=aspect, seconds=seconds, style=style,
                )
            except Exception as exc:
                logger.exception("Share video render failed")
                return jsonify({"error": f"Could not render the video: {exc}"}), 500
            meta = _read_share_meta(share_id) or meta
            meta.setdefault("videos", {})[name] = {**info, "render_sec": round(time.time() - started, 2)}
            _write_share_meta(share_id, meta)
            _commit_modal_storage()
    video = (meta.get("videos") or {}).get(name, {})
    return jsonify({"share_id": share_id, "video_url": f"{base}/v/{share_id}/{name}", **video}), 200


def _share_page_headers(resp: Any, cache: str = "private, max-age=300") -> Any:
    resp.headers["Cache-Control"] = cache
    resp.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@app.route("/v/<share_id>", methods=["GET"])
def share_viewer(share_id: str):
    meta = _load_active_share(share_id)
    if meta is None:
        html = render_template("share_viewer.html", unavailable=True, cfg=None, meta=None, og=None)
        return _share_page_headers(app.response_class(html, status=404, mimetype="text/html"), "no-store")
    base = _public_base_url()
    urls = _share_urls(share_id, base)
    cfg = {
        "imageUrl": f"/v/{share_id}/pano.jpg",
        "width": meta.get("width"),
        "height": meta.get("height"),
        "haov": meta.get("haov") or 360,
        "vaov": meta.get("vaov") or 180,
    }
    og = {
        "title": meta.get("title") or SHARE_DEFAULT_TITLE,
        "description": SHARE_DEFAULT_DESCRIPTION,
        "url": urls["url"],
        "image": urls["og_image_url"],
        "image_width": share_render.OG_WIDTH,
        "image_height": share_render.OG_HEIGHT,
        "expires": time.strftime("%d %b %Y", time.gmtime(float(meta.get("expires_at") or 0))),
    }
    html = render_template("share_viewer.html", unavailable=False, cfg=cfg, meta=meta, og=og)
    return _share_page_headers(app.response_class(html, status=200, mimetype="text/html"))


@app.route("/v/<share_id>/<asset>", methods=["GET"])
def share_asset(share_id: str, asset: str):
    if not _SHARE_ASSET_RE.fullmatch(asset or ""):
        return jsonify({"error": "Not found."}), 404
    meta = _load_active_share(share_id)
    if meta is None:
        return _share_page_headers(jsonify({"error": "Share link not found or expired."}), "no-store"), 404
    directory = _share_dir(share_id)
    if not (directory / asset).is_file():
        _reload_modal_storage()
    if not (directory / asset).is_file():
        return jsonify({"error": "Not found."}), 404
    mimetype = "video/mp4" if asset.endswith(".mp4") else "image/jpeg"
    resp = send_from_directory(str(directory), asset, mimetype=mimetype, conditional=True)
    # Crawlers (WhatsApp, Facebook, X) fetch og.jpg from their own caches; keep it cacheable.
    return _share_page_headers(resp, "public, max-age=86400" if asset == "og.jpg" else "private, max-age=3600")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
