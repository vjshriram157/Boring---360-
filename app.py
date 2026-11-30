import glob
import importlib.util
import json
import logging
import math
import os
import re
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
MAX_INPUT_EDGE_PX = 2048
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
ENHANCER.initialize()

STITCH_JOBS: dict[str, dict[str, Any]] = {}
STITCH_JOBS_LOCK = threading.Lock()
STITCH_JOB_TTL_SEC = 3600
STITCH_RETRIEVED_GRACE_SEC = 900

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
    Map Boring360 guided capture filenames to Hugin priors (yaw, pitch, roll).
    Supports:
      - `sphere_<row>-<idx>` and bare `<row>-<idx>` (`h-0..13`, `u-0..11`, `l-0..11`, `z-0..3`, `n-0..3`)
      - `frame_000`..`frame_045` matching the 46-frame portrait-FOV 4+12+14+12+4 layout:
        * 0..3:   4 zenith  (z-0..3)  at +74° pitch, 0°/90°/180°/270° yaw
        * 4..15:  12 upper  (u-0..11) at +42° pitch, 30° yaw steps
        * 16..29: 14 horizon(h-0..13) at   0° pitch, ~25.714° yaw steps
        * 30..41: 12 lower  (l-0..11) at -42° pitch, 30° yaw steps
        * 42..45: 4 nadir   (n-0..3)  at -74° pitch, 0°/90°/180°/270° yaw
    Verified Hugin sign: +pitch tilts up, -pitch tilts down.
    """
    stem = Path(filename).stem.lower()
    m = re.search(r"(?:^|[_-])(h|u|l|z|n)-(\d+)(?:$|[_-])", stem)
    if m:
        row, idx = m.group(1), int(m.group(2))
        if row == "h":
            return (_wrap_angle_deg(idx * (360.0 / 14.0)), 0.0, 0.0)
        if row == "u":
            return (_wrap_angle_deg(idx * 30.0), 42.0, 0.0)
        if row == "l":
            return (_wrap_angle_deg(idx * 30.0), -42.0, 0.0)
        if row == "z":
            return (_wrap_angle_deg(idx * 90.0), 74.0, 0.0)
        if row == "n":
            return (_wrap_angle_deg(idx * 90.0), -74.0, 0.0)

    fm = re.search(r"(?:^|[_-])frame_(\d+)$", stem)
    if fm:
        idx = int(fm.group(1))
        if 0 <= idx < 4:
            return (_wrap_angle_deg(idx * 90.0), 74.0, 0.0)
        if 4 <= idx < 16:
            return (_wrap_angle_deg((idx - 4) * 30.0), 42.0, 0.0)
        if 16 <= idx < 30:
            return (_wrap_angle_deg((idx - 16) * (360.0 / 14.0)), 0.0, 0.0)
        if 30 <= idx < 42:
            return (_wrap_angle_deg((idx - 30) * 30.0), -42.0, 0.0)
        if 42 <= idx < 46:
            return (_wrap_angle_deg((idx - 42) * 90.0), -74.0, 0.0)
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
        # 35mm full-frame reference width (36mm landscape, scaled by aspect in portrait)
        sensor_span_mm = 36.0 * aspect if is_portrait else 36.0
        hfov = 2.0 * math.degrees(math.atan(sensor_span_mm / (2.0 * fl35)))
        return round(max(35.0, min(115.0, hfov)), 1)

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


def compute_preblend_unmapped_void_mask(
    remapped_tifs: list[Path],
    canvas_w: int,
    canvas_h: int,
    is_full_360: bool,
    dilate_px: int = 10,
) -> np.ndarray | None:
    """
    Compute the exact pre-blend alpha-union across all `nona`-warped RGBA TIFFs (`remapped*.tif`).
    Any pixel where `union_alpha == 0` is an uncaptured ceiling/floor wedge or gap (even if
    `enblend` later fills it with dark grey). Dilates by 10px for seamless SimpleLaMa synthesis.
    """
    if not remapped_tifs or canvas_w <= 0 or canvas_h <= 0:
        return None
    union_alpha = np.zeros((canvas_h, canvas_w), dtype=bool)
    for tif_path in remapped_tifs:
        rgba, ox, oy, _ = _read_remapped_tiff_with_offset(tif_path)
        _paint_local_mask_onto_canvas(
            union_alpha,
            rgba[:, :, 3] > 0,
            ox,
            oy,
            is_full_360,
        )
    unmapped_union_mask = ~union_alpha
    if not np.any(unmapped_union_mask):
        return None

    # Restrict strictly to extreme polar caps only (ceiling y < 14% or floor y > 86%)
    polar_band = np.zeros((canvas_h, canvas_w), dtype=bool)
    top_y = int(canvas_h * 0.14)
    bot_y = int(canvas_h * 0.86)
    if top_y > 0:
        polar_band[:top_y, :] = True
    if bot_y < canvas_h:
        polar_band[bot_y:, :] = True
    unmapped_union_mask &= polar_band
    if not np.any(unmapped_union_mask):
        logger.info("No unmapped voids remain after polar-cap restriction; skipping pre-blend inpainting.")
        return None

    # Skip LaMa completely whenever the mask covers more than 1.5% of total image pixels
    void_px = int(np.count_nonzero(unmapped_union_mask))
    max_void_px = int(0.015 * canvas_w * canvas_h)
    if void_px > max_void_px:
        logger.warning(
            "Pre-blend polar void mask too large (%d px > 1.5%% limit %d px); skipping LaMa inpainting.",
            void_px, max_void_px,
        )
        return None

    dilated = _dilate_canvas_mask_wrapped(
        unmapped_union_mask,
        radius_px=max(1, dilate_px),
        is_full_360=is_full_360,
    )
    return dilated.astype(np.uint8) * 255


def polish_panorama_with_ai(
    output_path: Path,
    is_full_360: bool = True,
) -> dict[str, Any]:
    """
    Run an automatic wrap-aware AI equirectangular seam-refinement pass using `google-genai`
    (`gemini-2.5-flash-image` / `gemini-2.0-flash-exp-image-generation`) when `GEMINI_API_KEY`
    is set in the environment. Pads horizontally by ±180° wrap context, edits, and crops back to
    exact 2:1 equirectangular dimensions. Falls back cleanly on missing key or API failure.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"ai_polish_applied": False, "ai_polish_reason": "GEMINI_API_KEY not configured"}

    try:
        import io
        from google import genai
        from google.genai import types
    except Exception as exc:
        logger.warning("google-genai unavailable for AI seam polish (%s); skipping.", exc)
        return {"ai_polish_applied": False, "ai_polish_reason": str(exc)}

    try:
        with Image.open(output_path) as pil_in:
            rgb_img = pil_in.convert("RGB")
        orig_w, orig_h = rgb_img.size
        if orig_w < 64 or orig_h < 32:
            return {"ai_polish_applied": False, "ai_polish_reason": "Image too small"}

        np_rgb = np.array(rgb_img, dtype=np.uint8)
        pad_w = max(64, orig_w // 8) if is_full_360 else 0
        if pad_w > 0:
            padded_np = np.concatenate([np_rgb[:, -pad_w:], np_rgb, np_rgb[:, :pad_w]], axis=1)
        else:
            padded_np = np_rgb

        padded_pil = Image.fromarray(padded_np, mode="RGB")
        send_pil = padded_pil
        if padded_pil.width > 2048:
            scale = 2048.0 / float(padded_pil.width)
            send_pil = padded_pil.resize(
                (2048, max(32, int(round(padded_pil.height * scale)))),
                Image.Resampling.LANCZOS,
            )

        prompt = (
            "You are editing an equirectangular 360-degree panorama of an indoor room"
            + (" with horizontal wrap-around padding on the left and right edges." if is_full_360 else ".")
            + " Remove any remaining duplicate objects (such as twin or ghosted chairs, lamps, or furniture),"
            " seamlessly blend any visible frame seam boundaries or ceiling/floor patches, and strictly preserve"
            " the exact room geometry, perspective, lighting, colors, and fine details. Do not crop, zoom, or"
            " alter the layout."
        )

        client = genai.Client(api_key=api_key)
        polished_bytes: bytes | None = None
        used_model: str | None = None
        for model_name in ("gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation"):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, send_pil],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    ),
                )
                candidates = getattr(response, "candidates", None) or []
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    parts = getattr(content, "parts", None) or []
                    for part in parts:
                        inline_data = getattr(part, "inline_data", None)
                        if inline_data and getattr(inline_data, "data", None):
                            polished_bytes = bytes(inline_data.data)
                            used_model = model_name
                            break
                    if polished_bytes:
                        break
                if polished_bytes:
                    break
            except Exception as model_exc:
                logger.warning("AI seam polish model %s failed (%s).", model_name, model_exc)

        if not polished_bytes:
            return {"ai_polish_applied": False, "ai_polish_reason": "No image returned by Gemini"}

        edited_pil = Image.open(io.BytesIO(polished_bytes)).convert("RGB")
        target_padded_w = orig_w + 2 * pad_w
        if edited_pil.size != (target_padded_w, orig_h):
            edited_pil = edited_pil.resize((target_padded_w, orig_h), Image.Resampling.LANCZOS)

        if pad_w > 0:
            final_pil = edited_pil.crop((pad_w, 0, pad_w + orig_w, orig_h))
        else:
            final_pil = edited_pil

        if is_full_360:
            exact_h = max(2, orig_w // 2)
            if final_pil.size != (orig_w, exact_h):
                final_pil = final_pil.resize((orig_w, exact_h), Image.Resampling.LANCZOS)

        final_pil.save(
            str(output_path),
            format="JPEG",
            quality=FINAL_JPEG_QUALITY,
            subsampling=0,
            optimize=True,
        )
        logger.info("Wrap-aware AI seam polish applied via %s (%dx%d).", used_model, final_pil.width, final_pil.height)
        return {"ai_polish_applied": True, "ai_polish_model": used_model}
    except Exception as exc:
        logger.warning("AI equirectangular seam polish failed (%s); keeping Hugin+LaMa+RealESRGAN output.", exc)
        return {"ai_polish_applied": False, "ai_polish_reason": str(exc)}


def apply_post_stitch_enhancement(
    output_path: Path,
    is_full_360: bool,
    width: int,
    height: int,
    ai_quality: str = "4k",
) -> tuple[int, int, bool, dict[str, object]]:
    """
    Run RealESRGAN_x2plus enhancement (4K 4096x2048 or 2K 2048x1024) on the stitched
    panorama and save as 4:4:4 chroma JPEG (quality=95, subsampling=0).
    Falls back cleanly to the stitched output if AI inference raises or times out.
    """
    bgr = cv2.imread(str(output_path))
    if bgr is None:
        return width, height, False, {"ai_fallback_reason": "Unable to decode stitched panorama."}

    quality_mode = "2k" if str(ai_quality).strip().lower() == "2k" else "4k"
    target_cap_w = 2048 if quality_mode == "2k" else MAX_FINAL_OUTPUT_WIDTH
    ai_enhanced = False
    ai_meta: dict[str, object] = {}

    try:
        enhanced_bgr, ai_meta = ENHANCER.enhance_bgr(
            bgr,
            is_full_360=is_full_360,
            outscale=2,
            tile_size=256,
            tile_pad=16,
            ai_quality=quality_mode,
        )
        result_bgr = enhanced_bgr
        ai_enhanced = True
    except Exception as exc:
        logger.warning("Post-stitch %s failed (%s); returning unenhanced stitch.", AI_MODEL_NAME, exc)
        result_bgr = bgr
        ai_meta = {"ai_quality": quality_mode, "ai_fallback_reason": str(exc)}

    out_h, out_w = result_bgr.shape[:2]
    if out_w > target_cap_w:
        ratio = target_cap_w / float(out_w)
        out_w = target_cap_w
        out_h = max(2, target_cap_w // 2) if is_full_360 else max(32, int(round(out_h * ratio)))
        result_bgr = cv2.resize(result_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    elif is_full_360 and out_h != out_w // 2:
        out_h = max(2, out_w // 2)
        result_bgr = cv2.resize(result_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(
        str(output_path),
        format="JPEG",
        quality=FINAL_JPEG_QUALITY,
        subsampling=0,
        optimize=True,
    )

    return out_w, out_h, ai_enhanced, ai_meta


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


def _guard_pto_orientation_and_priors(
    pto_path: Path,
    priors: list[tuple[float, float, float] | None],
    pano_modify_bin: str,
    cwd: Path,
) -> None:
    """
    Prevent runaway outlier jumps from collapsing elevation rings or flipping the sphere upside down.
    """
    angles = _parse_pto_image_angles(pto_path)
    bad_indices: set[int] = set()
    restore_priors: list[tuple[float, float, float] | None] = [None] * len(angles)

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
        if (
            abs(_wrap_angle_deg(oy - py - global_yaw_shift)) > 30.0
            or abs(op - pp) > 28.0
            or abs(_wrap_angle_deg(oroll - pr)) > 28.0
        ):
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


def _filter_distant_control_points(
    pto_path: Path,
    frame_priors: list[tuple[float, float, float] | None],
    max_angular_dist_deg: float = 65.0,
) -> int:
    """
    Remove control-point pairs whose sensor priors are more than ``max_angular_dist_deg``
    apart in spherical angle.  This stops repetitive floor-tile medallions or indoor
    wall patterns from matching distant/opposite frames that could flip poses.
    Returns the number of control points removed.
    """
    lines = pto_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    removed = 0

    for line in lines:
        if line.startswith("c ") and " t0" in line:
            m = re.search(r"\bn(\d+)\s+N(\d+)", line)
            if m:
                ni, nj = int(m.group(1)), int(m.group(2))
                pi = frame_priors[ni] if ni < len(frame_priors) else None
                pj = frame_priors[nj] if nj < len(frame_priors) else None
                if pi is not None and pj is not None:
                    dist = _frame_spherical_distance_deg(pi[0], pi[1], pj[0], pj[1])
                    if dist > max_angular_dist_deg:
                        removed += 1
                        continue
        out_lines.append(line)

    if removed > 0:
        pto_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        logger.info("Filtered %d distant control points (>%.0f° spherical separation).", removed, max_angular_dist_deg)
    return removed


def _hard_clamp_poses_to_priors(
    pto_path: Path,
    frame_priors: list[tuple[float, float, float] | None],
    max_yaw_deg: float = 12.0,
    max_pitch_deg: float = 8.0,
    max_roll_deg: float = 5.0,
) -> int:
    """
    After ``autooptimiser``, check each frame's optimized (y, p, r) against its sensor
    prior.  If yaw error > ``max_yaw_deg``, pitch error > ``max_pitch_deg``, or roll
    error > ``max_roll_deg``, hard-reset that frame back to its sensor prior (shifted by
    the median global yaw offset).  Makes it mathematically impossible for a floor frame
    to flip onto the ceiling.  Returns the number of frames clamped.
    """
    angles = _parse_pto_image_angles(pto_path)

    # Compute median global yaw shift (Hugin may uniformly rotate the whole sphere)
    yaw_diffs = [
        _wrap_angle_deg(angles[i][0] - frame_priors[i][0])
        for i in range(min(len(angles), len(frame_priors)))
        if frame_priors[i] is not None
    ]
    global_yaw_shift = statistics.median(yaw_diffs) if yaw_diffs else 0.0

    clamped_priors: list[tuple[float, float, float] | None] = [None] * len(angles)
    clamped_count = 0

    for idx, (oy, op, oroll) in enumerate(angles):
        prior = frame_priors[idx] if idx < len(frame_priors) else None
        if prior is None:
            continue
        py, pp, pr = prior
        shifted_py = _wrap_angle_deg(py + global_yaw_shift)
        yaw_err = abs(_wrap_angle_deg(oy - shifted_py))
        pitch_err = abs(op - pp)
        roll_err = abs(_wrap_angle_deg(oroll - pr))
        if yaw_err > max_yaw_deg or pitch_err > max_pitch_deg or roll_err > max_roll_deg:
            clamped_priors[idx] = (shifted_py, pp, pr)
            clamped_count += 1

    if clamped_count > 0:
        logger.warning(
            "Hard-clamped %d frame(s) back to sensor priors (yaw>%.0f° / pitch>%.0f° / roll>%.0f°).",
            clamped_count, max_yaw_deg, max_pitch_deg, max_roll_deg,
        )
        _rewrite_pto_variables(pto_path, clamped_priors, [], lock_lens_distortion=False)
    return clamped_count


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

    # Strictly restrict SimpleLaMa to extreme polar caps (y < 14% or y > 86%)
    polar_mask = np.zeros((h, w), dtype=np.uint8)
    top_y = int(h * 0.14)
    bot_y = int(h * 0.86)
    if top_y > 0:
        polar_mask[:top_y, :] = 255
    if bot_y < h:
        polar_mask[bot_y:, :] = 255
    mask = cv2.bitwise_and((mask > 127).astype(np.uint8) * 255, polar_mask)

    nz = int(cv2.countNonZero(mask))
    if nz < 12:
        return bgr
    max_lama_px = int(0.015 * h * w)
    if nz > max_lama_px:
        logger.warning(
            "Skipping SimpleLaMa inpainting: polar mask %d px exceeds 1.5%% limit (%d px).",
            nz,
            max_lama_px,
        )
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

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 12:
            continue
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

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


def _detect_unmapped_black_void_mask(
    bgr: np.ndarray,
    alpha: np.ndarray,
    is_full_360: bool,
) -> np.ndarray | None:
    """
    Detect remaining unmapped voids after `enblend` (`alpha == 0` or pure-black boundary/polar
    crescent gaps such as zenith/nadir voids or narrow vertical frame gaps) and dilate by 8px.
    """
    h, w = bgr.shape[:2]
    alpha_void = alpha < 128

    # Pure digital black pixels (RGB <= 3) in polar caps or touching alpha voids
    pure_black = (bgr[:, :, 0] <= 3) & (bgr[:, :, 1] <= 3) & (bgr[:, :, 2] <= 3)
    void_candidates = alpha_void.copy()

    if np.any(pure_black):
        polar_band = np.zeros((h, w), dtype=bool)
        polar_h = max(16, int(0.14 * h))
        polar_band[:polar_h, :] = True
        polar_band[h - polar_h :, :] = True

        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(pure_black.astype(np.uint8), connectivity=8)
        for lbl in range(1, num_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 16:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            comp = lbls == lbl
            touches_edge = (by == 0) or ((by + bh) >= h) or (not is_full_360 and (bx == 0 or (bx + bw) >= w))
            in_polar = bool(np.any(comp & polar_band))
            touches_alpha = bool(np.any(comp & cv2.dilate(alpha_void.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
            is_narrow_vertical_gap = bw <= max(24, int(0.03 * w)) and bh >= max(32, int(0.08 * h))
            if touches_edge or in_polar or touches_alpha or is_narrow_vertical_gap:
                # Cap single void component to <= 12% of canvas to avoid touching genuine dark rooms
                if area <= int(0.12 * w * h):
                    void_candidates |= comp

    if int(np.count_nonzero(void_candidates)) == 0:
        return None

    # Dilate void mask by 8px so LaMa blends seamlessly into surrounding ceiling/wall texture
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    u8 = void_candidates.astype(np.uint8) * 255
    if is_full_360 and w > 16:
        padded = np.concatenate([u8[:, -8:], u8, u8[:, :8]], axis=1)
        dilated = cv2.dilate(padded, dilate_k, iterations=1)[:, 8:-8]
    else:
        dilated = cv2.dilate(u8, dilate_k, iterations=1)
    return dilated


def inpaint_tiny_pinholes(
    stitched_tif_path: Path,
    output_jpg_path: Path,
    seam_defect_mask: np.ndarray | None = None,
    is_full_360: bool = False,
) -> tuple[int, int]:
    """
    Convert enblend's RGBA TIFF to 4:4:4 JPEG, detect any unmapped alpha-zero / pure-black
    boundary or polar voids (dilated by 8px), and combine with `seam_defect_mask` for
    targeted LaMa inpainting so every gap and seam defect fills cleanly.
    """
    with Image.open(stitched_tif_path) as pil_img:
        rgba = np.array(pil_img.convert("RGBA"), dtype=np.uint8)

    h, w = rgba.shape[:2]
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = rgba[:, :, 3]

    void_mask = _detect_unmapped_black_void_mask(bgr, alpha, is_full_360=is_full_360)

    combined_mask: np.ndarray | None = None
    if seam_defect_mask is not None:
        sm = seam_defect_mask
        if sm.shape[0] != h or sm.shape[1] != w:
            sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST)
        combined_mask = (sm > 127).astype(np.uint8) * 255
    if void_mask is not None:
        if combined_mask is None:
            combined_mask = void_mask
        else:
            combined_mask = cv2.bitwise_or(combined_mask, void_mask)

    if combined_mask is not None:
        polar_mask = np.zeros((h, w), dtype=np.uint8)
        top_y = int(h * 0.14)
        bot_y = int(h * 0.86)
        if top_y > 0:
            polar_mask[:top_y, :] = 255
        if bot_y < h:
            polar_mask[bot_y:, :] = 255
        combined_mask = cv2.bitwise_and((combined_mask > 127).astype(np.uint8) * 255, polar_mask)
        nz = int(cv2.countNonZero(combined_mask))
        if 12 <= nz <= int(0.015 * h * w):
            bgr = heal_seams_with_lama(bgr, combined_mask, is_full_360=is_full_360)
        elif nz > int(0.015 * h * w):
            logger.warning("Skipping inpaint_tiny_pinholes LaMa pass (%d px > 1.5%% of %dx%d).", nz, w, h)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(
        str(output_jpg_path),
        format="JPEG",
        quality=FINAL_JPEG_QUALITY,
        subsampling=0,
        optimize=True,
    )
    return w, h


def stitch_with_hugin(
    image_filenames: list[str],
    estimated_hfovs: list[float],
    frame_priors: list[tuple[float, float, float] | None],
    job_dir: Path,
    output_path: Path,
    on_stage_update: Any = None,
) -> tuple[int, int, float, float, bool]:
    """
    Run calibrated Hugin equirectangular stitching with gyroscope priors, locked lens distortion
    (a=b=c=0), linefind vertical leveling, two-pass cpclean, and full 360x180 coverage when multi-row.
    """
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

    # 2. Match control points on adjacent frames only (--multirow) while masking moving sky/fans (--celeste)
    cp_ok = False
    try:
        run_cli(
            [
                cpfind,
                "--multirow",
                "--celeste",
                "--ransaciter=2000",
                "--ransacdist=35",
                "--sieve1size=150",
                "-o",
                "project.pto",
                "project.pto",
            ],
            cwd=job_dir,
        )
        cp_ok = True
    except Exception as exc:
        if not valid_priors:
            raise
        logger.warning("cpfind failed (%s); continuing with exact sensor priors.", exc)

    if cp_ok:
        # 3. Prune outlier control points on close indoor walls right after cpfind
        try:
            run_cli([cpclean, "-n", "1.5", "-o", "project.pto", "project.pto"], cwd=job_dir)
        except Exception as exc:
            logger.warning("cpclean skipped (%s); keeping filtered control points.", exc)

        # 3b. Filter CPs between frames whose sensor priors are >65° apart (stops repetitive
        # floor-tile medallions from matching distant/opposite frames that cause pose flips)
        if valid_priors:
            _filter_distant_control_points(pto_path, frame_priors, max_angular_dist_deg=65.0)

        # 4. Auto-align geometry, photometric exposure/WB (-m), horizon (-l), and size (-s)
        # without unconstrained lens shift optimization
        try:
            run_cli([autooptimiser, "-a", "-m", "-l", "-s", "-o", "project.pto", "project.pto"], cwd=job_dir)
        except Exception as exc:
            if not valid_priors:
                raise
            logger.warning("autooptimiser failed (%s); restoring exact sensor priors.", exc)
            _rewrite_pto_variables(pto_path, frame_priors, [], lock_lens_distortion=True)

        if valid_priors:
            _hard_clamp_poses_to_priors(pto_path, frame_priors, max_yaw_deg=12.0, max_pitch_deg=8.0, max_roll_deg=5.0)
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
                try:
                    plumb_cmd = [autooptimiser, "-n", "-l", "-o", "project.pto", "project.pto"]
                    run_cli(plumb_cmd, cwd=job_dir)
                except Exception as exc:
                    logger.warning("linefind plumb autooptimiser skipped (%s).", exc)
                if valid_priors:
                    _hard_clamp_poses_to_priors(pto_path, frame_priors, max_yaw_deg=12.0, max_pitch_deg=8.0, max_roll_deg=5.0)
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

    raw_hfov = 360.0 if len(image_filenames) >= 36 else 180.0
    if len(image_filenames) < 36:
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
        or len(image_filenames) >= 36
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
    if is_full_360:
        target_w = min(MAX_OUTPUT_CANVAS_WIDTH, canvas_w if canvas_w > 0 else MAX_OUTPUT_CANVAS_WIDTH)
        target_w = target_w - (target_w % 2)
        target_h = max(64, target_w // 2)
        if canvas_w != target_w or canvas_h != target_h:
            run_cli(
                [
                    pano_modify,
                    f"--canvas={target_w}x{target_h}",
                    "--output=project.pto",
                    "project.pto",
                ],
                cwd=job_dir,
            )
            pto_meta = parse_pto_panorama_line(pto_path)
            canvas_w = int(pto_meta["width"] or target_w)
            canvas_h = int(pto_meta["height"] or target_h)
    elif canvas_w > MAX_OUTPUT_CANVAS_WIDTH and canvas_h > 0:
        scaled_h = max(64, int(round(canvas_h * (MAX_OUTPUT_CANVAS_WIDTH / canvas_w))))
        run_cli(
            [
                pano_modify,
                f"--canvas={MAX_OUTPUT_CANVAS_WIDTH}x{scaled_h}",
                "--crop=AUTO",
                "--output=project.pto",
                "project.pto",
            ],
            cwd=job_dir,
        )
        pto_meta = parse_pto_panorama_line(pto_path)
        canvas_w = int(pto_meta["width"] or MAX_OUTPUT_CANVAS_WIDTH)
        canvas_h = int(pto_meta["height"] or scaled_h)

    # 8. Remap images to multi-layer TIFFs via Hugin nona
    run_cli([nona, "-m", "TIFF_m", "-o", "remapped", "project.pto"], cwd=job_dir)

    remapped_tifs = sorted(Path(p) for p in glob.glob(str(job_dir / "remapped*.tif")))
    if not remapped_tifs:
        raise RuntimeError("nona produced no remapped TIFF files.")

    if callable(on_stage_update):
        on_stage_update("Isolating foreground objects & seams...", 46)

    eff_canvas_w = canvas_w if canvas_w > 0 else MAX_OUTPUT_CANVAS_WIDTH
    eff_canvas_h = canvas_h if canvas_h > 0 else max(64, eff_canvas_w // 2)
    try:
        apply_exclusive_object_ownership_masks(
            remapped_tifs,
            canvas_w=eff_canvas_w,
            canvas_h=eff_canvas_h,
            is_full_360=is_full_360,
        )
    except Exception as exc:
        logger.warning("Object-ownership masking skipped: %s", exc)

    # Compute exact pre-blend alpha-union void mask (union_alpha == 0) across all remapped TIFFs
    # before running enblend so every uncaptured ceiling/floor wedge is healed by SimpleLaMa.
    preblend_void_mask: np.ndarray | None = None
    try:
        preblend_void_mask = compute_preblend_unmapped_void_mask(
            remapped_tifs,
            canvas_w=eff_canvas_w,
            canvas_h=eff_canvas_h,
            is_full_360=is_full_360,
            dilate_px=10,
        )
    except Exception as exc:
        logger.warning("Pre-blend alpha-union void mask computation skipped: %s", exc)

    if callable(on_stage_update):
        on_stage_update("Blending seams & filling voids...", 52)

    # 9. Clean multi-band blending with enblend (--fine-mask --optimize --levels=29) into RGBA TIFF,
    # with automatic flag fallback if graphcut/fine-mask hits Vigra BasicImage precondition errors
    stitched_tif = job_dir / "stitched_enblend.tif"
    non_empty_tifs: list[str] = []
    for tif_p in remapped_tifs:
        try:
            rgba_chk, _, _, _ = _read_remapped_tiff_with_offset(tif_p)
            if rgba_chk.shape[0] > 0 and rgba_chk.shape[1] > 0 and np.any(rgba_chk[:, :, 3] > 0):
                non_empty_tifs.append(tif_p.name)
        except Exception:
            non_empty_tifs.append(tif_p.name)
    remapped_names = non_empty_tifs or [p.name for p in remapped_tifs]

    wrap_flags = ["-w"] if is_full_360 else []
    enblend_attempts = [
        [enblend, "--fine-mask", "--optimize", "--levels=29", *wrap_flags, "-o", str(stitched_tif), *remapped_names],
        [enblend, "--primary-seam-generator=nft", "--levels=20", *wrap_flags, "-o", str(stitched_tif), *remapped_names],
        [enblend, *wrap_flags, "-o", str(stitched_tif), *remapped_names],
    ]
    last_enblend_err: Exception | None = None
    for attempt_idx, enblend_cmd in enumerate(enblend_attempts):
        try:
            stitched_tif.unlink(missing_ok=True)
            run_cli(enblend_cmd, cwd=job_dir)
            if stitched_tif.is_file() and stitched_tif.stat().st_size > 0:
                last_enblend_err = None
                break
        except Exception as exc:
            last_enblend_err = exc
            logger.warning("enblend attempt %d/%d failed (%s); retrying with safer seam flags.", attempt_idx + 1, len(enblend_attempts), exc)
    if last_enblend_err is not None:
        raise last_enblend_err

    for tif_file in remapped_tifs:
        tif_file.unlink(missing_ok=True)

    if not stitched_tif.is_file() or stitched_tif.stat().st_size == 0:
        raise RuntimeError("enblend did not produce a valid stitched TIFF.")

    # Pass preblend_void_mask so LaMa inpaints ONLY true uncaptured alpha-zero voids (ceiling/floor
    # wedges), never broad seam bands across walls/ceilings.
    inpaint_tiny_pinholes(
        stitched_tif,
        output_path,
        seam_defect_mask=preblend_void_mask,
        is_full_360=is_full_360,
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
    if is_full_360:
        final_w, final_h, final_haov, final_vaov = pad_equirectangular_canvas(
            output_path,
            is_full_360=True,
            haov=360.0,
            vaov=180.0,
        )
    return final_w, final_h, final_haov, final_vaov, is_full_360


def stitch_with_opencv(
    image_paths: list[Path],
    output_path: Path,
) -> tuple[int, int, float, float, bool]:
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
    if is_full_360:
        final_w, final_h, final_haov, final_vaov = pad_equirectangular_canvas(
            output_path,
            is_full_360=True,
            haov=360.0,
            vaov=180.0,
        )
    return final_w, final_h, final_haov, final_vaov, is_full_360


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
        }
    )


@app.route("/outputs/<path:filename>", methods=["GET"])
def serve_output(filename: str):
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    target_path = (OUTPUT_ROOT / filename).resolve()
    try:
        target_path.relative_to(OUTPUT_ROOT.resolve())
    except ValueError:
        return jsonify({"error": "Invalid output filename."}), 400
    if not target_path.is_file():
        _reload_modal_storage()
    if not target_path.is_file():
        return jsonify({"error": "Panorama output not found."}), 404
    return send_from_directory(str(OUTPUT_ROOT), filename)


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
    enhance: bool = True,
) -> None:
    try:
        _update_stitch_job(
            job_id,
            status="stitching",
            progress=15,
            stage_label="Aligning floor & furniture edges...",
        )

        engine = "hugin"
        hugin_error = None

        try:
            width, height, haov, vaov, is_full_360 = stitch_with_hugin(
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
            width, height, haov, vaov, is_full_360 = stitch_with_opencv(saved_paths, output_path)

        _update_stitch_job(
            job_id,
            status="stitching",
            progress=62,
            stage_label="Aligning floor & furniture edges...",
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
            progress=72,
            stage_label="Enhancing 4K clarity with AI..." if ai_quality != "2k" else "Enhancing 2K clarity with AI...",
        )
        width, height, ai_enhanced, ai_meta = apply_post_stitch_enhancement(
            output_path,
            is_full_360=is_full_360,
            width=width,
            height=height,
            ai_quality=ai_quality,
        )
        if enhance:
            polish_meta = polish_panorama_with_ai(output_path, is_full_360=is_full_360)
            ai_meta.update(polish_meta)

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
            **ai_meta,
        }
        if hugin_error:
            result_payload["fallback_reason"] = hugin_error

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

        worker = threading.Thread(
            target=_run_stitch_job,
            args=(
                job_id,
                job_dir,
                saved_names,
                saved_paths,
                estimated_hfovs,
                frame_priors,
                output_filename,
                output_path,
                ai_quality,
            ),
            daemon=True,
        )
        worker.start()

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

        frame_meta = {
            "index": frame_index,
            "target_id": request.form.get("target_id") or None,
            "yaw": _parse_optional_float(request.form.get("yaw")),
            "pitch": _parse_optional_float(request.form.get("pitch")),
            "roll": _parse_optional_float(request.form.get("roll")),
            "hfov": float(hfov),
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
            },
        )
        _commit_modal_storage()

        worker = threading.Thread(
            target=_run_stitch_job,
            args=(
                job_id,
                job_dir,
                saved_names,
                saved_paths,
                estimated_hfovs,
                frame_priors,
                output_filename,
                output_path,
                ai_quality,
            ),
            daemon=True,
        )
        worker.start()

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
        return jsonify({"error": "Stitch job not found or expired.", "job_id": job_id}), 404

    snapshot = dict(job)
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
