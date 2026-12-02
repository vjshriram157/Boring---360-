"""
SuperPoint + LightGlue deep keypoint matching for Boring360.

Runs on CUDA (mixed precision) when available, otherwise CPU. Used two ways:
  * in-process from `app.py` (local dev / CPU fallback), and
  * inside the Modal GPU worker (`modal_app_staging.py`), which calls `match_frames` remotely so
    the expensive GPU is only billed for the matching + super-resolution seconds.

Returns raw matched keypoint coordinates per pair; geometric outlier rejection (USAC_MAGSAC
homography) and `.pto` control-point writing happen in `app.py` so both paths share one filter.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("boring360.matcher")

DEFAULT_MAX_KEYPOINTS = 2048
MATCH_WORK_EDGE_PX = 1024

_MODEL_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {}


def is_available() -> bool:
    return importlib.util.find_spec("lightglue") is not None and importlib.util.find_spec("torch") is not None


def load_models(max_keypoints: int = DEFAULT_MAX_KEYPOINTS, device: str | None = None) -> dict[str, Any]:
    """
    Load SuperPoint + LightGlue once per process (weights are cached under TORCH_HOME).
    Pass device="cpu" to load during a Modal memory-snapshot phase (no GPU attached yet), then
    call `move_models("cuda")` after restore.
    """
    with _MODEL_LOCK:
        if _MODELS:
            return _MODELS
        import torch
        from lightglue import LightGlue, SuperPoint

        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(dev)
        matcher = LightGlue(features="superpoint").eval().to(dev)
        matcher.conf.mp = dev.type == "cuda"  # fp16 mixed precision on GPU
        _MODELS.update({"device": dev, "extractor": extractor, "matcher": matcher})
        logger.info("SuperPoint+LightGlue loaded on %s", dev)
        return _MODELS


def move_models(device: str) -> None:
    """Move already-loaded models to `device` (used after a CPU memory-snapshot restore)."""
    import torch

    with _MODEL_LOCK:
        if not _MODELS:
            return
        dev = torch.device(device)
        _MODELS["extractor"].to(dev)
        _MODELS["matcher"].to(dev)
        _MODELS["matcher"].conf.mp = dev.type == "cuda"
        _MODELS["device"] = dev
        logger.info("SuperPoint+LightGlue moved to %s", dev)


def _to_tensor(bgr: np.ndarray, device: Any) -> Any:
    import torch

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(device)


def match_frames(
    images: list[np.ndarray | bytes],
    pairs: list[tuple[int, int]],
    max_keypoints: int = DEFAULT_MAX_KEYPOINTS,
) -> dict[str, Any]:
    """
    Extract SuperPoint keypoints on every frame once, then LightGlue-match each requested pair.

    `images` are BGR arrays or encoded JPEG/PNG bytes (already downscaled by the caller).
    Returns `{"pairs": [(i, j, pts_i[K,2], pts_j[K,2], scores[K]), ...], "device", "elapsed_ms"}`
    with coordinates in the pixel space of the images as passed in.
    """
    import torch
    from lightglue.utils import rbd

    start = time.perf_counter()
    models = load_models(max_keypoints)
    device = models["device"]
    extractor = models["extractor"]
    matcher = models["matcher"]

    needed = sorted({i for pair in pairs for i in pair})
    feats: dict[int, Any] = {}
    with torch.inference_mode():
        for idx in needed:
            img = images[idx]
            if isinstance(img, (bytes, bytearray)):
                img = cv2.imdecode(np.frombuffer(img, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            feats[idx] = extractor.extract(_to_tensor(img, device), resize=None)

        out_pairs: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
        for i, j in pairs:
            if i not in feats or j not in feats:
                continue
            result = matcher({"image0": feats[i], "image1": feats[j]})
            f0, f1, res = rbd(feats[i]), rbd(feats[j]), rbd(result)
            m = res["matches"]
            if m.numel() == 0:
                continue
            pts0 = f0["keypoints"][m[:, 0]].float().cpu().numpy().astype(np.float32)
            pts1 = f1["keypoints"][m[:, 1]].float().cpu().numpy().astype(np.float32)
            scores = res["scores"].float().cpu().numpy().astype(np.float32)
            out_pairs.append((i, j, pts0, pts1, scores))

    return {
        "pairs": out_pairs,
        "device": str(device),
        "elapsed_ms": int(round((time.perf_counter() - start) * 1000)),
    }
