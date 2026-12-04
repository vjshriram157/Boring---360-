"""The ai_stitcher engine: gyro priors + ALIKED/LightGlue (LoFTR fallback) + pure cv2.detail
composition. No Hugin, no YOLO, no person/face detection or blurring: people stay exactly as
captured and GraphCutSeamFinder(COST_COLOR_GRAD) is what keeps seams off them.

`stitch()` returns the same tuple as app.stitch_with_hugin so app._run_stitch_job can switch
engines with a flag: (width, height, haov, vaov, is_full_360, healing_stats).
"""
from __future__ import annotations

import logging
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from . import align, compose, matching, poses

logger = logging.getLogger("boring360.ai_stitcher")

SEAM_WORK_WIDTH = int(os.environ.get("BORING360_AI_SEAM_WORK_WIDTH", "1280"))
SEAM_COST = os.environ.get("BORING360_AI_SEAM_COST", "COST_COLOR_GRAD")
# Per-channel block gains: prod job db13c0008942 kept a warm/dark ceiling patch that a
# brightness-only gain could not remove. "gain" restores the old brightness-only compensator.
EXPOSURE_MODE = os.environ.get("BORING360_AI_EXPOSURE", "channels")
# Per-channel gains cost ~3x the brightness-only solve (~+20 s on 4 CPU cores at 4K). 768 was
# cheaper but its coarser blocks left a dark cloud on a bench ceiling, so keep 1024.
EXPOSURE_WORK_WIDTH = int(os.environ.get("BORING360_AI_EXPOSURE_WORK_WIDTH", "1024"))
# Before the graph cut, hand overlap pixels to a clearly sharper frame (db13c0008942: a blurred
# floor frame won the seam, leaving a hazy patch and a table leg fading into it). 0 disables.
SHARP_RATIO = float(os.environ.get("BORING360_AI_SHARP_RATIO", "0.5"))
SHARP_ABS_MIN = float(os.environ.get("BORING360_AI_SHARP_ABS_MIN", "2.0"))
# Multi-band blend width as % of a frame's size. 5 (OpenCV's default) blended misaligned detail
# over a wide band, leaving see-through ghosts at the glass wall in db13c0008942.
BLEND_STRENGTH = float(os.environ.get("BORING360_AI_BLEND_STRENGTH", "2.5"))
MIN_LINK_INLIERS = 15
WRAP_PAD_FRACTION = 0.125
COMPOSE_OVERSAMPLE = 1.3  # source pixels per canvas pixel kept for warping
# Bicubic final remap: crisper than bilinear at ~1.3x minification, without the aliasing grain
# of resampling full-res sources. Final sharpening is NOT done here: production already runs
# app.apply_luminance_detail_pass (CLAHE + luma unsharp) on this engine's output (native_output).
COMPOSE_INTERP = cv2.INTER_CUBIC
# Minimum filled fraction of the sphere. Good captures reach 99.9-100%; job 56b8b0ff4994 shipped
# at 95.7% with black holes. Below this the engine raises so the job falls back to Hugin.
MIN_COVERAGE = float(os.environ.get("BORING360_AI_MIN_COVERAGE", "0.995"))
# Gaps that pass MIN_COVERAGE are filled (cv2.inpaint, Telea) instead of shipping black: prod job
# 25fff5b6629b passed at 99.87% with a black floor wedge and specks. Any single gap larger than
# this fraction of the sphere is too big to fill believably, so the job falls back to Hugin.
MAX_HOLE_FRACTION = float(os.environ.get("BORING360_AI_MAX_HOLE_FRACTION", "0.002"))
HOLE_PAD_PX = 16


def fill_small_holes(pano: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Inpaint the uncovered pixels of an equirect pano in place (horizontal wrap aware).
    Raises RuntimeError if any single gap exceeds MAX_HOLE_FRACTION of the sphere."""
    H, W = valid.shape
    void = (~valid).astype(np.uint8)
    info = {"holes": 0, "filled_px": 0, "largest_hole_pct": 0.0}
    if not void.any():
        return pano, info
    p = min(W // 4, 256)  # wrap pad so a gap crossing the 0/360 seam is one component
    vpad = np.concatenate([void[:, -p:], void, void[:, :p]], axis=1)
    ipad = np.concatenate([pano[:, -p:], pano, pano[:, :p]], axis=1)
    ncomp, labels, cstats, _ = cv2.connectedComponentsWithStats(vpad, connectivity=8)
    largest = 0
    for c in range(1, ncomp):
        x, y, w, h, area = (int(v) for v in cstats[c])
        if x + w <= p or x >= p + W:
            continue  # lies only in the wrap pad: its twin inside the canvas is handled
        largest = max(largest, area)
        if area > MAX_HOLE_FRACTION * H * W:
            raise RuntimeError(f"ai_stitcher gap of {100 * area / (H * W):.2f}% of the sphere "
                               f"> {100 * MAX_HOLE_FRACTION:.2f}%")
        x0, y0 = max(0, x - HOLE_PAD_PX), max(0, y - HOLE_PAD_PX)
        x1, y1 = min(vpad.shape[1], x + w + HOLE_PAD_PX), min(H, y + h + HOLE_PAD_PX)
        m = (labels[y0:y1, x0:x1] == c).astype(np.uint8) * 255
        ipad[y0:y1, x0:x1] = cv2.inpaint(np.ascontiguousarray(ipad[y0:y1, x0:x1]), m, 5, cv2.INPAINT_TELEA)
        info["holes"] += 1
    out = np.ascontiguousarray(ipad[:, p:p + W])
    info["filled_px"] = int(void.sum())
    info["largest_hole_pct"] = round(100 * largest / (H * W), 4)
    return out, info

# Optional remote matcher (e.g. the Modal T4 GpuWorker): fn(list[bytes], pairs) -> MatchReport
_REMOTE_MATCHER: Callable[..., matching.MatchReport] | None = None


def configure_remote_matcher(fn: Callable[..., matching.MatchReport] | None) -> None:
    global _REMOTE_MATCHER
    _REMOTE_MATCHER = fn


class _Timer:
    def __init__(self) -> None:
        self.stages_ms: dict[str, int] = {}

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ms = int(round((time.perf_counter() - t0) * 1000))
            self.stages_ms[name] = self.stages_ms.get(name, 0) + ms
            logger.info("stage %s: %d ms", name, ms)


def stitch(image_paths: list[Path], hfovs: list[float], priors: list[poses.Prior | None], output_path: Path, *,
           out_w: int = 2560, matcher: str = "deep", device: str = "auto", timer: Any = None,
           stats: dict | None = None, jpeg_quality: int = 95) -> tuple[int, int, float, float, bool, dict]:
    timer = timer or _Timer()
    stats = stats if stats is not None else {}
    n = len(image_paths)
    if n < 2:
        raise RuntimeError("ai_stitcher needs at least 2 frames")
    if sum(p is not None for p in priors) < max(2, int(0.7 * n)):
        raise RuntimeError("ai_stitcher needs gyro priors for >=70% of frames (gallery uploads use Hugin)")
    out_w -= out_w % 2
    W, H = out_w, out_w // 2

    with timer.stage("ai_load"):
        images = []
        for p in image_paths:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"unreadable frame {p}")
            images.append(img)
        sizes = [(im.shape[1], im.shape[0]) for im in images]
        f_full = [poses.focal_from_hfov(w, hf) for (w, _), hf in zip(sizes, hfovs)]
        K_full = [poses.K_matrix(f, w, h) for f, (w, h) in zip(f_full, sizes)]

    # 1. pairs from gyro priors, then deep matching
    pairs = poses.neighbour_pairs(priors)
    with timer.stage("ai_matching"):
        if _REMOTE_MATCHER is not None and matcher == "deep":
            enc = [cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for im in images]
            t_remote = time.perf_counter()
            rep = _REMOTE_MATCHER(enc, pairs)
            if hasattr(timer, "add_gpu_seconds"):  # app.StageTimer: feeds estimate_job_cost()
                timer.add_gpu_seconds(time.perf_counter() - t_remote)
        else:
            rep = matching.MATCHERS[matcher](images, pairs, device=device)
    stats["matching"] = rep.summary()
    stats["matching"]["pairs_from_priors"] = len(pairs)
    linked = [p for p in rep.pairs if p.inliers >= MIN_LINK_INLIERS]
    match_dict = {(p.i, p.j): (p.pts_i, p.pts_j) for p in linked}

    # 2. sign convention of the gyro fields + rotation-only bundle adjustment with priors
    with timer.stage("ai_alignment"):
        conv, conv_scores = poses.pick_convention(priors, K_full, match_dict)
        R_prior = [poses.prior_to_R(p, conv) if p is not None else None for p in priors]
        anchor = poses.anchor_index(priors)
        R0 = [R if R is not None else np.eye(3) for R in R_prior]
        Rs, fscale, dist, ba = align.bundle_adjust(R0, f_full, sizes, [(p.i, p.j, p.pts_i, p.pts_j) for p in linked],
                                                   R_prior, use_roll_prior=align.priors_have_roll(priors),
                                                   refine_distortion=align.REFINE_DISTORTION)
        reach = align.connected_to(n, [(p.i, p.j) for p in linked], anchor)
    stats["alignment"] = {"convention": conv.as_dict(), "convention_median_err_deg": conv_scores,
                          "anchor": anchor, "frames_linked_to_anchor": len(reach),
                          "frames_on_gyro_only": sorted(set(range(n)) - reach), **ba}

    # 3. warp at canvas resolution (sources downscaled to what the canvas can show)
    canvas_scale = W / (2 * math.pi)
    R_world, cut_yaw = compose.plan_world_rotation(Rs, anchor)
    pad = int(W * WRAP_PAD_FRACTION)
    with timer.stage("ai_warp"):
        small, Ks = [], []
        for im, f, (w, h) in zip(images, f_full, sizes):
            s = min(1.0, COMPOSE_OVERSAMPLE * canvas_scale / (f * fscale))
            sw, sh = max(8, int(round(w * s))), max(8, int(round(h * s)))
            small.append(cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else im)
            Ks.append(poses.K_matrix(f * fscale * sw / w, sw, sh))
        items, cw, ch = compose.warp_all(small, Ks, [R_world @ R for R in Rs], W, pad, dist, COMPOSE_INTERP)
    del images

    with timer.stage("ai_exposure"):
        stats["exposure"] = compose.compensate_exposure(items, cw, work_width=EXPOSURE_WORK_WIDTH, mode=EXPOSURE_MODE)
    with timer.stage("ai_seams"):
        stats["seams"] = compose.find_seams(items, cw, SEAM_WORK_WIDTH, SEAM_COST, canvas_h=ch,
                                            sharp_ratio=SHARP_RATIO, sharp_abs_min=SHARP_ABS_MIN)
    with timer.stage("ai_blend"):
        ext, ext_mask, binfo = compose.blend(items, cw, ch, blend_strength=BLEND_STRENGTH)
        stats["blend"] = binfo
        pano = ext[:, pad:pad + W]
        valid = ext_mask[:, pad:pad + W] > 0
        # put the anchor frame's yaw back at the canvas centre
        anchor_u = compose._yaw_of(R_world @ Rs[anchor])
        shift = int(round(W / 2 - (anchor_u * canvas_scale + W / 2)))
        pano = np.roll(pano, shift, axis=1)
        valid = np.roll(valid, shift, axis=1)
        pano[~valid] = 0

    coverage = float(valid.mean())
    stats["output"] = {"width": W, "height": H, "coverage_pct": round(100 * coverage, 2),
                       "warped_items": len(items), "wrap_copies": len(items) - n, "wrap_cut_yaw_deg": round(math.degrees(cut_yaw), 1)}
    if coverage < MIN_COVERAGE:
        # Never ship a sphere with holes: app._run_stitch_job catches this and runs Hugin instead.
        raise RuntimeError(f"ai_stitcher coverage {100 * coverage:.2f}% < {100 * MIN_COVERAGE:.1f}% "
                           f"(focal_scale {ba.get('focal_scale')}, pairs_rejected {ba.get('pairs_rejected')})")
    with timer.stage("ai_fill"):
        pano, stats["holes"] = fill_small_holes(pano, valid)

    with timer.stage("ai_encode"):
        output_path = Path(output_path)
        if not cv2.imwrite(str(output_path), pano, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            raise RuntimeError("failed to write panorama")

    stats["engine"] = "ai_stitcher"
    healing = {"regions_healed": stats["holes"]["holes"], "repaired_area_pct": round(100 * (1 - coverage), 3),
               "void_px": 0, "seam_px": 0, "smudge_px": 0}
    return W, H, 360.0, 180.0, True, healing
