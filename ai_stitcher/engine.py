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
# Kept at 1280 for 8K too: scaling it to 2560 at 8K (c830_base, Dec 6 2026) cost +11 s and did
# not fix the one seam artifact seen there, a sign broken by close-pillar parallax.
SEAM_COST = os.environ.get("BORING360_AI_SEAM_COST", "COST_COLOR_GRAD")
# Seams stay in a band around the midline of each overlap (compose.prefer_centre): a pixel is
# kept by frames seeing it at least (1 - band) as centrally as the best one. 0 = off.
# 0.2 on prod ad8d32d7101d: no loose wheels and whole chair bases (0.4 faded a leg, 0.6 broke one).
SEAM_CENTRE_BAND = float(os.environ.get("BORING360_AI_SEAM_CENTRE_BAND", "0.2"))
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
# The coarsest blend band must be wide, whatever BLEND_STRENGTH says: strength alone gave only 3
# bands at 4K, so brightness steps between frames were blended over ~8 px and showed as hard
# patches along every seam on the plain ceiling and floor (prod job e139b9ff2ccb). Fine detail
# still switches at the seam (band 0 is always cut sharp); only coarse tone is spread out.
BLEND_LOW_BAND_FRAC = float(os.environ.get("BORING360_AI_BLEND_LOW_BAND_FRAC", "0.03"))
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
# Ceiling / floor caps: gaps lying wholly beyond this latitude are plain ceiling or floor (and
# equirect rows there are stretched, so a pixel fraction overstates their real area). Prod job
# 497f693dddf2 reached only 99.06% and fell back to Hugin, whose output ghosted desks and lights;
# filling a cap gap is the better trade. Gaps in the middle band keep the strict limits above.
CAP_LAT_DEG = float(os.environ.get("BORING360_AI_CAP_LAT_DEG", "50"))
MAX_CAP_HOLE_FRACTION = float(os.environ.get("BORING360_AI_MAX_CAP_HOLE_FRACTION", "0.015"))
MIN_COVERAGE_WITH_CAPS = float(os.environ.get("BORING360_AI_MIN_COVERAGE_WITH_CAPS", "0.98"))
# Thin slivers between two neighbouring frames (prod job a4ab303fc569: a 0.5% lens-shaped gap,
# at most ~60 px wide at 4K, at the horizon) are a seam to paint over, not a missing frame. A
# middle-band gap is accepted whatever its area if it is at most this wide (fraction of W).
MAX_THIN_GAP_WIDTH_FRAC = float(os.environ.get("BORING360_AI_MAX_THIN_GAP_WIDTH_FRAC", "0.02"))
# Photographer in the floor shots: a frame aimed more than OPERATOR_PITCH_DEG below the horizon
# sees the operator's legs, feet and chair on its nadir side (prod job b7a0b78c1c87: blue jeans
# patches on the floor at lat -64). Pixels within OPERATOR_MARGIN_DEG of the nadir direction, and
# beyond it, are left to the ring frames wherever they cover them (compose.yield_avoid). 0 = off.
OPERATOR_PITCH_DEG = float(os.environ.get("BORING360_AI_OPERATOR_PITCH_DEG", "50"))
# 10 left the edge of the jeans outside the zone: blue edges on the floor wedges (b4fc12c7ad89).
OPERATOR_MARGIN_DEG = float(os.environ.get("BORING360_AI_OPERATOR_MARGIN_DEG", "16"))
# The operator-only floor left after the ring frames took what they could is repainted (LaMa in
# production) at this scale of its true size; larger zones than the fraction stay as photographed.
OPERATOR_FILL_SCALE = float(os.environ.get("BORING360_AI_OPERATOR_FILL_SCALE", "0.6"))
# With the 16 deg margin zones reach ~6% (b4fc12c7ad89: 6.2% after dilation).
OPERATOR_MAX_FILL_FRACTION = float(os.environ.get("BORING360_AI_OPERATOR_MAX_FILL_FRACTION", "0.08"))


def operator_masks(sizes: list[tuple[int, int]], Ks: list[np.ndarray], Rs: list[np.ndarray],
                   pitch_deg: float = OPERATOR_PITCH_DEG, margin_deg: float = OPERATOR_MARGIN_DEG
                   ) -> list[np.ndarray | None]:
    """Per source frame, uint8 0/255 where the photographer is likely to be, or None. Rs map camera
    to world, world +y points down. The zone is the half-plane of the image toward the nadir,
    starting margin_deg before the nadir direction (so it adapts to how far the phone was tilted
    and to any roll), which is where legs, feet and the chair appear when looking down."""
    out: list[np.ndarray | None] = []
    if pitch_deg <= 0:
        return [None] * len(Rs)
    for (w, h), K, R in zip(sizes, Ks, Rs):
        down = R.T @ np.array([0.0, 1.0, 0.0])  # nadir in camera coordinates
        if R[1, 2] < math.sin(math.radians(pitch_deg)) or down[2] <= 1e-6:
            out.append(None)
            continue
        d = down[:2] / max(1e-9, float(np.linalg.norm(down[:2])))
        nadir_ang = math.atan2(float(np.linalg.norm(down[:2])), float(down[2]))
        t = math.tan(max(0.0, nadir_ang - math.radians(margin_deg)))
        xs = (np.arange(w, dtype=np.float32) - K[0, 2]) / K[0, 0]
        ys = (np.arange(h, dtype=np.float32) - K[1, 2]) / K[1, 1]
        along = xs[None, :] * d[0] + ys[:, None] * d[1]
        m = (along >= t).astype(np.uint8) * 255
        out.append(m if m.any() else None)
    return out


def fill_operator_zone(pano: np.ndarray, op: np.ndarray) -> tuple[np.ndarray, dict]:
    """Paint over the operator-only pixels (legs, chair) that lie outside the nadir logo, with the
    same filler as coverage holes (LaMa in production). Rows the logo will cover are left alone,
    except a 2 deg overlap so the fill runs under the logo's rim. Never fails the job."""
    from .nadir import NADIR_RADIUS_DEG
    H, W = op.shape
    zone = op.copy()
    if NADIR_RADIUS_DEG > 0:
        cut = H - max(0, int(H * (NADIR_RADIUS_DEG - 2.0) / 180.0))
        zone[cut:] = False
        # Under the logo the legs stay, but the inpainter reads them as context and tints the fill
        # blue (b7a0b78c1c87). Paint them the floor's median colour first; the logo hides them.
        under = op[cut:]
        ring = pano[max(0, cut - int(H * 14 / 180.0)):cut][~op[max(0, cut - int(H * 14 / 180.0)):cut]]
        if under.any() and len(ring):
            pano = pano.copy()
            pano[cut:][under] = np.median(ring, axis=0).astype(np.uint8)
    zone = cv2.morphologyEx(zone.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    info = {"zone_pct": round(100.0 * float(zone.mean()), 3)}
    if not zone.any():
        return pano, info
    zone = cv2.dilate(zone.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # cover the blend fringe
    if float(zone.mean()) > OPERATOR_MAX_FILL_FRACTION:
        info["skipped"] = f"zone {100 * float(zone.mean()):.2f}% > {100 * OPERATOR_MAX_FILL_FRACTION:.1f}%"
        return pano, info
    # One wrap-padded band holding every zone row, shrunk to the sphere's true proportions (equirect
    # rows near the nadir are stretched ~1/cos(lat) sideways) and by OPERATOR_FILL_SCALE, so the
    # inpainter runs on ~1/5 of the pixels: 31 s -> a few s on CPU for b7a0b78c1c87. Only zone
    # pixels are replaced (feathered); everything else keeps full resolution.
    rows = np.nonzero(zone.any(axis=1))[0]
    pad_r = int(H * 4 / 180.0)
    y0, y1 = max(0, int(rows.min()) - pad_r), min(H, int(rows.max()) + 1 + pad_r)
    p = W // 16
    band = np.concatenate([pano[y0:y1, -p:], pano[y0:y1], pano[y0:y1, :p]], axis=1)
    zb = np.concatenate([zone[y0:y1, -p:], zone[y0:y1], zone[y0:y1, :p]], axis=1).astype(np.uint8) * 255
    # Scale for the zone's outermost row (nearest the horizon): that is where the fill shows beside
    # real floor; the middle row's scale left it a flat smear there (b4fc12c7ad89, sx 0.22).
    lat_top = math.radians(90.0 - 180.0 * float(rows.min()) / H)
    sy = OPERATOR_FILL_SCALE
    sx = max(0.1, OPERATOR_FILL_SCALE * abs(math.cos(lat_top)))
    small = cv2.resize(band, (max(8, int(band.shape[1] * sx)), max(8, int(band.shape[0] * sy))), interpolation=cv2.INTER_AREA)
    zsmall = (cv2.resize(zb, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
    filled = None
    if _INPAINTER is not None:
        try:
            filled = _learned_fill(small, zsmall)
            info["learned"] = True
        except Exception as exc:  # never lose the sphere over the inpainter
            info["learned_fill_error"] = str(exc)[:200]
    if filled is None:
        filled = cv2.inpaint(small, zsmall, 5, cv2.INPAINT_TELEA)
    up = cv2.resize(filled, (band.shape[1], band.shape[0]), interpolation=cv2.INTER_CUBIC)
    up = _add_floor_grain(up, pano[y0:y1], zone[y0:y1], p)
    a = cv2.GaussianBlur(zb.astype(np.float32) / 255.0, (0, 0), 3)
    a = np.maximum(a, zb > 0)[..., None]
    band = (band.astype(np.float32) * (1 - a) + up.astype(np.float32) * a).clip(0, 255).astype(np.uint8)
    out = pano.copy()
    out[y0:y1] = band[:, p:p + W]
    info.update({"band_rows": [y0, y1], "fill_px": [int(small.shape[1]), int(small.shape[0])]})
    return out, info


def _add_floor_grain(up: np.ndarray, rows_img: np.ndarray, rows_zone: np.ndarray, p: int) -> np.ndarray:
    """The inpainter runs at a fraction of the true size, so its fill upscales to a smooth patch
    beside speckled concrete (b4fc12c7ad89). Add back fine grain: the high-pass of the same rows
    taken from the yaw where the zone overlaps itself least (same rows = same equirect stretch).
    Strong edges (table legs, cables) are dropped so they don't reappear as ghosts."""
    W = rows_img.shape[1]
    f = rows_img.astype(np.float32)
    hp = f - cv2.GaussianBlur(f, (0, 0), 2.0)
    best, shift = None, 0
    for k in range(1, 12):
        s = k * W // 12
        ov = int((np.roll(rows_zone, s, axis=1) & rows_zone).sum())
        if best is None or ov < best:
            best, shift = ov, s
    g = np.roll(hp, shift, axis=1)
    bad = np.roll(rows_zone, shift, axis=1)
    mag = np.abs(g).max(axis=2)
    lim = 3.0 * float(np.median(mag[~bad])) + 1e-3 if (~bad).any() else 0.0
    g[bad | (cv2.dilate((mag > lim).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)] = 0
    g = np.concatenate([g[:, -p:], g, g[:, :p]], axis=1)
    return np.clip(up.astype(np.float32) + g, 0, 255).astype(np.uint8)


def neutralise_operator_pixels(items: list) -> None:
    """Before blending, paint the operator-zone pixels a frame still owns in that frame's median
    floor colour. The blender's coarse band spreads colour ~3% of the width across each seam, so
    jeans left in place tinted the clean floor around them blue even after the zone was refilled."""
    for w in items:
        if w.avoid is None:
            continue
        m = w.mask > 0
        # Every zone pixel, not only the owned ones: the multiband blend also reads a frame's
        # pixels just outside its seam mask, so jeans next to an owned wedge still edged it blue
        # (b4fc12c7ad89).
        sel = w.avoid > 0
        clean = m & (w.avoid == 0)
        if not sel.any() or not clean.any():
            continue
        w.img = w.img.copy()
        w.img[sel] = np.median(w.img[clean][::7], axis=0).astype(np.uint8)


def operator_only_map(items: list, canvas_w: int, canvas_h: int) -> np.ndarray:
    """Extended-canvas bool map of pixels the seam step left to a frame's operator zone because
    no other frame (nor that frame's own clean part) covers them: what will show legs or a chair."""
    op = np.zeros((canvas_h, canvas_w), bool)
    clean = np.zeros((canvas_h, canvas_w), bool)
    for w in items:
        h, wd = w.mask.shape
        sl = (slice(w.y, w.y + h), slice(w.x, w.x + wd))
        m = w.mask > 0
        if w.avoid is None:
            clean[sl] |= m
        else:
            a = w.avoid > 0
            op[sl] |= m & a
            clean[sl] |= m & ~a
    return op & ~clean


def _gap_width_px(component_mask: np.ndarray) -> float:
    """Width of a gap: twice its largest inscribed radius (distance transform)."""
    m = cv2.copyMakeBorder(component_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return 2.0 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max())


# Optional learned inpainter (production: LaMa, already loaded in the stitch worker for 2.5K
# healing): fn(bgr_crop, mask_crop uint8 0/255) -> bgr_crop. Telea smears a large gap into
# visible streaks on textured floor, so gaps above LEARNED_FILL_MIN_FRACTION use this when set.
_INPAINTER: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
LEARNED_FILL_MIN_FRACTION = float(os.environ.get("BORING360_AI_LEARNED_FILL_MIN_FRACTION", "0.0002"))
LEARNED_FILL_PAD_PX = 96


def configure_inpainter(fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None) -> None:
    global _INPAINTER
    _INPAINTER = fn


def _learned_fill(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Run _INPAINTER on a crop whose sides are multiples of 8, and composite only the masked
    pixels back (slightly feathered) so covered pixels never change."""
    h, w = mask.shape
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:  # reflect up to the next multiple of 8; the mask is reflected too, so a gap
        # touching the crop edge (e.g. the nadir row) stays a gap in the padding
        img_p = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        mask_p = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    else:
        img_p, mask_p = img, mask
    out = _INPAINTER(np.ascontiguousarray(img_p), np.ascontiguousarray(mask_p))  # type: ignore[misc]
    if out.shape[:2] != img_p.shape[:2]:
        out = cv2.resize(out, (img_p.shape[1], img_p.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = out[:h, :w]
    a = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(np.float32) / 255.0, (5, 5), 0)
    a = np.maximum(a, (mask > 0).astype(np.float32))[..., None]
    return (img.astype(np.float32) * (1 - a) + out.astype(np.float32) * a).clip(0, 255).astype(np.uint8)


def _cap_rows(H: int) -> int:
    return int(round(H * (90.0 - CAP_LAT_DEG) / 180.0))


def describe_gaps(valid: np.ndarray, limit: int = 8) -> dict:
    """Where the uncovered pixels are: per-band totals and the largest gaps (lat/lon centre,
    % of the canvas), so a refused or filled sphere says which part of the capture was missed."""
    H, W = valid.shape
    void = (~valid).astype(np.uint8)
    cap = _cap_rows(H)
    out = {"uncovered_pct": round(100 * float(void.mean()), 3),
           "top_cap_pct": round(100 * float(void[:cap].sum()) / (H * W), 3),
           "middle_pct": round(100 * float(void[cap:H - cap].sum()) / (H * W), 3),
           "bottom_cap_pct": round(100 * float(void[H - cap:].sum()) / (H * W), 3), "largest": []}
    if not void.any():
        return out
    ncomp, _, st, cen = cv2.connectedComponentsWithStats(void, connectivity=8)
    order = sorted(range(1, ncomp), key=lambda c: -st[c][4])[:limit]
    for c in order:
        cx, cy = cen[c]
        out["largest"].append({"pct": round(100 * float(st[c][4]) / (H * W), 3),
                               "lat_deg": round(90 - 180 * cy / H, 1), "lon_deg": round(360 * cx / W - 180, 1)})
    return out


def coverage_ok(valid: np.ndarray) -> tuple[bool, str]:
    """MIN_COVERAGE overall; or at least MIN_COVERAGE_WITH_CAPS with every middle-band gap either
    small (MAX_HOLE_FRACTION) or thin (a sliver between frames, MAX_THIN_GAP_WIDTH_FRAC wide):
    the rest is in the ceiling/floor caps, which fill_small_holes paints over."""
    H, W = valid.shape
    coverage = float(valid.mean())
    if coverage >= MIN_COVERAGE:
        return True, ""
    if coverage < MIN_COVERAGE_WITH_CAPS:
        return False, f"under {100 * MIN_COVERAGE_WITH_CAPS:.1f}% even counting cap gaps"
    cap = _cap_rows(H)
    void = (~valid).astype(np.uint8)
    ncomp, labels, st, _ = cv2.connectedComponentsWithStats(void, connectivity=8)
    thin_px = MAX_THIN_GAP_WIDTH_FRAC * W
    for c in range(1, ncomp):
        x, y, w, h, area = (int(v) for v in st[c])
        if y + h <= cap or y >= H - cap or area <= MAX_HOLE_FRACTION * H * W:
            continue
        width = _gap_width_px((labels[y:y + h, x:x + w] == c).astype(np.uint8))
        if width > thin_px:
            return False, (f"middle band gap {100 * area / (H * W):.2f}% and {width:.0f} px wide "
                           f"(lat {90 - 180 * (y + h / 2) / H:.0f} deg)")
    return True, "cap_or_thin_gaps"


def fill_small_holes(pano: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """Inpaint the uncovered pixels of an equirect pano in place (horizontal wrap aware).
    Raises RuntimeError if a gap exceeds MAX_HOLE_FRACTION of the sphere, or
    MAX_CAP_HOLE_FRACTION for a gap lying wholly in the ceiling or floor cap."""
    H, W = valid.shape
    void = (~valid).astype(np.uint8)
    info = {"holes": 0, "cap_holes": 0, "filled_px": 0, "largest_hole_pct": 0.0}
    if not void.any():
        return pano, info
    cap = _cap_rows(H)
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
        in_cap = y + h <= cap or y >= H - cap
        thin = (not in_cap and area > MAX_HOLE_FRACTION * H * W and
                _gap_width_px((labels[y:y + h, x:x + w] == c).astype(np.uint8)) <= MAX_THIN_GAP_WIDTH_FRAC * W)
        limit = MAX_CAP_HOLE_FRACTION if (in_cap or thin) else MAX_HOLE_FRACTION
        info["thin_gaps"] = info.get("thin_gaps", 0) + int(thin)
        if area > limit * H * W:
            where = "cap " if in_cap else ("thin " if thin else "")
            raise RuntimeError(f"ai_stitcher {where}gap of {100 * area / (H * W):.2f}% of the sphere "
                               f"> {100 * limit:.2f}% (lat {90 - 180 * (y + h / 2) / H:.0f} deg)")
        learned = _INPAINTER is not None and area >= LEARNED_FILL_MIN_FRACTION * H * W
        pad = LEARNED_FILL_PAD_PX if learned else HOLE_PAD_PX
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(vpad.shape[1], x + w + pad), min(H, y + h + pad)
        m = (labels[y0:y1, x0:x1] == c).astype(np.uint8) * 255
        roi = np.ascontiguousarray(ipad[y0:y1, x0:x1])
        filled = None
        if learned:
            try:
                filled = _learned_fill(roi, m)
                info["learned_fills"] = info.get("learned_fills", 0) + 1
            except Exception as exc:  # never lose the sphere over the inpainter
                logger.warning("learned inpaint failed (%s); using Telea", exc)
                info["learned_fill_error"] = str(exc)[:200]
        ipad[y0:y1, x0:x1] = filled if filled is not None else cv2.inpaint(roi, m, 5, cv2.INPAINT_TELEA)
        info["holes"] += 1
        info["cap_holes"] += int(in_cap)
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
            # Full-res q95 frames on purpose. Uploading frames pre-shrunk to MATCH_WORK_EDGE (q92,
            # ~5 MB instead of ~34 MB) was tried on Dec 6 2026: it saved little, and on c830fab641fb
            # it moved a weakly matched blank-wall frame ~9 deg (2 of 2 staging runs, 0 of 2 before).
            enc = [cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for im in images]
            t_remote = time.perf_counter()
            rep = _REMOTE_MATCHER(enc, pairs)
            if hasattr(timer, "add_gpu_seconds"):  # app.StageTimer: feeds estimate_job_cost()
                timer.add_gpu_seconds(time.perf_counter() - t_remote)
            rep.upload_bytes = sum(len(b) for b in enc)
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
        R_canvas = [R_world @ R for R in Rs]
        avoid = operator_masks([(im.shape[1], im.shape[0]) for im in small], Ks, R_canvas)
        items, cw, ch = compose.warp_all(small, Ks, R_canvas, W, pad, dist, COMPOSE_INTERP, avoid=avoid)
    del images

    with timer.stage("ai_exposure"):
        stats["exposure"] = compose.compensate_exposure(items, cw, work_width=EXPOSURE_WORK_WIDTH, mode=EXPOSURE_MODE)
    with timer.stage("ai_seams"):
        stats["seams"] = compose.find_seams(items, cw, SEAM_WORK_WIDTH, SEAM_COST, canvas_h=ch,
                                            sharp_ratio=SHARP_RATIO, sharp_abs_min=SHARP_ABS_MIN,
                                            unverified=set(range(n)) - reach, centre_band=SEAM_CENTRE_BAND)
        op_ext = None
        if any(w.avoid is not None for w in items):
            op_ext = operator_only_map(items, cw, ch)
            neutralise_operator_pixels(items)
    with timer.stage("ai_blend"):
        ext, ext_mask, binfo = compose.blend(items, cw, ch, blend_strength=BLEND_STRENGTH,
                                             low_band_frac=BLEND_LOW_BAND_FRAC)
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
    stats["output"]["gaps"] = describe_gaps(valid)
    ok, why = coverage_ok(valid)
    stats["output"]["coverage_rule"] = why or "min_coverage"
    if not ok:
        # Never ship a sphere with holes: app._run_stitch_job catches this and runs Hugin instead.
        g = stats["output"]["gaps"]
        raise RuntimeError(f"ai_stitcher coverage {100 * coverage:.2f}% < {100 * MIN_COVERAGE:.1f}% ({why}; "
                           f"top cap {g['top_cap_pct']}%, middle {g['middle_pct']}%, bottom cap {g['bottom_cap_pct']}%; "
                           f"focal_scale {ba.get('focal_scale')}, pairs_rejected {ba.get('pairs_rejected')})")
    with timer.stage("ai_fill"):
        pano, stats["holes"] = fill_small_holes(pano, valid)
    if op_ext is not None:
        with timer.stage("ai_operator_fill"):
            pano, stats["operator_fill"] = fill_operator_zone(pano, np.roll(op_ext[:, pad:pad + W], shift, axis=1))

    with timer.stage("ai_encode"):
        output_path = Path(output_path)
        if not cv2.imwrite(str(output_path), pano, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]):
            raise RuntimeError("failed to write panorama")

    stats["engine"] = "ai_stitcher"
    healing = {"regions_healed": stats["holes"]["holes"], "repaired_area_pct": round(100 * (1 - coverage), 3),
               "void_px": 0, "seam_px": 0, "smudge_px": 0}
    return W, H, 360.0, 180.0, True, healing
