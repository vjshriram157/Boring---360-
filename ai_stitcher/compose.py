"""Spherical warp -> BlocksGainCompensator -> GraphCutSeamFinder -> MultiBandBlender, wrap-aware.

Canvas: cv2.PyRotationWarper("spherical", s) with s = W / (2*pi) maps longitude to
u in [-pi*s, pi*s] and colatitude to v in [0, pi*s], i.e. exactly one W x W/2 equirectangular
frame once shifted by +pi*s. Poles are handled by OpenCV's own ROI detection.

Wrap (0/360) handling: none of the cv2.detail seam finders or blenders know the canvas is
periodic. We work on an extended canvas [-P, W+P): any warped image touching the first or
last P columns gets a copy shifted by +/-W, so seams and blending see the true neighbours across
the wrap. After blending we keep one period [0, W). The world is also pre-rotated so the cut
falls through the middle of a horizon frame (one image owns both sides of the wrap), then the
result is rolled back with np.roll so the anchor frame's yaw sits at the canvas centre.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .poses import NO_DISTORTION, Distortion, distort_norm, pixel_rays, rot_y


@dataclass
class Warped:
    src: int            # index of the source frame
    x: int              # top-left on the extended canvas
    y: int
    img: np.ndarray     # uint8 BGR
    mask: np.ndarray    # uint8 0/255


def _yaw_of(R: np.ndarray) -> float:
    z = R[:, 2]
    return math.atan2(z[0], z[2])


def plan_world_rotation(Rs: list[np.ndarray], anchor: int) -> tuple[np.ndarray, float]:
    """Return (R_world, cut_yaw). The cut (u = +/-pi) goes through the centre of the most level
    frame whose yaw is closest to anchor + 180 deg."""
    anchor_yaw = _yaw_of(Rs[anchor])
    target = anchor_yaw + math.pi

    def level(R):  # small = optical axis near the horizon
        return abs(R[1, 2])

    cands = sorted(range(len(Rs)), key=lambda k: (level(Rs[k]) > 0.3, abs(math.remainder(_yaw_of(Rs[k]) - target, 2 * math.pi))))
    cut_yaw = _yaw_of(Rs[cands[0]])
    # world yaw `cut_yaw` -> u = +/-pi  <=>  rotate world by (pi - cut_yaw) about y
    return rot_y(math.pi - cut_yaw), cut_yaw


# --------------------------------------------------------------------------------------------
# Spherical warping.
#
# The projection is exactly cv2.detail.SphericalWarper's (SphericalProjector::mapBackward):
#   u = s * lon,  v = s * (pi - acos(y/r)),  ray_world = R * K^-1 * pixel
# but the destination ROI is computed here. OpenCV's SphericalWarper::detectResultRoi gets full
# spheres wrong: a zenith frame's ROI starts ~17% below the top instead of at the pole, and every
# frame whose border crosses the +/-pi cut gets a full-width ROI (the 0/360 wrap then has no true
# neighbours). We take each frame's longitude span relative to its own centre (so a frame across
# the cut gets an ROI that runs into the wrap padding) and extend pole-containing frames to the
# pole row and the full extended width. Pixel equivalence with cv2.PyRotationWarper on an
# ordinary frame is asserted in tests/test_engine.py.
# --------------------------------------------------------------------------------------------
def _r_max(K: np.ndarray, w: int, h: int) -> float:
    """Normalised radius of the frame corner (bounds the inverse distortion solve)."""
    return math.hypot(w / 2.0, h / 2.0) / K[0, 0]


def _border_rays(K: np.ndarray, w: int, h: int, dist: Distortion = NO_DISTORTION, step: int = 8) -> np.ndarray:
    xs = np.arange(0, w + 1, step, dtype=np.float64)
    ys = np.arange(0, h + 1, step, dtype=np.float64)
    pts = np.concatenate([np.c_[xs, np.zeros_like(xs)], np.c_[xs, np.full_like(xs, h)],
                          np.c_[np.zeros_like(ys), ys], np.c_[np.full_like(ys, w), ys]])
    return pixel_rays(pts, K, dist)


def _project(K: np.ndarray, cam: np.ndarray, dist: Distortion, r_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera-frame points (..., 3) -> pixel (px, py, ok) through the pinhole + radial model."""
    z = cam[..., 2]
    ok = z > 1e-6
    zs = np.where(ok, z, 1.0)
    xd, yd, ok_d = distort_norm(cam[..., 0] / zs, cam[..., 1] / zs, dist, r_max)
    return K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2], ok & ok_d


def _contains_dir(K: np.ndarray, R: np.ndarray, w: int, h: int, world_dir: np.ndarray,
                  dist: Distortion = NO_DISTORTION) -> bool:
    px, py, ok = _project(K, (R.T @ world_dir)[None], dist, _r_max(K, w, h))
    return bool(ok[0]) and 0 <= px[0] <= w and 0 <= py[0] <= h


def frame_roi(K: np.ndarray, R: np.ndarray, w: int, h: int, W: int, pad: int,
              dist: Distortion = NO_DISTORTION) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) on the extended canvas, x may run past [0, W+2*pad) (wrap), clipped later."""
    s = W / (2 * math.pi)
    H = W // 2
    wr = _border_rays(K, w, h, dist) @ R.T
    lon = np.arctan2(wr[:, 0], wr[:, 2])
    v = s * (math.pi - np.arccos(np.clip(wr[:, 1] / np.linalg.norm(wr, axis=1), -1, 1)))
    north = _contains_dir(K, R, w, h, np.array([0.0, -1.0, 0.0]), dist)
    south = _contains_dir(K, R, w, h, np.array([0.0, 1.0, 0.0]), dist)
    y0 = 0 if north else max(0, int(math.floor(v.min())) - 1)
    y1 = H if south else min(H, int(math.ceil(v.max())) + 2)
    if north or south:
        return 0, y0, W + 2 * pad, y1
    c = R[:, 2]
    lon_c = math.atan2(c[0], c[2])
    rel = np.remainder(lon - lon_c + math.pi, 2 * math.pi) - math.pi
    x_c = lon_c * s + W / 2 + pad
    return int(math.floor(x_c + s * rel.min())) - 1, y0, int(math.ceil(x_c + s * rel.max())) + 2, y1


def remap_roi(img: np.ndarray, K: np.ndarray, R: np.ndarray, W: int, pad: int,
              roi: tuple[int, int, int, int], dist: Distortion = NO_DISTORTION,
              interp: int = cv2.INTER_LINEAR) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = roi
    h, w = img.shape[:2]
    s = W / (2 * math.pi)
    xs = (np.arange(x0, x1, dtype=np.float64) - pad - W / 2) / s
    ys = np.arange(y0, y1, dtype=np.float64) / s
    lon, colat = np.meshgrid(xs, ys)  # colat measured from the north pole: v/s
    sin_c = np.sin(colat)
    world = np.stack([sin_c * np.sin(lon), -np.cos(colat), sin_c * np.cos(lon)], -1)
    cam = world @ R  # == (R^T world) per pixel
    px, py, ok = _project(K, cam, dist, _r_max(K, w, h))
    px = np.where(ok, px, -1e6).astype(np.float32)
    py = np.where(ok, py, -1e6).astype(np.float32)
    warped = cv2.remap(img, px, py, interp, borderMode=cv2.BORDER_REPLICATE)
    inside = ok & (px >= 0.5) & (px <= w - 1.5) & (py >= 0.5) & (py <= h - 1.5)
    return warped, inside.astype(np.uint8) * 255


def warp_all(images: list[np.ndarray], Ks: list[np.ndarray], Rs: list[np.ndarray], out_w: int,
             pad: int, dist: Distortion = NO_DISTORTION, interp: int = cv2.INTER_LINEAR
             ) -> tuple[list[Warped], int, int]:
    """Warp every frame onto the extended canvas (width out_w + 2*pad, height out_w/2). A frame
    whose ROI runs past either end is also placed one period (W) away, clipped to the canvas, so
    the padding holds the true wrap-around neighbours. Returns (warped, canvas_w, canvas_h)."""
    W, H = out_w, out_w // 2
    cw = W + 2 * pad
    out: list[Warped] = []
    for k, (img, K, R) in enumerate(zip(images, Ks, Rs)):
        h, w = img.shape[:2]
        x0, y0, x1, y1 = frame_roi(K, R, w, h, W, pad, dist)
        for shift in (0, W, -W):
            a, b = max(0, x0 + shift), min(cw, x1 + shift)
            if b - a < 2 or y1 - y0 < 2:
                continue
            if shift and (x0 == 0 and x1 == cw):  # pole frame already spans everything
                continue
            wimg, wmask = remap_roi(img, K, R, W, pad, (a, y0, b, y1), dist, interp)
            if not wmask.any():
                continue
            ys, xs = np.nonzero(wmask)
            ty0, ty1, tx0, tx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1  # tighten
            out.append(Warped(k, a + int(tx0), y0 + int(ty0),
                              np.ascontiguousarray(wimg[ty0:ty1, tx0:tx1]),
                              np.ascontiguousarray(wmask[ty0:ty1, tx0:tx1])))
    return out, cw, H


def compensate_exposure(items: list[Warped], canvas_w: int, work_width: int = 1024) -> dict:
    """BlocksGainCompensator over the extended set (so overlaps across the wrap count), estimated
    at `work_width` canvas resolution like OpenCV's stitching_detailed (block count, and so cost,
    grows with the square of resolution); apply() resizes each block-gain map to full size.
    Every copy is corrected with its *source* frame's gain map so copies stay pixel-identical."""
    s = min(1.0, work_width / canvas_w)
    comp = cv2.detail_BlocksGainCompensator()
    corners, imgs, masks = [], [], []
    for w in items:
        sz = (max(1, int(round(w.img.shape[1] * s))), max(1, int(round(w.img.shape[0] * s))))
        imgs.append(cv2.resize(w.img, sz, interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(w.mask, sz, interpolation=cv2.INTER_NEAREST))
        corners.append((int(round(w.x * s)), int(round(w.y * s))))
    comp.feed(corners, imgs, masks)
    first_of: dict[int, int] = {}
    for idx, w in enumerate(items):
        first_of.setdefault(w.src, idx)
    for w in items:
        out = comp.apply(first_of[w.src], (w.x, w.y), w.img, w.mask)
        if out is not None:
            w.img = out.get() if hasattr(out, "get") else out
    return {"compensator": "BlocksGainCompensator", "exposure_work_scale": round(s, 3)}


def find_seams(items: list[Warped], canvas_w: int, work_width: int, cost: str = "COST_COLOR_GRAD") -> dict:
    """GraphCutSeamFinder at `work_width` canvas resolution; masks are upsampled, dilated and
    re-intersected with the full-res valid masks (same recipe as OpenCV's stitching_detailed)."""
    s = min(1.0, work_width / canvas_w)
    imgs, masks, corners = [], [], []
    for w in items:
        sz = (max(1, int(round(w.img.shape[1] * s))), max(1, int(round(w.img.shape[0] * s))))
        imgs.append(cv2.resize(w.img, sz, interpolation=cv2.INTER_AREA).astype(np.float32))
        masks.append(cv2.resize(w.mask, sz, interpolation=cv2.INTER_NEAREST))
        corners.append((int(round(w.x * s)), int(round(w.y * s))))
    finder = cv2.detail_GraphCutSeamFinder(cost)
    seam_masks = finder.find(imgs, corners, masks)
    kernel = np.ones((3, 3), np.uint8)
    for w, sm in zip(items, seam_masks):
        sm = sm.get() if hasattr(sm, "get") else sm
        up = cv2.resize(cv2.dilate(sm, kernel), (w.img.shape[1], w.img.shape[0]), interpolation=cv2.INTER_LINEAR)
        w.mask = cv2.bitwise_and(up, w.mask)
    return {"seam_finder": f"GraphCutSeamFinder({cost})", "seam_work_scale": round(s, 3)}


def blend(items: list[Warped], canvas_w: int, canvas_h: int, blend_strength: float = 5.0) -> tuple[np.ndarray, np.ndarray, dict]:
    area = canvas_w * canvas_h / max(1, len({w.src for w in items}))
    blend_width = math.sqrt(area) * blend_strength / 100.0
    bands = max(1, int(math.ceil(math.log2(max(2.0, blend_width)) - 1)))
    blender = cv2.detail_MultiBandBlender(0, bands)
    blender.prepare((0, 0, canvas_w, canvas_h))
    for w in items:
        blender.feed(w.img.astype(np.int16), w.mask, (w.x, w.y))
    result, result_mask = blender.blend(None, None)
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result, result_mask, {"blender": "MultiBandBlender", "bands": bands}
