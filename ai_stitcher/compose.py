"""Spherical warp -> BlocksChannelsCompensator -> sharpness-aware GraphCutSeamFinder ->
MultiBandBlender, wrap-aware.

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
    avoid: np.ndarray | None = None  # uint8 0/255: pixels this frame should give up when another frame covers them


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
              interp: int = cv2.INTER_LINEAR, extra: np.ndarray | None = None):
    """Returns (warped, inside_mask), plus the warped `extra` source mask when one is given."""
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
    if extra is None:
        return warped, inside.astype(np.uint8) * 255
    wextra = cv2.remap(extra, px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, inside.astype(np.uint8) * 255, wextra


def warp_all(images: list[np.ndarray], Ks: list[np.ndarray], Rs: list[np.ndarray], out_w: int,
             pad: int, dist: Distortion = NO_DISTORTION, interp: int = cv2.INTER_LINEAR,
             avoid: list[np.ndarray | None] | None = None) -> tuple[list[Warped], int, int]:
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
            src_avoid = avoid[k] if avoid is not None else None
            if src_avoid is not None:
                wimg, wmask, wavoid = remap_roi(img, K, R, W, pad, (a, y0, b, y1), dist, interp, extra=src_avoid)
            else:
                (wimg, wmask), wavoid = remap_roi(img, K, R, W, pad, (a, y0, b, y1), dist, interp), None
            if not wmask.any():
                continue
            ys, xs = np.nonzero(wmask)
            ty0, ty1, tx0, tx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1  # tighten
            out.append(Warped(k, a + int(tx0), y0 + int(ty0),
                              np.ascontiguousarray(wimg[ty0:ty1, tx0:tx1]),
                              np.ascontiguousarray(wmask[ty0:ty1, tx0:tx1]),
                              None if wavoid is None or not wavoid.any()
                              else np.ascontiguousarray(wavoid[ty0:ty1, tx0:tx1])))
    return out, cw, H


EXPOSURE_COMPENSATORS = {
    # one gain per block: fixes brightness only
    "gain": ("BlocksGainCompensator", lambda: cv2.detail_BlocksGainCompensator()),
    # one gain per block and per B/G/R channel: also evens out white-balance (warm/cool) patches
    "channels": ("BlocksChannelsCompensator", lambda: cv2.detail_BlocksChannelsCompensator()),
}


def compensate_exposure(items: list[Warped], canvas_w: int, work_width: int = 1024, mode: str = "channels") -> dict:
    """Blocks{Gain,Channels}Compensator over the extended set (so overlaps across the wrap count),
    estimated at `work_width` canvas resolution like OpenCV's stitching_detailed (block count, and
    so cost, grows with the square of resolution); apply() resizes each block-gain map to full size.
    Every copy is corrected with its *source* frame's gain map so copies stay pixel-identical."""
    s = min(1.0, work_width / canvas_w)
    name, make = EXPOSURE_COMPENSATORS[mode]
    comp = make()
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
    return {"compensator": name, "exposure_work_scale": round(s, 3)}


def _local_sharpness(w: Warped, s: float, window_frac: float) -> np.ndarray:
    """Mean |Laplacian| of the warped frame over a local window, measured at full canvas
    resolution (a few pixels of motion blur vanish at seam work scale) and returned at work scale.
    Pixels near the frame border are left at 0 so remap edge effects never look 'sharp'."""
    gray = cv2.cvtColor(w.img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    inner = cv2.erode(w.mask, np.ones((5, 5), np.uint8)) > 0
    lap[~inner] = 0
    k = max(3, int(round(window_frac * max(w.img.shape[:2]))) | 1)
    num = cv2.blur(lap, (k, k))
    den = cv2.blur(inner.astype(np.float32), (k, k))
    sharp = np.where(den > 0.25, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)
    sz = (max(1, int(round(w.img.shape[1] * s))), max(1, int(round(w.img.shape[0] * s))))
    return cv2.resize(sharp, sz, interpolation=cv2.INTER_AREA)


def prefer_sharp(items: list[Warped], masks: list[np.ndarray], corners: list[tuple[int, int]],
                 canvas_w: int, canvas_h: int, s: float, ratio: float, abs_min: float,
                 window_frac: float = 0.02, edge_margin: float = 0.12) -> tuple[list[np.ndarray], dict]:
    """Give up overlaps to a neighbour that is sharper *as a frame* before the graph cut.

    Blur from hand shake or focus hunting affects a whole frame, but per-pixel sharpness also
    changes with content: under parallax a vent sits at different spots in two frames, and a
    per-pixel winner duplicates it. So each pair of overlapping frames is compared over their
    whole common area: if frame i's mean |Laplacian| there is below `ratio` x frame j's (and the
    overlap is textured, mean > `abs_min` grey levels), i drops that overlap and the graph cut
    can only give it to j. Pixels every frame dropped are given back, so coverage is unchanged."""
    cw, ch = int(round(canvas_w * s)) + 2, int(round(canvas_h * s)) + 2
    maps = []
    for w, m in zip(items, masks):
        sm = _local_sharpness(w, s, window_frac)[:m.shape[0], :m.shape[1]]
        sm[m[:sm.shape[0], :sm.shape[1]] == 0] = 0
        maps.append(sm)
    out = [m.copy() for m in masks]
    min_overlap = 0.02  # of the smaller frame, so thin border slivers don't decide anything
    # pass 1: per-pair sharpness ratio over each textured overlap
    pair_ratio: dict[tuple[int, int], float] = {}
    pair_box: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for i in range(len(items)):
        hi, wi = masks[i].shape
        xi, yi = corners[i]
        for j in range(len(items)):
            if items[i].src == items[j].src:
                continue
            hj, wj = masks[j].shape
            xj, yj = corners[j]
            x0, y0 = max(xi, xj), max(yi, yj)
            x1, y1 = min(xi + wi, xj + wj), min(yi + hi, yj + hj)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            si = maps[i][y0 - yi:y1 - yi, x0 - xi:x1 - xi]
            sj = maps[j][y0 - yj:y1 - yj, x0 - xj:x1 - xj]
            both = (si > 0) & (sj > 0)
            if both.sum() < min_overlap * min((masks[i] > 0).sum(), (masks[j] > 0).sum()):
                continue
            mi, mj = float(si[both].mean()), float(sj[both].mean())
            if max(mi, mj) <= abs_min:
                continue  # flat overlap (plain wall/ceiling): says nothing about blur
            pair_ratio[(i, j)] = mi / max(mj, 1e-6) if mj - mi > abs_min or mi >= mj else 1.0
            pair_box[(i, j)] = (x0, y0, x1, y1)
    # pass 2: a frame is blurred only if it is clearly softer than most of its neighbours. Under
    # parallax single pairs disagree for content reasons; a truly shaken frame loses to nearly all.
    per_src: dict[int, list[float]] = {}
    for (i, j), r in pair_ratio.items():
        per_src.setdefault(items[i].src, []).append(r)
    blurred = sorted(src for src, rs in per_src.items()
                     if sum(r < ratio for r in rs) > len(rs) / 2)
    blurred_pairs = []
    for (i, j), r in pair_ratio.items():
        if items[i].src not in blurred or items[j].src in blurred or r >= ratio:
            continue
        x0, y0, x1, y1 = pair_box[(i, j)]
        xi, yi = corners[i]
        xj, yj = corners[j]
        hj, wj = masks[j].shape
        # drop only j's interior: the band along j's edge stays shared, so the graph cut still
        # has room to hide the seam instead of a hard cut on j's straight border
        k = max(3, int(edge_margin * min(hj, wj)) | 1)
        inner_j = cv2.erode(masks[j], np.ones((k, k), np.uint8))
        mj_mask = inner_j[y0 - yj:y1 - yj, x0 - xj:x1 - xj] > 0
        out[i][y0 - yi:y1 - yi, x0 - xi:x1 - xi][mj_mask] = 0
        blurred_pairs.append((items[i].src, items[j].src, round(r, 2)))
    # coverage guard: a pixel no frame kept goes back to every frame that covered it
    orig_u = np.zeros((ch, cw), bool)
    kept_u = np.zeros((ch, cw), bool)
    for m, t, (cx, cy) in zip(masks, out, corners):
        orig_u[cy:cy + m.shape[0], cx:cx + m.shape[1]] |= m[:ch - cy, :cw - cx] > 0
        kept_u[cy:cy + t.shape[0], cx:cx + t.shape[1]] |= t[:ch - cy, :cw - cx] > 0
    lost = orig_u & ~kept_u
    dropped = total = 0
    for m, t, (cx, cy) in zip(masks, out, corners):
        view = lost[cy:cy + m.shape[0], cx:cx + m.shape[1]]
        t[:view.shape[0], :view.shape[1]][view & (m[:view.shape[0], :view.shape[1]] > 0)] = 255
        dropped += int(((m > 0) & (t == 0)).sum())
        total += int((m > 0).sum())
    return out, {"sharp_ratio": ratio, "sharp_abs_min": abs_min, "blurred_frames": blurred,
                 "blurred_pairs": blurred_pairs[:40],
                 "sharp_trimmed_pct": round(100.0 * dropped / max(1, total), 2)}


def yield_unverified(items: list[Warped], masks: list[np.ndarray], corners: list[tuple[int, int]],
                     canvas_w: int, canvas_h: int, s: float, unverified: set[int],
                     edge_margin: float = 0.12) -> tuple[list[np.ndarray], dict]:
    """Frames with no feature links (placed by gyro alone, typically the plain-ceiling/floor
    shots) can be a few degrees off. Prod job c717e4b0f110: zenith frame 33 won the graph cut over
    a ring light and drew its copy of the lamp in the wrong place, leaving half a ring. Such a
    frame gives up the interior of every matched neighbour, so it only fills what no matched frame
    sees (plus the shared band along the neighbour's edge, for a soft seam). Coverage unchanged."""
    out = [m.copy() for m in masks]
    if not unverified:
        return out, {"unverified_frames": []}
    for i, wi in enumerate(items):
        if wi.src not in unverified:
            continue
        hi, wi_w = masks[i].shape
        xi, yi = corners[i]
        for j, wj in enumerate(items):
            if wj.src in unverified:
                continue
            hj, wj_w = masks[j].shape
            xj, yj = corners[j]
            x0, y0 = max(xi, xj), max(yi, yj)
            x1, y1 = min(xi + wi_w, xj + wj_w), min(yi + hi, yj + hj)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            k = max(3, int(edge_margin * min(hj, wj_w)) | 1)
            inner_j = cv2.erode(masks[j], np.ones((k, k), np.uint8))
            out[i][y0 - yi:y1 - yi, x0 - xi:x1 - xi][inner_j[y0 - yj:y1 - yj, x0 - xj:x1 - xj] > 0] = 0
    _restore_lost(masks, out, corners, canvas_w, canvas_h, s)
    kept = {}
    for w, m, t in zip(items, masks, out):
        if w.src in unverified:
            a, b = kept.get(w.src, (0, 0))
            kept[w.src] = (a + int((t > 0).sum()), b + int((m > 0).sum()))
    return out, {"unverified_frames": sorted(unverified),
                 "unverified_kept_pct": {int(k): round(100.0 * a / max(1, b), 1) for k, (a, b) in kept.items()}}


def prefer_centre(items: list[Warped], masks: list[np.ndarray], corners: list[tuple[int, int]],
                  canvas_w: int, canvas_h: int, s: float, band: float,
                  skip: set[int] | None = None) -> tuple[list[np.ndarray], dict]:
    """Under parallax (the phone swung around the body, not the lens) a nearby object sits at
    different places in neighbouring frames. The graph cut only prices the seam line itself, so a
    frame's whole region may carry a copy of the object that another frame placed elsewhere: prod
    ad8d32d7101d drew a chair base once and two of its wheels again beside it. Here each pixel
    stays only with the frames that see it nearly as centrally as the most central one (distance
    to the frame's edge >= (1 - band) x the best), so the seam runs in a band around the midline
    of every overlap and objects come whole from the frame that sees them most directly.
    Pixels every frame dropped are given back, so coverage is unchanged.

    Frames in `skip` (placed by gyro alone) take no part: a zenith frame sees the whole ceiling
    centrally, so it would win it all and then nothing would be left for yield_unverified to take
    back (prod 85960cbf29bb: gyro-only frame 0 kept 76% instead of ~5% and drew a line beside the
    ring light). They keep their masks here and yield_unverified handles them afterwards."""
    skip = skip or set()
    cw, ch = int(round(canvas_w * s)) + 2, int(round(canvas_h * s)) + 2
    dists = []
    best = np.zeros((ch, cw), np.float32)
    for it, m, (cx, cy) in zip(items, masks, corners):
        d = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 3)
        dists.append(d)
        if it.src in skip:
            continue
        h, w = min(d.shape[0], ch - cy), min(d.shape[1], cw - cx)
        np.maximum(best[cy:cy + h, cx:cx + w], d[:h, :w], out=best[cy:cy + h, cx:cx + w])
    out = []
    for it, m, d, (cx, cy) in zip(items, masks, dists, corners):
        if it.src in skip:
            out.append(m.copy())
            continue
        h, w = min(d.shape[0], ch - cy), min(d.shape[1], cw - cx)
        t = m.copy()
        keep = d[:h, :w] >= (1.0 - band) * best[cy:cy + h, cx:cx + w]
        t[:h, :w][~keep] = 0
        out.append(t)
    _restore_lost(masks, out, corners, canvas_w, canvas_h, s)
    kept = sum(int((t > 0).sum()) for t in out)
    total = sum(int((m > 0).sum()) for m in masks)
    return out, {"centre_band": band, "centre_kept_pct": round(100.0 * kept / max(1, total), 1)}


def yield_avoid(items: list[Warped], masks: list[np.ndarray], corners: list[tuple[int, int]],
                canvas_w: int, canvas_h: int, s: float) -> tuple[list[np.ndarray], dict]:
    """Floor shots taken looking down show the photographer's legs, feet and chair near the bottom
    of the frame (prod job b7a0b78c1c87: blue jeans patches at lat -64). Each item's `avoid` pixels
    are dropped from its seam mask; any pixel no other frame covers is given back, so coverage never
    changes and the nadir logo still hides what only the floor shots see."""
    out = [m.copy() for m in masks]
    for i, w in enumerate(items):
        if w.avoid is None:
            continue
        a = cv2.resize(w.avoid, (out[i].shape[1], out[i].shape[0]), interpolation=cv2.INTER_NEAREST)
        out[i][a > 0] = 0
    _restore_lost(masks, out, corners, canvas_w, canvas_h, s)
    given: dict[int, list[int]] = {}
    for w, m, t in zip(items, masks, out):
        if w.avoid is not None:
            g = given.setdefault(w.src, [0, 0])
            g[0] += int(((m > 0) & (t == 0)).sum())
            g[1] += int((m > 0).sum())
    return out, {"operator_masked_frames": sorted(given),
                 "operator_given_up_pct": {int(k): round(100.0 * a / max(1, b), 1) for k, (a, b) in given.items()}}


def _restore_lost(masks: list[np.ndarray], out: list[np.ndarray], corners: list[tuple[int, int]],
                  canvas_w: int, canvas_h: int, s: float) -> None:
    """A pixel no frame kept goes back to every frame that covered it (in place on `out`)."""
    cw, ch = int(round(canvas_w * s)) + 2, int(round(canvas_h * s)) + 2
    orig_u = np.zeros((ch, cw), bool)
    kept_u = np.zeros((ch, cw), bool)
    for m, t, (cx, cy) in zip(masks, out, corners):
        orig_u[cy:cy + m.shape[0], cx:cx + m.shape[1]] |= m[:ch - cy, :cw - cx] > 0
        kept_u[cy:cy + t.shape[0], cx:cx + t.shape[1]] |= t[:ch - cy, :cw - cx] > 0
    lost = orig_u & ~kept_u
    for m, t, (cx, cy) in zip(masks, out, corners):
        view = lost[cy:cy + m.shape[0], cx:cx + m.shape[1]]
        t[:view.shape[0], :view.shape[1]][view & (m[:view.shape[0], :view.shape[1]] > 0)] = 255


def find_seams(items: list[Warped], canvas_w: int, work_width: int, cost: str = "COST_COLOR_GRAD",
               canvas_h: int | None = None, sharp_ratio: float = 0.0, sharp_abs_min: float = 0.0,
               unverified: set[int] | None = None, centre_band: float = 0.0) -> dict:
    """GraphCutSeamFinder at `work_width` canvas resolution; masks are upsampled, dilated and
    re-intersected with the full-res valid masks (same recipe as OpenCV's stitching_detailed).
    With sharp_ratio > 0, overlap pixels where a neighbour is clearly sharper are taken away
    first (prefer_sharp), so a blurred frame can't win the seam on low-detail floor or walls."""
    s = min(1.0, work_width / canvas_w)
    imgs, masks, corners = [], [], []
    for w in items:
        sz = (max(1, int(round(w.img.shape[1] * s))), max(1, int(round(w.img.shape[0] * s))))
        imgs.append(cv2.resize(w.img, sz, interpolation=cv2.INTER_AREA).astype(np.float32))
        masks.append(cv2.resize(w.mask, sz, interpolation=cv2.INTER_NEAREST))
        corners.append((int(round(w.x * s)), int(round(w.y * s))))
    info: dict = {}
    if sharp_ratio > 0:
        masks, info = prefer_sharp(items, masks, corners, canvas_w, canvas_h or canvas_w // 2,
                                   s, sharp_ratio, sharp_abs_min)
    # gyro-only frames give way first, judged against the matched frames' full masks; only then
    # are the matched frames' overlaps narrowed (narrowed masks would leave the gyro-only frame
    # strips along every new boundary)
    if unverified:
        masks, uinfo = yield_unverified(items, masks, corners, canvas_w, canvas_h or canvas_w // 2, s, unverified)
        info.update(uinfo)
    if centre_band > 0:
        masks, cinfo = prefer_centre(items, masks, corners, canvas_w, canvas_h or canvas_w // 2, s, centre_band,
                                     skip=unverified)
        info.update(cinfo)
    if any(w.avoid is not None for w in items):
        masks, ainfo = yield_avoid(items, masks, corners, canvas_w, canvas_h or canvas_w // 2, s)
        info.update(ainfo)
    finder = cv2.detail_GraphCutSeamFinder(cost)
    seam_masks = finder.find(imgs, corners, masks)
    kernel = np.ones((3, 3), np.uint8)
    for w, sm in zip(items, seam_masks):
        sm = sm.get() if hasattr(sm, "get") else sm
        up = cv2.resize(cv2.dilate(sm, kernel), (w.img.shape[1], w.img.shape[0]), interpolation=cv2.INTER_LINEAR)
        w.mask = cv2.bitwise_and(up, w.mask)
    return {"seam_finder": f"GraphCutSeamFinder({cost})", "seam_work_scale": round(s, 3), **info}


def blend_bands(canvas_w: int, canvas_h: int, n_frames: int, blend_strength: float,
                low_band_frac: float = 0.0) -> int:
    """MultiBandBlender band count. `blend_strength` (OpenCV's recipe, % of a frame's size) sets
    the minimum; `low_band_frac` raises it until the coarsest band spans that fraction of the
    canvas width, so exposure steps between frames fade out instead of showing as patches."""
    area = canvas_w * canvas_h / max(1, n_frames)
    blend_width = math.sqrt(area) * blend_strength / 100.0
    bands = max(1, int(math.ceil(math.log2(max(2.0, blend_width)) - 1)))
    if low_band_frac > 0:
        bands = max(bands, int(math.ceil(math.log2(max(2.0, low_band_frac * canvas_w)))))
    return min(bands, 10)


def blend(items: list[Warped], canvas_w: int, canvas_h: int, blend_strength: float = 5.0,
          low_band_frac: float = 0.0) -> tuple[np.ndarray, np.ndarray, dict]:
    bands = blend_bands(canvas_w, canvas_h, len({w.src for w in items}), blend_strength, low_band_frac)
    blender = cv2.detail_MultiBandBlender(0, bands)
    blender.prepare((0, 0, canvas_w, canvas_h))
    for w in items:
        blender.feed(w.img.astype(np.int16), w.mask, (w.x, w.y))
    result, result_mask = blender.blend(None, None)
    result = np.clip(result, 0, 255).astype(np.uint8)
    return result, result_mask, {"blender": "MultiBandBlender", "bands": bands, "blend_strength": blend_strength,
                                 "low_band_frac": low_band_frac}
