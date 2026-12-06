"""Feature matching: ALIKED + LightGlue primary, Kornia LoFTR fallback, MAGSAC verification.

Per pair:
  1. ALIKED keypoints (extracted once per frame) matched with LightGlue('aliked').
  2. USAC_MAGSAC homography (a rotating camera relates frames by H = K R K^-1) -> inliers.
  3. If inliers < LOFTR_MIN_INLIERS (35), run LoFTR (weights from BORING360_LOFTR_WEIGHTS,
     default "indoor_new") on the pair, verify the same way, keep whichever has more inliers.

All points are returned in FULL-RESOLUTION pixel coordinates of the input frames.

`sift` is a dependency-free OpenCV matcher used only for local tests and machines where torch
cannot load; it is never selected automatically in production.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("boring360.ai_stitcher.matching")

LOFTR_MIN_INLIERS = int(os.environ.get("BORING360_LOFTR_MIN_INLIERS", "35"))
LOFTR_WEIGHTS = os.environ.get("BORING360_LOFTR_WEIGHTS", "indoor_new")  # indoor_new|indoor|outdoor|off
MATCH_WORK_EDGE = int(os.environ.get("BORING360_MATCH_EDGE", "1024"))
# Which weak pairs get the LoFTR fallback. "all": every pair under LOFTR_MIN_INLIERS (88 of 156
# pairs on c830_base, ~15 s of T4, only 7 improved). "weak": only pairs touching a frame that
# LightGlue left with fewer than LOFTR_WEAK_DEGREE linked neighbours, i.e. where a better match
# can change the alignment graph.
LOFTR_POLICY = os.environ.get("BORING360_LOFTR_POLICY", "all")
LOFTR_WEAK_DEGREE = int(os.environ.get("BORING360_LOFTR_WEAK_DEGREE", "3"))
LINK_INLIERS = 15  # same as engine.MIN_LINK_INLIERS
LOFTR_WORK_EDGE = 640
MAX_KEYPOINTS = 2048
MAGSAC_THRESH_PX = 3.0  # at match work scale

_LOCK = threading.Lock()
_MODELS: dict[str, Any] = {}


@dataclass
class PairMatch:
    i: int
    j: int
    pts_i: np.ndarray            # (K, 2) full-res inliers
    pts_j: np.ndarray
    method: str                  # "aliked_lightglue" | "loftr" | "sift"
    raw_matches: int
    inliers: int
    primary_inliers: int         # ALIKED+LightGlue inliers before any fallback


@dataclass
class MatchReport:
    pairs: list[PairMatch] = field(default_factory=list)
    device: str = "cpu"
    extract_ms: int = 0
    lightglue_ms: int = 0
    loftr_ms: int = 0
    loftr_pairs: int = 0
    loftr_won: int = 0
    loftr_skipped: int = 0       # weak pairs not sent to LoFTR under LOFTR_POLICY="weak"
    verify_ms: int = 0           # MAGSAC verification (CPU)
    decode_ms: int = 0           # remote worker: JPEG decode of the uploaded frames
    remote_ms: int = 0           # remote worker: time inside the call (rest of the round trip is overhead)
    upload_bytes: int = 0

    def summary(self) -> dict:
        good = [p for p in self.pairs if p.inliers >= 15]
        return {
            "device": self.device,
            "pairs_tried": len(self.pairs),
            "pairs_linked": len(good),
            "loftr_fallback_pairs": self.loftr_pairs,
            "loftr_won": self.loftr_won,
            "median_inliers": int(np.median([p.inliers for p in self.pairs])) if self.pairs else 0,
            "extract_ms": self.extract_ms,
            "lightglue_ms": self.lightglue_ms,
            "loftr_ms": self.loftr_ms,
            "loftr_policy": LOFTR_POLICY,
            "loftr_skipped": self.loftr_skipped,
            "verify_ms": self.verify_ms,
            "decode_ms": self.decode_ms,
            "remote_ms": self.remote_ms,
            "upload_bytes": self.upload_bytes,
        }


# ---------------------------------------------------------------------------- helpers
def _resize_max_edge(img: np.ndarray, edge: int, multiple: int = 1) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, edge / max(h, w))
    nw, nh = max(multiple, int(round(w * s / multiple)) * multiple), max(multiple, int(round(h * s / multiple)) * multiple)
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA) if (nw, nh) != (w, h) else img
    return out, nw / w  # x-scale (y-scale equal up to rounding)


def verify(p0: np.ndarray, p1: np.ndarray, thresh: float = MAGSAC_THRESH_PX) -> np.ndarray:
    """Boolean inlier mask from a USAC_MAGSAC homography (empty -> all False)."""
    if len(p0) < 8:
        return np.zeros(len(p0), bool)
    H, mask = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, thresh, confidence=0.999, maxIters=10000)
    if H is None or mask is None:
        return np.zeros(len(p0), bool)
    return mask.ravel().astype(bool)


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def load_models(device: str = "auto", with_loftr: bool = True) -> dict[str, Any]:
    """Load ALIKED + LightGlue (+ LoFTR) once per process. Safe to call during a Modal
    memory snapshot with device="cpu", then `move_models("cuda")` after restore."""
    with _LOCK:
        if _MODELS:
            return _MODELS
        import torch
        from lightglue import ALIKED, LightGlue

        dev = torch.device(resolve_device(device))
        _MODELS["device"] = dev
        _MODELS["extractor"] = ALIKED(max_num_keypoints=MAX_KEYPOINTS).eval().to(dev)
        lg = LightGlue(features="aliked").eval().to(dev)
        lg.conf.mp = dev.type == "cuda"
        _MODELS["lightglue"] = lg
        if with_loftr and LOFTR_WEIGHTS != "off":
            from kornia.feature import LoFTR
            _MODELS["loftr"] = LoFTR(pretrained=LOFTR_WEIGHTS).eval().to(dev)
        logger.info("ALIKED+LightGlue%s loaded on %s", "+LoFTR" if "loftr" in _MODELS else "", dev)
        return _MODELS


def move_models(device: str) -> None:
    import torch
    with _LOCK:
        if not _MODELS:
            return
        dev = torch.device(device)
        for k in ("extractor", "lightglue", "loftr"):
            if k in _MODELS:
                _MODELS[k].to(dev)
        _MODELS["lightglue"].conf.mp = dev.type == "cuda"
        _MODELS["device"] = dev


def _sync(dev: Any) -> None:
    if getattr(dev, "type", "") == "cuda":
        import torch
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------- deep matcher
def match_deep(images: list[np.ndarray], pairs: list[tuple[int, int]], device: str = "auto") -> MatchReport:
    import torch
    from lightglue.utils import rbd

    m = load_models(device)
    dev = m["device"]
    rep = MatchReport(device=str(dev))

    work: dict[int, tuple[np.ndarray, float]] = {}
    feats: dict[int, Any] = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for idx in sorted({k for p in pairs for k in p}):
            small, s = _resize_max_edge(images[idx], MATCH_WORK_EDGE)
            work[idx] = (small, s)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(dev)
            feats[idx] = m["extractor"].extract(tensor, resize=None)
        _sync(dev)
        rep.extract_ms = int((time.perf_counter() - t0) * 1000)

        for i, j in pairs:
            t1 = time.perf_counter()
            res = m["lightglue"]({"image0": feats[i], "image1": feats[j]})
            f0, f1, r = rbd(feats[i]), rbd(feats[j]), rbd(res)
            mm = r["matches"]
            p0 = f0["keypoints"][mm[:, 0]].float().cpu().numpy() if mm.numel() else np.zeros((0, 2), np.float32)
            p1 = f1["keypoints"][mm[:, 1]].float().cpu().numpy() if mm.numel() else np.zeros((0, 2), np.float32)
            _sync(dev)
            rep.lightglue_ms += int((time.perf_counter() - t1) * 1000)
            tv = time.perf_counter()
            inl = verify(p0, p1)
            rep.verify_ms += int((time.perf_counter() - tv) * 1000)
            rep.pairs.append(PairMatch(i, j, p0[inl] / work[i][1], p1[inl] / work[j][1], "aliked_lightglue",
                                       len(p0), int(inl.sum()), int(inl.sum())))

        if "loftr" in m:
            weak = [k for k, p in enumerate(rep.pairs) if p.inliers < LOFTR_MIN_INLIERS]
            if LOFTR_POLICY == "weak":
                degree: dict[int, int] = {}
                for p in rep.pairs:
                    if p.inliers >= LINK_INLIERS:
                        degree[p.i] = degree.get(p.i, 0) + 1
                        degree[p.j] = degree.get(p.j, 0) + 1
                keep = [k for k in weak if min(degree.get(rep.pairs[k].i, 0),
                                               degree.get(rep.pairs[k].j, 0)) < LOFTR_WEAK_DEGREE]
                rep.loftr_skipped = len(weak) - len(keep)
                weak = keep
            for k in weak:
                best = rep.pairs[k]
                i, j = best.i, best.j
                rep.loftr_pairs += 1
                t2 = time.perf_counter()
                lp = _loftr_pair(m, images[i], images[j])
                _sync(dev)
                rep.loftr_ms += int((time.perf_counter() - t2) * 1000)
                if lp is not None:
                    q0, q1 = lp
                    tv = time.perf_counter()
                    linl = verify(q0, q1, MAGSAC_THRESH_PX * max(1.0, images[i].shape[1] / 1024))
                    rep.verify_ms += int((time.perf_counter() - tv) * 1000)
                    if linl.sum() > best.inliers:
                        rep.loftr_won += 1
                        rep.pairs[k] = PairMatch(i, j, q0[linl], q1[linl], "loftr", len(q0), int(linl.sum()),
                                                 best.primary_inliers)
    return rep


def _loftr_pair(m: dict, img_i: np.ndarray, img_j: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    import torch

    dev = m["device"]
    gi, si = _resize_max_edge(cv2.cvtColor(img_i, cv2.COLOR_BGR2GRAY), LOFTR_WORK_EDGE, multiple=8)
    gj, sj = _resize_max_edge(cv2.cvtColor(img_j, cv2.COLOR_BGR2GRAY), LOFTR_WORK_EDGE, multiple=8)
    ti = torch.from_numpy(gi).float().div(255)[None, None].to(dev)
    tj = torch.from_numpy(gj).float().div(255)[None, None].to(dev)
    out = m["loftr"]({"image0": ti, "image1": tj})
    k0 = out["keypoints0"].cpu().numpy()
    k1 = out["keypoints1"].cpu().numpy()
    if len(k0) < 8:
        return None
    sxi, syi = img_i.shape[1] / gi.shape[1], img_i.shape[0] / gi.shape[0]
    sxj, syj = img_j.shape[1] / gj.shape[1], img_j.shape[0] / gj.shape[0]
    return k0 * [sxi, syi], k1 * [sxj, syj]


# ---------------------------------------------------------------------------- test matcher
def match_sift(images: list[np.ndarray], pairs: list[tuple[int, int]], device: str = "cpu") -> MatchReport:
    """OpenCV SIFT + ratio test. Dev/test only (no torch)."""
    rep = MatchReport(device="cpu (sift test matcher)")
    sift = cv2.SIFT_create(nfeatures=4000)
    t0 = time.perf_counter()
    feats = {}
    for idx in sorted({k for p in pairs for k in p}):
        small, s = _resize_max_edge(images[idx], MATCH_WORK_EDGE)
        kp, des = sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
        feats[idx] = (np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32), des, s)
    rep.extract_ms = int((time.perf_counter() - t0) * 1000)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    t1 = time.perf_counter()
    for i, j in pairs:
        ki, di, si = feats[i]
        kj, dj, sj = feats[j]
        if di is None or dj is None or len(ki) < 8 or len(kj) < 8:
            rep.pairs.append(PairMatch(i, j, np.zeros((0, 2)), np.zeros((0, 2)), "sift", 0, 0, 0))
            continue
        knn = bf.knnMatch(di, dj, k=2)
        good = [a for a, *b in knn if b and a.distance < 0.75 * b[0].distance]
        p0 = np.float32([ki[g.queryIdx] for g in good]).reshape(-1, 2)
        p1 = np.float32([kj[g.trainIdx] for g in good]).reshape(-1, 2)
        inl = verify(p0, p1)
        rep.pairs.append(PairMatch(i, j, p0[inl] / si, p1[inl] / sj, "sift", len(p0), int(inl.sum()), int(inl.sum())))
    rep.lightglue_ms = int((time.perf_counter() - t1) * 1000)
    return rep


MATCHERS = {"deep": match_deep, "sift": match_sift}
