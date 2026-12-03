"""Gyro priors -> camera rotations, intrinsics and neighbour pairs.

Conventions (OpenCV camera frame): x right, y down, z forward. A rotation R maps a camera ray
to a world ray (camera-to-world), which is what cv2.detail warpers expect. World "down" is +y,
so the spherical warper puts the nadir at the bottom of the equirectangular canvas.

The capture app reports Hugin-style (yaw, pitch, roll) degrees. The sign conventions of those
fields are not something we want to trust blindly (Hugin, iOS and Android disagree), so
`pick_convention` scores all 8 sign combinations against the matched rays and keeps the best.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

Prior = tuple[float, float, float]


def rot_y(a: float) -> np.ndarray:  # yaw: +a turns the forward axis toward +x (to the right)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_x(a: float) -> np.ndarray:  # pitch: +a tilts the forward axis toward -y (up)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:  # roll about the optical axis
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


@dataclass(frozen=True)
class Convention:
    yaw: int = 1
    pitch: int = 1
    roll: int = 1

    def as_dict(self) -> dict[str, int]:
        return {"yaw": self.yaw, "pitch": self.pitch, "roll": self.roll}


DEFAULT_CONVENTION = Convention()


def prior_to_R(prior: Prior, conv: Convention = DEFAULT_CONVENTION) -> np.ndarray:
    yaw, pitch, roll = (math.radians(v) for v in prior)
    return rot_y(conv.yaw * yaw) @ rot_x(conv.pitch * pitch) @ rot_z(conv.roll * roll)


def focal_from_hfov(width_px: int, hfov_deg: float) -> float:
    return (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def K_matrix(f: float, w: int, h: int) -> np.ndarray:
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], dtype=np.float64)


# --------------------------------------------------------------------------------------------
# Radial lens distortion, shared by every frame of a capture (same phone, same lens).
# Model on focal-normalised image coordinates (x = (u - cx) / f): the *pixel* (distorted) point
# maps to the ideal pinhole point by
#     x_u = x_d * (1 + k1 r_d^2 + k2 r_d^4),   r_d^2 = x_d^2 + y_d^2
# This direction (distorted -> ideal) is closed-form, so bundle adjustment never iterates; the
# warper needs the inverse (ideal -> pixel), solved with a few Newton steps on the radius.
# k1 > 0 = barrel (phone main/ultrawide lenses), k1 < 0 = pincushion.
# --------------------------------------------------------------------------------------------
Distortion = tuple[float, float]
NO_DISTORTION: Distortion = (0.0, 0.0)


def undistort_norm(xd: np.ndarray, yd: np.ndarray, k: Distortion) -> tuple[np.ndarray, np.ndarray]:
    r2 = xd * xd + yd * yd
    fac = 1.0 + k[0] * r2 + k[1] * r2 * r2
    return xd * fac, yd * fac


def distort_norm(xu: np.ndarray, yu: np.ndarray, k: Distortion, r_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of undistort_norm. Returns (xd, yd, ok); ok is False where the model is not
    monotonic or the point lies far outside the frame (r_d > 1.5 r_max)."""
    if k[0] == 0.0 and k[1] == 0.0:
        return xu, yu, np.ones(np.shape(xu), bool)
    ru = np.sqrt(xu * xu + yu * yu)
    rd = ru.copy()
    for _ in range(8):
        rd2 = rd * rd
        g = rd * (1 + k[0] * rd2 + k[1] * rd2 * rd2) - ru
        dg = 1 + 3 * k[0] * rd2 + 5 * k[1] * rd2 * rd2
        rd = rd - g / np.where(np.abs(dg) > 1e-6, dg, 1e-6)
    rd2 = rd * rd
    ok = ((1 + 3 * k[0] * rd2 + 5 * k[1] * rd2 * rd2) > 0.05) & (rd >= 0) & (rd <= 1.5 * r_max)
    ok &= np.abs(rd * (1 + k[0] * rd2 + k[1] * rd2 * rd2) - ru) < 1e-6 * (1 + ru)
    scale = np.where(ru > 1e-12, rd / np.maximum(ru, 1e-12), 1.0)
    return xu * scale, yu * scale, ok


def pixel_rays(pts: np.ndarray, K: np.ndarray, k: Distortion = NO_DISTORTION) -> np.ndarray:
    """Unit camera rays for pixel points (N, 2)."""
    xd = (pts[:, 0] - K[0, 2]) / K[0, 0]
    yd = (pts[:, 1] - K[1, 2]) / K[1, 1]
    xu, yu = undistort_norm(xd, yd, k)
    r = np.stack([xu, yu, np.ones_like(xu)], 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def optical_axis(prior: Prior) -> np.ndarray:
    """Unit forward axis. Invariant to the sign convention up to a global mirror, so the angle
    between two axes (used for pair selection) is convention-independent."""
    return prior_to_R(prior)[:, 2]


def neighbour_pairs(priors: list[Prior | None], max_angle_deg: float = 70.0) -> list[tuple[int, int]]:
    """Pairs whose optical axes are within max_angle. Frames without a prior pair with everyone
    (the gallery-upload case), so matching degrades to exhaustive rather than failing."""
    n = len(priors)
    axes = [optical_axis(p) if p is not None else None for p in priors]
    cos_max = math.cos(math.radians(max_angle_deg))
    pairs = []
    for i, j in itertools.combinations(range(n), 2):
        if axes[i] is None or axes[j] is None or float(axes[i] @ axes[j]) >= cos_max:
            pairs.append((i, j))
    return pairs


def anchor_index(priors: list[Prior | None]) -> int:
    """Same rule as app.stitch_with_hugin: most level frame nearest yaw 0."""
    best, best_score = 0, float("inf")
    for i, p in enumerate(priors):
        if p is None:
            continue
        score = abs(p[1]) * 3.0 + abs(p[0])
        if score < best_score:
            best, best_score = i, score
    return best


def _rays(pts: np.ndarray, K: np.ndarray) -> np.ndarray:
    hom = np.c_[pts, np.ones(len(pts))]
    r = hom @ np.linalg.inv(K).T
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def pick_convention(priors: list[Prior | None], Ks: list[np.ndarray],
                    matches: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]) -> tuple[Convention, dict]:
    """Score every yaw/pitch/roll sign combination by the median angle between matched world rays
    under the prior rotations; return the best and the per-convention scores (degrees)."""
    scores = {}
    for signs in itertools.product((1, -1), repeat=3):
        conv = Convention(*signs)
        errs = []
        for (i, j), (pi, pj) in matches.items():
            if priors[i] is None or priors[j] is None or len(pi) == 0:
                continue
            wi = _rays(pi, Ks[i]) @ prior_to_R(priors[i], conv).T
            wj = _rays(pj, Ks[j]) @ prior_to_R(priors[j], conv).T
            cosang = np.clip(np.sum(wi * wj, axis=1), -1, 1)
            errs.append(np.degrees(np.arccos(cosang)))
        scores[signs] = float(np.median(np.concatenate(errs))) if errs else float("inf")
    best = min(scores, key=scores.get)
    return Convention(*best), {",".join(f"{s:+d}" for s in k): round(v, 3) for k, v in scores.items()}
