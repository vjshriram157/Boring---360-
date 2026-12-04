"""Round logo "sticker" on the floor straight below the camera (the nadir).

A handheld capture never sees the floor under the person holding the phone: the downward shots
show their feet and chair, which move between shots and stitch into a smear (prod job
c717e4b0f110). Like 360 cameras do, that spot is covered with a round logo patch.

The logo is laid flat on the floor (gnomonic projection about the nadir), so in a 360 viewer it
looks like a round sticker under the viewer, not a band stretched across the bottom of the image.
It is "upright" when the viewer looks down while facing the panorama's centre (longitude 0).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np

LOGO_PATH = Path(os.environ.get("BORING360_NADIR_LOGO", str(Path(__file__).parent / "assets" / "nadir_logo.png")))
# Angular radius of the sticker, measured from straight down. 28 deg hid all of the photographer's
# feet/chair smear but looked far too big in the viewer; 14 deg reads as a floor sticker.
NADIR_RADIUS_DEG = float(os.environ.get("BORING360_NADIR_RADIUS_DEG", "14"))

_logo_cache: dict[str, np.ndarray] = {}


def _load_logo(path: Path) -> np.ndarray:
    key = str(path)
    if key not in _logo_cache:
        logo = cv2.imread(key, cv2.IMREAD_UNCHANGED)
        if logo is None:
            raise FileNotFoundError(f"nadir logo not found: {path}")
        if logo.ndim == 2:
            logo = cv2.cvtColor(logo, cv2.COLOR_GRAY2BGRA)
        if logo.shape[2] == 3:  # no alpha: cut a circle
            h, w = logo.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            r = np.hypot(xx - (w - 1) / 2, yy - (h - 1) / 2)
            a = np.clip(min(w, h) / 2 - r, 0, 1) * 255
            logo = np.dstack([logo, a.astype(np.uint8)])
        _logo_cache[key] = logo
    return _logo_cache[key]


def apply_nadir_logo(pano: np.ndarray, radius_deg: float = NADIR_RADIUS_DEG,
                     logo_path: Path = LOGO_PATH) -> dict:
    """Composite the logo onto a full 360x180 equirectangular image in place. Returns stats."""
    H, W = pano.shape[:2]
    if radius_deg <= 0 or W != 2 * H:
        return {"applied": False, "reason": "disabled" if radius_deg <= 0 else "not a full 360x180 image"}
    logo = _load_logo(logo_path)
    lh, lw = logo.shape[:2]
    theta_max = math.radians(radius_deg)
    rows = int(math.ceil(H * radius_deg / 180.0)) + 2       # only the bottom rows can be touched
    y0 = H - rows
    v = (np.arange(y0, H, dtype=np.float32) + 0.5) / H       # 0 top .. 1 bottom
    theta = (1.0 - v) * math.pi                               # angle from straight down
    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    lon = (u - 0.5) * 2 * math.pi                             # 0 at the image centre
    rho = np.tan(np.minimum(theta, math.pi / 2 - 1e-3)) / math.tan(theta_max)  # flat on the floor
    rho = rho[:, None]
    # viewer looking down, facing lon 0: forward (lon 0) is up in the logo, lon +90 is right
    map_x = ((lw - 1) / 2 + rho * np.sin(lon)[None, :] * (lw / 2)).astype(np.float32)
    map_y = ((lh - 1) / 2 - rho * np.cos(lon)[None, :] * (lh / 2)).astype(np.float32)
    patch = cv2.remap(logo, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha = patch[..., 3:4].astype(np.float32) / 255.0
    region = pano[y0:H].astype(np.float32)
    pano[y0:H] = np.clip(region * (1 - alpha) + patch[..., :3].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return {"applied": True, "radius_deg": radius_deg, "logo": logo_path.name,
            "covered_pct": round(100.0 * float((alpha > 0.5).sum()) / (H * W), 3)}
