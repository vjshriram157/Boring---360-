"""
Rendering helpers for shared 360° links: the Open Graph preview card and the short pan video.

Kept free of Flask so it can be exercised on its own. Both renders sample the equirectangular
panorama through a per-pixel ray map, so they work for full spheres (2:1) and for partial
panoramas (narrower horizontal / vertical field of view).
"""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OG_WIDTH = 1200
OG_HEIGHT = 630
OG_MAX_BYTES = 300 * 1024
# Long edge the panorama is reduced to before sampling previews / video frames.
SAMPLE_MAX_WIDTH = 4096


def load_equirect(path: Path) -> np.ndarray:
    """Read the panorama as BGR, downscaled to at most SAMPLE_MAX_WIDTH wide."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not decode panorama {path.name}.")
    h, w = bgr.shape[:2]
    if w > SAMPLE_MAX_WIDTH:
        scale = SAMPLE_MAX_WIDTH / w
        bgr = cv2.resize(bgr, (SAMPLE_MAX_WIDTH, max(2, round(h * scale))), interpolation=cv2.INTER_AREA)
    return bgr


def infer_fov(width: int, height: int, haov: float | None = None, vaov: float | None = None) -> tuple[float, float]:
    """Horizontal / vertical angle of view in degrees, from metadata or the 2:1 aspect."""
    if haov and vaov and haov > 0 and vaov > 0:
        return float(min(360.0, haov)), float(min(180.0, vaov))
    aspect = width / max(1, height)
    if abs(aspect - 2.0) < 0.06:
        return 360.0, 180.0
    if aspect > 2.0:
        return 360.0, min(180.0, 360.0 / aspect)
    return min(360.0, 180.0 * aspect), 180.0


def _camera_rays(out_w: int, out_h: int, hfov_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit ray directions (x right, y up, z forward) for a rectilinear camera."""
    f = (out_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    xs = (np.arange(out_w, dtype=np.float32) - (out_w - 1) / 2.0) / f
    ys = -(np.arange(out_h, dtype=np.float32) - (out_h - 1) / 2.0) / f
    x, y = np.meshgrid(xs, ys)
    z = np.ones_like(x)
    norm = np.sqrt(x * x + y * y + z * z)
    return x / norm, y / norm, z / norm


def _planet_rays(out_w: int, out_h: int, zoom: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rays for a stereographic 'tiny planet' looking straight down at the nadir."""
    scale = zoom / (min(out_w, out_h) / 2.0)
    xs = (np.arange(out_w, dtype=np.float32) - (out_w - 1) / 2.0) * scale
    ys = (np.arange(out_h, dtype=np.float32) - (out_h - 1) / 2.0) * scale
    px, py = np.meshgrid(xs, ys)
    r2 = px * px + py * py
    # Inverse stereographic projection from the zenith onto the unit sphere; the nadir sits at the
    # image centre and the horizon becomes the ring at radius `zoom` / 2 in normalised units.
    denom = 1.0 + r2 / 4.0
    dx = px / denom
    dz = -py / denom
    dy = -(1.0 - r2 / 4.0) / denom
    return dx.astype(np.float32), dy.astype(np.float32), dz.astype(np.float32)


def _rotate_pitch(x: np.ndarray, y: np.ndarray, z: np.ndarray, pitch_deg: float):
    if abs(pitch_deg) < 1e-6:
        return x, y, z
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    return x, y * cp + z * sp, -y * sp + z * cp


def _lonlat(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon = np.arctan2(x, z)  # 0 = panorama centre column
    lat = np.arcsin(np.clip(y, -1.0, 1.0))
    return lon.astype(np.float32), lat.astype(np.float32)


def _sample(pano: np.ndarray, lon: np.ndarray, lat: np.ndarray, haov: float, vaov: float) -> np.ndarray:
    h, w = pano.shape[:2]
    haov_r, vaov_r = math.radians(haov), math.radians(vaov)
    u = 0.5 + lon / haov_r
    v = 0.5 - lat / vaov_r
    full = haov >= 355.0
    if full:
        u = np.mod(u, 1.0)
    map_x = (u * w - 0.5).astype(np.float32)
    map_y = np.clip(v * h - 0.5, 0, h - 1).astype(np.float32)
    if full:
        # Pad one column on each side so bilinear sampling wraps across the 360° seam.
        padded = cv2.copyMakeBorder(pano, 0, 0, 1, 1, cv2.BORDER_WRAP)
        out = cv2.remap(padded, map_x + 1.0, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        out = cv2.remap(pano, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(21, 31, 10))
    if not full or vaov < 178.0:
        outside = (u < 0) | (u > 1) | (v < 0) | (v > 1)
        out[outside] = (21, 31, 10)
    return out


def render_view(
    pano: np.ndarray,
    out_w: int,
    out_h: int,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    hfov_deg: float = 100.0,
    haov: float = 360.0,
    vaov: float = 180.0,
) -> np.ndarray:
    x, y, z = _camera_rays(out_w, out_h, hfov_deg)
    x, y, z = _rotate_pitch(x, y, z, pitch_deg)
    lon, lat = _lonlat(x, y, z)
    lon = lon + math.radians(yaw_deg)
    lon = np.mod(lon + math.pi, 2 * math.pi) - math.pi
    return _sample(pano, lon, lat, haov, vaov)


def render_planet(pano: np.ndarray, out_w: int, out_h: int, spin_deg: float = 0.0, zoom: float = 4.4,
                  haov: float = 360.0, vaov: float = 180.0) -> np.ndarray:
    x, y, z = _planet_rays(out_w, out_h, zoom)
    lon, lat = _lonlat(x, y, z)
    lon = np.mod(lon + math.radians(spin_deg) + math.pi, 2 * math.pi) - math.pi
    return _sample(pano, lon, lat, haov, vaov)


# ---------------------------------------------------------------------------------------------
# Open Graph preview card
# ---------------------------------------------------------------------------------------------

def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _draw_badge(img: Image.Image) -> None:
    """'360°' pill and a 'Tap to look around' hint, so the card reads as interactive."""
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    # Soft bottom gradient for legibility
    grad_h = 170
    grad = Image.new("L", (1, grad_h))
    for i in range(grad_h):
        grad.putpixel((0, i), int(170 * (i / grad_h) ** 1.6))
    shade = Image.new("RGBA", (w, grad_h), (10, 31, 21, 255))
    shade.putalpha(grad.resize((w, grad_h)))
    img.paste(shade, (0, h - grad_h), shade)

    pill_font = _font(46)
    label = "360°"
    tb = draw.textbbox((0, 0), label, font=pill_font)
    pw, ph = tb[2] - tb[0] + 44, tb[3] - tb[1] + 28
    x0, y0 = 36, h - ph - 36
    draw.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=ph // 2, fill=(160, 234, 61, 245))
    draw.text((x0 + 22 - tb[0], y0 + 14 - tb[1]), label, font=pill_font, fill=(10, 31, 21, 255))

    hint_font = _font(34)
    hint = "Tap to look around"
    hb = draw.textbbox((0, 0), hint, font=hint_font)
    hy = y0 + (ph - (hb[3] - hb[1])) // 2 - hb[1]
    draw.text((x0 + pw + 22, hy), hint, font=hint_font, fill=(246, 250, 241, 255))


def encode_jpeg_under(img: Image.Image, max_bytes: int = OG_MAX_BYTES) -> bytes:
    data = b""
    for quality in (86, 80, 74, 68, 60, 52, 45):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data
    return data


def render_og_image(pano: np.ndarray, haov: float, vaov: float, style: str = "wide") -> bytes:
    """1200x630 JPEG (< 300 KB) preview card: a wide-angle view or a tiny planet."""
    if style == "planet" and haov >= 355.0:
        planet = render_planet(pano, OG_HEIGHT, OG_HEIGHT, haov=haov, vaov=vaov)
        # Wide card: blurred wide view as the backdrop, the planet centred on top.
        back = render_view(pano, OG_WIDTH // 4, OG_HEIGHT // 4, hfov_deg=120.0, haov=haov, vaov=vaov)
        back = cv2.GaussianBlur(cv2.resize(back, (OG_WIDTH, OG_HEIGHT)), (0, 0), 18)
        back = (back * 0.55).astype(np.uint8)
        x0 = (OG_WIDTH - OG_HEIGHT) // 2
        back[:, x0 : x0 + OG_HEIGHT] = planet
        frame = back
    else:
        hfov = 110.0 if haov >= 355.0 else min(110.0, haov * 0.9)
        frame = render_view(pano, OG_WIDTH, OG_HEIGHT, yaw_deg=0.0, pitch_deg=-4.0, hfov_deg=hfov, haov=haov, vaov=vaov)
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    _draw_badge(img)
    return encode_jpeg_under(img)


# ---------------------------------------------------------------------------------------------
# Pan video (H.264 MP4)
# ---------------------------------------------------------------------------------------------

VIDEO_SIZES = {
    "portrait": (720, 1280),   # WhatsApp Status / Instagram Stories / Reels
    "landscape": (1280, 720),
    "square": (1080, 1080),
}


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def iter_pan_frames(
    pano: np.ndarray,
    haov: float,
    vaov: float,
    size: tuple[int, int],
    seconds: float,
    fps: int,
    style: str = "pan",
):
    """
    Yield BGR frames. A yaw turn only shifts longitude, i.e. a constant horizontal offset in the
    equirect, so the sampling maps are built once and each frame is one add + one remap.
    """
    out_w, out_h = size
    n = max(1, int(round(seconds * fps)))
    full = haov >= 355.0
    h, w = pano.shape[:2]
    if style == "planet" and full:
        x, y, z = _planet_rays(out_w, out_h, zoom=4.4 if out_w >= out_h else 3.6)
        hfov = 0.0
    else:
        hfov = 75.0 if out_h > out_w else 95.0
        if not full:
            hfov = min(hfov, haov * 0.8)
        x, y, z = _camera_rays(out_w, out_h, hfov)
        x, y, z = _rotate_pitch(x, y, z, -3.0)
    lon0, lat = _lonlat(x, y, z)
    u0 = 0.5 + lon0 / math.radians(haov)
    v = 0.5 - lat / math.radians(vaov)
    map_y = np.clip(v * h - 0.5, 0, h - 1).astype(np.float32)
    v_out = (v < 0) | (v > 1) if vaov < 178.0 else None
    bg = (21, 31, 10)
    src = cv2.copyMakeBorder(pano, 0, 0, 1, 1, cv2.BORDER_WRAP) if full else pano
    base_x = (u0 * w - 0.5).astype(np.float32)
    amp = max(0.0, haov / 2.0 - hfov / 2.0)
    for i in range(n):
        t = i / n
        if full:
            # One full turn; mod keeps x in [0, w) and the 1-px wrap padding covers the seam.
            map_x = np.mod(base_x + np.float32(w * t), np.float32(w)) + np.float32(1.0)
            frame = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            outside = v_out
        else:
            # Ease back and forth across the captured range.
            yaw = amp * math.sin(2 * math.pi * t)
            map_x = base_x + np.float32(w * yaw / haov)
            frame = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
            u_out = (map_x < -0.5) | (map_x > w - 0.5)
            outside = u_out if v_out is None else (u_out | v_out)
        if outside is not None:
            frame[outside] = bg
        yield frame


def render_pan_video(
    pano: np.ndarray,
    out_path: Path,
    haov: float,
    vaov: float,
    aspect: str = "portrait",
    seconds: float = 8.0,
    fps: int = 30,
    style: str = "pan",
    timeout_sec: float = 300.0,
) -> dict:
    """Encode an H.264 / yuv420p / faststart MP4 that plays everywhere (WhatsApp, Instagram)."""
    out_w, out_h = VIDEO_SIZES.get(aspect, VIDEO_SIZES["portrait"])
    seconds = float(min(10.0, max(6.0, seconds)))
    tmp_path = out_path.with_suffix(".tmp.mp4")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        # Dev fallback (e.g. Windows Media Foundation through OpenCV). Production images ship
        # ffmpeg, whose libx264 output is the one tuned for messengers (yuv420p + faststart).
        frames = iter_pan_frames(pano, haov, vaov, (out_w, out_h), seconds, fps, style)
        if not _encode_with_opencv(frames, tmp_path, out_w, out_h, fps):
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError("No H.264 encoder available (install ffmpeg).")
        tmp_path.replace(out_path)
        return {"width": out_w, "height": out_h, "seconds": seconds, "fps": fps,
                "bytes": out_path.stat().st_size, "encoder": "opencv"}
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-profile:v", "high", "-level", "4.0", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-an", str(tmp_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdin is not None
        for frame in iter_pan_frames(pano, haov, vaov, (out_w, out_h), seconds, fps, style):
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        # communicate() flushes and closes stdin itself (closing it first raises "flush of closed file").
        _, err = proc.communicate(timeout=timeout_sec)
    except Exception:
        proc.kill()
        tmp_path.unlink(missing_ok=True)
        raise
    if proc.returncode != 0 or not tmp_path.is_file():
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {(err or b'').decode(errors='replace')[-400:]}")
    tmp_path.replace(out_path)
    return {"width": out_w, "height": out_h, "seconds": seconds, "fps": fps,
            "bytes": out_path.stat().st_size, "encoder": "libx264"}


def h264_encoder_available() -> bool:
    if find_ffmpeg():
        return True
    with tempfile.TemporaryDirectory() as tmp:
        writer = _open_opencv_writer(Path(tmp) / "probe.mp4", 64, 64, 30)
        if writer is None:
            return False
        writer.release()
        return True


def _open_opencv_writer(path: Path, w: int, h: int, fps: int):
    backends = [cv2.CAP_MSMF, cv2.CAP_ANY] if hasattr(cv2, "CAP_MSMF") else [cv2.CAP_ANY]
    for backend in backends:
        for code in ("avc1", "H264"):
            try:
                writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*code), fps, (w, h))
            except cv2.error:
                continue
            if writer.isOpened():
                return writer
            writer.release()
    return None


def _encode_with_opencv(frames, path: Path, w: int, h: int, fps: int) -> bool:
    writer = _open_opencv_writer(path, w, h, fps)
    if writer is None:
        return False
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0
