import logging
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("boring360.ai")

AI_MODEL_NAME = "RealESRGAN_x2plus"
REALESRGAN_X2PLUS_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
)

DEFAULT_TILE_SIZE = 256
DEFAULT_TILE_PAD = 16
MAX_FINAL_OUTPUT_WIDTH = 4096
AI_TARGET_OUTPUT_WIDTH = int(os.environ.get("AI_TARGET_OUTPUT_WIDTH", "4096"))
DEFAULT_TIMEOUT_SEC = float(os.environ.get("AI_ENHANCE_TIMEOUT_SEC", "300"))


class ResidualDenseBlock(nn.Module):
    """5-layer dense block matching the official BasicSR / Real-ESRGAN architecture."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block."""

    def __init__(self, num_feat: int, num_grow_ch: int = 32) -> None:
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Official RealESRGAN_x2plus generator architecture (pixel_unshuffle x2 + 23 RRDB blocks)."""

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 2,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ) -> None:
        super().__init__()
        self.scale = scale
        if scale == 2:
            num_in_ch = num_in_ch * 4
        elif scale == 1:
            num_in_ch = num_in_ch * 16

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = F.pixel_unshuffle(x, downscale_factor=2)
        elif self.scale == 1:
            feat = F.pixel_unshuffle(x, downscale_factor=4)
        else:
            feat = x

        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def _bgr_to_nchw_rgb(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])


def _nchw_rgb_to_bgr(tensor: np.ndarray) -> np.ndarray:
    chw = np.clip(tensor[0], 0.0, 1.0)
    rgb = (np.transpose(chw, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _apply_luminance_detail_and_clahe(bgr_img: np.ndarray) -> np.ndarray:
    """
    Apply gentle CLAHE micro-contrast and a luminance-only unsharp mask in CIE LAB
    so indoor edges and textures stay crisp without introducing chroma color noise.
    """
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.35, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    l_contrast = cv2.addWeighted(l_chan, 0.55, l_clahe, 0.45, 0)

    l_blur = cv2.GaussianBlur(l_contrast, (0, 0), sigmaX=1.1, sigmaY=1.1)
    l_sharp = cv2.addWeighted(l_contrast, 1.22, l_blur, -0.22, 0)

    merged = cv2.merge((l_sharp, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class RealESRGANEnhancer:
    """
    Self-hosted RealESRGAN_x2plus enhancer supporting:
      1. PyTorch CUDA (half=True)
      2. ONNX Runtime DirectML GPU (DmlExecutionProvider on Windows AMD/Intel/NVIDIA iGPUs)
      3. PyTorch CPU fallback (half=False)
    """

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.weights_dir = base_dir / "weights"
        self.weights_path = self.weights_dir / "RealESRGAN_x2plus.pth"
        self.onnx_path = self.weights_dir / "RealESRGAN_x2plus.onnx"
        self.ncnn_bin_path = base_dir / "bin" / "realesrgan-ncnn-vulkan.exe"

        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._backend: str = "uninitialized"
        self._pt_model: RRDBNet | None = None
        self._pt_device: torch.device = torch.device("cpu")
        self._pt_half: bool = False
        self._ort_session: Any = None
        self._init_error: str | None = None

    def ensure_weights(self) -> Path:
        """Download official RealESRGAN_x2plus.pth weights if missing."""
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        if self.weights_path.is_file() and self.weights_path.stat().st_size > 1_000_000:
            return self.weights_path

        tmp_path = self.weights_path.with_suffix(".pth.part")
        logger.info("Downloading %s weights from %s...", AI_MODEL_NAME, REALESRGAN_X2PLUS_URL)
        req = urllib.request.Request(REALESRGAN_X2PLUS_URL, headers={"User-Agent": "Boring360/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp_path.open("wb") as out_file:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_file.write(chunk)
        tmp_path.replace(self.weights_path)
        logger.info("Saved %s (%d bytes)", self.weights_path, self.weights_path.stat().st_size)
        return self.weights_path

    def _load_pytorch_model(self) -> RRDBNet:
        weights_path = self.ensure_weights()
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        state = ckpt.get("params_ema") or ckpt.get("params") or ckpt
        model = RRDBNet(num_in_ch=3, num_out_ch=3, scale=2, num_feat=64, num_block=23, num_grow_ch=32)
        model.load_state_dict(state, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    def _ensure_onnx_exported(self, pt_model: RRDBNet) -> Path:
        if self.onnx_path.is_file() and self.onnx_path.stat().st_size > 1_000_000:
            return self.onnx_path

        tmp_onnx = self.onnx_path.with_suffix(".onnx.part")
        logger.info("Exporting %s to ONNX for DirectML/ORT inference...", AI_MODEL_NAME)
        dummy = torch.rand(1, 3, 256, 256)
        torch.onnx.export(
            pt_model,
            dummy,
            str(tmp_onnx),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "output": {2: "out_height", 3: "out_width"}},
            opset_version=18,
            dynamo=False,
        )
        tmp_onnx.replace(self.onnx_path)
        logger.info("Exported %s (%d bytes)", self.onnx_path, self.onnx_path.stat().st_size)
        return self.onnx_path

    def initialize(self) -> bool:
        """Lazily initialize the fastest available inference backend."""
        with self._lock:
            if self._pt_model is not None or self._ort_session is not None:
                return True
            try:
                self.ensure_weights()
                if torch.cuda.is_available():
                    model = self._load_pytorch_model().cuda().half()
                    self._pt_model = model
                    self._pt_device = torch.device("cuda")
                    self._pt_half = True
                    self._backend = "pytorch-cuda"
                    self._init_error = None
                    logger.info("%s initialized on CUDA (half=True)", AI_MODEL_NAME)
                    return True

                try:
                    import onnxruntime as ort

                    providers = ort.get_available_providers()
                    if "DmlExecutionProvider" in providers:
                        if not (self.onnx_path.is_file() and self.onnx_path.stat().st_size > 1_000_000):
                            pt_model = self._load_pytorch_model()
                            self._ensure_onnx_exported(pt_model)
                            del pt_model
                        self._ort_session = ort.InferenceSession(
                            str(self.onnx_path),
                            providers=["DmlExecutionProvider", "CPUExecutionProvider"],
                        )
                        self._backend = "onnxruntime-directml"
                        self._init_error = None
                        logger.info("%s initialized with DirectML GPU acceleration", AI_MODEL_NAME)
                        return True
                except Exception as dml_exc:
                    logger.warning("DirectML initialization skipped (%s); using PyTorch CPU.", dml_exc)

                self._pt_model = self._load_pytorch_model()
                self._pt_device = torch.device("cpu")
                self._pt_half = False
                self._backend = "pytorch-cpu"
                self._init_error = None
                logger.info("%s initialized on PyTorch CPU (half=False)", AI_MODEL_NAME)
                return True
            except Exception as exc:
                self._init_error = str(exc)
                logger.warning("Failed to initialize %s: %s", AI_MODEL_NAME, exc)
                return False

    def load_cpu(self) -> bool:
        """Load weights onto CPU only (Modal memory-snapshot phase, before a GPU is attached)."""
        with self._lock:
            if self._pt_model is not None:
                return True
            try:
                self._pt_model = self._load_pytorch_model()
                self._pt_device = torch.device("cpu")
                self._pt_half = False
                self._backend = "pytorch-cpu"
                self._init_error = None
                return True
            except Exception as exc:
                self._init_error = str(exc)
                logger.warning("Failed to load %s on CPU: %s", AI_MODEL_NAME, exc)
                return False

    def move_to_cuda(self) -> bool:
        """Move a CPU-loaded model onto CUDA in FP16 (after snapshot restore)."""
        with self._lock:
            if self._pt_model is None or not torch.cuda.is_available():
                return False
            self._pt_model = self._pt_model.cuda().half()
            self._pt_device = torch.device("cuda")
            self._pt_half = True
            self._backend = "pytorch-cuda"
            logger.info("%s moved to CUDA (half=True)", AI_MODEL_NAME)
            return True

    def status(self) -> dict[str, Any]:
        ready = (self._pt_model is not None) or (self._ort_session is not None)
        return {
            "ai_enhanced": ready,
            "ai_ready": ready,
            "ai_model": AI_MODEL_NAME,
            "ai_backend": self._backend,
            "ai_weights_ready": self.weights_path.is_file() and self.weights_path.stat().st_size > 1_000_000,
            "cuda_available": torch.cuda.is_available(),
            "ncnn_fallback_present": self.ncnn_bin_path.is_file(),
            **({"ai_error": self._init_error} if self._init_error else {}),
        }

    def _run_tile(self, tile_nchw: np.ndarray) -> np.ndarray:
        # RealESRGAN_x2plus applies pixel_unshuffle(2), so spatial dims must be even.
        _, _, h, w = tile_nchw.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            tile_nchw = np.pad(tile_nchw, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

        if self._ort_session is not None:
            out = self._ort_session.run(None, {"input": tile_nchw})[0]
        elif self._pt_model is not None:
            tensor = torch.from_numpy(tile_nchw).to(self._pt_device)
            if self._pt_half:
                tensor = tensor.half()
            with torch.inference_mode():
                out = self._pt_model(tensor).float().cpu().numpy()
        else:
            raise RuntimeError("AI enhancer backend is not initialized.")

        if pad_h or pad_w:
            out = out[:, :, : h * 2, : w * 2]
        return out

    def enhance_bgr(
        self,
        bgr_img: np.ndarray,
        is_full_360: bool = False,
        outscale: int = 2,
        tile_size: int = DEFAULT_TILE_SIZE,
        tile_pad: int = DEFAULT_TILE_PAD,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        ai_quality: str = "4k",
        target_width: int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Enhance a BGR panorama with tiled RealESRGAN_x2plus inference followed by a
        luminance-only CLAHE + unsharp detail pass.
        Wraps horizontal edges across 0°/360° when is_full_360=True so seams stay invisible.
        """
        if not self.initialize():
            raise RuntimeError(self._init_error or "RealESRGAN_x2plus initialization failed.")

        start_ts = time.perf_counter()
        quality_mode = "2k" if str(ai_quality).strip().lower() == "2k" else "4k"

        # In 4K mode, target 4096x2048 final width (so 2048x1024 input upscales 2x cleanly without downscaling).
        # In 2K mode, target 2048x1024 final width (1024x512 input -> 2048x1024).
        if target_width:
            target_final_w = int(target_width)
        elif quality_mode == "2k":
            target_final_w = 2048
        else:
            target_final_w = min(MAX_FINAL_OUTPUT_WIDTH, max(2048, AI_TARGET_OUTPUT_WIDTH))
        max_input_w = max(512, target_final_w // max(1, outscale))
        work_img = bgr_img
        if work_img.shape[1] > max_input_w:
            scale_down = max_input_w / float(work_img.shape[1])
            new_h = max(32, int(round(work_img.shape[0] * scale_down)))
            # Keep dimensions even for 2x pixel_unshuffle
            new_w = max_input_w - (max_input_w % 2)
            new_h = new_h - (new_h % 2)
            work_img = cv2.resize(work_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        orig_h, orig_w = work_img.shape[:2]

        # Circular horizontal wrap padding eliminates seam discontinuities at 0°/360°
        wrap_pad = min(tile_pad, orig_w // 4) if is_full_360 and orig_w >= 64 else 0
        if wrap_pad > 0:
            left_strip = work_img[:, -wrap_pad:]
            right_strip = work_img[:, :wrap_pad]
            work_img = np.concatenate([left_strip, work_img, right_strip], axis=1)

        inp_nchw = _bgr_to_nchw_rgb(work_img)
        _, _, height, width = inp_nchw.shape
        scale = 2

        out_height = height * scale
        out_width = width * scale
        output_nchw = np.zeros((1, 3, out_height, out_width), dtype=np.float32)

        tiles_x = max(1, (width + tile_size - 1) // tile_size)
        tiles_y = max(1, (height + tile_size - 1) // tile_size)

        with self._infer_lock:
            for y in range(tiles_y):
                for x in range(tiles_x):
                    if timeout_sec > 0 and (time.perf_counter() - start_ts) > timeout_sec:
                        raise TimeoutError(
                            f"{AI_MODEL_NAME} exceeded {timeout_sec:.0f}s budget at tile ({x + 1}/{tiles_x}, {y + 1}/{tiles_y})."
                        )

                    ofs_x = x * tile_size
                    ofs_y = y * tile_size
                    in_start_x = ofs_x
                    in_end_x = min(ofs_x + tile_size, width)
                    in_start_y = ofs_y
                    in_end_y = min(ofs_y + tile_size, height)

                    pad_start_x = max(in_start_x - tile_pad, 0)
                    pad_end_x = min(in_end_x + tile_pad, width)
                    pad_start_y = max(in_start_y - tile_pad, 0)
                    pad_end_y = min(in_end_y + tile_pad, height)

                    tile = inp_nchw[:, :, pad_start_y:pad_end_y, pad_start_x:pad_end_x]
                    out_tile = self._run_tile(tile)

                    out_start_x = in_start_x * scale
                    out_end_x = in_end_x * scale
                    out_start_y = in_start_y * scale
                    out_end_y = in_end_y * scale

                    crop_start_x = (in_start_x - pad_start_x) * scale
                    crop_end_x = crop_start_x + (in_end_x - in_start_x) * scale
                    crop_start_y = (in_start_y - pad_start_y) * scale
                    crop_end_y = crop_start_y + (in_end_y - in_start_y) * scale

                    output_nchw[:, :, out_start_y:out_end_y, out_start_x:out_end_x] = out_tile[
                        :, :, crop_start_y:crop_end_y, crop_start_x:crop_end_x
                    ]

        enhanced_bgr = _nchw_rgb_to_bgr(output_nchw)
        if wrap_pad > 0:
            crop_x = wrap_pad * scale
            enhanced_bgr = enhanced_bgr[:, crop_x : crop_x + orig_w * scale]

        enhanced_bgr = _apply_luminance_detail_and_clahe(enhanced_bgr)

        # Ensure output respects selected mode target width (4096px for 4K, 2048px for 2K)
        if enhanced_bgr.shape[1] > target_final_w:
            ratio = target_final_w / float(enhanced_bgr.shape[1])
            target_h = max(32, int(round(enhanced_bgr.shape[0] * ratio)))
            enhanced_bgr = cv2.resize(
                enhanced_bgr, (target_final_w, target_h), interpolation=cv2.INTER_AREA
            )

        elapsed_ms = int(round((time.perf_counter() - start_ts) * 1000))
        return enhanced_bgr, {
            "ai_enhanced": True,
            "ai_model": AI_MODEL_NAME,
            "ai_backend": self._backend,
            "ai_quality": quality_mode,
            "ai_precision": "fp16" if self._pt_half else "fp32",
            "ai_duration_ms": elapsed_ms,
        }
