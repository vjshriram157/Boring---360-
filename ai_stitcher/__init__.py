"""Boring360 in-house 360 stitching engine (ALIKED + LightGlue, LoFTR fallback, cv2.detail).

Select it in the app with BORING360_STITCH_ENGINE=ai (or job option {"engine": "ai"}).
"""
from .engine import configure_inpainter, configure_remote_matcher, stitch

__all__ = ["stitch", "configure_remote_matcher", "configure_inpainter"]
