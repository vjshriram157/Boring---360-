"""Side-by-side crops of the same capture stitched at two widths (e.g. 4K vs 8K).

    python -m ai_stitcher.compare_res LOW.jpg HIGH.jpg OUT_DIR [--low-raw X --high-raw Y]

The low-res crop is upscaled to the high-res pixel grid with Lanczos, so both are shown at the
same zoom (what a viewer zoomed into the low-res image would show at best). Per region it also
reports the Laplacian variance of each crop, a rough measure of resolvable detail.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

# name -> (x0, y0, x1, y1), fractions of the equirect (scene c830_base)
REGIONS = {
    "doors_signage": (0.3125, 0.375, 0.46875, 0.625),
    "desks_chairs": (0.125, 0.40, 0.30, 0.60),
    "lounge_sofas": (0.65, 0.33, 0.82, 0.58),
    "tiled_floor": (0.06, 0.62, 0.22, 0.80),
    "sign_text": (0.03, 0.15, 0.13, 0.42),
}


def _lap_var(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (min(out.shape[1], 18 * len(text) + 20), 44), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _crop_pair(low: np.ndarray, high: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    H, W = high.shape[:2]
    x0, y0, x1, y1 = (int(round(box[0] * W)), int(round(box[1] * H)), int(round(box[2] * W)), int(round(box[3] * H)))
    hc = high[y0:y1, x0:x1]
    h, w = low.shape[:2]
    lc = low[int(round(box[1] * h)):int(round(box[3] * h)), int(round(box[0] * w)):int(round(box[2] * w))]
    lc = cv2.resize(lc, (hc.shape[1], hc.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    return lc, hc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("low")
    ap.add_argument("high")
    ap.add_argument("out_dir")
    ap.add_argument("--low-raw")
    ap.add_argument("--high-raw")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    low, high = cv2.imread(args.low), cv2.imread(args.high)
    lw, hw = low.shape[1], high.shape[1]
    raws = None
    if args.low_raw and args.high_raw:
        raws = cv2.imread(args.low_raw), cv2.imread(args.high_raw)

    report = {"low": f"{lw}x{low.shape[0]}", "high": f"{hw}x{high.shape[0]}", "regions": {}}
    for name, box in REGIONS.items():
        lc, hc = _crop_pair(low, high, box)
        rec = {"final_lapvar_low_upscaled": round(_lap_var(lc), 1), "final_lapvar_high": round(_lap_var(hc), 1)}
        rows = [np.hstack([_label(lc, f"{lw // 1024}K final (upscaled to match)"), _label(hc, f"{hw // 1024}K final")])]
        if raws is not None:
            lr, hr = _crop_pair(raws[0], raws[1], box)
            rec.update(raw_lapvar_low_upscaled=round(_lap_var(lr), 1), raw_lapvar_high=round(_lap_var(hr), 1))
            rows.append(np.hstack([_label(lr, f"{lw // 1024}K raw, no sharpening"), _label(hr, f"{hw // 1024}K raw, no sharpening")]))
        sheet = np.vstack(rows)
        cv2.imwrite(str(out / f"cmp_{name}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        report["regions"][name] = rec
    (out / "compare.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
