# ai_stitcher: in-house 360° stitching engine

`ai_stitcher` is a stitching engine that does not use Hugin. It runs on branch `feat/ai-2k-stitcher`
and is switched on with `BORING360_STITCH_ENGINE=ai`. You can also pick it per job with
`options.engine = "ai"` or per replay with `POST /replay/<job>` and `{"engine": "ai"}`. The default
engine is still Hugin.

If the ai engine fails, `_run_stitch_job` falls back to the current Hugin → OpenCV path and records
the reason in `ai_engine_fallback_reason`.

The engine has **no person or face detection and no blurring**. People are left exactly as they
were captured. `GraphCutSeamFinder(COST_COLOR_GRAD)` places seams through low-gradient regions,
which keeps them off people. The YOLOv8n-seg step in the current Hugin pipeline is untouched, so
the three-way comparison is fair.

## Pipeline

| Stage (timer key) | What it does |
|---|---|
| `ai_load` | Decodes the frames and builds K from each frame's HFOV. |
| `ai_matching` | Builds candidate pairs from gyro priors (optical axes within 70° of each other). Matches each pair with **ALIKED + LightGlue** and verifies it with MAGSAC homography. Pairs with fewer than 35 inliers fall back to **Kornia LoFTR** (`BORING360_LOFTR_WEIGHTS`, default `indoor_new`), and the result with more inliers wins. On Modal, this stage runs on the T4 `GpuWorker` (`match_frames_ai`). |
| `ai_alignment` | Detects the sign convention of the gyro fields automatically, then runs a **rotation-only bundle adjustment** in SciPy (sparse TRF, IRLS Huber weights on matches, quadratic gyro priors, a shared focal scale, and whole-pair rejection). The gauge is fitted to the consensus of the priors with Kabsch, so the horizon is levelled by every frame's pitch. Roll priors are used only when the phone actually reports roll. |
| `ai_warp` | Warps to equirectangular with a bicubic `cv2.remap`, using exactly the `cv2.detail` SphericalWarper projection, plus optional shared k1/k2 radial distortion. The pole and wrap ROIs are computed correctly (see the findings below). Copies are added at ±W for the 0/360° wrap. |
| `ai_exposure` | `BlocksGainCompensator`, estimated at a 1024 px working width. |
| `ai_seams` | `GraphCutSeamFinder(COST_COLOR_GRAD)`, run at a 1280 px working width. |
| `ai_blend` | `MultiBandBlender`. Crops the wrap padding and rolls the anchor frame to the centre of the image. |
| `ai_encode` | Writes a JPEG at exactly 2:1. `app.py` then adds GPano XMP with `inject_gpano_xmp`. |

## Tests and benchmarks

**Geometry tests.** These run on CPU without torch. They render synthetic captures from a
known panorama, add gyro noise and up to ±25° of unreported hand roll, and then assert:

- 2:1 output;
- median ray error below 0.1°;
- yaw drift of 3 px or less;
- MAE below 14;
- a continuous wrap.

They also check that the remap matches `cv2.PyRotationWarper` pixel for pixel.

```powershell
.\venv\Scripts\python.exe -m ai_stitcher.tests.test_engine
```

**Local benchmark.** This uses the SIFT development matcher, because PyTorch is blocked by
Windows Application Control on the dev PC:

```powershell
.\venv\Scripts\python.exe -m ai_stitcher.bench --engines ai --matcher sift ai_stitcher\bench_data\7e1017023e34 ai_stitcher\bench_data\357f18231505
```

**Three-way benchmark on Modal.** This compares Legacy (`cv2.Stitcher`), Current (Hugin +
SuperPoint/LightGlue) and AI, on a CPU container (4 vCPU / 8 GiB) and a T4 container. It is an
ephemeral app: no deploy, and it does not touch the staging volume.

```powershell
modal run ai_stitcher/modal_bench.py
```

Results go to `bench_results/modal/<capture>/<engine>_<cpu|gpu>.jpg` and `results.json`.

## Captures

Both captures were pulled from the staging volume's archived inputs.

| Capture | Frames | Scene | Layout | Gyro roll |
|---|---:|---|---|---|
| `7e1017023e34` | 30 × 1536×2048 | Office, with people | 10 horizon, 9 at +45°, zenith, 9 at −45°, nadir | Reported. Detected convention: roll −1. |
| `357f18231505` | 31 × 600×800 | Bedroom | 12 horizon, 8 at ±35°, zenith, nadir, plus 1 extra | Always 0, so treated as unmeasured |

## Results

### Local: ai engine, SIFT dev matcher, Windows laptop CPU, 2560×1280

All times are in milliseconds.

| Capture | load | matching | alignment | warp | exposure | seams | blend | encode | **total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7e1017023e34 | 1092 | 4821 | 12018 | 2735 | 4811 | 4403 | 777 | 22 | **30.7 s** |
| 357f18231505 | 192 | 8504 | 23815 | 2904 | 7367 | 5544 | 825 | 27 | **49.2 s** |

| Capture | Coverage | Horizon band | Wrap seam ratio | Alignment (median ray error) | Notes |
|---|---:|---:|---:|---:|---|
| 7e1017023e34 | 100% | 100% | 1.21 | 0.75° | SIFT finds few matches on the office's blank walls and ceiling (median 16 inliers), and 40 pairs were rejected. Even so, the output is clean and level, and people are intact. |
| 357f18231505 | 99.95% | 100% | 1.08 | 0.021° | The output is tilted, and so is Hugin's output for this capture. Its priors are not gravity-referenced (see the findings). |

A wrap seam ratio of 1.0 means the 0/360° edge is as smooth as any other column.

### Modal three-way comparison (deep matchers)

Run on 2026-12-03 with `modal run ai_stitcher/modal_bench.py`. Each container had 4 vCPU and
8 GiB, and the GPU rows also had a T4. The output was 2560×1280 with GPano XMP.

Model load is excluded from the timings, because production restores the models from a memory
snapshot. It took 13–17 s per container.

Costs are Modal list price for the stitch wall time on that container. In production, only the
matching call runs on the GPU worker, so the GPU rows overstate per-job cost for both deep engines.

**Wall time and cost**

| Capture | Engine | CPU wall | CPU cost | T4 wall | T4 cost |
|---|---|---:|---:|---:|---:|
| 7e1017023e34 (office, 30 frames) | Legacy `cv2.Stitcher` | 94.9 s | $0.0067 | — | — |
| | Current Hugin + SuperPoint/LightGlue | 131.3 s | $0.0092 | 50.4 s | $0.0118 |
| | **AI** ALIKED/LightGlue + LoFTR | 211.3 s | $0.0148 | **32.0 s** | **$0.0075** |
| 357f18231505 (bedroom, 31 frames) | Legacy | 96.9 s | $0.0068 | — | — |
| | Current | 84.7 s | $0.0059 | 41.0 s | $0.0096 |
| | **AI** | 160.5 s | $0.0113 | **28.0 s** | **$0.0066** |

**Stage times on T4 (ms)**

| Capture | Engine | Matching | Alignment | Warp / remap | Exposure + ownership | Seams + blend | Heal |
|---|---|---:|---:|---:|---:|---:|---:|
| 7e1017023e34 | Current | 5361 | 6424 + 12291 | 3388 | 5514 | 9382 | 7549 |
| | AI | 13041 | 13100 | 2053 | 307 | 2652 | — |
| 357f18231505 | Current | 4001 | 3197 + 8735 | 2984 | 3235 | 11390 | 6891 |
| | AI | 12066 | 10225 | 1587 | 331 | 3626 | — |

For Current, the alignment column is cpclean + optimise/project.

**Quality metrics**

| Capture | Engine | Coverage | Wrap seam ratio (1.0 = seamless) | Sharpness (Laplacian variance) |
|---|---|---:|---:|---:|
| 7e1017023e34 | Legacy | 99.76% (canvas 8244 px wide, padded) | **20.5** | 573 |
| | Current | 99.96% | 1.25 | 4601* |
| | AI | 99.99% | **1.09** | 715 |
| 357f18231505 | Legacy | 99.96% | 3.16 | 276 |
| | Current | 99.95% | 1.64 | 639* |
| | AI | 99.96% | **0.93** | 406 |

\* The current pipeline sharpens its inputs and output, so its Laplacian variance is mostly
amplified floor grain and JPEG noise. Treat it as a different processing style, not as more
detail. The side-by-side crops are `bench_results/modal/cmp_*.jpg`.

**AI engine internals (T4)**

| Capture | Pairs tried / linked | LoFTR fallback / won | Median inliers | BA median error before → after | Pairs rejected | Focal scale |
|---|---|---|---:|---|---:|---:|
| 7e1017023e34 | 127 / 86 | 52 / 10 | 55 | 10.17° → 0.86° | 49 | 1.223 |
| 357f18231505 | 142 / 104 | 52 / 25 | 121 | 1.51° → 0.069° | 1 | 0.998 |

**What the images show** (all six were inspected by eye)

- **People.** People are intact in both deep engines, and the AI engine has no blurring.
  - In the office, the Current output ghosts the mesh chair back and leaves LaMa smudges near the
    nadir.
  - The AI output has a single clean chair, no duplicated ceiling tubes, and continuous floor
    features. It is visibly softer, because it is not sharpened.
- **Bedroom.** All three engines produce the same tilt, which comes from the capture's priors (see
  finding 3).
  - AI and Current are otherwise comparable.
  - Legacy bends the wardrobe and duplicates the right wall.

**Verdict at 2.5K**

- **On T4, the AI engine is the fastest and cheapest.** It is 36% faster than Current on the office
  and 32% faster on the bedroom, at about 0.65× the cost. It also has the cleanest 0/360° wrap and
  no ghosting.
- **On CPU only, it is the slowest.** LoFTR runs on CPU for 52 pairs, and that alone costs 140–195 s.
  - The AI engine should only be used with the `GpuWorker`.
  - On CPU, use `BORING360_LOFTR_WEIGHTS=off`.

### Polish pass (T4, 2026-12-03)

This pass made four changes:

1. **Shared radial lens distortion (k1, k2)** in the bundle adjustment and in the spherical remap.
   - The remap inverts the model exactly with Newton steps on the radius.
   - Test case C recovers k1 = 0.080, k2 = 0.030 and the focal scale (0.9063) exactly.
2. **Bicubic final remap**, replacing bilinear.
3. **No extra sharpening inside the engine.** Production already runs `apply_luminance_detail_pass`
   (CLAHE + luma unsharp) on this engine's output, so a second pass would sharpen twice. Instead,
   the benchmark now applies that production finish to both deep engines.
4. **Results:** `bench_results/modal_polish*/`. The crop is `bench_results/polish_compare_7e10.jpg`.

| Capture | Run | Wall | Cost | Median BA error | Pairs rejected | Wrap | Sharpness raw → final |
|---|---|---:|---:|---:|---:|---:|---:|
| 7e1017023e34 | AI, before polish | 32.0 s | $0.0075 | 0.862° | 49 | 1.09 | 715 → (not finished) |
| | AI + distortion | 44.2 s | $0.0104 | 0.862° | 37 | 1.15 | 1228 → 2343 |
| | **AI, polish default** (cubic, distortion off) | 39.7 s | $0.0093 | 0.862° | 49 | 1.32 | **1201 → 2302** |
| | Current, production finish | 49.4 s | $0.0116 | — | — | 1.28 | 4600 → 8218* |
| 357f18231505 | AI, before polish | 28.0 s | $0.0066 | 0.069° | 1 | 0.93 | 406 → (not finished) |
| | AI + distortion | 40.3 s | $0.0094 | 0.069° | 1 | 1.07 | 617 → 1200 |
| | **AI, polish default** | 29.7 s | $0.0070 | 0.069° | 1 | 1.05 | **618 → 1202** |
| | Current, production finish | 41.8 s | $0.0098 | — | — | 1.81 | 639 → 1301 |

\* As noted above, Current's number on the office capture is mostly resampling grain.

**Findings**

- **Lens distortion is not what limits the office capture.** The solver found modest distortion
  (k1 −0.07, k2 +0.09), and about 0 on the bedroom capture's lens. Fewer pairs were rejected
  (49 → 37), but the median error did not move from 0.86°.
- The residual is **hand-held parallax**: the phone rotates around the wrist, not the lens.
  - Close objects (chairs 1–2 m away) then disagree by an amount that depends on their depth.
  - No rotation-only model can absorb that, Hugin's included. Its output ghosts the same chair.
  - The fix belongs in capture: a "rotate around the phone" cue, or a gimbal or tripod. It is not
    a solver problem.
- Distortion costs about 10 s (bundle adjustment, plus the per-pixel inverse in the warp) and
  gains nothing on these lenses.
  - It ships **off** by default.
  - Turn it on with `BORING360_AI_REFINE_DISTORTION=1` for ultrawide or other strongly distorted
    lenses.
- **The bicubic remap is a real gain.** Raw sharpness roughly doubles on the office capture
  (715 → 1201) and rises 1.5× on the bedroom (406 → 618), with no added grain.
  - After the production finish, the bedroom capture matches Current (1202 vs 1301).
  - The polished AI image is visibly crisper than before and has none of Current's chair ghosting.
- **Timing is noisy from run to run on Modal.** Matching alone ranged 12.1–16.1 s for the office
  capture with the same code. Even so, AI stayed faster and cheaper than Current in every run.

### Native 4K (T4, 2026-12-03)

`BORING360_NATIVE_4K=1` is the production default. With it, a 4K job passes `out_w=4096` to this
engine, which renders the sphere directly at 4096×2048 from the source pixels. There is no
RealESRGAN upscale, and the production detail pass is applied afterwards.

Command:

```powershell
modal run ai_stitcher/modal_bench.py "--cpu-engines=," --gpu-engines current,ai --out-w 4096 --out modal_4k
```

| Capture | Engine | Wall | Cost | Wrap | Sharpness raw → final |
|---|---|---:|---:|---:|---:|
| 7e1017023e34 (1536×2048 frames) | **AI** | **36.1 s** | **$0.0085 (₹0.74)** | 1.49 | 1221 → 2387 |
| | Current (Hugin) | 74.7 s | $0.0175 (₹1.54) | 1.59 | 4026 → 7359* |
| 357f18231505 (600×800 frames) | **AI** | **36.9 s** | **$0.0086 (₹0.76)** | 1.31 | 142 → 262 |
| | Current | 96.9 s | $0.0227 (₹2.00) | 2.16 | 152 → 293 |

\* As before, this is mostly resampling grain.

- **Speed and cost.** At 4K the AI engine is 2–2.6× faster and about half the cost of Current.
  - Current's seam blending and object-ownership stages grow sharply with canvas size.
  - The AI engine's 4K run costs only about 6 s more than its 2.5K run; the extra time is in warping.
- **Detail.** In the comparison `bench_results/compare_4k_7e10.jpg`, native 4K resolves the wall
  text "Enhances Human Capabilities", which the 2.5K render upscaled to 4K smears.
  - Current at 4K still ghosts the chair and breaks the desk edge.
- **Source resolution.** Native 4K only adds real detail when the frames carry it. The 1536×2048
  frames hold about 1205 px per radian, against 652 px per radian needed for 4K, so there is real
  headroom.
  - The 600×800 bedroom frames hold about 470 px per radian, so their 4K output is effectively
    upscaled (low sharpness for both engines).
  - Capture at least 1536 px on the short edge for 4K.

**Still to do**

- **Speed.** Alignment takes 10–16 s and is the slowest stage. It could be cut with fewer IRLS rounds
  or by subsampling observations.
- **Parallax.** This is a capture-guidance problem, not a stitching one: coach the user to rotate the
  phone around the lens.

## Findings

1. **OpenCV's `SphericalWarper` ROI is wrong at the poles and at the ±π cut.**
   - For a zenith frame, `detectResultRoi` starts at y = 179 instead of 0. A frame whose view crosses
     the back seam becomes 2047 px wide.
   - Using that ROI directly produced a wrap seam ratio of 17 and 31 wrap copies.
   - The fix computes the ROI ourselves, keeps the same projection, and proves the two match pixel
     for pixel. After the fix, the wrap ratio is about 1.1, and seam finding dropped from 42 s to 8 s.
2. **Gyro roll of 0 is not a measurement.** Older app builds send roll = 0 for every frame. Treating
   that as a strong prior fought the matches and flipped frames. Now, when roll is unmeasured, the
   engine first solves with a weak 30° roll prior and then solves with no roll prior.
3. **Capture `357f18231505` is tilted by its priors.** Its pitch priors are not gravity-referenced.
   Hugin produces the same tilt for this capture. A follow-up could level it from vertical lines.
4. **The focal estimate disagrees with the reported HFOV.** On `7e1017023e34`, the solved focal
   scale is 1.2155, which implies a true HFOV of about 55° rather than the 65° the app reports. The
   capture app's HFOV estimate is worth checking.

## Licences

See [`LICENSES/THIRD_PARTY_NOTICES.md`](../LICENSES/THIRD_PARTY_NOTICES.md).

- ALIKED is BSD-3-Clause. LightGlue, Kornia and the LoFTR code are Apache-2.0. All are
  commercially usable.
- The current engine uses SuperPoint, whose licence is non-commercial.
- The LoFTR `indoor_new` *weights* were trained on ScanNet, which is licensed for non-commercial
  research. Set `BORING360_LOFTR_WEIGHTS=off` until counsel clears them.
