# Boring360

> **Start here: [docs/MODAL_GUIDE.md](docs/MODAL_GUIDE.md)**. It covers how the server runs on Modal today and how to deploy and check it. Parts of this README describe the earlier Hugin-only pipeline and the older 44-photo capture.

Full-stack **360° equirectangular panorama capture, AI-assisted stitching, and interactive viewing platform** combining a React Native / Expo mobile studio, a Flask + Hugin CLI + OpenCV backend, Modal serverless cloud execution, and a web workbench.

---

## Key Capabilities

### 1. Guided 44-Target 3D Sphere Capture (`mobile/`)
- **Portrait-FOV 44-Frame Grid (`~45%–50%` Overlap):** Captures **44 overlapping frames** (`3 + 12 + 14 + 12 + 3`) calibrated for portrait phone cameras (~50° HFOV):
  - **Zenith (`+78°`):** 3 evenly spaced shots at `0°`, `120°`, `240°` yaw (`z-0`, `z-1`, `z-2`) to close the ceiling without polar pinching.
  - **Upper Ring (`+38°`):** 12 shots (`30°` yaw steps).
  - **Horizon Ring (`0°`):** 14 shots (`25.71°` yaw steps).
  - **Lower Ring (`-38°`):** 12 shots (`30°` yaw steps).
  - **Nadir (`-78°`):** 3 evenly spaced shots at `0°`, `120°`, `240°` yaw (`n-0`, `n-1`, `n-2`) to close the floor cleanly.
- **True 3D Cartesian (`X, Y, Z`) Projection & Ghost Strip:** Reconstructs a full 3D orthonormal camera basis from the device attitude quaternion/rotation matrix, projects world unit vectors via pinhole dot products (`fx`, `fy`), locks targets by true great-circle angular error (`acos(clamp(dot(forward, targetVec), -1, 1))`), and renders a toggleable 12%-width trailing-edge ghost overlap strip.
- **Known-Pose Sensor Priors:** Records per-frame `yaw`, `pitch`, and `roll` degrees as a JSON `poses` array alongside uploaded images (gracefully omitted for manual gallery uploads).

### 2. AI-Assisted Hugin Stitching Pipeline (`app.py`, `modal_app.py`)
1. **EXIF Normalization & Pose Seeding:** Normalizes orientation via `ImageOps.exif_transpose()`, runs `pto_gen`, and seeds `y`, `p`, `r` values onto each `i` image line in `project.pto` before `cpfind --multirow --celeste`.
2. **Geometric & Vertical Alignment:** Runs `cpclean -n 1.5`, `autooptimiser -a -m -l -s`, `linefind` vertical plumb refinement, `pano_modify --projection=2 --fov=360x180 --center --straighten`, and `nona -m TIFF_m`.
3. **Wrap-Aware YOLOv8n-seg Object Ownership & DIS Optical Flow:** Matches foreground objects across `±180°` wrap boundaries, masks loser frames (`24px` wrapped dilation), and refines overlapping strips with dense `DISOpticalFlow` alignment before `enblend --fine-mask --optimize --levels=29`.
4. **Void Detection + Targeted LaMa Healing:** Detects remaining unmapped black/transparent voids (`8px` dilated) and seam disagreements, running wrap-aware `SimpleLama` inpainting.
5. **OpenCV & RealESRGAN Enhancement:** Automatically falls back to `cv2.Stitcher_PANORAMA` if Hugin fails, and enhances final output with `RealESRGAN_x2plus` (`4K` `4096×2048` or `2K` `2048×1024`).

### 3. Gallery-First Collection & Interactive WebGL "Tiny Planet" Viewer (`HomeScreen.tsx`, `PanoramaViewerModal.tsx`)
- **Gallery-First Collection:** Saved 360° panoramas persist offline under `Paths.document/panoramas/` and `@boring360/saved_panoramas` only when explicitly saved via **Save to Gallery**.
- **WebGL Viewer:** Supports **Tiny Planet** / **Normal 360°** smooth transitions, touch pan with inertia, pinch-to-zoom, `Motion` (gyroscope look-around), `Auto-Rotate`, `Reset View`, gallery export, and native share.
- Also includes a Flask-served darkroom web workbench (`templates/index.html`) powered by Pannellum.

### 4. In-house AI Stitching Engine and Commercial Licence Upgrade (`ai_stitcher/`)
Turn it on with `BORING360_STITCH_ENGINE=ai`. The default engine is still Hugin.

- **Matching:** ALIKED + LightGlue, with Kornia LoFTR as a fallback for pairs with fewer than 35 inliers.
- **Alignment:** rotation-only bundle adjustment, seeded with gyro priors.
- **Composition:** OpenCV `cv2.detail` spherical warp, block gain compensation, graph-cut seams and multi-band blending.
- **People:** no person or face detection and no blurring. People stay intact, and graph-cut seams route around them.

**Licence upgrade:**
- The current engine uses **SuperPoint** weights, which are non-commercial.
- The ai engine uses **ALIKED** (BSD-3-Clause), **LightGlue** (Apache-2.0) and **Kornia/LoFTR** (Apache-2.0) instead.
- One caveat: the LoFTR `indoor_new` *weights* were trained on ScanNet, whose terms are non-commercial. Set `BORING360_LOFTR_WEIGHTS=off` until counsel clears them.

See [`LICENSES/THIRD_PARTY_NOTICES.md`](LICENSES/THIRD_PARTY_NOTICES.md) and the [`ai_stitcher/README.md`](ai_stitcher/README.md) benchmark.

### 5. Shared 360° Links (`app.py`, `share_render.py`, `templates/share_viewer.html`, `ShareSheetModal.tsx`)
WhatsApp and most messengers recompress shared photos and strip the GPano XMP, so a shared JPEG arrives flat. The app's share sheet therefore offers:

- **Share 360° link (recommended):** `POST /share/<job_id>` creates a link `/v/<share_id>`. The page is a WebGL sphere with drag, pinch, gyro, tiny planet and full screen. Its Open Graph and Twitter tags point at a 1200×630 preview card (under 300 KB), so WhatsApp shows a rich preview.
- **Share video:** `POST /share/<share_id>/video` renders an 8 s H.264 pan or tiny-planet MP4 (720×1280 by default) for Status, Reels and chats. It needs `ffmpeg`, which the Modal images install.
- **Share 360° file:** the original JPEG with XMP, for Facebook and Google Photos.
- **Stop sharing:** `DELETE /share/<share_id>` with the `X-Share-Token` returned at creation. It deletes the files and leaves a tombstone in the jobs Dict.

Privacy:
- Share ids are 128-bit random, and the pages are `noindex` and `no-referrer`.
- Links expire after 30 days by default (`expires_in_days`, 1–365).
- Each share keeps its own copy under `<storage>/shares/<share_id>/` and is pruned once it expires.
- If a job's output is gone, the app uploads its on-device JPEG as `file`.
- Set `BORING360_PUBLIC_BASE_URL` if links should use a custom domain.
- WebGL1 browsers get the texture resampled to a power of two, because 2560×1280 would render black. Add `?gl=1` to a link to test that path.

---

## Project Structure

```text
Boring360/
├── app.py                        # Flask stitching API, Hugin CLI + YOLOv8n-seg + LaMa + OpenCV fallback
├── ai_enhancer.py                # RealESRGAN_x2plus 2K/4K tiled upscaler (CUDA / DirectML / CPU)
├── modal_app.py                  # Modal serverless deployment image & WSGI app
├── ai_stitcher/                  # In-house engine: ALIKED+LightGlue (LoFTR fallback) + cv2.detail compose
├── LICENSES/                     # Third-party notices (ALIKED BSD-3, LightGlue/Kornia/LoFTR Apache-2.0)
├── Boring360_Colab_Studio.ipynb  # Self-contained Google Colab T4 GPU notebook
├── templates/index.html          # Browser-based Optical Darkroom 360° Workbench
├── Dockerfile                    # Container build for Docker / Hugging Face / Render
├── requirements.txt              # Python dependencies
└── mobile/                       # Expo / React Native guided capture & WebGL 360° viewer app
    ├── App.tsx
    ├── app.json
    └── src/
        ├── components/           # GuidedCaptureScreen, PanoramaViewerModal, SphereCoverageRadar, HomeScreen
        ├── config/firebase.ts    # Reads EXPO_PUBLIC_FIREBASE_* env vars (optional auth)
        ├── services/api.ts       # Chunked session + multipart upload client & poses payload builder
        └── utils/sphereMath.ts   # 44-target spherical grid, 3D quaternion projection & sharpness scoring
```

---

## Running & Deploying

### Modal Serverless Backend
```bash
python -m modal deploy modal_app.py
```
Default endpoint configured in `mobile/src/services/api.ts`:
`https://vijay-shriram157--boring360-web.us-east.modal.run`

### Local Flask Studio
```bash
python -m venv venv
# Windows: .\venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python app.py
```
Ensure Hugin CLI binaries (`pto_gen`, `cpfind`, `cpclean`, `linefind`, `autooptimiser`, `pano_modify`, `nona`, `enblend`) are installed and on `PATH`.

### Mobile App (Expo / React Native)
```bash
cd mobile
npm install
npx tsc --noEmit
npx expo start
```
Optional Firebase / Google Sign-In credentials can be supplied locally via `mobile/.env.local` (`EXPO_PUBLIC_FIREBASE_*` and `EXPO_PUBLIC_GOOGLE_*`) and `mobile/google-services.json` (both gitignored). Guest mode works out of the box with zero configuration.
