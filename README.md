# Boring360

Full-stack **360° equirectangular panorama capture, AI-assisted stitching, and interactive viewing platform** combining a React Native / Expo mobile studio, a Flask + Hugin CLI + OpenCV backend, Modal serverless cloud execution, and a web workbench.

---

## Key Capabilities

### 1. Guided 34-Target Sphere Capture (`mobile/`)
- **Google Camera-Style Triangular Pole Caps:** Captures **34 overlapping frames** (`3 + 9 + 10 + 9 + 3`):
  - **Zenith (`+78°`):** 3 evenly spaced shots at `0°`, `120°`, `240°` yaw (`z-0`, `z-1`, `z-2`) to close the ceiling without polar pinching.
  - **Upper Ring (`+45°`):** 9 shots (`40°` yaw steps).
  - **Horizon Ring (`0°`):** 10 shots (`36°` yaw steps).
  - **Lower Ring (`-45°`):** 9 shots (`40°` yaw steps).
  - **Nadir (`-78°`):** 3 evenly spaced shots at `0°`, `120°`, `240°` yaw (`n-0`, `n-1`, `n-2`) to close the floor cleanly.
- **3-Axis Alignment & Blur Guard:** Hardware `DeviceMotion` + `Accelerometer` guidance, optical focus-lock pulse, Laplacian sharpness validation, and `SphereCoverageRadar` live mini-map (`FLR 0/3..3/3`).
- **Known-Pose Sensor Priors:** Records per-frame `yaw`, `pitch`, and `roll` degrees as a JSON `poses` array alongside uploaded images (gracefully omitted for manual gallery uploads).

### 2. AI-Assisted Hugin Stitching Pipeline (`app.py`, `modal_app.py`)
1. **EXIF Normalization & Pose Seeding:** Normalizes orientation via `ImageOps.exif_transpose()`, runs `pto_gen`, and seeds `y`, `p`, `r` values onto each `i` image line in `project.pto` before `cpfind --multirow --celeste`.
2. **Geometric & Vertical Alignment:** Runs `cpclean -n 1.5`, `autooptimiser -a -m -l -s`, `linefind` vertical plumb refinement, `pano_modify --projection=2 --fov=360x180 --center --straighten`, and `nona -m TIFF_m`.
3. **YOLOv8n-seg Exclusive Object-Ownership Masking:** Segments foreground objects (`chairs`, `furniture`, `TVs`, `bottles`, `appliances`, etc.) across warped RGBA TIFFs, scores each frame's mask by completeness and border distance, keeps 100% of each object in the winning frame's alpha channel, and masks it out of overlapping loser frames (`~12px` dilated within winner bounds) before blending.
4. **Enblend + Targeted LaMa Seam Healing:** Runs `enblend --fine-mask --optimize --levels=29` (with `-w` wrap-around on full 360° spheres), repairs `<6px` interior pinholes, and runs `SimpleLama` inpainting strictly on padded crops around high-gradient Voronoi seam disagreements (e.g., tall wall corners or ceiling fixtures) while leaving the rest of the room unaltered.
5. **OpenCV & RealESRGAN Enhancement:** Automatically falls back to `cv2.Stitcher_PANORAMA` if Hugin fails, and enhances final output with `RealESRGAN_x2plus` (`4K` `4096×2048` or `2K` `2048×1024`).

### 3. Interactive WebGL "Tiny Planet" & 360° Viewer (`PanoramaViewerModal.tsx` & `templates/index.html`)
- Self-contained **WebGL generalized perspective / stereographic shader** inside the mobile viewer with smooth `requestAnimationFrame` transitions between **Normal 360°** equirectangular sphere navigation and a nadir-facing wide-FOV **Tiny Planet** ("Little Planet") projection.
- Supports touch pan with inertia, pinch-to-zoom, `Motion` (gyroscope look-around), `Auto-Rotate`, `Reset View`, gallery export, and native share.
- Also includes a Flask-served darkroom web workbench (`templates/index.html`) powered by Pannellum.

---

## Project Structure

```text
Boring360/
├── app.py                        # Flask stitching API, Hugin CLI + YOLOv8n-seg + LaMa + OpenCV fallback
├── ai_enhancer.py                # RealESRGAN_x2plus 2K/4K tiled upscaler (CUDA / DirectML / CPU)
├── modal_app.py                  # Modal serverless deployment image & WSGI app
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
        └── utils/sphereMath.ts   # 34-target spherical grid, 3-axis alignment & sharpness scoring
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
