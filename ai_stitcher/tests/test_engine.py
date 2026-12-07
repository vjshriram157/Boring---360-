"""Ground-truth test for the ai_stitcher geometry (runs without torch, using the SIFT test matcher).

Renders perspective "phone frames" from a known equirectangular texture at the 30-frame
capture layout (10 horizon / 9 upper / zenith / 9 lower / nadir, 65 deg portrait HFOV), feeds
the engine noisy gyro priors written in Hugin's yaw/pitch/roll fields, and checks that:
  * the output is exactly W x W/2,
  * the stitched sphere lines up with the source texture (low photometric error, no yaw shift),
  * bundle adjustment beats the noisy gyro priors,
  * the 0/360 wrap is continuous (180-deg np.roll seam ratio, as in Task 01).

    python -m ai_stitcher.tests.test_engine
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ai_stitcher import engine, poses

ROOT = Path(__file__).resolve().parents[2]
TEXTURE = ROOT / "outputs" / "pano_a1d1b286ade4.jpg"


def render_view(equi: np.ndarray, K: np.ndarray, R: np.ndarray, w: int, h: int,
                dist: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    H, W = equi.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    xu, yu = poses.undistort_norm((xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], dist)
    rays = np.stack([xu, yu, np.ones_like(xs)], -1) @ R.T
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
    r = np.linalg.norm(rays, axis=-1)
    lon = np.arctan2(x, z)
    colat = np.arccos(np.clip(y / r, -1, 1))
    mapx = ((lon / (2 * math.pi)) * W + W / 2).astype(np.float32) % W
    mapy = ((math.pi - colat) / math.pi * H).astype(np.float32)
    return cv2.remap(equi, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def layout() -> list[tuple[float, float, float]]:
    out = [(k * 36.0, 0.0, 0.0) for k in range(10)]
    out += [(k * 40.0 + 2, 45.0, 0.0) for k in range(9)]
    out += [(0.0, 88.0, 30.0)]
    out += [(k * 40.0 + 20, -45.0, 0.0) for k in range(9)]
    out += [(180.0, -88.0, -20.0)]
    return out


def wrap_ratio(pano: np.ndarray) -> float:
    W = pano.shape[1]
    rolled = np.roll(pano, W // 2, axis=1).astype(np.float32)
    band = rolled[int(0.25 * pano.shape[0]):int(0.75 * pano.shape[0])]
    d = lambda c: float(np.mean(np.abs(band[:, c] - band[:, c - 1])))
    base = np.median([d(W // 2 + k) for k in range(-12, 13) if abs(k) >= 3])
    return d(W // 2) / max(base, 1e-6)


def check_warp_matches_opencv() -> None:
    """Our remap must reproduce cv2.PyRotationWarper('spherical') pixel-for-pixel on an ordinary
    frame (same projection), and must fix its ROI on a zenith frame (must touch the pole row)."""
    from ai_stitcher import compose
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (400, 300, 3), dtype=np.uint8), (0, 0), 2)
    K = poses.K_matrix(poses.focal_from_hfov(300, 65), 300, 400)
    W, pad = 1024, 128
    s = W / (2 * math.pi)
    R = poses.prior_to_R((30.0, 10.0, 3.0))
    (u0, v0), ref = cv2.PyRotationWarper("spherical", s).warp(img, K.astype(np.float32), R.astype(np.float32),
                                                             cv2.INTER_LINEAR, cv2.BORDER_CONSTANT)
    x0 = int(u0 + W / 2) + pad
    ours, mask = compose.remap_roi(img, K, R, W, pad, (x0, int(v0), x0 + ref.shape[1], int(v0) + ref.shape[0]))
    m = (mask > 0) & (ref.max(axis=2) > 0)
    diff = float(np.abs(ours[m].astype(int) - ref[m].astype(int)).mean())
    assert diff < 1.0, f"remap differs from cv2 SphericalWarper by {diff:.2f}"
    zen = poses.prior_to_R((0.0, 88.0, 30.0))
    roi = compose.frame_roi(K, zen, 300, 400, W, pad)
    assert roi[1] == 0 and roi[0] == 0 and roi[2] == W + 2 * pad, f"zenith ROI wrong: {roi}"
    print(f"warp == cv2.PyRotationWarper (mean |diff| {diff:.3f}); zenith ROI {roi} reaches the pole")
    # radial model: distort_norm must invert undistort_norm across the whole frame
    k = (0.08, 0.03)
    g = np.linspace(-0.7, 0.7, 41)
    xd, yd = np.meshgrid(g, g)
    xu, yu = poses.undistort_norm(xd, yd, k)
    xb, yb, ok = poses.distort_norm(xu, yu, k, r_max=1.0)
    inv_err = float(np.max(np.hypot(xb - xd, yb - yd)))
    assert ok.all() and inv_err < 1e-9, f"distortion inverse off by {inv_err}"
    print(f"distortion inverse exact (max err {inv_err:.1e})")


def main() -> int:
    check_warp_matches_opencv()
    tex = cv2.imread(str(TEXTURE))
    if tex is None:
        print(f"SKIP: texture {TEXTURE} not found")
        return 0
    tex = cv2.resize(tex, (2048, 1024), interpolation=cv2.INTER_AREA)
    print("\n-- case A: priors with gyro noise (yaw 2, pitch 1, roll 1 deg)")
    run_case(tex, roll_unknown=False)
    print("\n-- case B: frames hand-rolled up to +/-25 deg, app reports roll = 0 (capture 357f18231505)")
    run_case(tex, roll_unknown=True)
    print("\n-- case C: barrel lens (k1 0.08, k2 0.03) and app HFOV 60 deg for a 65 deg lens")
    from ai_stitcher import align
    align.REFINE_DISTORTION = True  # opt-in in production (BORING360_AI_REFINE_DISTORTION=1)
    try:
        run_case(tex, roll_unknown=False, dist=(0.08, 0.03), hfov_reported=60.0)
    finally:
        align.REFINE_DISTORTION = False
    print("\n-- case D: focal runaway guard (app says 25 deg HFOV for a 65 deg lens -> holes -> must refuse)")
    check_coverage_guard(tex)
    print("\n-- case E: small gaps are filled (incl. one across the 0/360 seam), big gaps refuse")
    check_hole_fill()
    print("\n-- case F: a blurred frame loses the overlap to a sharp one; coverage unchanged")
    check_prefer_sharp(tex)
    print("\n-- case G: ceiling/floor cap gaps up to 1.5% are filled; middle-band gaps still refuse")
    check_cap_gaps()
    print("\n-- case H: a brightness step between frames on a plain ceiling fades out, no hard patch")
    check_seam_tone()
    print("\n-- case I: a frame placed by gyro alone only fills what matched frames don't see")
    check_unverified_yields()
    print("\n-- case J: nadir logo is a round, upright sticker under the camera")
    check_nadir_logo()
    print("\n-- case K: floor shots give up the photographer's side, ring shots don't")
    check_operator_masks()
    print("\nai_stitcher geometry test passed")
    return 0


def check_cap_gaps() -> None:
    """Prod job 497f693dddf2 reached 99.06% and fell back to Hugin (ghosted desks). A shortfall
    that lies only in the floor/ceiling caps is filled; the same amount in the middle band is not."""
    W, H = 2048, 1024
    yy, xx = np.mgrid[0:H, 0:W]
    pano = np.dstack([(xx * 255 // W), (yy * 255 // H), np.full((H, W), 128)]).astype(np.uint8)

    floor = np.ones((H, W), bool)
    floor[H - 40:H - 10, 600:1300] = False          # ~1.0% of the canvas, below -50 deg
    ok, why = engine.coverage_ok(floor)
    gaps = engine.describe_gaps(floor)
    print(f"floor gap: coverage {100 * floor.mean():.2f}% ok={ok} ({why}) gaps {gaps['bottom_cap_pct']}% "
          f"bottom, largest at lat {gaps['largest'][0]['lat_deg']}")
    assert ok and why == "cap_or_thin_gaps" and gaps["bottom_cap_pct"] > 0.9 and gaps["middle_pct"] == 0
    out, info = engine.fill_small_holes(np.where(floor[..., None], pano, 0).astype(np.uint8), floor)
    assert info["cap_holes"] == 1 and (out[~floor] > 0).all(), info

    middle = np.ones((H, W), bool)
    middle[440:590, 900:1040] = False               # ~1% wide blob at the horizon: a missed frame
    ok, why = engine.coverage_ok(middle)
    print(f"middle blob: ok={ok} ({why})")
    assert not ok and "middle band" in why
    try:
        engine.fill_small_holes(pano.copy(), middle)
    except RuntimeError as exc:
        print(f"refused as expected: {exc}")
    else:
        raise AssertionError("1% horizon blob was filled")

    sliver = np.ones((H, W), bool)                  # prod a4ab303fc569: lens-shaped sliver between
    sliver[((xx - 1000) / 15.0) ** 2 + ((yy - 520) / 230.0) ** 2 < 1] = False  # two frames, 30 px wide
    ok, why = engine.coverage_ok(sliver)
    out, info = engine.fill_small_holes(np.where(sliver[..., None], pano, 0).astype(np.uint8), sliver)
    print(f"thin sliver {100 * (~sliver).mean():.2f}%: ok={ok} ({why}) thin_gaps={info.get('thin_gaps')}")
    assert ok and info.get("thin_gaps") == 1 and (out[~sliver] > 0).all()

    huge = np.ones((H, W), bool)
    huge[H - 60:, :] = False                        # 5.9% floor: under MIN_COVERAGE_WITH_CAPS
    assert not engine.coverage_ok(huge)[0], "a missing floor was accepted"


def check_seam_tone() -> None:
    """Prod job e139b9ff2ccb: with only 3 blend bands at 4K, the few-percent brightness difference
    left after exposure compensation showed as hard-edged patches along every seam on the plain
    ceiling and floor. Two flat frames 12% apart in brightness meet at a seam; with production
    settings the step must spread out (no column-to-column jump a viewer can see), and the old
    3-band setting must fail the same check so this test catches a regression."""
    from ai_stitcher import compose
    for out_w, n in ((4096, 34), (2560, 34)):           # 4K and 2.5K jobs, 34-shot capture
        cw, ch = out_w + 2 * int(out_w * engine.WRAP_PAD_FRACTION), out_w // 2
        b = compose.blend_bands(cw, ch, n, engine.BLEND_STRENGTH, engine.BLEND_LOW_BAND_FRAC)
        print(f"{out_w}: {b} bands")
        assert b >= 7, f"{out_w} canvas blends with only {b} bands: tone steps will show as patches"

    cw, ch = 2400, 400
    half = np.full((ch, cw // 2 + 200), 255, np.uint8)
    ceiling = np.full((ch, cw // 2 + 200, 3), 170, np.uint8)
    seam_x = cw // 2

    def ramp_width(low_band_frac: float, strength: float) -> tuple[float, int]:
        """Pixels the brightness takes to go from 10% to 90% of the step: a hard patch edge is a
        few px, a seam nobody notices on a plain ceiling is spread over 100+ px."""
        m0, m1 = half.copy(), half.copy()
        m0[:, seam_x:] = 0                                # frame 0 owns x < seam
        m1[:, :seam_x - (cw // 2 - 200)] = 0              # frame 1 owns x >= seam
        items = [compose.Warped(0, 0, 0, ceiling.copy(), m0),
                 compose.Warped(1, cw // 2 - 200, 0, (ceiling * 1.12).astype(np.uint8), m1)]
        out, _, info = compose.blend(items, cw, ch, blend_strength=strength, low_band_frac=low_band_frac)
        row = out[ch // 2, 200:cw - 200].astype(np.float32).mean(1)
        lo, hi = row[:50].mean(), row[-50:].mean()
        t = (row - lo) / max(hi - lo, 1e-6)
        return float(np.argmax(t >= 0.9) - np.argmax(t >= 0.1)), info["bands"]

    new_w, new_bands = ramp_width(engine.BLEND_LOW_BAND_FRAC, engine.BLEND_STRENGTH)
    old_w, old_bands = ramp_width(0.0, 2.5)
    print(f"20-level step: {new_bands} bands -> spread over {new_w:.0f} px; old {old_bands} bands -> {old_w:.0f} px")
    assert new_w >= 60, f"seam brightness step is a hard edge ({new_w:.0f} px wide)"
    assert old_w < new_w / 3, "test no longer distinguishes the old (patchy) blend"


def check_unverified_yields() -> None:
    """Prod job c717e4b0f110: zenith frame 33 had no feature links (plain ceiling), sat a few
    degrees off, and won the graph cut over a ring light: half the ring vanished. A gyro-only frame
    must keep only what no matched frame covers (plus the shared edge band); coverage unchanged."""
    from ai_stitcher import compose
    rng = np.random.default_rng(3)
    a = rng.integers(60, 200, (300, 800, 3), dtype=np.uint8)        # matched frame, x 0..800
    b = np.roll(a, 9, axis=1)[:, 300:].copy()                         # gyro-only, 9 px off, x 300..800+
    b = np.hstack([b, rng.integers(60, 200, (300, 300, 3), dtype=np.uint8)])  # x 300..1100
    full_a, full_b = np.full((300, 800), 255, np.uint8), np.full((300, 800), 255, np.uint8)
    kept = {}
    for unverified in (set(), {1}):
        items = [compose.Warped(0, 0, 0, a.copy(), full_a.copy()), compose.Warped(1, 300, 0, b.copy(), full_b.copy())]
        info = compose.find_seams(items, 1100, 1100, canvas_h=300, unverified=unverified)
        union = np.zeros((300, 1100), bool)
        for w in items:
            union[w.y:w.y + w.mask.shape[0], w.x:w.x + w.mask.shape[1]] |= w.mask > 0
        assert union.all(), "seam masks lost coverage"
        kept[bool(unverified)] = float((items[1].mask[:, :500] > 0).mean())  # gyro frame's share of the overlap
        print(f"unverified={sorted(unverified)}: gyro-only frame keeps {100 * kept[bool(unverified)]:.1f}% of the overlap "
              f"{ {k: v for k, v in info.items() if 'unverified' in k} }")
    assert kept[True] < 0.2, f"gyro-only frame still owns {100 * kept[True]:.0f}% of the overlap"
    assert (items[1].mask[:, 520:] > 0).all(), "gyro-only frame lost the area only it covers"


def check_operator_masks() -> None:
    w, h = 480, 640
    K = poses.K_matrix(poses.focal_from_hfov(w, 56.8), w, h)

    def tilt(pitch_deg: float) -> np.ndarray:  # camera -> world, world +y down; pitch < 0 looks down
        a = math.radians(-pitch_deg)
        return np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])

    ring, floor = engine.operator_masks([(w, h)] * 2, [K, K], [tilt(-33), tilt(-65)], 50, 10)
    assert ring is None, "a ring frame must keep all its pixels"
    assert floor is not None
    rows = np.nonzero(floor.any(axis=1))[0]
    print(f"floor frame: operator zone rows {rows.min()}..{rows.max()} of {h}, {100 * (floor > 0).mean():.1f}%")
    assert rows.max() == h - 1 and 0.5 * h < rows.min() < 0.8 * h, "zone must be the bottom band"
    assert floor[:, 0].any() == floor[:, -1].any(), "level camera: the zone spans the full width"


def check_nadir_logo() -> None:
    """The logo must land round (not a stretched band), upright when facing the pano centre,
    and only in the bottom radius_deg of the sphere."""
    from ai_stitcher import nadir
    W, H = 2048, 1024
    pano = np.full((H, W, 3), 128, np.uint8)
    marker = np.zeros((200, 200, 4), np.uint8)           # opaque disc, red top half, blue bottom half
    yy, xx = np.mgrid[0:200, 0:200]
    disc = np.hypot(xx - 99.5, yy - 99.5) < 100
    marker[disc & (yy < 100)] = (0, 0, 255, 255)
    marker[disc & (yy >= 100)] = (255, 0, 0, 255)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.png"
        cv2.imwrite(str(p), marker)
        info = nadir.apply_nadir_logo(pano, radius_deg=25, logo_path=p)
    print(info)
    touched = (pano != 128).any(2)
    rows = np.nonzero(touched.any(1))[0]
    top_lat = 90 - 180 * (rows.min() + 0.5) / H
    assert -66 < top_lat < -64, f"logo reaches lat {top_lat:.1f}, expected -65 (radius 25)"
    assert touched[H - 5:].all(), "logo does not cover the nadir"
    # facing the centre (lon 0) the top of the logo (red) is ahead of the viewer: lon 0 is red,
    # lon 180 (behind) is blue; lon +90 / -90 split in between
    r = H - int(H * 15 / 180)                            # 15 deg from nadir
    ahead, behind = pano[r, W // 2], pano[r, 2]
    assert ahead[2] > 200 and ahead[0] < 50, f"lon 0 should show the logo's top (red), got {ahead}"
    assert behind[0] > 200 and behind[2] < 50, f"lon 180 should show the logo's bottom (blue), got {behind}"


def check_prefer_sharp(tex: np.ndarray) -> None:
    """Prod job db13c0008942: a motion-blurred floor frame won the graph cut and left a hazy patch.
    Two frames show the same textured strip with a wide overlap; one is blurred. After find_seams
    the sharp frame must own (nearly) all of the overlap, and the union of the masks must not shrink."""
    from ai_stitcher import compose
    strip = cv2.resize(tex, (1200, 300), interpolation=cv2.INTER_AREA)
    a = strip[:, :800].copy()                                   # x 0..800
    b = cv2.GaussianBlur(strip[:, 400:].copy(), (0, 0), 4.0)    # x 400..1200, blurred
    full = np.full((300, 800), 255, np.uint8)
    kept = {}
    for sharp_ratio in (0.0, 0.6):
        items = [compose.Warped(0, 0, 0, a.copy(), full.copy()), compose.Warped(1, 400, 0, b.copy(), full.copy())]
        info = compose.find_seams(items, 1200, 1200, canvas_h=300, sharp_ratio=sharp_ratio, sharp_abs_min=2.0)
        union = np.zeros((300, 1200), bool)
        for w in items:
            union[w.y:w.y + w.mask.shape[0], w.x:w.x + w.mask.shape[1]] |= w.mask > 0
        overlap_b = float((items[1].mask[:, :400] > 0).mean())  # share of the overlap the blurred frame keeps
        print(f"sharp_ratio {sharp_ratio}: blurred frame keeps {100 * overlap_b:.1f}% of the overlap, "
              f"coverage {100 * union.mean():.1f}% {info}")
        assert union.all(), "seam masks lost coverage"
        kept[sharp_ratio] = overlap_b
    # the blurred frame may keep only the seam band along the sharp frame's edge (edge_margin)
    assert kept[0.6] < 0.15 and kept[0.6] < 0.5 * kept[0.0], f"blurred frame still owns {kept}"


def check_hole_fill() -> None:
    """Prod job 25fff5b6629b passed the 99.5% guard with a black floor wedge; such gaps must be
    inpainted, and a single gap over MAX_HOLE_FRACTION must raise (Hugin fallback)."""
    W, H = 1024, 512
    yy, xx = np.mgrid[0:H, 0:W]
    pano = np.dstack([(xx * 255 // W), (yy * 255 // H), np.full((H, W), 128)]).astype(np.uint8)
    valid = np.ones((H, W), bool)
    valid[400:410, 300:340] = False       # floor wedge
    valid[100:103, 500:503] = False       # speck
    valid[200:208, :6] = False            # gap across the seam
    valid[200:208, -6:] = False
    src = pano.copy()
    pano[~valid] = 0
    out, info = engine.fill_small_holes(pano, valid)
    print(f"holes {info['holes']} filled_px {info['filled_px']} largest {info['largest_hole_pct']}%")
    assert out.shape == pano.shape and (out[~valid] > 0).all(), "gaps left black"
    assert np.abs(out[~valid].astype(int) - src[~valid].astype(int)).mean() < 25, "fill does not match surroundings"
    assert (out[valid] == pano[valid]).all(), "covered pixels changed"
    big = np.ones((H, W), bool)
    big[100:160, 100:160] = False  # 0.69% of the sphere
    try:
        engine.fill_small_holes(pano.copy(), big)
    except RuntimeError as exc:
        print(f"refused as expected: {exc}")
    else:
        raise AssertionError("large gap was filled instead of refused")


def check_coverage_guard(tex: np.ndarray) -> None:
    """Production job 56b8b0ff4994 shipped a 95.7%-covered sphere. With the focal scale bounded,
    a badly wrong HFOV can no longer be fully absorbed, frames come out too small, and the engine
    must raise (app.py then falls back to Hugin) rather than write a panorama with holes."""
    w, h, hfov = 600, 800, 65.0
    K = poses.K_matrix(poses.focal_from_hfov(w, hfov), w, h)
    truth = layout()
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for k, prior in enumerate(truth):
            p = Path(td) / f"img_{k:03d}.jpg"
            cv2.imwrite(str(p), render_view(tex, K, poses.prior_to_R(prior), w, h), [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths.append(p)
        out = Path(td) / "pano.jpg"
        stats: dict = {}
        try:
            engine.stitch(paths, [25.0] * len(paths), truth, out, out_w=1024, matcher="sift", stats=stats)
        except RuntimeError as exc:
            assert "coverage" in str(exc), exc
            assert not out.exists(), "a refused panorama must not be written"
            print(f"refused as expected: {exc}")
            return
    raise AssertionError(f"engine shipped a sphere at {stats['output']['coverage_pct']}% coverage")


def run_case(tex: np.ndarray, roll_unknown: bool, dist: tuple[float, float] = (0.0, 0.0),
             hfov_reported: float | None = None) -> None:
    rng = np.random.default_rng(7)
    w, h, hfov = 600, 800, 65.0
    K = poses.K_matrix(poses.focal_from_hfov(w, hfov), w, h)
    hfov_reported = hfov_reported or hfov
    truth = layout()
    if roll_unknown:
        truth = [(y, p, r + rng.uniform(-25, 25)) for y, p, r in truth]
        noisy = [(y + rng.normal(0, 2.0), p + rng.normal(0, 1.0), 0.0) for y, p, _ in truth]
    else:
        noisy = [(y + rng.normal(0, 2.0), p + rng.normal(0, 1.0), r + rng.normal(0, 1.0)) for y, p, r in truth]

    with tempfile.TemporaryDirectory() as td:
        paths = []
        for k, prior in enumerate(truth):
            img = render_view(tex, K, poses.prior_to_R(prior), w, h, dist)
            p = Path(td) / f"img_{k:03d}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths.append(p)
        out = Path(td) / "pano.jpg"
        stats: dict = {}
        W_out = 2048
        res = engine.stitch(paths, [hfov_reported] * len(paths), noisy, out, out_w=W_out, matcher="sift", stats=stats)
        pano = cv2.imread(str(out))

    al = stats["alignment"]
    print("stages ms:", "(see stats)")
    print("convention:", al["convention"], "BA median err deg:", al["median_err_before_deg"], "->", al["median_err_after_deg"])
    print("matching:", stats["matching"])
    print("coverage %:", stats["output"]["coverage_pct"], "wrap copies:", stats["output"]["wrap_copies"])

    assert res[:2] == (W_out, W_out // 2) and pano.shape[:2] == (W_out // 2, W_out), "output not exact 2:1"
    assert al["convention"]["yaw"] == 1 and al["convention"]["pitch"] == 1, al["convention"]
    assert al["median_err_after_deg"] < al["median_err_before_deg"], "bundle adjustment did not improve on gyro priors"
    assert al["median_err_after_deg"] < 0.1, f"residual too high: {al['median_err_after_deg']} deg"

    # photometric agreement with the source texture where both are valid (mid-latitudes)
    src = cv2.resize(tex, (W_out, W_out // 2))
    band = slice(int(0.2 * pano.shape[0]), int(0.8 * pano.shape[0]))
    valid = (pano[band].max(axis=2) > 8) & (src[band].max(axis=2) > 8)
    err = np.abs(pano[band].astype(np.float32) - src[band].astype(np.float32)).mean(axis=2)[valid]
    mae = float(err.mean())
    # yaw shift check: best circular shift between pano and source rows
    g1 = cv2.cvtColor(pano[band], cv2.COLOR_BGR2GRAY).astype(np.float32).mean(axis=0)
    g2 = cv2.cvtColor(src[band], cv2.COLOR_BGR2GRAY).astype(np.float32).mean(axis=0)
    shifts = range(-40, 41)
    best = min(shifts, key=lambda s: float(np.abs(np.roll(g1, s) - g2).mean()))
    wr = wrap_ratio(pano)
    print(f"MAE vs source {mae:.2f}, yaw shift {best}px ({best * 360 / W_out:.2f} deg), wrap ratio {wr:.2f}")
    assert abs(best) <= 3, f"panorama is rotated by {best}px relative to the source"
    assert mae < 14, f"stitched sphere disagrees with source (MAE {mae:.1f})"
    assert wr < 1.6, f"visible 0/360 wrap seam (ratio {wr:.2f})"
    assert al["roll_prior_used"] is (not roll_unknown)
    # intrinsics: shared focal scale and radial distortion recovered
    fs_true = poses.focal_from_hfov(w, hfov) / poses.focal_from_hfov(w, hfov_reported)
    print(f"focal scale {al['focal_scale']} (true {fs_true:.4f}), k1 {al['distortion_k1']} k2 {al['distortion_k2']} (true {dist})")
    assert abs(al["focal_scale"] / fs_true - 1) < 0.01, "focal scale not recovered"
    if dist != (0.0, 0.0):
        assert abs(al["distortion_k1"] - dist[0]) < 0.03 and abs(al["distortion_k2"] - dist[1]) < 0.05, "distortion not recovered"


if __name__ == "__main__":
    sys.exit(main())
