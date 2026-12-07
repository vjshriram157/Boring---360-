"""Rotation-only bundle adjustment with gyro priors.

Same model as cv2.detail.BundleAdjusterRay (minimise the angle between matched world rays of
a purely rotating camera, shared focal scale), plus what that class cannot take: soft gyro priors.

Priors are split by what a phone actually measures well:
  * forward axis (yaw + pitch): cross(R[:,2], Rp[:,2]) / SIGMA_AXIS  -> always used
  * roll (right axis):          cross(R[:,0], Rp[:,0]) / SIGMA_ROLL  -> only when the capture
    reports roll (older app builds send roll == 0 for every frame, which is not a measurement)
No camera is held fixed. The gauge (global yaw + gravity direction) comes from the consensus of
all priors, so one frame with a bad prior cannot tilt the whole sphere, and the horizon is levelled
by the pitch priors of every frame instead of a separate wave-correction step. Robust soft_l1 loss
on all residuals downweights both outlier matches and outlier priors.

Reported error = median angle (deg) between matched world rays; RMS is dominated by the outliers
the robust loss deliberately ignores, so it is reported but not used as the quality figure.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

SIGMA_MATCH_RAD = 0.0025
SIGMA_AXIS_RAD = math.radians(3.0)
SIGMA_ROLL_RAD = math.radians(5.0)
MAX_PTS_PER_PAIR = 150
IRLS_ROUNDS = 4
HUBER_C = 2.0  # in units of SIGMA_MATCH_RAD
PRIOR_GATE_DEG = 10.0        # pair median error under gyro priors (roll measured)
PRIOR_GATE_NOROLL_DEG = 60.0  # ... roll not measured: two frames hand-rolled +/-25 deg differ by up to 50
PAIR_REJECT_DEG = 1.0        # pair median error against the current solution
# Shared radial distortion (k1, k2), solved jointly with rotations + focal. A weak zero-mean
# prior keeps it bounded when overlaps are thin. OFF by default: on the 2026-12-03 Modal re-check
# both real captures came out near-rectified (k ~ 0 on 357f) or unchanged in error (7e10 stays at
# 0.86 deg: hand-held parallax, not lens), while costing ~10 s of BA + per-pixel inverse in the warp.
# Recovers synthetic distortion exactly (tests case C), so enable it for wide/ultrawide lenses.
REFINE_DISTORTION = os.environ.get("BORING360_AI_REFINE_DISTORTION", "0") == "1"
SIGMA_K = 0.25
# Hard bounds on the shared focal scale (solved focal / focal from the app's HFOV). With the old
# angle-only cost, noisy captures drifted upward (7e10: 1.22; prod 56b8b0ff4994: 1.47, which shrank
# every frame and left 4.3% holes); the cost is now pixel-scaled (see residuals), the bounds stay
# as a backstop. Max 1.4 (~49 deg for the app's 65 deg default): with the unbiased cost, prod
# captures 25fff5b6629b and 80b28a212aa3 still pinned the old 1.25 bound, i.e. the current phone's
# lens is narrower than 65 deg (the app's capture guide assumes 50 deg). Coverage guard + gap fill
# still refuse/repair undersized frames.
# Since the app sends the lens's own HFOV (EXIF, 56.8 deg on the test phone), good captures solve
# to 1.02-1.06. Blurred frames (smudged lens, prod df7f42b47a56) let it drift to 1.13, which put
# the ring light twice on the ceiling; capped at 1.08 the same capture stitched cleanly and 6
# replays kept their error and coverage (2026-12-07). The floor stays low for lenses wider than
# their reported HFOV (tests case C: 0.91).
FOCAL_SCALE_MIN = float(os.environ.get("BORING360_AI_FOCAL_SCALE_MIN", "0.8"))
FOCAL_SCALE_MAX = float(os.environ.get("BORING360_AI_FOCAL_SCALE_MAX", "1.08"))


def priors_have_roll(priors: list) -> bool:
    rolls = [abs(p[2]) for p in priors if p is not None]
    return bool(rolls) and max(rolls) > 1e-6


def bundle_adjust(R0: list[np.ndarray], f0: list[float], sizes: list[tuple[int, int]],
                  matches: list[tuple[int, int, np.ndarray, np.ndarray]],
                  R_prior: list[np.ndarray | None], use_roll_prior: bool = True,
                  refine_focal: bool = True, refine_distortion: bool = REFINE_DISTORTION
                  ) -> tuple[list[np.ndarray], float, tuple[float, float], dict]:
    """Returns (rotations, focal_scale, (k1, k2), stats); per-frame focal = f0[k] * focal_scale,
    radial distortion (k1, k2) shared by all frames (see poses.undistort_norm).

    When roll is not measured, solve twice: first with a very weak roll prior (sigma 30 deg, wide
    enough for hand-held roll of +/-25 deg) so no frame can wander into a wrong basin, then
    without it, starting from that solution."""
    if use_roll_prior:
        return _bundle_adjust(R0, f0, sizes, matches, R_prior, SIGMA_ROLL_RAD, refine_focal, refine_distortion)
    R1, fs1, k1, s1 = _bundle_adjust(R0, f0, sizes, matches, R_prior, math.radians(30.0), refine_focal,
                                     refine_distortion, gauge=False)
    R2, fs, k, s2 = _bundle_adjust(R1, f0, sizes, matches, R_prior, None, refine_focal, refine_distortion,
                                   fs0=fs1, dist0=k1)
    s2["median_err_before_deg"] = s1["median_err_before_deg"]
    s2["nfev"] = s1["nfev"] + s2["nfev"]
    return R2, fs, k, s2


def _bundle_adjust(R0, f0, sizes, matches, R_prior, sigma_roll: float | None, refine_focal: bool,
                   refine_dist: bool, gauge: bool = True, fs0: float = 1.0,
                   dist0: tuple[float, float] = (0.0, 0.0)):
    use_roll_prior = sigma_roll is not None
    n = len(R0)
    rng = np.random.default_rng(0)
    I, J, PID, UI, VI, UJ, VJ = [], [], [], [], [], [], []
    for pid, (i, j, pi, pj) in enumerate(matches):
        if len(pi) < 8:
            continue
        if len(pi) > MAX_PTS_PER_PAIR:
            sel = rng.choice(len(pi), MAX_PTS_PER_PAIR, replace=False)
            pi, pj = pi[sel], pj[sel]
        I.append(np.full(len(pi), i)); J.append(np.full(len(pi), j)); PID.append(np.full(len(pi), pid))
        UI.append(pi[:, 0] - sizes[i][0] / 2); VI.append(pi[:, 1] - sizes[i][1] / 2)
        UJ.append(pj[:, 0] - sizes[j][0] / 2); VJ.append(pj[:, 1] - sizes[j][1] / 2)
    if not I:
        return list(R0), fs0, tuple(dist0), {"observations": 0}
    I, J, PID = np.concatenate(I), np.concatenate(J), np.concatenate(PID)
    UI, VI, UJ, VJ = map(np.concatenate, (UI, VI, UJ, VJ))
    F = np.asarray(f0, dtype=np.float64)
    m = len(I)

    pk = [k for k in range(n) if R_prior[k] is not None]
    P_fwd = np.array([R_prior[k][:, 2] for k in pk])
    P_right = np.array([R_prior[k][:, 0] for k in pk])
    n_prior_res = 3 * len(pk) * (2 if use_roll_prior else 1)
    i_fs = 3 * n if refine_focal else None
    i_k = 3 * n + (1 if refine_focal else 0) if refine_dist else None
    n_par = 3 * n + (1 if refine_focal else 0) + (2 if refine_dist else 0)
    n_k_res = 2 if refine_dist else 0
    x0 = np.concatenate([Rotation.from_matrix(np.array(R0)).as_rotvec().ravel()]
                        + ([np.array([math.log(fs0)])] if refine_focal else [])
                        + ([np.asarray(dist0, dtype=np.float64)] if refine_dist else []))

    def unpack(x):
        Rs = Rotation.from_rotvec(x[:3 * n].reshape(n, 3)).as_matrix()
        fs = math.exp(x[i_fs]) if refine_focal else fs0
        k = (float(x[i_k]), float(x[i_k + 1])) if refine_dist else tuple(dist0)
        return Rs, fs, k

    def cam_rays(U, V, f, k):
        xd, yd = U / f, V / f
        r2 = xd * xd + yd * yd
        fac = 1.0 + k[0] * r2 + k[1] * r2 * r2
        r = np.stack([xd * fac, yd * fac, np.ones(m)], 1)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def world_rays(Rs, fs, k):
        ri = cam_rays(UI, VI, F[I] * fs, k)
        rj = cam_rays(UJ, VJ, F[J] * fs, k)
        return np.einsum("nab,nb->na", Rs[I], ri), np.einsum("nab,nb->na", Rs[J], rj)

    sqrt_w = np.ones(3 * m)  # IRLS weights on match residuals only; priors stay quadratic

    def residuals(x):
        Rs, fs, k = unpack(x)
        wi, wj = world_rays(Rs, fs, k)
        # Scale the angular residual by fs so it is measured in (source) pixels: a pure ray-angle
        # cost shrinks for every match as focal grows, so noisy/parallax captures dragged the shared
        # focal upward (7e10: 1.22, prod 25fff5b6629b: 1.25 at the bound, 56b8b0ff4994: 1.47)
        # and shrank the frames until the sphere had gaps. Identical to the old cost at fs = 1.
        parts = [sqrt_w * np.cross(wi, wj).ravel() * (fs / SIGMA_MATCH_RAD),
                 np.cross(Rs[pk][:, :, 2], P_fwd).ravel() / SIGMA_AXIS_RAD]
        if use_roll_prior:
            parts.append(np.cross(Rs[pk][:, :, 0], P_right).ravel() / sigma_roll)
        if refine_dist:
            parts.append(np.asarray(k) / SIGMA_K)
        return np.concatenate(parts)

    sp = lil_matrix((3 * m + n_prior_res + n_k_res, n_par), dtype=np.int8)
    rows = np.arange(3 * m)
    for c in range(3):
        sp[rows, 3 * np.repeat(I, 3) + c] = 1
        sp[rows, 3 * np.repeat(J, 3) + c] = 1
    if refine_focal:
        sp[rows, i_fs] = 1
    if refine_dist:
        sp[rows, i_k] = 1
        sp[rows, i_k + 1] = 1
    base = 3 * m
    for block in range(2 if use_roll_prior else 1):
        for t, k in enumerate(pk):
            r0 = base + 3 * (t + block * len(pk))
            sp[r0:r0 + 3, 3 * k:3 * k + 3] = 1
    if refine_dist:
        sp[base + n_prior_res, i_k] = 1
        sp[base + n_prior_res + 1, i_k + 1] = 1

    def angle_stats(x):
        wi, wj = world_rays(*unpack(x))
        ang = np.degrees(np.arccos(np.clip(np.sum(wi * wj, axis=1), -1, 1)))
        return float(np.median(ang)), float(np.sqrt(np.mean(ang ** 2))), float(np.mean(ang < 0.25))

    lb, ub = np.full(n_par, -np.inf), np.full(n_par, np.inf)
    if refine_focal:
        lb[i_fs], ub[i_fs] = math.log(FOCAL_SCALE_MIN), math.log(FOCAL_SCALE_MAX)
        x0[i_fs] = min(max(x0[i_fs], lb[i_fs] + 1e-9), ub[i_fs] - 1e-9)  # start strictly inside
    med0, rms0, _ = angle_stats(x0)
    # IRLS with a Huber weight on match residuals (scipy's `loss` would also robustify the gyro
    # priors, letting bad matches outvote the gyro and rotate the rig or flip a frame).
    x, nfev = x0, 0
    pair_ok = np.ones(PID.max() + 1, bool)
    for it in range(IRLS_ROUNDS):
        Rs_it, fs_it, k_it = unpack(x)
        wi, wj = world_rays(Rs_it, fs_it, k_it)
        ang = np.degrees(np.arccos(np.clip(np.sum(wi * wj, axis=1), -1, 1)))
        if it >= 1 and refine_dist:
            # re-judge every pair against the current solution: border-heavy pairs that only
            # disagreed because distortion was not solved yet come back in
            pair_ok[:] = True
        # whole-pair rejection: a confident false match (repeating texture) is self-consistent,
        # so per-point weights cannot remove it; its median disagreement with the rig can.
        gate = (PRIOR_GATE_DEG if use_roll_prior else PRIOR_GATE_NOROLL_DEG) if it == 0 else PAIR_REJECT_DEG
        for pid in np.unique(PID):
            sel = PID == pid
            if np.median(ang[sel]) > gate:
                pair_ok[pid] = False
        r = np.linalg.norm(np.cross(wi, wj), axis=1) * (fs_it / SIGMA_MATCH_RAD)
        c = HUBER_C if it else HUBER_C * 20  # first round: only drop gross outliers
        w = np.where(r <= c, 1.0, c / np.maximum(r, 1e-12)) * pair_ok[PID]
        sqrt_w[:] = np.repeat(np.sqrt(w), 3)
        sol = least_squares(residuals, x, jac_sparsity=sp, loss="linear", x_scale="jac",
                            max_nfev=60, method="trf", bounds=(lb, ub))
        x, nfev = sol.x, nfev + sol.nfev
    sol.x = x
    sol.nfev = nfev
    Rs, fs, kd = unpack(sol.x)
    med1, rms1, frac = angle_stats(sol.x)
    gstats: dict = {}
    if gauge:
        G, gstats = gauge_from_priors([Rs[k] for k in pk], [R_prior[k] for k in pk], use_roll_prior)
        Rs = np.einsum("ab,nbc->nac", G, Rs)
    return [R for R in Rs], fs, kd, {
        "distortion_k1": round(kd[0], 5),
        "distortion_k2": round(kd[1], 5),
        **gstats,
        "observations": int(m),
        "roll_prior_used": bool(use_roll_prior),
        "median_err_before_deg": round(med0, 4),
        "median_err_after_deg": round(med1, 4),
        "rms_err_after_deg": round(rms1, 3),
        "inlier_frac_below_0p25deg": round(frac, 3),
        "pairs_rejected": int((~pair_ok[np.unique(PID)]).sum()),
        "focal_scale": round(fs, 4),
        "focal_scale_at_bound": bool(refine_focal and (fs <= FOCAL_SCALE_MIN * 1.001 or fs >= FOCAL_SCALE_MAX * 0.999)),
        "nfev": int(sol.nfev),
    }


def _kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation G minimising sum |G a_k - b_k|^2 (rows of A, B are unit vectors)."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def gauge_from_priors(R_est: list[np.ndarray], R_pri: list[np.ndarray], use_roll: bool,
                      iters: int = 3) -> tuple[np.ndarray, dict]:
    """Fix the global rotation (yaw + gravity) of the solved rig to the gyro priors' consensus.

    The robust BA loss treats a large prior residual as an outlier, so the solved rig can rotate
    as a whole; the gyro is the only absolute reference we have. Fit G with Kabsch on forward
    axes (and right axes when roll is measured), dropping frames > 3x the median misfit."""
    A = [R[:, 2] for R in R_est] + ([R[:, 0] for R in R_est] if use_roll else [])
    B = [R[:, 2] for R in R_pri] + ([R[:, 0] for R in R_pri] if use_roll else [])
    A, B = np.array(A), np.array(B)
    keep = np.ones(len(A), bool)
    G = np.eye(3)
    for _ in range(iters):
        G = _kabsch(A[keep], B[keep])
        err = np.degrees(np.arccos(np.clip(np.sum((A @ G.T) * B, axis=1), -1, 1)))
        keep = err <= max(3 * np.median(err), 2.0)
    ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(G).as_rotvec())))
    return G, {"gauge_correction_deg": round(ang, 3), "prior_axis_misfit_median_deg": round(float(np.median(err)), 3),
               "prior_axis_outliers": int((~keep).sum())}


def connected_to(n: int, links: list[tuple[int, int]], start: int) -> set[int]:
    adj = {k: set() for k in range(n)}
    for i, j in links:
        adj[i].add(j)
        adj[j].add(i)
    seen, stack = {start}, [start]
    while stack:
        for nb in adj[stack.pop()]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen
