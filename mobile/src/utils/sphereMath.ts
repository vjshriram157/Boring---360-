import type { SphereRow, SphereTarget } from '../types';

export const CAMERA_HFOV_DEG = 65;
export const CAMERA_VFOV_DEG = 50;
export const TARGET_LOCK_THRESHOLD_DEG = 3.5;
export const TARGET_ROLL_LOCK_THRESHOLD_DEG = 4.0;
export const TARGET_POLE_LOCK_THRESHOLD_DEG = 7.0;
export const TARGET_APPROACH_THRESHOLD_DEG = 18;
export const TARGET_DWELL_MS = 850;
export const TARGET_STABILITY_DEG_PER_SEC = 8;
export const TARGET_POLE_STABILITY_DEG_PER_SEC = 12;
export const LINEAR_SHAKE_THRESHOLD_G = 0.045;

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface CameraBasis {
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  worldYawRad: number;
  pitchDeg: number;
  rollDeg: number;
}

export interface ProjectedTarget {
  target: SphereTarget;
  screenX: number;
  screenY: number;
  isInFront: boolean;
  isVisible: boolean;
  angularErrorDeg: number;
  edgeAngleRad: number;
}

export interface GuidanceDelta {
  yawDeltaDeg: number;
  pitchDeltaDeg: number;
  text: string;
}

/**
 * Full 360° spherical target grid (34 anchors total, 3+9+10+9+3):
 * - Row 0 (Zenith): 3 triangular targets at +78° (0°, 120°, 240° yaw)
 * - Row 1 (Upper): 9 targets at +45° (40° yaw steps)
 * - Row 2 (Horizon): 10 targets at 0° (36° yaw steps)
 * - Row 3 (Lower): 9 targets at -45° (40° yaw steps)
 * - Row 4 (Nadir/Floor): 3 triangular targets at -78° (0°, 120°, 240° yaw)
 */
export const SPHERE_TARGETS: SphereTarget[] = (() => {
  const targets: SphereTarget[] = [];
  let index = 0;

  for (let i = 0; i < 3; i++) {
    targets.push({
      id: `z-${i}`,
      label: `Z0${i + 1}`,
      row: 'zenith',
      yawDeg: i * 120,
      pitchDeg: 78,
      index: index++,
    });
  }

  for (let i = 0; i < 9; i++) {
    targets.push({
      id: `u-${i}`,
      label: `U${String(i + 1).padStart(2, '0')}`,
      row: 'upper',
      yawDeg: i * 40,
      pitchDeg: 45,
      index: index++,
    });
  }

  for (let i = 0; i < 10; i++) {
    targets.push({
      id: `h-${i}`,
      label: `H${String(i + 1).padStart(2, '0')}`,
      row: 'horizon',
      yawDeg: i * 36,
      pitchDeg: 0,
      index: index++,
    });
  }

  for (let i = 0; i < 9; i++) {
    targets.push({
      id: `l-${i}`,
      label: `L${String(i + 1).padStart(2, '0')}`,
      row: 'lower',
      yawDeg: i * 40,
      pitchDeg: -45,
      index: index++,
    });
  }

  for (let i = 0; i < 3; i++) {
    targets.push({
      id: `n-${i}`,
      label: `N0${i + 1}`,
      row: 'nadir',
      yawDeg: i * 120,
      pitchDeg: -78,
      index: index++,
    });
  }

  return targets;
})();

export const SPHERE_ROW_GROUPS: Array<{ row: SphereRow; targets: SphereTarget[] }> = (
  ['zenith', 'upper', 'horizon', 'lower', 'nadir'] as SphereRow[]
).map((row) => ({
  row,
  targets: SPHERE_TARGETS.filter((t) => t.row === row),
}));

export const HORIZON_TARGET_IDS = SPHERE_TARGETS.filter((t) => t.row === 'horizon').map((t) => t.id);

/**
 * Deterministic room-first capture sequence: starts straight ahead on Horizon (`h-0..h-9`),
 * moves to Upper (`u-0..u-8`), Zenith (`z-0`), Lower (`l-0..l-8`), and Nadir (`n-0`).
 */
export const GUIDED_CAPTURE_SEQUENCE: SphereTarget[] = (() => {
  const rowOrder: SphereRow[] = ['horizon', 'upper', 'zenith', 'lower', 'nadir'];
  const ordered: SphereTarget[] = [];
  for (const row of rowOrder) {
    for (const target of SPHERE_TARGETS) {
      if (target.row === row) ordered.push(target);
    }
  }
  return ordered;
})();

/** Return immediate left/right neighbor target IDs within the same horizontal ring (if any). */
export function getAdjacentRowTargets(target: SphereTarget): { leftId: string | null; rightId: string | null } {
  const group = SPHERE_ROW_GROUPS.find((g) => g.row === target.row);
  if (!group || group.targets.length <= 1) {
    return { leftId: null, rightId: null };
  }
  const idx = group.targets.findIndex((item) => item.id === target.id);
  if (idx < 0) {
    return { leftId: null, rightId: null };
  }
  const len = group.targets.length;
  return {
    leftId: group.targets[(idx - 1 + len) % len].id,
    rightId: group.targets[(idx + 1) % len].id,
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function dot(a: Vec3, b: Vec3): number {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

function normalize(v: Vec3): Vec3 {
  const len = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / len, y: v.y / len, z: v.z / len };
}

export interface TargetAlignmentState {
  isPoleTarget: boolean;
  yawDiffDeg: number;
  pitchDiffDeg: number;
  rollDeg: number;
  isPositionAligned: boolean;
  isLevelAligned: boolean;
  isSteady: boolean;
  is3AxisAligned: boolean;
  isFullLocked: boolean;
}

/**
 * Reconstruct the device-to-world orthonormal camera basis from Expo DeviceMotion
 * Z-X'-Y'' Euler angles (`alpha`, `beta`, `gamma` in radians).
 */
export function getCameraBasis(alpha: number, beta: number, gamma: number): CameraBasis {
  const ca = Math.cos(alpha);
  const sa = Math.sin(alpha);
  const cb = Math.cos(beta);
  const sb = Math.sin(beta);
  const cg = Math.cos(gamma);
  const sg = Math.sin(gamma);

  const rx0 = cg;
  const ry0 = sb * sg;
  const rz0 = -cb * sg;
  const right: Vec3 = {
    x: ca * rx0 - sa * ry0,
    y: sa * rx0 + ca * ry0,
    z: rz0,
  };

  const rx1 = 0;
  const ry1 = cb;
  const rz1 = sb;
  const up: Vec3 = {
    x: ca * rx1 - sa * ry1,
    y: sa * rx1 + ca * ry1,
    z: rz1,
  };

  const rx2 = sg;
  const ry2 = -sb * cg;
  const rz2 = cb * cg;
  const forward: Vec3 = {
    x: -(ca * rx2 - sa * ry2),
    y: -(sa * rx2 + ca * ry2),
    z: -rz2,
  };

  const worldYawRad = Math.atan2(forward.x, forward.y);
  const pitchDeg = Math.asin(clamp(forward.z, -1, 1)) * RAD_TO_DEG;

  // Pitch-invariant sideways horizon roll relative to world-vertical plane
  let rollDeg = Math.atan2(right.z, up.z) * RAD_TO_DEG;
  const horizRight = { x: forward.y, y: -forward.x, z: 0 };
  const horizLen = Math.hypot(horizRight.x, horizRight.y);
  if (horizLen > 0.08) {
    const worldRight = { x: horizRight.x / horizLen, y: horizRight.y / horizLen, z: 0 };
    const worldUp = normalize(cross(worldRight, forward));
    rollDeg = Math.atan2(dot(up, worldRight), dot(up, worldUp)) * RAD_TO_DEG;
  }

  return { right, up, forward, worldYawRad, pitchDeg, rollDeg };
}

export function wrapAngleDeg(deg: number): number {
  let d = ((deg + 180) % 360 + 360) % 360 - 180;
  if (d === -180) d = 180;
  return d;
}

export function wrapAngleRad(rad: number): number {
  let r = (rad + Math.PI) % (Math.PI * 2);
  if (r < 0) r += Math.PI * 2;
  return r - Math.PI;
}

/**
 * Compute tilt-compensated magnetic world azimuth from device Magnetometer + camera basis.
 * Returns null near poles (|pitch| >= 68°) or under local magnetic interference so gyro
 * drift correction only runs against clean earth-field vectors.
 */
export function computeMagneticHeadingYawRad(
  mag: { x: number; y: number; z: number },
  basis: CameraBasis
): number | null {
  if (Math.abs(basis.pitchDeg) >= 68) return null;
  const norm = Math.hypot(mag.x, mag.y, mag.z);
  if (norm < 15 || norm > 95) return null;

  const worldX = mag.x * basis.right.x + mag.y * basis.up.x - mag.z * basis.forward.x;
  const worldY = mag.x * basis.right.y + mag.y * basis.up.y - mag.z * basis.forward.y;
  if (Math.hypot(worldX, worldY) < 8) return null;

  return Math.atan2(worldX, worldY);
}

/** Unit 3D Cartesian direction vector from yaw and pitch degrees. */
export function sphericalDirectionFromYawPitch(yawDeg: number, pitchDeg: number): Vec3 {
  const yRad = yawDeg * DEG_TO_RAD;
  const pRad = pitchDeg * DEG_TO_RAD;
  const cosP = Math.cos(pRad);
  return {
    x: cosP * Math.sin(yRad),
    y: cosP * Math.cos(yRad),
    z: Math.sin(pRad),
  };
}

/**
 * Mandatory pre-shutter bounds check: ensures the camera orientation is strictly
 * inside the active target box limits before or at the instant shutter fires.
 */
export function isTargetStrictlyInsideBox(
  target: SphereTarget,
  currentWorldYawRad: number,
  referenceYawRad: number,
  currentPitchDeg: number,
  currentRollDeg: number
): boolean {
  const yawDiff = wrapAngleDeg(
    referenceYawRad * RAD_TO_DEG + target.yawDeg - currentWorldYawRad * RAD_TO_DEG
  );
  const pitchDiff = target.pitchDeg - currentPitchDeg;

  if (Math.abs(target.pitchDeg) >= 70) {
    // 3-shot triangular pole anchors (±78° pitch, 0°/120°/240° yaw): scale yaw tolerance by 1/cos(78°) ≈ 4.8x
    return Math.abs(yawDiff) <= 18.0 && Math.abs(pitchDiff) <= 5.5;
  }

  return (
    Math.abs(yawDiff) <= TARGET_LOCK_THRESHOLD_DEG &&
    Math.abs(pitchDiff) <= TARGET_LOCK_THRESHOLD_DEG &&
    Math.abs(currentRollDeg) <= TARGET_ROLL_LOCK_THRESHOLD_DEG
  );
}

/**
 * Prevent duplicate overlapping captures caused by gyro drift:
 * blocks any shot whose true 3D angular distance to an existing captured frame is below
 * 16° (3-shot ±78° pole targets, which sit ~20.75° apart at 0°/120°/240°) or 30° (horizon / cross-ring).
 */
export function isFrameTooCloseToCaptured(
  candidateYawDeg: number,
  candidatePitchDeg: number,
  capturedFrames: Array<{ targetId?: string; angles?: { yaw: number; pitch: number } }>,
  isPolarTarget: boolean,
  candidateTargetId?: string
): boolean {
  if (capturedFrames.length === 0) return false;
  const candVec = sphericalDirectionFromYawPitch(candidateYawDeg, candidatePitchDeg);

  for (const frame of capturedFrames) {
    if (!frame.angles) continue;
    const prevVec = sphericalDirectionFromYawPitch(frame.angles.yaw, frame.angles.pitch);
    const angularSep = angularDistanceDeg(candVec, prevVec);

    if (isPolarTarget) {
      if (angularSep < 16) return true;
      continue;
    }

    const sameElevatedRing =
      Math.abs(candidatePitchDeg) >= 30 &&
      Math.abs(frame.angles.pitch) >= 30 &&
      candidatePitchDeg * frame.angles.pitch > 0 &&
      Boolean(candidateTargetId && frame.targetId && candidateTargetId !== frame.targetId);

    if (sameElevatedRing) {
      const yawSep = Math.abs(wrapAngleDeg(candidateYawDeg - frame.angles.yaw));
      if (yawSep < 30 || angularSep < 24.5) return true;
    } else if (angularSep < 30) {
      return true;
    }
  }
  return false;
}

/**
 * Evaluate strict 3-axis alignment (yaw, pitch, roll) and angular velocity stability.
 * Ring targets require |yawDiff|<=3.5°, |pitchDiff|<=3.5°, |roll|<=4.0°, speed<=8°/s.
 * 3-shot pole targets (±78° pitch, 0°/120°/240° yaw) exempt gimbal roll and lock within 5.5° pitch / 18° yaw.
 */
export function evaluateTargetAlignment(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number,
  _angularErrorDeg: number,
  angularVelDegPerSec: number
): TargetAlignmentState {
  const isPoleTarget = Math.abs(target.pitchDeg) >= 70;
  const currentYawDeg = basis.worldYawRad * RAD_TO_DEG;
  const targetYawDeg = referenceYawRad * RAD_TO_DEG + target.yawDeg;
  const yawDiffDeg = wrapAngleDeg(targetYawDeg - currentYawDeg);
  const pitchDiffDeg = target.pitchDeg - basis.pitchDeg;

  if (isPoleTarget) {
    const isPositionAligned = Math.abs(yawDiffDeg) <= 18.0 && Math.abs(pitchDiffDeg) <= 5.5;
    const isLevelAligned = true;
    const isSteady = angularVelDegPerSec <= TARGET_POLE_STABILITY_DEG_PER_SEC;
    const is3AxisAligned = isPositionAligned;
    const isFullLocked = is3AxisAligned && isSteady;

    return {
      isPoleTarget: true,
      yawDiffDeg,
      pitchDiffDeg,
      rollDeg: 0,
      isPositionAligned,
      isLevelAligned,
      isSteady,
      is3AxisAligned,
      isFullLocked,
    };
  }

  const isPositionAligned =
    Math.abs(yawDiffDeg) <= TARGET_LOCK_THRESHOLD_DEG &&
    Math.abs(pitchDiffDeg) <= TARGET_LOCK_THRESHOLD_DEG;

  const isLevelAligned = Math.abs(basis.rollDeg) <= TARGET_ROLL_LOCK_THRESHOLD_DEG;
  const isSteady = angularVelDegPerSec <= TARGET_STABILITY_DEG_PER_SEC;
  const is3AxisAligned = isPositionAligned && isLevelAligned;
  const isFullLocked = is3AxisAligned && isSteady;

  return {
    isPoleTarget: false,
    yawDiffDeg,
    pitchDiffDeg,
    rollDeg: basis.rollDeg,
    isPositionAligned,
    isLevelAligned,
    isSteady,
    is3AxisAligned,
    isFullLocked,
  };
}

/** Compute angular separation in degrees between two camera forward vectors. */
export function angularDistanceDeg(a: Vec3, b: Vec3): number {
  return Math.acos(clamp(dot(a, b), -1, 1)) * RAD_TO_DEG;
}

/** Project a spherical target onto 2D viewport coordinates using rectilinear perspective. */
export function projectTargetToScreen(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number,
  viewportWidth: number,
  viewportHeight: number,
  hfovDeg: number = CAMERA_HFOV_DEG,
  vfovDeg: number = CAMERA_VFOV_DEG
): ProjectedTarget {
  const worldYaw = referenceYawRad + target.yawDeg * DEG_TO_RAD;
  const pitchRad = target.pitchDeg * DEG_TO_RAD;
  const cosPitch = Math.cos(pitchRad);

  const worldVec: Vec3 = {
    x: cosPitch * Math.sin(worldYaw),
    y: cosPitch * Math.cos(worldYaw),
    z: Math.sin(pitchRad),
  };

  const xCam = dot(worldVec, basis.right);
  const yCam = dot(worldVec, basis.up);
  const zCam = dot(worldVec, basis.forward);

  const angularErrorDeg = Math.acos(clamp(zCam, -1, 1)) * RAD_TO_DEG;
  const isInFront = zCam > 0.08;

  const tanHalfH = Math.tan((hfovDeg * 0.5) * DEG_TO_RAD);
  const tanHalfV = Math.tan((vfovDeg * 0.5) * DEG_TO_RAD);

  let screenX = viewportWidth * 0.5;
  let screenY = viewportHeight * 0.5;

  if (isInFront) {
    screenX = viewportWidth * 0.5 + (xCam / zCam / tanHalfH) * (viewportWidth * 0.5);
    screenY = viewportHeight * 0.5 - (yCam / zCam / tanHalfV) * (viewportHeight * 0.5);
  } else {
    const dirLen = Math.hypot(xCam, yCam) || 1;
    screenX = viewportWidth * 0.5 + (xCam / dirLen) * viewportWidth;
    screenY = viewportHeight * 0.5 - (yCam / dirLen) * viewportHeight;
  }

  const margin = 28;
  const isVisible =
    isInFront &&
    screenX >= -margin &&
    screenX <= viewportWidth + margin &&
    screenY >= -margin &&
    screenY <= viewportHeight + margin;

  const edgeAngleRad = Math.atan2(-yCam, xCam);

  return {
    target,
    screenX,
    screenY,
    isInFront,
    isVisible,
    angularErrorDeg,
    edgeAngleRad,
  };
}

/** Compute crisp directional yaw/pitch delta readout toward a spherical target. */
export function computeTargetGuidance(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number,
  angularErrorDeg: number,
  alignment?: TargetAlignmentState
): GuidanceDelta {
  const state =
    alignment ?? evaluateTargetAlignment(target, basis, referenceYawRad, angularErrorDeg, 0);

  if (state.isPoleTarget) {
    if (state.isPositionAligned) {
      return {
        yawDeltaDeg: state.yawDiffDeg,
        pitchDeltaDeg: state.pitchDiffDeg,
        text: state.isSteady ? 'FOCUSING & HOLD STEADY...' : 'HOLD STILL · FOCUSING',
      };
    }

    const parts: string[] = [];
    if (Math.abs(state.yawDiffDeg) >= 12) {
      const dir = state.yawDiffDeg > 0 ? 'RIGHT' : 'LEFT';
      parts.push(`TURN ${dir} ${Math.round(Math.abs(state.yawDiffDeg))}°`);
    }
    if (Math.abs(state.pitchDiffDeg) >= 4) {
      const isZenith = target.pitchDeg > 0;
      parts.push(
        isZenith
          ? `TILT UP ${Math.round(Math.abs(state.pitchDiffDeg))}°`
          : `TILT DOWN ${Math.round(Math.abs(state.pitchDiffDeg))}°`
      );
    }
    return {
      yawDeltaDeg: state.yawDiffDeg,
      pitchDeltaDeg: state.pitchDiffDeg,
      text: parts.length > 0 ? parts.join(' · ') : 'CENTER POLE TARGET',
    };
  }

  if (state.isPositionAligned) {
    if (!state.isLevelAligned) {
      return {
        yawDeltaDeg: state.yawDiffDeg,
        pitchDeltaDeg: state.pitchDiffDeg,
        text: `LEVEL PHONE · ${Math.round(Math.abs(state.rollDeg))}°`,
      };
    }
    if (!state.isSteady) {
      return {
        yawDeltaDeg: state.yawDiffDeg,
        pitchDeltaDeg: state.pitchDiffDeg,
        text: 'HOLD STILL · FOCUSING',
      };
    }
    return {
      yawDeltaDeg: state.yawDiffDeg,
      pitchDeltaDeg: state.pitchDiffDeg,
      text: 'FOCUSING & HOLD STEADY...',
    };
  }

  const parts: string[] = [];
  if (Math.abs(state.yawDiffDeg) >= 3.5) {
    const dir = state.yawDiffDeg > 0 ? 'RIGHT' : 'LEFT';
    parts.push(`TURN ${dir} ${Math.round(Math.abs(state.yawDiffDeg))}°`);
  }
  if (Math.abs(state.pitchDiffDeg) >= 3.5) {
    const dir = state.pitchDiffDeg > 0 ? 'UP' : 'DOWN';
    parts.push(`TILT ${dir} ${Math.round(Math.abs(state.pitchDiffDeg))}°`);
  }
  if (!state.isLevelAligned && parts.length === 0) {
    parts.push('LEVEL PHONE');
  }

  if (parts.length === 0) {
    parts.push('CENTER TARGET');
  }

  return {
    yawDeltaDeg: state.yawDiffDeg,
    pitchDeltaDeg: state.pitchDiffDeg,
    text: parts.join(' · '),
  };
}

export interface SharpnessEvaluation {
  score: number;
  rawLapVariance: number;
  contrastRatio: number;
  meanLuminance: number;
  isSharp: boolean;
}

/**
 * Computes a lighting-normalized 2D Laplacian sharpness score over an RGBA patch.
 * Dim indoor rooms are normalized via brightness gain and luminance variance so
 * low-light focused frames pass while blurry or focus-hunting frames fail.
 */
export function evaluateImageSharpness(
  rgba: Uint8Array,
  width: number,
  height: number
): SharpnessEvaluation {
  if (width < 4 || height < 4 || rgba.length < width * height * 4) {
    return {
      score: 100,
      rawLapVariance: 100,
      contrastRatio: 10,
      meanLuminance: 128,
      isSharp: true,
    };
  }

  const total = width * height;
  const lum = new Float32Array(total);
  for (let i = 0, p = 0; i < total; i++, p += 4) {
    lum[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
  }

  const interiorCount = (width - 2) * (height - 2);
  let lumSum = 0;
  let lumSqSum = 0;
  let lapSum = 0;
  let lapSqSum = 0;

  for (let y = 1; y < height - 1; y++) {
    const rowOffset = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = rowOffset + x;
      const center = lum[idx];
      const lap =
        lum[idx - 1] +
        lum[idx + 1] +
        lum[idx - width] +
        lum[idx + width] -
        4 * center;

      lumSum += center;
      lumSqSum += center * center;
      lapSum += lap;
      lapSqSum += lap * lap;
    }
  }

  const meanLuminance = lumSum / interiorCount;
  const lumVariance = Math.max(0, lumSqSum / interiorCount - meanLuminance * meanLuminance);
  const lapMean = lapSum / interiorCount;
  const rawLapVariance = Math.max(0, lapSqSum / interiorCount - lapMean * lapMean);

  const brightnessGain = Math.min(3.5, Math.max(1.0, 110 / Math.max(20, meanLuminance)));
  const score = rawLapVariance * brightnessGain * brightnessGain;
  const contrastRatio = (rawLapVariance / Math.max(12, lumVariance)) * 100;

  // Smooth painted ceilings and blank walls have gentle light gradients without textured edges;
  // allow low-texture surfaces on first crisp capture while catching motion-blurred scenes.
  const isLowTextureSurface = lumVariance < 85;
  const isSharp = isLowTextureSurface
    ? score >= 1.2 || contrastRatio >= 0.8
    : score >= 32 || (score >= 10 && contrastRatio >= 0.9);

  return {
    score: Math.round(score * 10) / 10,
    rawLapVariance: Math.round(rawLapVariance * 10) / 10,
    contrastRatio: Math.round(contrastRatio * 100) / 100,
    meanLuminance: Math.round(meanLuminance * 10) / 10,
    isSharp,
  };
}
