import type { SphereTarget } from '../types';
import {
  SPHERE_TARGETS,
  SPHERE_ROW_GROUPS,
  HORIZON_TARGET_IDS,
  GUIDED_CAPTURE_SEQUENCE,
} from '../constants/sphereTargets';

export { SPHERE_TARGETS, SPHERE_ROW_GROUPS, HORIZON_TARGET_IDS, GUIDED_CAPTURE_SEQUENCE };

export const CAMERA_HFOV_DEG = 50;
export const CAMERA_VFOV_DEG = 66;
export const TARGET_LOCK_THRESHOLD_DEG = 6.0;
export const TARGET_ROLL_LOCK_THRESHOLD_DEG = 6.0;
export const TARGET_POLE_LOCK_THRESHOLD_DEG = 13.0;
export const TARGET_APPROACH_THRESHOLD_DEG = 16;
export const TARGET_DWELL_MS = 1100;
export const TARGET_STABILITY_DEG_PER_SEC = 8.5;
export const TARGET_POLE_STABILITY_DEG_PER_SEC = 12;
export const LINEAR_SHAKE_THRESHOLD_G = 0.045;

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;

export function safeFinite(value: number, fallback = 0): number {
  return Number.isFinite(value) ? value : fallback;
}

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

/**
 * Full 3D orthonormal camera basis in Y-up Cartesian world coordinates:
 * - `+X`: right at yaw 0
 * - `+Y`: vertical gravity axis (+Y = ceiling zenith, -Y = floor nadir)
 * - `+Z`: forward at yaw 0
 */
export interface CameraBasis {
  quaternion: Quat;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  worldYawRad: number;
  pitchDeg: number;
  rollDeg: number;
}

export interface ProjectedTarget {
  target: SphereTarget;
  targetVec: Vec3;
  screenX: number;
  screenY: number;
  isInFront: boolean;
  isVisible: boolean;
  angularErrorDeg: number;
  horizontalErrorDeg: number;
  verticalErrorDeg: number;
  edgeAngleRad: number;
}

export interface GuidanceDelta {
  yawDeltaDeg: number;
  pitchDeltaDeg: number;
  text: string;
}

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

export function dot(a: Vec3, b: Vec3): number {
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

function mulQuat(a: Quat, b: Quat): Quat {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

function normalizeQuat(q: Quat): Quat {
  const norm = Math.hypot(q.x, q.y, q.z, q.w) || 1;
  return { x: q.x / norm, y: q.y / norm, z: q.z / norm, w: q.w / norm };
}

export interface TargetAlignmentState {
  isPoleTarget: boolean;
  angularErrorDeg: number;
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
 * Reconstruct the device attitude quaternion (`q = qZ(alpha) * qX(beta) * qY(gamma)`)
 * from Expo DeviceMotion (`alpha`, `beta`, `gamma` in radians) and extract the exact 3D
 * orthonormal camera basis (`right`, `up`, `forward`) in Y-up Cartesian world coordinates
 * (`+Y` = ceiling zenith, `-Y` = floor nadir) without Euler angle approximations.
 */
export function getCameraBasis(alpha: number, beta: number, gamma: number): CameraBasis {
  const ha = alpha * 0.5;
  const hb = beta * 0.5;
  const hg = gamma * 0.5;

  const qZ: Quat = { x: 0, y: 0, z: Math.sin(ha), w: Math.cos(ha) };
  const qX: Quat = { x: Math.sin(hb), y: 0, z: 0, w: Math.cos(hb) };
  const qY: Quat = { x: 0, y: Math.sin(hg), z: 0, w: Math.cos(hg) };
  const quaternion = normalizeQuat(mulQuat(mulQuat(qZ, qX), qY));

  const { x, y, z, w } = quaternion;
  const xx = x * x;
  const yy = y * y;
  const zz = z * z;
  const xy = x * y;
  const xz = x * z;
  const yz = y * z;
  const xw = x * w;
  const yw = y * w;
  const zw = z * w;

  // Device-to-Earth matrix columns in Earth (East, North, Up), remapped cleanly to
  // Y-up Cartesian (x = East, y = GravityUp, z = North).
  const right = normalize({
    x: 1 - 2 * (yy + zz),
    y: 2 * (xz - yw),
    z: 2 * (xy + zw),
  });

  const up = normalize({
    x: 2 * (xy - zw),
    y: 2 * (yz + xw),
    z: 1 - 2 * (xx + zz),
  });

  // Back camera points along -Z_device; re-orthogonalize against right × up
  const rawForward: Vec3 = {
    x: -2 * (xz + yw),
    y: -(1 - 2 * (xx + yy)),
    z: -2 * (yz - xw),
  };
  const forward = normalize(rawForward);

  const worldYawRad = safeFinite(Math.atan2(forward.x, forward.z), 0);
  const pitchDeg = safeFinite(Math.asin(clamp(forward.y, -1, 1)) * RAD_TO_DEG, 0);

  // Pitch-invariant sideways roll relative to the vertical (+Y) world meridian plane
  let rollDeg = 0;
  const horizRight = { x: forward.z, y: 0, z: -forward.x };
  const horizLen = Math.hypot(horizRight.x, horizRight.z);
  if (horizLen > 0.08) {
    const worldRight = { x: horizRight.x / horizLen, y: 0, z: horizRight.z / horizLen };
    const worldUp = normalize(cross(forward, worldRight));
    rollDeg = safeFinite(Math.atan2(dot(up, worldRight), dot(up, worldUp)) * RAD_TO_DEG, 0);
  } else {
    rollDeg = safeFinite(Math.atan2(right.y, up.y) * RAD_TO_DEG, 0);
  }

  return { quaternion, right, up, forward, worldYawRad, pitchDeg, rollDeg };
}

/**
 * Turn rate about the world vertical (rad/s, positive = turning right, i.e. worldYawRad
 * increasing) from the raw gyroscope (Android TYPE_GYROSCOPE, device axes, deg/s as Expo
 * DeviceMotion.rotationRate reports it). Only the basis's vertical (+Y) components are used, and
 * those come from gravity, so magnetometer heading errors in `basis` cannot leak in.
 */
export function verticalYawRateRad(
  basis: CameraBasis,
  rate: { alpha: number; beta: number; gamma: number }
): number {
  // world-up component of the device angular velocity; device +Z (out of the screen) = -forward
  const upRate =
    (rate.alpha * basis.right.y + rate.beta * basis.up.y - rate.gamma * basis.forward.y) * DEG_TO_RAD;
  // a counter-clockwise turn about Up (right-hand rule) is a turn to the left: yaw decreases
  return safeFinite(-upRate, 0);
}

/**
 * Rotate a camera basis about the world vertical so its heading becomes `yawRad`, leaving pitch
 * and roll untouched. Used to replace the magnetometer-fused heading with a gyro-integrated one.
 */
export function withWorldYaw(basis: CameraBasis, yawRad: number): CameraBasis {
  const d = wrapAngleRad(yawRad - basis.worldYawRad);
  if (d === 0) return basis;
  const c = Math.cos(d);
  const s = Math.sin(d);
  const rot = (v: Vec3): Vec3 => ({ x: v.x * c + v.z * s, y: v.y, z: -v.x * s + v.z * c });
  return {
    ...basis,
    right: rot(basis.right),
    up: rot(basis.up),
    forward: rot(basis.forward),
    worldYawRad: wrapAngleRad(yawRad),
  };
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

  const worldEast = mag.x * basis.right.x + mag.y * basis.up.x - mag.z * basis.forward.x;
  const worldNorth = mag.x * basis.right.z + mag.y * basis.up.z - mag.z * basis.forward.z;
  if (Math.hypot(worldEast, worldNorth) < 8) return null;

  return Math.atan2(worldEast, worldNorth);
}

/**
 * Exact 3D unit vector on the Y-up world sphere:
 * - `x = cos(pitch) * sin(yaw)`
 * - `y = sin(pitch)` (`+Y` ceiling zenith, `-Y` floor nadir)
 * - `z = cos(pitch) * cos(yaw)`
 */
export function sphericalDirectionFromYawPitch(yawDeg: number, pitchDeg: number): Vec3 {
  const yRad = yawDeg * DEG_TO_RAD;
  const pRad = pitchDeg * DEG_TO_RAD;
  const cosP = Math.cos(pRad);
  return {
    x: cosP * Math.sin(yRad),
    y: Math.sin(pRad),
    z: cosP * Math.cos(yRad),
  };
}

/** Extract camera-space directional offsets and true great-circle angular error for a target. */
export function computeTargetVectorMetrics(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number
): {
  targetVec: Vec3;
  xCam: number;
  yCam: number;
  zCam: number;
  angularErrorDeg: number;
  horizontalErrorDeg: number;
  verticalErrorDeg: number;
} {
  const targetVec = sphericalDirectionFromYawPitch(
    referenceYawRad * RAD_TO_DEG + target.yawDeg,
    target.pitchDeg
  );
  const xCam = dot(targetVec, basis.right);
  const yCam = dot(targetVec, basis.up);
  const zCam = dot(targetVec, basis.forward);

  const angularErrorDeg = Math.acos(clamp(zCam, -1, 1)) * RAD_TO_DEG;

  // The "turn left/right" and "tilt up/down" readouts are deliberately NOT derived from
  // atan2(xCam, zCam)/atan2(yCam, hypot(...)): those camera-local azimuth formulas degenerate
  // (swing wildly between near +/-90 deg on pure sensor noise) whenever the target sits near the
  // top/bottom of the current view, i.e. zCam ~= 0 - which happens routinely while tilting
  // pitch toward an upper/lower/pole target, producing exactly the "TURN RIGHT 85 -> TURN LEFT
  // 17" gimbal-flip jumps. Instead, compare the target and camera-forward bearings projected onto
  // the fixed WORLD-horizontal plane (world +Y up), which stays well-conditioned up to +/-80 deg
  // pitch (only degenerating when the camera itself points almost exactly straight up/down, a much
  // narrower and genuinely ambiguous case), and take pitch error directly from each side's own
  // world pitch (both already computed via the gimbal-safe asin(forward.y)/sin(pitch)).
  const camForwardHoriz = { x: basis.forward.x, z: basis.forward.z };
  const camHorizLen = Math.hypot(camForwardHoriz.x, camForwardHoriz.z);
  const targetHoriz = { x: targetVec.x, z: targetVec.z };
  const targetHorizLen = Math.hypot(targetHoriz.x, targetHoriz.z);

  let horizontalErrorDeg: number;
  if (camHorizLen > 1e-4 && targetHorizLen > 1e-4) {
    const cx = camForwardHoriz.x / camHorizLen;
    const cz = camForwardHoriz.z / camHorizLen;
    const tx = targetHoriz.x / targetHorizLen;
    const tz = targetHoriz.z / targetHorizLen;
    const crossY = cz * tx - cx * tz;
    const dotHoriz = cx * tx + cz * tz;
    horizontalErrorDeg = Math.atan2(crossY, dotHoriz) * RAD_TO_DEG;
  } else {
    // Camera (or target) is pointing almost exactly straight up/down: horizontal bearing is
    // genuinely undefined there, so fall back to the camera-local formula rather than divide
    // by a near-zero length.
    horizontalErrorDeg = Math.atan2(xCam, zCam) * RAD_TO_DEG;
  }

  const targetPitchDeg = safeFinite(Math.asin(clamp(targetVec.y, -1, 1)) * RAD_TO_DEG, 0);
  const verticalErrorDeg = targetPitchDeg - basis.pitchDeg;

  return {
    targetVec,
    xCam,
    yCam,
    zCam,
    angularErrorDeg,
    horizontalErrorDeg,
    verticalErrorDeg,
  };
}

/**
 * Smoothly attenuate roll angle when camera pitch exceeds ±50° so the reticle/HOLD box
 * stays level and steady near the ceiling or floor instead of tilting diagonally.
 */
export function attenuateRollAtHighPitch(rollDeg: number, pitchDeg: number): number {
  const safeRoll = safeFinite(rollDeg, 0);
  const safePitch = safeFinite(pitchDeg, 0);
  const absPitch = Math.abs(safePitch);
  if (absPitch <= 50) return safeRoll;
  const factor = Math.max(0, 1 - (absPitch - 50) / 22);
  return safeFinite(safeRoll * factor, 0);
}

/**
 * Mandatory pre-shutter 3D great-circle bounds check: ensures camera forward vector
 * (`acos(clamp(dot(forward, targetVec), -1, 1))`) and ring roll lie strictly inside the
 * target acceptance cone before and at the instant shutter fires.
 */
export function isTargetStrictlyInsideBox(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number
): boolean {
  const { angularErrorDeg } = computeTargetVectorMetrics(
    target,
    basis,
    safeFinite(referenceYawRad, 0)
  );
  const safeErr = safeFinite(angularErrorDeg, 180);
  const isPoleTarget = Math.abs(safeFinite(target.pitchDeg, 0)) >= 70;

  if (isPoleTarget) {
    return safeErr <= TARGET_POLE_LOCK_THRESHOLD_DEG;
  }

  const effectiveRoll = Math.abs(attenuateRollAtHighPitch(basis.rollDeg, basis.pitchDeg));
  return safeErr <= TARGET_LOCK_THRESHOLD_DEG && effectiveRoll <= TARGET_ROLL_LOCK_THRESHOLD_DEG;
}

/**
 * Prevent duplicate overlapping captures while permitting the dense 44-target portrait-FOV grid
 * (`25.71°` horizon steps, `23.54°` great-circle steps on ±38° rings, `20.75°` on ±78° pole caps).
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
      if (angularSep < 14) return true;
      continue;
    }

    const sameElevatedRing =
      Math.abs(candidatePitchDeg) >= 28 &&
      Math.abs(frame.angles.pitch) >= 28 &&
      candidatePitchDeg * frame.angles.pitch > 0 &&
      Boolean(candidateTargetId && frame.targetId && candidateTargetId !== frame.targetId);

    if (sameElevatedRing) {
      const yawSep = Math.abs(wrapAngleDeg(candidateYawDeg - frame.angles.yaw));
      if (yawSep < 20 || angularSep < 16) return true;
    } else if (angularSep < 17) {
      return true;
    }
  }
  return false;
}

/**
 * Evaluate strict 3D great-circle target alignment, roll leveling, and angular velocity stability.
 * Ring targets lock cleanly by true great-circle error (`<= 6.0°`), roll (`<= 6.0°`, attenuated above ±50° pitch),
 * and speed (`<= 8.5°/s`); pole cap targets lock solely by 3D great-circle vector error (`<= 13.0°`) with zero
 * Euler yaw gimbal singularity.
 */
export function evaluateTargetAlignment(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number,
  angularVelDegPerSec: number,
  precomputedMetrics?: ReturnType<typeof computeTargetVectorMetrics>
): TargetAlignmentState {
  const isPoleTarget = Math.abs(safeFinite(target.pitchDeg, 0)) >= 70;
  const safeRefYaw = safeFinite(referenceYawRad, 0);
  const safeVel = safeFinite(angularVelDegPerSec, 0);
  const metrics = precomputedMetrics ?? computeTargetVectorMetrics(target, basis, safeRefYaw);
  const safeAngErr = safeFinite(metrics.angularErrorDeg, 180);
  const safeYawDiff = safeFinite(metrics.horizontalErrorDeg, 0);
  const safePitchDiff = safeFinite(metrics.verticalErrorDeg, 0);

  if (isPoleTarget) {
    const isPositionAligned = safeAngErr <= TARGET_POLE_LOCK_THRESHOLD_DEG;
    const isLevelAligned = true;
    const isSteady = safeVel <= TARGET_POLE_STABILITY_DEG_PER_SEC;
    const is3AxisAligned = isPositionAligned;
    const isFullLocked = is3AxisAligned && isSteady;

    return {
      isPoleTarget: true,
      angularErrorDeg: safeAngErr,
      yawDiffDeg: safeYawDiff,
      pitchDiffDeg: safePitchDiff,
      rollDeg: 0,
      isPositionAligned,
      isLevelAligned,
      isSteady,
      is3AxisAligned,
      isFullLocked,
    };
  }

  const attenuatedRoll = attenuateRollAtHighPitch(basis.rollDeg, basis.pitchDeg);
  const isPositionAligned = safeAngErr <= TARGET_LOCK_THRESHOLD_DEG;
  const isLevelAligned = Math.abs(attenuatedRoll) <= TARGET_ROLL_LOCK_THRESHOLD_DEG;
  const isSteady = safeVel <= TARGET_STABILITY_DEG_PER_SEC;
  const is3AxisAligned = isPositionAligned && isLevelAligned;
  const isFullLocked = is3AxisAligned && isSteady;

  return {
    isPoleTarget: false,
    angularErrorDeg: safeAngErr,
    yawDiffDeg: safeYawDiff,
    pitchDiffDeg: safePitchDiff,
    rollDeg: attenuatedRoll,
    isPositionAligned,
    isLevelAligned,
    isSteady,
    is3AxisAligned,
    isFullLocked,
  };
}

/** Compute true great-circle angular separation (degrees) between two 3D unit vectors. */
export function angularDistanceDeg(a: Vec3, b: Vec3): number {
  return Math.acos(clamp(dot(a, b), -1, 1)) * RAD_TO_DEG;
}

/**
 * Project a 3D spherical target onto 2D viewfinder coordinates via orthonormal camera dot products
 * (`xCam = dot(targetVec, right)`, `yCam = dot(targetVec, up)`, `zCam = dot(targetVec, forward)`)
 * and pinhole FOV scaling (`fx`, `fy`), returning true great-circle angular error.
 */
export function projectTargetToScreen(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number,
  viewportWidth: number,
  viewportHeight: number,
  hfovDeg: number = CAMERA_HFOV_DEG,
  vfovDeg?: number
): ProjectedTarget {
  const {
    targetVec,
    xCam,
    yCam,
    zCam,
    angularErrorDeg,
    horizontalErrorDeg,
    verticalErrorDeg,
  } = computeTargetVectorMetrics(target, basis, referenceYawRad);

  const isInFront = zCam > 0.08;
  const tanHalfH = Math.tan((hfovDeg * 0.5) * DEG_TO_RAD);
  const fx = (viewportWidth * 0.5) / tanHalfH;
  // Default fy matches fx (isotropic square sensor pixels) unless explicit vfovDeg is supplied
  const fy =
    typeof vfovDeg === 'number' && vfovDeg > 0
      ? (viewportHeight * 0.5) / Math.tan((vfovDeg * 0.5) * DEG_TO_RAD)
      : fx;

  let screenX = viewportWidth * 0.5;
  let screenY = viewportHeight * 0.5;

  if (isInFront) {
    screenX = viewportWidth * 0.5 + fx * (xCam / zCam);
    screenY = viewportHeight * 0.5 - fy * (yCam / zCam);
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
    targetVec,
    screenX,
    screenY,
    isInFront,
    isVisible,
    angularErrorDeg,
    horizontalErrorDeg,
    verticalErrorDeg,
    edgeAngleRad,
  };
}

/** Compute crisp directional camera-plane guidance readout toward a 3D spherical target. */
export function computeTargetGuidance(
  target: SphereTarget,
  basis: CameraBasis,
  referenceYawRad: number,
  alignment?: TargetAlignmentState
): GuidanceDelta {
  const state = alignment ?? evaluateTargetAlignment(target, basis, referenceYawRad, 0);

  if (state.isPoleTarget) {
    if (state.isPositionAligned) {
      return {
        yawDeltaDeg: state.yawDiffDeg,
        pitchDeltaDeg: state.pitchDiffDeg,
        text: state.isSteady ? 'FOCUSING & HOLD STEADY...' : 'HOLD STILL · FOCUSING',
      };
    }

    const parts: string[] = [];
    if (Math.abs(state.yawDiffDeg) >= 4.5) {
      const dir = state.yawDiffDeg > 0 ? 'RIGHT' : 'LEFT';
      parts.push(`PAN ${dir} ${Math.round(Math.abs(state.yawDiffDeg))}°`);
    }
    if (Math.abs(state.pitchDiffDeg) >= 3.5) {
      const dir = state.pitchDiffDeg > 0 ? 'UP' : 'DOWN';
      parts.push(`TILT ${dir} ${Math.round(Math.abs(state.pitchDiffDeg))}°`);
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
  if (Math.abs(state.yawDiffDeg) >= 3.0) {
    const dir = state.yawDiffDeg > 0 ? 'RIGHT' : 'LEFT';
    parts.push(`TURN ${dir} ${Math.round(Math.abs(state.yawDiffDeg))}°`);
  }
  if (Math.abs(state.pitchDiffDeg) >= 3.0) {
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
