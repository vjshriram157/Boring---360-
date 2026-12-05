import type { SelectedFrame, SphereRow, SphereTarget } from '../types';

/**
 * Boring360 Lab "gap-fill": after the 34 fixed dots, find the parts of the sphere that no photo
 * actually covers (using each frame's real yaw/pitch, which is also what the stitcher uses) and
 * offer one extra dot at the biggest hole, until no meaningful hole is left or the cap is hit.
 */

export const GAP_TARGET_PREFIX = 'x-';
export const MAX_GAP_SHOTS = 5;

/** Fibonacci-lattice samples: ~4° apart, each standing for ~16.5 deg² of sphere. */
const SAMPLE_COUNT = 2500;
/** Only the middle of a photo counts as covered, so a gap shot also leaves stitching overlap. */
const USABLE_FOV_FRACTION = 0.9;
/** Below this pitch the nadir logo patch covers the floor anyway. */
const NADIR_LOGO_PITCH_DEG = -76;
/** Holes smaller than this many samples (~50 deg²) are left to the server's fill. */
const MIN_GAP_SAMPLES = 3;
const NEIGHBOR_COS = Math.cos((4.07 * 1.7 * Math.PI) / 180);
const DEG = Math.PI / 180;

interface V3 {
  x: number;
  y: number;
  z: number;
}

// Same convention as sphereMath.sphericalDirectionFromYawPitch.
function dir(yawDeg: number, pitchDeg: number): V3 {
  const cp = Math.cos(pitchDeg * DEG);
  return { x: cp * Math.sin(yawDeg * DEG), y: Math.sin(pitchDeg * DEG), z: cp * Math.cos(yawDeg * DEG) };
}

const SAMPLES: V3[] = (() => {
  const pts: V3[] = [];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < SAMPLE_COUNT; i += 1) {
    const y = 1 - ((i + 0.5) / SAMPLE_COUNT) * 2;
    const r = Math.sqrt(1 - y * y);
    const t = golden * i;
    pts.push({ x: Math.cos(t) * r, y, z: Math.sin(t) * r });
  }
  return pts;
})();

export function isGapTargetId(id: string | undefined): boolean {
  return Boolean(id && id.startsWith(GAP_TARGET_PREFIX));
}

export function countGapShots(frames: SelectedFrame[]): number {
  return frames.filter((f) => isGapTargetId(f.targetId)).length;
}

function rowForPitch(pitch: number): SphereRow {
  if (pitch >= 55) return 'zenith';
  if (pitch >= 18) return 'upper';
  if (pitch > -18) return 'horizon';
  if (pitch > -55) return 'lower';
  return 'nadir';
}

/**
 * The next gap-fill dot, or null when the photos already cover the sphere well enough.
 * `photoVfovDeg` is the long (vertical, portrait) side; the short side follows the 3:4 sensor.
 */
export function findNextGapTarget(frames: SelectedFrame[], photoVfovDeg: number): SphereTarget | null {
  const shot = countGapShots(frames);
  if (shot >= MAX_GAP_SHOTS) return null;

  const tanV = Math.tan((photoVfovDeg * DEG) / 2) * USABLE_FOV_FRACTION;
  const tanH = Math.tan(((photoVfovDeg * DEG) / 2)) * 0.75 * USABLE_FOV_FRACTION;
  const cams = frames
    .filter((f) => f.angles && Number.isFinite(f.angles.yaw) && Number.isFinite(f.angles.pitch))
    .map((f) => {
      const yaw = f.angles!.yaw * DEG;
      const pitch = f.angles!.pitch * DEG;
      const sp = Math.sin(pitch);
      const cp = Math.cos(pitch);
      const sy = Math.sin(yaw);
      const cy = Math.cos(yaw);
      // Roll is left out: the capture only fires within ±6° of level.
      return {
        f: { x: cp * sy, y: sp, z: cp * cy },
        r: { x: cy, y: 0, z: -sy },
        u: { x: -sp * sy, y: cp, z: -sp * cy },
      };
    });
  if (cams.length === 0) return null;

  const minY = Math.sin(NADIR_LOGO_PITCH_DEG * DEG);
  const holes: number[] = [];
  for (let i = 0; i < SAMPLES.length; i += 1) {
    const d = SAMPLES[i];
    if (d.y < minY) continue;
    let covered = false;
    for (const c of cams) {
      const z = d.x * c.f.x + d.y * c.f.y + d.z * c.f.z;
      if (z <= 0.1) continue;
      const x = Math.abs(d.x * c.r.x + d.z * c.r.z) / z;
      const y = Math.abs(d.x * c.u.x + d.y * c.u.y + d.z * c.u.z) / z;
      if (x <= tanH && y <= tanV) {
        covered = true;
        break;
      }
    }
    if (!covered) holes.push(i);
  }
  if (holes.length < MIN_GAP_SAMPLES) return null;

  // Group holes into connected patches and aim at the biggest one.
  const seen = new Set<number>();
  let best: number[] = [];
  for (const start of holes) {
    if (seen.has(start)) continue;
    const patch: number[] = [];
    const stack = [start];
    seen.add(start);
    while (stack.length > 0) {
      const cur = stack.pop()!;
      patch.push(cur);
      const a = SAMPLES[cur];
      for (const other of holes) {
        if (seen.has(other)) continue;
        const b = SAMPLES[other];
        if (a.x * b.x + a.y * b.y + a.z * b.z >= NEIGHBOR_COS) {
          seen.add(other);
          stack.push(other);
        }
      }
    }
    if (patch.length > best.length) best = patch;
  }
  if (best.length < MIN_GAP_SAMPLES) return null;

  let sx = 0;
  let sy = 0;
  let sz = 0;
  for (const i of best) {
    sx += SAMPLES[i].x;
    sy += SAMPLES[i].y;
    sz += SAMPLES[i].z;
  }
  const len = Math.hypot(sx, sy, sz);
  if (!(len > 1e-6)) return null;
  // Keep the dot reachable: straight up/down has no stable heading for the phone.
  const pitchDeg = Math.max(-78, Math.min(78, Math.asin(Math.max(-1, Math.min(1, sy / len))) / DEG));
  const yawDeg = Math.atan2(sx / len, sz / len) / DEG;
  if (!Number.isFinite(pitchDeg) || !Number.isFinite(yawDeg)) return null;

  return {
    id: `${GAP_TARGET_PREFIX}${shot}`,
    label: `X${shot + 1}`,
    row: rowForPitch(pitchDeg),
    yawDeg: Math.round(yawDeg * 10) / 10,
    pitchDeg: Math.round(pitchDeg * 10) / 10,
    index: 100 + shot,
  };
}
