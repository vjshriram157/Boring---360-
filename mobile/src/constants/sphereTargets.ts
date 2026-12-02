import type { CaptureLens, SphereRow, SphereTarget } from '../types';

/**
 * 34-target portrait-FOV spherical grid, defined column-first (10 vertical yaw columns, 36°
 * apart, each holding Horizon/Upper/Lower), plus 4 polar cap targets:
 * - Horizon ring:  10 targets at   0° pitch (36° yaw steps)
 * - Upper ring:    10 targets at +35° pitch (same yaw steps as horizon)
 * - Lower ring:    10 targets at -35° pitch (same yaw steps as horizon)
 * - Zenith cap (+Y): 2 targets at +72° pitch (0°, 180° yaw)
 * - Nadir cap (-Y):  2 targets at -72° pitch (0°, 180° yaw) — two opposing nadir shots instead
 *   of one avoids the single-nadir floor "pinwheel" swirl artifact.
 *
 * 10 columns (down from 12) cuts cpfind feature-matching time by roughly a third while keeping
 * the same serpentine, single-spot-per-column capture ergonomics.
 *
 * `SPHERE_TARGETS` lists them in natural row-grouped order (for UI displays such as the frame
 * tray and coverage radar); `GUIDED_CAPTURE_SEQUENCE` below defines the actual capture order.
 */
const COLUMN_COUNT = 10;
const COLUMN_YAW_STEP_DEG = 360 / COLUMN_COUNT;

export const SPHERE_TARGETS: SphereTarget[] = (() => {
  const targets: SphereTarget[] = [];
  let index = 0;

  for (let i = 0; i < 2; i++) {
    targets.push({
      id: `z-${i}`,
      label: `Z0${i + 1}`,
      row: 'zenith',
      yawDeg: i * 180,
      pitchDeg: 72,
      index: index++,
    });
  }

  for (let i = 0; i < COLUMN_COUNT; i++) {
    targets.push({
      id: `u-${i}`,
      label: `U${String(i + 1).padStart(2, '0')}`,
      row: 'upper',
      yawDeg: i * COLUMN_YAW_STEP_DEG,
      pitchDeg: 35,
      index: index++,
    });
  }

  for (let i = 0; i < COLUMN_COUNT; i++) {
    targets.push({
      id: `h-${i}`,
      label: `H${String(i + 1).padStart(2, '0')}`,
      row: 'horizon',
      yawDeg: i * COLUMN_YAW_STEP_DEG,
      pitchDeg: 0,
      index: index++,
    });
  }

  for (let i = 0; i < COLUMN_COUNT; i++) {
    targets.push({
      id: `l-${i}`,
      label: `L${String(i + 1).padStart(2, '0')}`,
      row: 'lower',
      yawDeg: i * COLUMN_YAW_STEP_DEG,
      pitchDeg: -35,
      index: index++,
    });
  }

  for (let i = 0; i < 2; i++) {
    targets.push({
      id: `n-${i}`,
      label: `N0${i + 1}`,
      row: 'nadir',
      yawDeg: i * 180,
      pitchDeg: -72,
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

function findTarget(row: SphereRow, columnIndex: number): SphereTarget {
  const target = SPHERE_TARGETS.find((t) => t.row === row && t.id === `${row[0]}-${columnIndex}`);
  if (!target) {
    throw new Error(`Missing sphere target for row=${row} column=${columnIndex}`);
  }
  return target;
}

/**
 * Vertical column-by-column capture sequence: for each of the 10 yaw columns (visited in order),
 * capture Horizon/Upper/Lower in one spot so the user tilts the phone up and down instead of
 * spinning their body around the room 3-5 separate times. Adjacent columns serpentine the
 * vertical order (even columns: Horizon -> Upper -> Lower; odd columns: Lower -> Horizon ->
 * Upper) so consecutive targets are always ~35-36° apart. Finishes with the 4 polar cap targets,
 * ordered as an edge-walk of the yaw x zenith/nadir grid (z-0 -> n-0 -> n-1 -> z-1) so no
 * consecutive pair is antipodal (opposite ends of the sphere).
 */
export const GUIDED_CAPTURE_SEQUENCE: SphereTarget[] = (() => {
  const ordered: SphereTarget[] = [];
  for (let col = 0; col < COLUMN_COUNT; col++) {
    const isEvenColumn = col % 2 === 0;
    const rowOrder: SphereRow[] = isEvenColumn
      ? ['horizon', 'upper', 'lower']
      : ['lower', 'horizon', 'upper'];
    for (const row of rowOrder) {
      ordered.push(findTarget(row, col));
    }
  }
  ordered.push(findTarget('zenith', 0));
  ordered.push(findTarget('nadir', 0));
  ordered.push(findTarget('nadir', 1));
  ordered.push(findTarget('zenith', 1));
  return ordered;
})();

/**
 * 16-target layout for the 0.5x ultra-wide lens (~85-95 deg portrait HFOV, ~105-115 deg VFOV),
 * roughly half the shots and half the seams of the 1x grid:
 * - Horizon ring: 6 targets at   0 deg pitch (60 deg yaw steps)
 * - Upper ring:   4 targets at +50 deg pitch (90 deg steps; its top edge also covers the zenith)
 * - Lower ring:   4 targets at -50 deg pitch (90 deg steps, offset 45 deg from the upper ring)
 * - Nadir:        2 targets at -78 deg pitch (0/180 deg) so the floor under the photographer is
 *                 owned by a near-vertical shot (server nadir ownership) instead of grazing views.
 * IDs carry a `w` prefix so they never collide with 1x targets.
 */
const WIDE_TARGETS: SphereTarget[] = (() => {
  const targets: SphereTarget[] = [];
  let index = 0;
  for (let i = 0; i < 4; i++) {
    targets.push({ id: `wu-${i}`, label: `WU${i + 1}`, row: 'upper', yawDeg: i * 90, pitchDeg: 50, index: index++ });
  }
  for (let i = 0; i < 6; i++) {
    targets.push({ id: `wh-${i}`, label: `WH${i + 1}`, row: 'horizon', yawDeg: i * 60, pitchDeg: 0, index: index++ });
  }
  for (let i = 0; i < 4; i++) {
    targets.push({ id: `wl-${i}`, label: `WL${i + 1}`, row: 'lower', yawDeg: 45 + i * 90, pitchDeg: -50, index: index++ });
  }
  for (let i = 0; i < 2; i++) {
    targets.push({ id: `wn-${i}`, label: `WN${i + 1}`, row: 'nadir', yawDeg: i * 180, pitchDeg: -78, index: index++ });
  }
  return targets;
})();

function wide(id: string): SphereTarget {
  const t = WIDE_TARGETS.find((x) => x.id === id);
  if (!t) throw new Error(`Missing wide target ${id}`);
  return t;
}

/** Horizon ring first (easiest to lock), then the upper ring, lower ring and the two floor shots. */
const WIDE_SEQUENCE: SphereTarget[] = [
  ...[0, 1, 2, 3, 4, 5].map((i) => wide(`wh-${i}`)),
  ...[3, 2, 1, 0].map((i) => wide(`wu-${i}`)),
  ...[0, 1, 2, 3].map((i) => wide(`wl-${i}`)),
  wide('wn-0'),
  wide('wn-1'),
];

export interface SphereLayout {
  lens: CaptureLens;
  targets: SphereTarget[];
  rowGroups: Array<{ row: SphereRow; targets: SphereTarget[] }>;
  horizonIds: string[];
  sequence: SphereTarget[];
  /** Field of view of the live preview, used to project targets onto the screen. */
  previewHfovDeg: number;
  previewVfovDeg: number;
}

function groupRows(targets: SphereTarget[]): SphereLayout['rowGroups'] {
  return (['zenith', 'upper', 'horizon', 'lower', 'nadir'] as SphereRow[])
    .map((row) => ({ row, targets: targets.filter((t) => t.row === row) }))
    .filter((g) => g.targets.length > 0);
}

export const SPHERE_LAYOUTS: Record<CaptureLens, SphereLayout> = {
  '1x': {
    lens: '1x',
    targets: SPHERE_TARGETS,
    rowGroups: SPHERE_ROW_GROUPS,
    horizonIds: HORIZON_TARGET_IDS,
    sequence: GUIDED_CAPTURE_SEQUENCE,
    previewHfovDeg: 50,
    previewVfovDeg: 66,
  },
  '0.5x': {
    lens: '0.5x',
    targets: WIDE_TARGETS,
    rowGroups: groupRows(WIDE_TARGETS),
    horizonIds: WIDE_TARGETS.filter((t) => t.row === 'horizon').map((t) => t.id),
    sequence: WIDE_SEQUENCE,
    // ~2x the tangent span of the 1x preview (50 x 66 deg)
    previewHfovDeg: 86,
    previewVfovDeg: 105,
  },
};

/** Every target of every layout (labels for the frame tray, etc.). */
export const ALL_SPHERE_TARGETS: SphereTarget[] = [...SPHERE_TARGETS, ...WIDE_TARGETS];

/**
 * Horizontal FOV to send the server for a 0.5x frame: from EXIF `FocalLengthIn35mmFilm` when the
 * camera reports it (portrait frame: horizontal span = 36mm * 3/4), else a typical ultra-wide value.
 */
export function ultraWideHfovFromExif(exif: Record<string, unknown> | undefined | null, isPortrait = true): number {
  const raw = exif?.FocalLengthIn35mmFilm ?? exif?.FocalLenIn35mmFilm;
  const f35 = typeof raw === 'number' ? raw : typeof raw === 'string' ? parseFloat(raw) : NaN;
  if (Number.isFinite(f35) && f35 >= 8 && f35 <= 24) {
    const span = isPortrait ? 27 : 36;
    return (2 * Math.atan(span / (2 * f35)) * 180) / Math.PI;
  }
  return 90;
}
