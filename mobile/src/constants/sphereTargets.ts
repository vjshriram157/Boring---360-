import type { SphereRow, SphereTarget } from '../types';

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
