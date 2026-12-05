import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Svg, { Circle, Line, Path } from 'react-native-svg';
import { accentAlpha, colors, monoFont, radii } from '../theme';
import { SPHERE_TARGETS } from '../utils/sphereMath';

interface SphereCoverageRadarProps {
  capturedIds: Set<string>;
  nearestTargetId: string | null;
  relativeYawDeg: number;
}

const SIZE = 76;
const CX = SIZE / 2;
const CY = SIZE / 2;

const RADAR_RINGS: Record<string, number> = {
  zenith: 5.5,
  upper: 13.5,
  horizon: 21.5,
  lower: 29,
  nadir: 34,
};

/**
 * Compact 360° spherical coverage radar showing captured vs. remaining anchors
 * across all 34 targets (2 zenith +72°, 10 upper +35°, 10 horizon 0°, 10 lower -35°, 2 nadir -72°)
 * plus a live camera heading cone calibrated for ~50° portrait HFOV.
 */
export function SphereCoverageRadar({
  capturedIds,
  nearestTargetId,
  relativeYawDeg,
}: SphereCoverageRadarProps) {
  const fovHalfRad = (25 * Math.PI) / 180;
  // Never let a NaN heading reach the SVG path string: react-native-svg's native parser throws on it.
  const safeYawDeg = Number.isFinite(relativeYawDeg) ? relativeYawDeg : 0;
  const headingRad = ((safeYawDeg - 90) * Math.PI) / 180;
  const coneLen = 34;
  const x1 = CX + Math.cos(headingRad - fovHalfRad) * coneLen;
  const y1 = CY + Math.sin(headingRad - fovHalfRad) * coneLen;
  const x2 = CX + Math.cos(headingRad + fovHalfRad) * coneLen;
  const y2 = CY + Math.sin(headingRad + fovHalfRad) * coneLen;
  const wedgePath = `M ${CX} ${CY} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${coneLen} ${coneLen} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z`;

  const nadirTargets = SPHERE_TARGETS.filter((t) => t.row === 'nadir');
  const nadirCapturedCount = nadirTargets.filter((t) => capturedIds.has(t.id)).length;
  const allNadirCaptured = nadirTargets.length > 0 && nadirCapturedCount === nadirTargets.length;
  const nadirNearest = nadirTargets.some((t) => nearestTargetId === t.id);

  return (
    <View style={styles.wrap} pointerEvents="none">
      <View style={styles.radarCircle}>
        <Svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`}>
          {/* Concentric pitch rings */}
          <Circle cx={CX} cy={CY} r={29} stroke={colors.borderSubtle} strokeWidth={1} fill="none" />
          <Circle cx={CX} cy={CY} r={21.5} stroke={colors.borderStrong} strokeWidth={1} fill="none" />
          <Circle cx={CX} cy={CY} r={13.5} stroke={colors.borderSubtle} strokeWidth={1} fill="none" />
          <Circle cx={CX} cy={CY} r={5.5} stroke={colors.borderSubtle} strokeWidth={0.8} fill="none" />

          {/* Cardinal cross lines */}
          <Line x1={CX} y1={4} x2={CX} y2={SIZE - 4} stroke="rgba(255,255,255,0.06)" strokeWidth={1} />
          <Line x1={4} y1={CY} x2={SIZE - 4} y2={CY} stroke="rgba(255,255,255,0.06)" strokeWidth={1} />

          {/* Live camera FOV cone */}
          <Path d={wedgePath} fill={accentAlpha(0.22)} />

          {/* 34 Spherical anchor dots (2 zenith +72°, 10 upper +35°, 10 horizon 0°, 10 lower -35°, 2 nadir -72°) */}
          {SPHERE_TARGETS.map((t) => {
            const radius = RADAR_RINGS[t.row] ?? 21.5;
            const angleRad = ((t.yawDeg - 90) * Math.PI) / 180;
            const px = CX + Math.cos(angleRad) * radius;
            const py = CY + Math.sin(angleRad) * radius;
            const isCaptured = capturedIds.has(t.id);
            const isNearest = nearestTargetId === t.id;

            return (
              <Circle
                key={t.id}
                cx={px}
                cy={py}
                r={isNearest ? 3.1 : isCaptured ? 2.5 : 2.0}
                fill={
                  isCaptured
                    ? colors.ok
                    : isNearest
                      ? colors.accent
                      : 'rgba(244, 244, 246, 0.42)'
                }
                stroke={colors.canvas}
                strokeWidth={0.75}
              />
            );
          })}
        </Svg>
      </View>

      {/* Quad-shot Nadir (-74° floor) status indicator */}
      <View
        style={[
          styles.nadirTag,
          allNadirCaptured && styles.nadirCaptured,
          !allNadirCaptured && nadirNearest && styles.nadirNearest,
        ]}
      >
        <Text
          style={[
            styles.nadirText,
            allNadirCaptured && styles.nadirTextActive,
            !allNadirCaptured && nadirNearest && styles.nadirTextNearest,
          ]}
        >
          FLR {nadirCapturedCount}/{nadirTargets.length}
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: {
    alignItems: 'center',
    gap: 4,
  },
  radarCircle: {
    width: SIZE,
    height: SIZE,
    borderRadius: SIZE / 2,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    overflow: 'hidden',
  },
  nadirTag: {
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  nadirCaptured: {
    backgroundColor: colors.okTint,
    borderColor: colors.ok,
  },
  nadirNearest: {
    backgroundColor: colors.accentTint,
    borderColor: colors.accent,
  },
  nadirText: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 9,
    fontWeight: '700',
    letterSpacing: 0.6,
    fontVariant: ['tabular-nums'],
  },
  nadirTextActive: {
    color: colors.ok,
  },
  nadirTextNearest: {
    color: colors.accent,
  },
});
