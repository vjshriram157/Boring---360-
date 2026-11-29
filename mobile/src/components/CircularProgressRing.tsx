import React from 'react';
import { StyleSheet, View } from 'react-native';

interface CircularProgressRingProps {
  size: number;
  strokeWidth: number;
  progress: number; // 0..1
  color: string;
  trackColor?: string;
}

/**
 * Dependency-free radial progress ring rendered via two clipped rotating semicircles.
 */
export function CircularProgressRing({
  size,
  strokeWidth,
  progress,
  color,
  trackColor = 'transparent',
}: CircularProgressRingProps) {
  const clamped = Math.max(0, Math.min(1, progress));
  const half = size / 2;

  const rightDeg = -135 + Math.min(clamped, 0.5) * 360;
  const leftDeg = -135 + Math.max(0, clamped - 0.5) * 360;

  return (
    <View style={[styles.container, { width: size, height: size }]} pointerEvents="none">
      {trackColor !== 'transparent' ? (
        <View
          style={[
            styles.track,
            {
              width: size,
              height: size,
              borderRadius: half,
              borderWidth: strokeWidth,
              borderColor: trackColor,
            },
          ]}
        />
      ) : null}

      <View style={[styles.halfClipRight, { width: half, height: size }]}>
        <View
          style={[
            styles.circle,
            {
              width: size,
              height: size,
              borderRadius: half,
              borderWidth: strokeWidth,
              borderTopColor: color,
              borderRightColor: color,
              borderBottomColor: 'transparent',
              borderLeftColor: 'transparent',
              right: 0,
              transform: [{ rotate: `${rightDeg}deg` }],
            },
          ]}
        />
      </View>

      {clamped > 0.5 ? (
        <View style={[styles.halfClipLeft, { width: half, height: size }]}>
          <View
            style={[
              styles.circle,
              {
                width: size,
                height: size,
                borderRadius: half,
                borderWidth: strokeWidth,
                borderBottomColor: color,
                borderLeftColor: color,
                borderTopColor: 'transparent',
                borderRightColor: 'transparent',
                left: 0,
                transform: [{ rotate: `${leftDeg}deg` }],
              },
            ]}
          />
        </View>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    position: 'relative',
  },
  track: {
    position: 'absolute',
    top: 0,
    left: 0,
  },
  halfClipRight: {
    position: 'absolute',
    top: 0,
    right: 0,
    overflow: 'hidden',
  },
  halfClipLeft: {
    position: 'absolute',
    top: 0,
    left: 0,
    overflow: 'hidden',
  },
  circle: {
    position: 'absolute',
    top: 0,
  },
});
