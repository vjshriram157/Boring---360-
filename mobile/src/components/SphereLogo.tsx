import React from 'react';
import Svg, { Circle, Ellipse, G, Line } from 'react-native-svg';
import { colors } from '../theme';

interface SphereLogoProps {
  size?: number;
}

/** Geometric equirectangular sphere and precision aperture mark. */
export function SphereLogo({ size = 64 }: SphereLogoProps) {
  return (
    <Svg width={size} height={size} viewBox="0 0 64 64" fill="none">
      {/* Outer machined bezel */}
      <Circle cx="32" cy="32" r="29" stroke={colors.borderStrong} strokeWidth="1.25" />
      <Circle cx="32" cy="32" r="23" stroke={colors.textPrimary} strokeWidth="1.4" />

      {/* Equirectangular projection meridians & equator */}
      <Ellipse cx="32" cy="32" rx="11.5" ry="23" stroke={colors.textPrimary} strokeOpacity="0.58" strokeWidth="1.15" />
      <Ellipse cx="32" cy="32" rx="23" ry="8.5" stroke={colors.textPrimary} strokeOpacity="0.58" strokeWidth="1.15" />

      {/* Precision cardinal reticle ticks */}
      <G stroke={colors.accent} strokeWidth="1.5" strokeLinecap="round">
        <Line x1="32" y1="3" x2="32" y2="7.5" />
        <Line x1="32" y1="56.5" x2="32" y2="61" />
        <Line x1="3" y1="32" x2="7.5" y2="32" />
        <Line x1="56.5" y1="32" x2="61" y2="32" />
      </G>

      {/* Center optical node */}
      <Circle cx="32" cy="32" r="3.4" fill={colors.accent} />
    </Svg>
  );
}
