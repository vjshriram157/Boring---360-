import React from 'react';
import Svg, { Circle, Rect } from 'react-native-svg';
import { colors } from '../theme';

interface SphereLogoProps {
  size?: number;
  /** Color shown through the cut-out of the "b" glyph. Defaults to the app canvas. */
  cutoutColor?: string;
}

/** Boring360 brand mark: lime "b" glyph cut from a solid ring. */
export function SphereLogo({ size = 64, cutoutColor = colors.canvas }: SphereLogoProps) {
  return (
    <Svg width={size} height={size} viewBox="0 0 64 64" fill="none">
      <Circle cx="32" cy="32" r="30" fill={colors.accent} />
      <Rect x="17" y="14" width="17" height="36" rx="8" fill={cutoutColor} />
      <Circle cx="35.5" cy="33" r="12.5" fill={cutoutColor} />
      <Rect x="26.5" y="26" width="4.5" height="11" rx="2.25" fill={colors.accent} />
      <Rect x="35" y="26" width="4.5" height="11" rx="2.25" fill={colors.accent} />
    </Svg>
  );
}
