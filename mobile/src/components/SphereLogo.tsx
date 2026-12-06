import React from 'react';
import Svg, { Circle, Path, Rect } from 'react-native-svg';
import { colors } from '../theme';

interface SphereLogoProps {
  size?: number;
  /** Color shown through the cut-out of the "B" glyph. Defaults to the app canvas. */
  cutoutColor?: string;
}

/**
 * Boring360 brand mark: a capital "B" with two eyes, cut from a solid disc. Traced from
 * assets/new-logo-source.jpg (disc r=310 px -> 30 units): square-cornered left side, a smaller
 * upper bowl (centre 38.1,21.9 r 8.7) and a larger lower bowl (centre 40.8,39.8 r 11.1) meeting
 * at the notch (43.2,29.0), and two narrow eye pills in the upper middle.
 */
export function SphereLogo({ size = 64, cutoutColor = colors.canvas }: SphereLogoProps) {
  return (
    <Svg width={size} height={size} viewBox="0 0 64 64" fill="none">
      <Circle cx="32" cy="32" r="30" fill={colors.accent} />
      <Path
        d="M18.4 13.2 H38.1 A8.7 8.7 0 0 1 43.18 28.96 A11.1 11.1 0 0 1 40.8 50.9 H18.4 A3.8 3.8 0 0 1 14.6 47.1 V17 A3.8 3.8 0 0 1 18.4 13.2 Z"
        fill={cutoutColor}
      />
      <Rect x="27.98" y="25.89" width="3.68" height="7.75" rx="1.84" fill={colors.accent} />
      <Rect x="35.15" y="25.89" width="3.68" height="7.75" rx="1.84" fill={colors.accent} />
    </Svg>
  );
}
