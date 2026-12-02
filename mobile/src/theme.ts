import { Platform } from 'react-native';

// Palette derived from the Boring360 "b" mark: deep forest-green canvas,
// bright lime/chartreuse accent (sampled from assets/new-logo-source.jpg).
export const colors = {
  canvas: '#0A1F15',
  panel: '#11291C',
  elevated: '#173420',
  interactive: '#1E3F28',
  hudGlass: 'rgba(17, 41, 28, 0.86)',
  hudGlassStrong: 'rgba(10, 31, 21, 0.95)',
  borderSubtle: 'rgba(160, 234, 61, 0.12)',
  borderStrong: 'rgba(160, 234, 61, 0.38)',
  textPrimary: '#F6FAF1',
  textSecondary: '#9FB8A8',
  textMuted: '#6E8577',
  accent: '#A0EA3D',
  accentPressed: '#86C736',
  accentInk: '#0A1F15',
  accentTint: 'rgba(160, 234, 61, 0.14)',
  accentBorder: 'rgba(160, 234, 61, 0.50)',
  ok: '#A0EA3D',
  okTint: 'rgba(160, 234, 61, 0.14)',
  okBorder: 'rgba(160, 234, 61, 0.50)',
  warn: '#F2B705',
  warnTint: 'rgba(242, 183, 5, 0.14)',
  warnBorder: 'rgba(242, 183, 5, 0.42)',
  danger: '#F2455C',
  dangerTint: 'rgba(242, 69, 92, 0.14)',
  dangerBorder: 'rgba(242, 69, 92, 0.42)',
  overlay: 'rgba(10, 31, 21, 0.92)',
} as const;

export const radii = {
  sm: 10,
  md: 14,
  lg: 20,
  pill: 999,
} as const;

export const spacing = {
  xs: 4,
  sm: 8,
  md: 12,
  lg: 16,
  xl: 20,
  xxl: 24,
} as const;

export const monoFont = Platform.select({
  ios: 'Menlo',
  android: 'monospace',
  default: 'monospace',
});
