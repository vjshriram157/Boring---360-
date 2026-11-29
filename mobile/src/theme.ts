import { Platform } from 'react-native';

export const colors = {
  canvas: '#09090B',
  panel: '#141417',
  elevated: '#1C1C21',
  interactive: '#27272A',
  hudGlass: 'rgba(20, 20, 23, 0.84)',
  hudGlassStrong: 'rgba(9, 9, 11, 0.94)',
  borderSubtle: '#27272A',
  borderStrong: 'rgba(254, 240, 138, 0.34)',
  textPrimary: '#FAFAFA',
  textSecondary: '#A1A1AA',
  textMuted: '#71717A',
  accent: '#FACC15',
  accentPressed: '#EAB308',
  accentInk: '#09090B',
  accentTint: 'rgba(250, 204, 21, 0.14)',
  accentBorder: 'rgba(250, 204, 21, 0.50)',
  ok: '#FACC15',
  okTint: 'rgba(250, 204, 21, 0.14)',
  okBorder: 'rgba(250, 204, 21, 0.50)',
  warn: '#FEF08A',
  warnTint: 'rgba(254, 240, 138, 0.14)',
  warnBorder: 'rgba(254, 240, 138, 0.45)',
  danger: '#EF4444',
  dangerTint: 'rgba(239, 68, 68, 0.14)',
  dangerBorder: 'rgba(239, 68, 68, 0.42)',
  overlay: 'rgba(9, 9, 11, 0.90)',
} as const;

export const radii = {
  sm: 8,
  md: 12,
  lg: 16,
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
