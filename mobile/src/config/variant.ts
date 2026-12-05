/**
 * Build variant. `EXPO_PUBLIC_APP_VARIANT=lab` is set only by the "lab" EAS profile
 * (Boring360 Lab). Every Lab-only look/behaviour change checks this flag, so the main app
 * (preview/production profiles) renders exactly as before even when built from the same code.
 */
export const IS_LAB = process.env.EXPO_PUBLIC_APP_VARIANT === 'lab';
