/**
 * Build variant. `EXPO_PUBLIC_APP_VARIANT=lab` is set only by the "lab" EAS profile
 * (Boring360 Lab): it decides the app's identity only (name, app id, staging server).
 */
export const IS_LAB = process.env.EXPO_PUBLIC_APP_VARIANT === 'lab';

/**
 * The Lab experience (dark-reveal capture, simple scan guide, closer 360° view, black/white
 * theme). Promoted from the Lab to every build on 2026-12-06, so the main app and the Lab look
 * the same. Set to false to bring back the previous main-app screens, which are still in the code.
 */
export const LAB_UI: boolean = true;
