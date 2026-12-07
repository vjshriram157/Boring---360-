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

/**
 * When true, guests ("Continue as Guest / Offline Demo") are asked to sign in before scanning,
 * and the server (BORING360_AUTH_MODE=required) rejects uploads without a sign-in token.
 * Off since 2026-12-07 at the user's request: Google Sign-In still fails (DEVELOPER_ERROR, no
 * SHA fingerprint registered in Firebase), so guests must be able to scan for testing.
 * Turn on once Google Sign-In works, together with the server's "required" mode.
 */
export const REQUIRE_SIGN_IN_TO_SCAN: boolean = false;
