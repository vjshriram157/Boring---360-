// Dynamic config layered over app.json.
// google-services.json is gitignored, so EAS Build never receives it with the project upload.
// On EAS, it is provided as the `GOOGLE_SERVICES_JSON` file environment variable (secret);
// locally, the existing ./google-services.json from app.json is used.
//
// APP_VARIANT=lab (the "lab" EAS profile) builds "Boring360 Lab": a separate app id, so it installs
// next to the real app instead of replacing it. google-services.json only lists the main package,
// so the lab build ships without it (no push notifications / native Google sign-in; use guest or
// email login there).
const IS_LAB = process.env.APP_VARIANT === 'lab';

module.exports = ({ config }) => {
  // Black/white theme (the Lab look, used by every build since 2026-12-06; see
  // src/config/variant.ts LAB_UI): pure black splash / window background. The stock splash logo
  // has a see-through "B" (it relied on the green background), so this uses a copy with the B
  // filled in brand dark green, otherwise it would show as a black B on black.
  const plugins = (config.plugins || []).map((p) =>
    Array.isArray(p) && p[0] === 'expo-splash-screen'
      ? [p[0], { ...p[1], image: './assets/lab-splash-icon.png', backgroundColor: '#000000' }]
      : p
  );
  if (IS_LAB) {
    const { googleServicesFile: _omit, ...android } = config.android;
    return {
      ...config,
      name: 'Boring360 Lab',
      scheme: ['boring360lab'],
      backgroundColor: '#000000',
      plugins,
      android: {
        ...android,
        package: 'com.vijayshriram.boring360.lab',
        // launcher icon keeps the brand green background so it matches the real logo
      },
      ios: { ...config.ios, bundleIdentifier: 'com.vijayshriram.boring360.lab' },
    };
  }
  return {
    ...config,
    backgroundColor: '#000000',
    plugins,
    android: {
      ...config.android,
      googleServicesFile: process.env.GOOGLE_SERVICES_JSON ?? config.android.googleServicesFile,
    },
  };
};
