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
  if (IS_LAB) {
    const { googleServicesFile: _omit, ...android } = config.android;
    return {
      ...config,
      name: 'Boring360 Lab',
      scheme: ['boring360lab'],
      android: { ...android, package: 'com.vijayshriram.boring360.lab' },
      ios: { ...config.ios, bundleIdentifier: 'com.vijayshriram.boring360.lab' },
    };
  }
  return {
    ...config,
    android: {
      ...config.android,
      googleServicesFile: process.env.GOOGLE_SERVICES_JSON ?? config.android.googleServicesFile,
    },
  };
};
