// Dynamic config layered over app.json.
// google-services.json is gitignored, so EAS Build never receives it with the project upload.
// On EAS, it is provided as the `GOOGLE_SERVICES_JSON` file environment variable (secret);
// locally, the existing ./google-services.json from app.json is used.
module.exports = ({ config }) => ({
  ...config,
  android: {
    ...config.android,
    googleServicesFile: process.env.GOOGLE_SERVICES_JSON ?? config.android.googleServicesFile,
  },
});
