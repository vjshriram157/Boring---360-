import AsyncStorage from '@react-native-async-storage/async-storage';
import { getApp, getApps, initializeApp, type FirebaseApp } from 'firebase/app';
import * as FirebaseAuth from 'firebase/auth';

export const FIREBASE_CONFIG = {
  apiKey: process.env.EXPO_PUBLIC_FIREBASE_API_KEY ?? 'YOUR_FIREBASE_API_KEY',
  authDomain: process.env.EXPO_PUBLIC_FIREBASE_AUTH_DOMAIN ?? 'YOUR_PROJECT.firebaseapp.com',
  projectId: process.env.EXPO_PUBLIC_FIREBASE_PROJECT_ID ?? 'YOUR_PROJECT_ID',
  storageBucket: process.env.EXPO_PUBLIC_FIREBASE_STORAGE_BUCKET ?? 'YOUR_PROJECT.firebasestorage.app',
  messagingSenderId: process.env.EXPO_PUBLIC_FIREBASE_MESSAGING_SENDER_ID ?? 'YOUR_SENDER_ID',
  appId: process.env.EXPO_PUBLIC_FIREBASE_APP_ID ?? 'YOUR_APP_ID',
  measurementId: process.env.EXPO_PUBLIC_FIREBASE_MEASUREMENT_ID ?? 'YOUR_MEASUREMENT_ID',
} as const;

export const GOOGLE_ANDROID_CLIENT_ID =
  process.env.EXPO_PUBLIC_GOOGLE_ANDROID_CLIENT_ID ?? 'YOUR_GOOGLE_ANDROID_CLIENT_ID';

export const GOOGLE_WEB_CLIENT_ID =
  process.env.EXPO_PUBLIC_GOOGLE_WEB_CLIENT_ID ?? 'YOUR_GOOGLE_WEB_CLIENT_ID';

export const GOOGLE_AUTH_CONFIG = {
  androidClientId: GOOGLE_ANDROID_CLIENT_ID,
  iosClientId: GOOGLE_WEB_CLIENT_ID,
  webClientId: GOOGLE_WEB_CLIENT_ID,
} as const;

export const isFirebaseConfigured =
  !FIREBASE_CONFIG.apiKey.startsWith('YOUR_') &&
  !FIREBASE_CONFIG.projectId.startsWith('YOUR_') &&
  !FIREBASE_CONFIG.appId.startsWith('YOUR_');

export const isGoogleAuthConfigured =
  !GOOGLE_AUTH_CONFIG.androidClientId.startsWith('YOUR_') ||
  !GOOGLE_AUTH_CONFIG.webClientId.startsWith('YOUR_') ||
  !GOOGLE_AUTH_CONFIG.iosClientId.startsWith('YOUR_');

type ReactNativePersistenceFactory = (storage: typeof AsyncStorage) => FirebaseAuth.Persistence;

let cachedApp: FirebaseApp | null = null;
let cachedAuth: FirebaseAuth.Auth | null = null;

/** Lazily initialize Firebase App & Auth with AsyncStorage persistence when configured. */
export function getFirebaseAuthInstance(): FirebaseAuth.Auth | null {
  if (!isFirebaseConfigured) {
    return null;
  }

  if (cachedAuth) {
    return cachedAuth;
  }

  cachedApp = getApps().length > 0 ? getApp() : initializeApp(FIREBASE_CONFIG);

  const getRnPersistence = (
    FirebaseAuth as unknown as { getReactNativePersistence?: ReactNativePersistenceFactory }
  ).getReactNativePersistence;

  try {
    if (typeof getRnPersistence === 'function') {
      cachedAuth = FirebaseAuth.initializeAuth(cachedApp, {
        persistence: getRnPersistence(AsyncStorage),
      });
    } else {
      cachedAuth = FirebaseAuth.getAuth(cachedApp);
    }
  } catch {
    cachedAuth = FirebaseAuth.getAuth(cachedApp);
  }

  return cachedAuth;
}
