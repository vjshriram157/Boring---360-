import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, StyleSheet, View } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { GoogleSignin } from '@react-native-google-signin/google-signin';
import * as ImagePicker from 'expo-image-picker';
import * as SplashScreen from 'expo-splash-screen';
import { StatusBar } from 'expo-status-bar';
import { onAuthStateChanged, signOut, type User } from 'firebase/auth';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { AccountModal } from './src/components/AccountModal';
import { AuthScreen } from './src/components/AuthScreen';
import { GuidedCaptureScreen } from './src/components/GuidedCaptureScreen';
import { HomeScreen } from './src/components/HomeScreen';
import { PanoramaViewerModal } from './src/components/PanoramaViewerModal';
import { PostureGuideModal } from './src/components/PostureGuideModal';
import { SplashOverlay } from './src/components/SplashOverlay';
import { StitchingScreen } from './src/components/StitchingScreen';
import { StudioServerModal } from './src/components/StudioServerModal';
import { getFirebaseAuthInstance } from './src/config/firebase';
import {
  DEFAULT_SERVER_URL,
  loadAiQuality,
  loadServerUrl,
  prewarmCloudStudio,
  resetServerUrl,
  resolveOutputUrl,
  saveAiQuality,
  saveServerUrl,
  startStitchUpload,
  type StitchUploadHandle,
} from './src/services/api';
import {
  deleteSavedPanorama,
  loadSavedPanoramas,
  savedItemToViewerItem,
} from './src/services/collectionStorage';
import { colors } from './src/theme';
import type {
  AiQualityPreset,
  AppUserSession,
  PanoramaHistoryItem,
  SavedPanoramaItem,
  SelectedFrame,
  StitchProgress,
} from './src/types';

SplashScreen.preventAutoHideAsync().catch(() => {});

const GUEST_SESSION_KEY = '@boring360/guest_session';

const GUEST_USER: AppUserSession = {
  mode: 'guest',
  uid: 'guest-offline',
  email: null,
  displayName: 'Guest',
  providerLabel: 'Guest Access',
};

function firebaseUserToSession(fbUser: User): AppUserSession {
  const providerId = fbUser.providerData?.[0]?.providerId;
  const providerLabel = providerId === 'google.com' ? 'Google' : 'Email';
  return {
    mode: 'firebase',
    uid: fbUser.uid,
    email: fbUser.email,
    displayName: fbUser.displayName,
    providerLabel,
  };
}

function assetToFrame(
  asset: ImagePicker.ImagePickerAsset,
  source: 'camera' | 'gallery',
  indexOffset: number
): SelectedFrame {
  const fallbackName = `${source}_${Date.now()}_${indexOffset + 1}.jpg`;
  const rawFileName = asset.fileName || asset.uri.split('/').pop() || fallbackName;
  const mimeType = asset.mimeType || 'image/jpeg';

  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}-${indexOffset}`,
    uri: asset.uri,
    fileName: rawFileName,
    mimeType,
    width: asset.width,
    height: asset.height,
    fileSize: asset.fileSize,
    source,
  };
}

function StudioRoot() {
  const [authReady, setAuthReady] = useState(false);
  const [showSplashOverlay, setShowSplashOverlay] = useState(true);
  const [user, setUser] = useState<AppUserSession | null>(null);
  const [accountModalOpen, setAccountModalOpen] = useState(false);

  const [activeScreen, setActiveScreen] = useState<'home' | 'camera'>('home');
  const [postureModalMode, setPostureModalMode] = useState<'enter-camera' | 'tips' | null>(null);
  const [aiQuality, setAiQuality] = useState<AiQualityPreset>('4k');
  const [serverUrl, setServerUrl] = useState<string>(DEFAULT_SERVER_URL);
  const [serverModalOpen, setServerModalOpen] = useState(false);

  const [frames, setFrames] = useState<SelectedFrame[]>([]);
  const [stitchError, setStitchError] = useState<string | null>(null);
  const [stitchProgress, setStitchProgress] = useState<StitchProgress | null>(null);
  const [savedPanoramas, setSavedPanoramas] = useState<SavedPanoramaItem[]>([]);
  const [activePanorama, setActivePanorama] = useState<PanoramaHistoryItem | null>(null);
  const [viewerVisible, setViewerVisible] = useState(false);

  const uploadHandleRef = useRef<StitchUploadHandle | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Load saved 360° collection persisted on-device via explicit "Save to Gallery"
  useEffect(() => {
    let active = true;
    loadSavedPanoramas()
      .then((items) => {
        if (active) setSavedPanoramas(items);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  // Restore Firebase or Guest session on cold start
  useEffect(() => {
    let active = true;
    const auth = getFirebaseAuthInstance();

    if (!auth) {
      AsyncStorage.getItem(GUEST_SESSION_KEY)
        .then((val) => {
          if (!active) return;
          setUser(val === '1' ? GUEST_USER : null);
          setAuthReady(true);
        })
        .catch(() => {
          if (active) setAuthReady(true);
        });
      return () => {
        active = false;
      };
    }

    const unsubscribe = onAuthStateChanged(auth, async (fbUser) => {
      if (!active) return;
      if (fbUser) {
        await AsyncStorage.removeItem(GUEST_SESSION_KEY).catch(() => {});
        if (active) setUser(firebaseUserToSession(fbUser));
      } else {
        const guestFlag = await AsyncStorage.getItem(GUEST_SESSION_KEY).catch(() => null);
        if (active) setUser(guestFlag === '1' ? GUEST_USER : null);
      }
      if (active) setAuthReady(true);
    });

    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  useEffect(() => {
    let active = true;
    loadAiQuality().then((preset) => {
      if (active) setAiQuality(preset);
    });
    loadServerUrl().then((savedUrl) => {
      if (active) setServerUrl(savedUrl);
    });

    return () => {
      active = false;
      if (timerRef.current) clearInterval(timerRef.current);
      uploadHandleRef.current?.abort();
    };
  }, []);

  const handleRootLayout = useCallback(() => {
    SplashScreen.hideAsync().catch(() => {});
  }, []);

  const handleContinueGuest = useCallback(async () => {
    await AsyncStorage.setItem(GUEST_SESSION_KEY, '1').catch(() => {});
    setUser(GUEST_USER);
  }, []);

  const handleSignOut = useCallback(async () => {
    await AsyncStorage.removeItem(GUEST_SESSION_KEY).catch(() => {});
    await GoogleSignin.signOut().catch(() => {});
    const auth = getFirebaseAuthInstance();
    if (auth && auth.currentUser) {
      await signOut(auth);
    }
    setActiveScreen('home');
    setUser(null);
  }, []);

  const handleChangeAiQuality = useCallback((nextQuality: AiQualityPreset) => {
    setAiQuality(nextQuality);
    void saveAiQuality(nextQuality);
  }, []);

  const handleSaveServerUrl = useCallback(async (nextUrl: string) => {
    const saved = await saveServerUrl(nextUrl);
    setServerUrl(saved);
    setStitchError(null);
    void prewarmCloudStudio(true);
    return saved;
  }, []);

  const handleResetServerUrl = useCallback(async () => {
    const fallback = await resetServerUrl();
    setServerUrl(fallback);
    setStitchError(null);
    return fallback;
  }, []);

  const handleCaptureFrame = useCallback((frame: SelectedFrame) => {
    setStitchError(null);
    setFrames((prev) => {
      if (frame.targetId) {
        const filtered = prev.filter((item) => item.targetId !== frame.targetId);
        return [...filtered, frame];
      }
      return [...prev, frame];
    });
  }, []);

  const handleResetCapture = useCallback(() => {
    setFrames([]);
    setStitchError(null);
  }, []);

  const handleCancelStitch = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    uploadHandleRef.current?.abort();
    uploadHandleRef.current = null;
    setStitchProgress(null);
  }, []);

  const runStitchForFrames = useCallback(
    async (targetFrames: SelectedFrame[]) => {
      if (stitchProgress || targetFrames.length < 3) return;
      setStitchError(null);

      const startedAt = Date.now();
      setStitchProgress({
        phase: 'uploading',
        uploadProgress: 0,
        elapsedSeconds: 0,
        stageLabel: 'Preparing cloud studio...',
      });

      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = setInterval(() => {
        const secs = Math.floor((Date.now() - startedAt) / 1000);
        setStitchProgress((prev) => (prev ? { ...prev, elapsedSeconds: secs } : null));
      }, 1000);

      const handle = startStitchUpload(targetFrames, {
        aiQuality,
        onUploadProgress: (fraction, stageLabel) => {
          setStitchProgress((prev) =>
            prev
              ? {
                  ...prev,
                  phase: 'uploading',
                  uploadProgress: fraction,
                  stageLabel:
                    stageLabel ?? (fraction < 0.16 ? 'Optimizing photos...' : 'Uploading frames...'),
                }
              : null
          );
        },
        onUploadComplete: () => {
          setStitchProgress((prev) =>
            prev
              ? {
                  ...prev,
                  phase: 'stitching',
                  uploadProgress: 1,
                  serverProgress: prev.serverProgress ?? 8,
                  stageLabel: prev.stageLabel ?? 'Preparing cloud studio...',
                }
              : null
          );
        },
        onProgress: (stageLabel, progress, status) => {
          setStitchProgress((prev) =>
            prev
              ? {
                  ...prev,
                  phase:
                    status === 'uploading'
                      ? 'uploading'
                      : status === 'enhancing'
                        ? 'enhancing'
                        : 'stitching',
                  uploadProgress: status === 'uploading' ? prev.uploadProgress : 1,
                  serverProgress: progress,
                  stageLabel,
                }
              : null
          );
        },
      });
      uploadHandleRef.current = handle;

      try {
        const result = await handle.promise;
        const elapsed = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
        const activeUrl = await loadServerUrl();
        const fullImageUrl = resolveOutputUrl(result.output_url, activeUrl);

        const historyItem: PanoramaHistoryItem = {
          ...result,
          fullImageUrl,
          createdAt: Date.now(),
          frameCount: targetFrames.length,
          elapsedSeconds: elapsed,
        };

        setActivePanorama(historyItem);
        setViewerVisible(true);
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Unable to stitch panorama.';
        if (message !== 'Stitching request cancelled.') {
          setStitchError(message);
        }
      } finally {
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
        uploadHandleRef.current = null;
        setStitchProgress(null);
      }
    },
    [aiQuality, stitchProgress]
  );

  const handleUploadGalleryAndStitch = useCallback(async () => {
    if (stitchProgress) return;
    const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted) {
      Alert.alert(
        'Photo Library Permission Needed',
        'Allow photo library access to select overlapping photos for 360° stitching.'
      );
      return;
    }

    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsMultipleSelection: true,
      selectionLimit: 34,
      orderedSelection: true,
      quality: 0.9,
      preferredAssetRepresentationMode:
        ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Compatible,
    });

    if (result.canceled || !result.assets?.length) {
      return;
    }

    const picked = result.assets.slice(0, 34).map((asset, idx) => assetToFrame(asset, 'gallery', idx));
    if (picked.length < 3) {
      Alert.alert(
        'Select More Photos',
        'Please select at least 3 overlapping photos to create a panorama.'
      );
      return;
    }

    setFrames(picked);
    await runStitchForFrames(picked);
  }, [runStitchForFrames, stitchProgress]);

  const handleStartGuidedCapture = useCallback(() => {
    if (stitchProgress) return;
    setStitchError(null);
    setFrames([]);
    setPostureModalMode('enter-camera');
  }, [stitchProgress]);

  const handleDismissPostureModal = useCallback(() => {
    const mode = postureModalMode;
    setPostureModalMode(null);
    if (mode === 'enter-camera') {
      setActiveScreen('camera');
    }
  }, [postureModalMode]);

  const handleExitCamera = useCallback(() => {
    if (stitchProgress) {
      handleCancelStitch();
    }
    setActiveScreen('home');
  }, [handleCancelStitch, stitchProgress]);

  return (
    <View style={styles.root} onLayout={handleRootLayout}>
      <StatusBar style="light" />

      {!showSplashOverlay && authReady ? (
        user ? (
          <>
            {stitchProgress ? (
              <StitchingScreen
                frameCount={frames.length}
                aiQuality={aiQuality}
                stitchProgress={stitchProgress}
                onCancel={handleCancelStitch}
              />
            ) : activeScreen === 'camera' ? (
              <GuidedCaptureScreen
                isActive={!showSplashOverlay && activeScreen === 'camera' && !stitchProgress && !serverModalOpen}
                serverUrl={serverUrl}
                frames={frames}
                stitchProgress={stitchProgress}
                stitchError={stitchError}
                onCaptureFrame={handleCaptureFrame}
                onResetCapture={handleResetCapture}
                onOpenServerSettings={() => setServerModalOpen(true)}
                onStitch={() => void runStitchForFrames(frames)}
                onCancelStitch={handleCancelStitch}
                onDismissError={() => setStitchError(null)}
                onExit={handleExitCamera}
              />
            ) : (
              <HomeScreen
                user={user}
                aiQuality={aiQuality}
                serverUrl={serverUrl}
                savedPanoramas={savedPanoramas}
                stitchProgress={stitchProgress}
                stitchError={stitchError}
                onStartCapture={handleStartGuidedCapture}
                onUploadGallery={() => void handleUploadGalleryAndStitch()}
                onOpenAccount={() => setAccountModalOpen(true)}
                onOpenServerSettings={() => setServerModalOpen(true)}
                onOpenProTips={() => setPostureModalMode('tips')}
                onChangeAiQuality={handleChangeAiQuality}
                onCancelStitch={handleCancelStitch}
                onDismissError={() => setStitchError(null)}
                onOpenSavedPanorama={(saved) => {
                  setActivePanorama(savedItemToViewerItem(saved));
                  setViewerVisible(true);
                }}
                onDeleteSavedPanorama={(id) => {
                  void deleteSavedPanorama(id).then(setSavedPanoramas);
                }}
              />
            )}

            <PostureGuideModal
              visible={postureModalMode !== null}
              onDismiss={handleDismissPostureModal}
            />

            <StudioServerModal
              visible={serverModalOpen}
              currentUrl={serverUrl}
              onClose={() => setServerModalOpen(false)}
              onSaveUrl={handleSaveServerUrl}
              onResetDefault={handleResetServerUrl}
            />

            <AccountModal
              visible={accountModalOpen}
              user={user}
              onClose={() => setAccountModalOpen(false)}
              onSignOut={handleSignOut}
            />

            <PanoramaViewerModal
              visible={viewerVisible}
              item={activePanorama}
              isSavedToCollection={
                activePanorama
                  ? savedPanoramas.some(
                      (saved) => saved.jobId === activePanorama.job_id || saved.id === activePanorama.job_id
                    )
                  : false
              }
              onSavedToCollection={(savedEntry) => {
                setSavedPanoramas((prev) => [
                  savedEntry,
                  ...prev.filter((entry) => entry.id !== savedEntry.id && entry.jobId !== savedEntry.jobId),
                ]);
              }}
              onClose={() => setViewerVisible(false)}
            />
          </>
        ) : (
          <AuthScreen onContinueGuest={() => void handleContinueGuest()} />
        )
      ) : null}

      {authReady && !user && showSplashOverlay ? (
        <AuthScreen onContinueGuest={() => void handleContinueGuest()} />
      ) : null}

      {showSplashOverlay ? (
        <SplashOverlay
          readyToDismiss={authReady}
          onDismissed={() => setShowSplashOverlay(false)}
        />
      ) : null}
    </View>
  );
}

export default function App() {
  return (
    <SafeAreaProvider>
      <StudioRoot />
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
});
