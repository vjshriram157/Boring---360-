import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Alert, AppState, BackHandler, StyleSheet, View } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { GoogleSignin } from '@react-native-google-signin/google-signin';
import * as ImagePicker from 'expo-image-picker';
import * as Notifications from 'expo-notifications';
import * as SplashScreen from 'expo-splash-screen';
import { StatusBar } from 'expo-status-bar';
import { onAuthStateChanged, signOut, type User } from 'firebase/auth';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { AccountModal } from './src/components/AccountModal';
import { AuthScreen } from './src/components/AuthScreen';
import { GalleryScreen } from './src/components/GalleryScreen';
import { GuidedCaptureScreen } from './src/components/GuidedCaptureScreen';
import { HomeScreen } from './src/components/HomeScreen';
import { PanoramaViewerModal } from './src/components/PanoramaViewerModal';
import { PostureGuideModal } from './src/components/PostureGuideModal';
import { SplashOverlay } from './src/components/SplashOverlay';
import { StitchingScreen } from './src/components/StitchingScreen';
import { StudioServerModal } from './src/components/StudioServerModal';
import { getFirebaseAuthInstance } from './src/config/firebase';
import { REQUIRE_SIGN_IN_TO_SCAN } from './src/config/variant';
import {
  DEFAULT_SERVER_URL,
  fetchStitchStatusOnce,
  loadAiQuality,
  loadServerUrl,
  pollStitchJobUntilDone,
  prewarmCloudStudio,
  resetServerUrl,
  resolveOutputUrl,
  resolveStitchResponseToHistoryItem,
  saveAiQuality,
  saveServerUrl,
  startStitchUpload,
  type StitchUploadHandle,
} from './src/services/api';
import { syncEagerUploads, takeEagerSession } from './src/services/eagerUpload';
import {
  type ActiveStitchJobRecord,
  checkPersistedStitchJobStatus,
  clearActiveStitchJob,
  defineBackgroundStitchTask,
  loadActiveStitchJob,
  registerBackgroundStitchFetch,
  requestNotificationPermission,
  saveActiveStitchJob,
  sendPanoramaReadyNotification,
  updateActiveStitchJob,
} from './src/services/backgroundStitchService';
import {
  deleteFromGallery,
  loadGallery,
  retryPendingGallerySaves,
  savePanoramaToGallery,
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
  StitchResponse,
} from './src/types';

defineBackgroundStitchTask();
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

  const [activeScreen, setActiveScreen] = useState<'home' | 'camera' | 'gallery'>('home');
  const [postureModalMode, setPostureModalMode] = useState<'enter-camera' | 'tips' | null>(null);
  const [aiQuality, setAiQuality] = useState<AiQualityPreset>('2k');
  const [serverUrl, setServerUrl] = useState<string>(DEFAULT_SERVER_URL);
  const [serverModalOpen, setServerModalOpen] = useState(false);

  const [frames, setFrames] = useState<SelectedFrame[]>([]);
  const [activeStitchFrameCount, setActiveStitchFrameCount] = useState<number>(0);
  const [stitchError, setStitchError] = useState<string | null>(null);
  const [stitchProgress, setStitchProgress] = useState<StitchProgress | null>(null);
  const [isBackgroundedStitch, setIsBackgroundedStitch] = useState(false);
  const [savedPanoramas, setSavedPanoramas] = useState<SavedPanoramaItem[]>([]);
  const [activePanorama, setActivePanorama] = useState<PanoramaHistoryItem | null>(null);
  const [viewerVisible, setViewerVisible] = useState(false);

  const uploadHandleRef = useRef<StitchUploadHandle | null>(null);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const isBackgroundedStitchRef = useRef(false);
  isBackgroundedStitchRef.current = isBackgroundedStitch;

  // One auto-submit per capture session. Lives here (not in GuidedCaptureScreen) because that
  // screen unmounts while Processing is shown; only Reset / a new session / completion clear it.
  const autoSubmittedRef = useRef(false);
  const [autoSubmitted, setAutoSubmitted] = useState(false);
  const resetAutoSubmit = useCallback(() => {
    autoSubmittedRef.current = false;
    setAutoSubmitted(false);
  }, []);

  // Load the in-app gallery (every finished stitch), pruning entries whose files are gone
  useEffect(() => {
    let active = true;
    loadGallery()
      .then((items) => {
        if (active) setSavedPanoramas(items);
      })
      .catch(() => {});
    // Finish any scan whose gallery download did not complete last time (stall, app killed).
    const finishPendingSaves = () => {
      retryPendingGallerySaves()
        .then((saved) => {
          if (!active || saved.length === 0) return;
          const ids = new Set(saved.map((s) => s.id));
          setSavedPanoramas((prev) => [...saved, ...prev.filter((e) => !ids.has(e.id))]);
        })
        .catch(() => {});
    };
    finishPendingSaves();
    const pendingSub = AppState.addEventListener('change', (next) => {
      if (next === 'active') finishPendingSaves();
    });
    return () => {
      pendingSub.remove();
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

  // Upload each guided frame in the background as soon as it is captured (stitch waits for the
  // rest, or falls back to a full upload if the server copy doesn't match exactly).
  useEffect(() => {
    syncEagerUploads(frames, aiQuality);
  }, [aiQuality, frames]);

  const handleResetCapture = useCallback(() => {
    setFrames([]);
    setStitchError(null);
    resetAutoSubmit();
  }, [resetAutoSubmit]);

  const openCompletedStitch = useCallback(
    async (
      result: StitchResponse,
      usedServerUrl: string,
      frameCount: number,
      startedAt: number
    ) => {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
      uploadHandleRef.current = null;
      setStitchProgress(null);
      setIsBackgroundedStitch(false);
      await clearActiveStitchJob();

      const elapsed = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
      const historyItem = resolveStitchResponseToHistoryItem(
        result,
        usedServerUrl,
        frameCount,
        elapsed
      );

      // The capture session is finished: clear it and put the Gallery underneath the viewer, so
      // Android Back / the viewer's back arrow land in the Gallery - never Capture or Processing.
      setFrames([]);
      autoSubmittedRef.current = false;
      setAutoSubmitted(false);
      setActiveScreen('gallery');
      setActivePanorama(historyItem);
      setViewerVisible(true);

      // Auto-save every finished stitch to the in-app gallery (JPEG bytes kept intact).
      savePanoramaToGallery(historyItem)
        .then((saved) => {
          setSavedPanoramas((prev) => [saved, ...prev.filter((e) => e.id !== saved.id)]);
        })
        .catch((err) => {
          const message = err instanceof Error ? err.message : '';
          if (message === 'This panorama is still being saved.') return;
          Alert.alert(
            'Saving to Gallery Later',
            "Your 360° is safe on the server, but the connection is slow. It will be saved to your gallery automatically the next time you open the app."
          );
        });
    },
    []
  );

  const attachForegroundPollToSavedJob = useCallback(
    (job: ActiveStitchJobRecord) => {
      if (uploadHandleRef.current) return;

      const startedAt = job.startedAt || Date.now();
      setActiveStitchFrameCount(job.frameCount);
      setIsBackgroundedStitch(true);
      setActiveScreen('home');
      setStitchError(null);
      setStitchProgress({
        phase: job.status === 'enhancing' ? 'enhancing' : 'stitching',
        uploadProgress: 1,
        serverProgress: job.serverProgress ?? 20,
        stageLabel: job.stageLabel || 'Aligning 360° room view...',
        elapsedSeconds: Math.max(0, Math.floor((Date.now() - startedAt) / 1000)),
      });

      if (timerRef.current) clearInterval(timerRef.current);
      timerRef.current = setInterval(() => {
        const secs = Math.max(0, Math.floor((Date.now() - startedAt) / 1000));
        setStitchProgress((prev) => (prev ? { ...prev, elapsedSeconds: secs } : null));
      }, 1000);

      const handle = pollStitchJobUntilDone(job.jobId, job.serverUrl, {
        startedAt,
        onProgress: (stageLabel, progress, status) => {
          setStitchProgress((prev) =>
            prev
              ? {
                  ...prev,
                  phase: status === 'enhancing' ? 'enhancing' : 'stitching',
                  uploadProgress: 1,
                  serverProgress: progress,
                  stageLabel,
                }
              : null
          );
          void updateActiveStitchJob({
            status: status === 'enhancing' ? 'enhancing' : 'stitching',
            stageLabel,
            serverProgress: progress,
          });
        },
      });
      uploadHandleRef.current = handle;

      handle.promise
        .then(async (result) => {
          const fullUrl = resolveOutputUrl(result.output_url, job.serverUrl);
          if (AppState.currentState !== 'active') {
            await saveActiveStitchJob({
              ...job,
              status: 'completed',
              stageLabel: 'Ready',
              serverProgress: 100,
              result,
              notifiedCompleted: true,
            });
            await sendPanoramaReadyNotification(result.job_id, fullUrl);
            uploadHandleRef.current = null;
            return;
          }
          await openCompletedStitch(result, job.serverUrl, job.frameCount, startedAt);
        })
        .catch(async (err) => {
          const message = err instanceof Error ? err.message : 'Unable to stitch panorama.';
          if (timerRef.current) {
            clearInterval(timerRef.current);
            timerRef.current = null;
          }
          uploadHandleRef.current = null;
          setStitchProgress(null);
          setIsBackgroundedStitch(false);
          await clearActiveStitchJob();
          if (message !== 'Stitching request cancelled.') {
            // The server keeps finished scans for 7 days and rebuilds them from the saved file, so
            // a 404 here means the scan is really gone: say so plainly instead of the raw HTTP text.
            setStitchError(
              /\(404\)/.test(message)
                ? 'That earlier scan is no longer available on the server. Please capture it again.'
                : message
            );
          }
        });
    },
    [openCompletedStitch]
  );

  const syncPersistedStitchJob = useCallback(async () => {
    const job = await checkPersistedStitchJobStatus();
    if (!job) return;

    if (job.status === 'completed' && job.result) {
      await openCompletedStitch(job.result, job.serverUrl, job.frameCount, job.startedAt);
      return;
    }

    if (job.status === 'failed') {
      if (timerRef.current) {
        clearInterval(timerRef.current);
        timerRef.current = null;
      }
      uploadHandleRef.current = null;
      setStitchProgress(null);
      setIsBackgroundedStitch(false);
      await clearActiveStitchJob();
      setStitchError(job.error || 'Could not stitch panorama in the cloud.');
      return;
    }

    if (!uploadHandleRef.current) {
      attachForegroundPollToSavedJob(job);
    }
  }, [attachForegroundPollToSavedJob, openCompletedStitch]);

  useEffect(() => {
    void syncPersistedStitchJob();

    Notifications.getLastNotificationResponseAsync()
      .then(async (response) => {
        const data = response?.notification.request.content.data as
          | { jobId?: string }
          | undefined;
        if (!data?.jobId) return;
        const job = await loadActiveStitchJob();
        if (job && job.jobId === data.jobId && job.result) {
          await openCompletedStitch(job.result, job.serverUrl, job.frameCount, job.startedAt);
          return;
        }
        const activeUrl = job?.serverUrl || (await loadServerUrl());
        const status = await fetchStitchStatusOnce(activeUrl, data.jobId).catch(() => null);
        const result = (status?.result ?? status) as StitchResponse | null;
        if (status?.status === 'completed' && result?.output_url) {
          await openCompletedStitch(result, activeUrl, job?.frameCount ?? 0, job?.startedAt ?? Date.now());
        }
      })
      .catch(() => {});

    const notifSub = Notifications.addNotificationResponseReceivedListener((response) => {
      const data = response.notification.request.content.data as { jobId?: string } | undefined;
      void (async () => {
        const job = await loadActiveStitchJob();
        if (job && (!data?.jobId || job.jobId === data.jobId) && job.result) {
          await openCompletedStitch(job.result, job.serverUrl, job.frameCount, job.startedAt);
          return;
        }
        if (data?.jobId) {
          const activeUrl = job?.serverUrl || (await loadServerUrl());
          const status = await fetchStitchStatusOnce(activeUrl, data.jobId).catch(() => null);
          const result = (status?.result ?? status) as StitchResponse | null;
          if (status?.status === 'completed' && result?.output_url) {
            await openCompletedStitch(result, activeUrl, job?.frameCount ?? 0, job?.startedAt ?? Date.now());
          }
        }
      })();
    });

    const appStateSub = AppState.addEventListener('change', (nextState) => {
      if (nextState === 'active') {
        void syncPersistedStitchJob();
      }
    });

    return () => {
      notifSub.remove();
      appStateSub.remove();
    };
  }, [openCompletedStitch, syncPersistedStitchJob]);

  const handleCancelStitch = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    uploadHandleRef.current?.abort();
    uploadHandleRef.current = null;
    setStitchProgress(null);
    setIsBackgroundedStitch(false);
    void clearActiveStitchJob();
  }, []);

  const handleContinueInBackground = useCallback(() => {
    setIsBackgroundedStitch(true);
    setActiveScreen('home');
  }, []);

  const runStitchForFrames = useCallback(
    async (targetFrames: SelectedFrame[]) => {
      if (stitchProgress || targetFrames.length < 3) return;
      setStitchError(null);
      setIsBackgroundedStitch(false);
      setActiveStitchFrameCount(targetFrames.length);
      void requestNotificationPermission();

      const startedAt = Date.now();
      const queuedJobRef: { current: ActiveStitchJobRecord | null } = { current: null };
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
        resolveSessionId: (base, onUploaded) =>
          takeEagerSession(targetFrames, aiQuality, base, onUploaded),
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
        onJobQueued: ({ jobId, serverUrl: queuedServerUrl, aiQuality: queuedQuality }) => {
          const record: ActiveStitchJobRecord = {
            jobId,
            serverUrl: queuedServerUrl,
            enhance: true,
            aiQuality: queuedQuality,
            frameCount: targetFrames.length,
            startedAt,
            status: 'stitching',
            stageLabel: 'Aligning 360° room view...',
            serverProgress: 8,
            notifiedCompleted: false,
          };
          queuedJobRef.current = record;
          void saveActiveStitchJob(record);
          void registerBackgroundStitchFetch();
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
          const normalizedStatus =
            status === 'uploading'
              ? 'uploading'
              : status === 'enhancing'
                ? 'enhancing'
                : 'stitching';
          setStitchProgress((prev) =>
            prev
              ? {
                  ...prev,
                  phase: normalizedStatus,
                  uploadProgress: status === 'uploading' ? prev.uploadProgress : 1,
                  serverProgress: progress,
                  stageLabel,
                }
              : null
          );
          if (normalizedStatus !== 'uploading') {
            void updateActiveStitchJob({
              status: normalizedStatus,
              stageLabel,
              serverProgress: progress,
            });
          }
        },
      });
      uploadHandleRef.current = handle;

      try {
        const result = await handle.promise;
        const activeUrl = queuedJobRef.current?.serverUrl || (await loadServerUrl());
        const fullImageUrl = resolveOutputUrl(result.output_url, activeUrl);

        if (AppState.currentState !== 'active') {
          if (queuedJobRef.current) {
            await saveActiveStitchJob({
              ...queuedJobRef.current,
              status: 'completed',
              stageLabel: 'Ready',
              serverProgress: 100,
              result,
              notifiedCompleted: true,
            });
          }
          await sendPanoramaReadyNotification(result.job_id, fullImageUrl);
          return;
        }

        await openCompletedStitch(result, activeUrl, targetFrames.length, startedAt);
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Unable to stitch panorama.';
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
        uploadHandleRef.current = null;
        setStitchProgress(null);
        setIsBackgroundedStitch(false);
        await clearActiveStitchJob();
        if (message !== 'Stitching request cancelled.') {
          setStitchError(message);
        }
      }
    },
    [aiQuality, openCompletedStitch, stitchProgress]
  );

  /** Scans need a signed-in account (the server rejects guest uploads). True when the user may scan. */
  const ensureSignedInForScan = useCallback((): boolean => {
    if (!REQUIRE_SIGN_IN_TO_SCAN || user?.mode !== 'guest') return true;
    Alert.alert('Sign in to scan', 'Create a free account or sign in to make 360° scans.', [
      { text: 'Not now', style: 'cancel' },
      { text: 'Sign in', onPress: () => void handleSignOut() },
    ]);
    return false;
  }, [handleSignOut, user]);

  const handleUploadGalleryAndStitch = useCallback(async () => {
    if (stitchProgress) return;
    if (!ensureSignedInForScan()) return;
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
      selectionLimit: 46,
      orderedSelection: true,
      quality: 0.9,
      preferredAssetRepresentationMode:
        ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Compatible,
    });

    if (result.canceled || !result.assets?.length) {
      return;
    }

    const picked = result.assets.slice(0, 46).map((asset, idx) => assetToFrame(asset, 'gallery', idx));
    if (picked.length < 3) {
      Alert.alert(
        'Select More Photos',
        'Please select at least 3 overlapping photos to create a panorama.'
      );
      return;
    }

    setFrames(picked);
    await runStitchForFrames(picked);
  }, [ensureSignedInForScan, runStitchForFrames, stitchProgress]);

  const handleStartGuidedCapture = useCallback(() => {
    if (stitchProgress) return;
    if (!ensureSignedInForScan()) return;
    setStitchError(null);
    setFrames([]);
    resetAutoSubmit();
    setPostureModalMode('enter-camera');
  }, [ensureSignedInForScan, resetAutoSubmit, stitchProgress]);

  const handleAutoSubmit = useCallback(() => {
    if (autoSubmittedRef.current) return; // at most once per capture session
    autoSubmittedRef.current = true;
    setAutoSubmitted(true);
    void runStitchForFrames(frames);
  }, [frames, runStitchForFrames]);

  const handleDeleteFromGallery = useCallback((id: string) => {
    void deleteFromGallery(id).then(setSavedPanoramas);
    setActivePanorama((current) => {
      if (current && current.job_id === id) {
        setViewerVisible(false);
        return null;
      }
      return current;
    });
  }, []);

  // Android hardware Back: Gallery -> Home, Capture -> Home (Processing stays put; the viewer
  // modal handles its own Back via onRequestClose and reveals the Gallery underneath).
  useEffect(() => {
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      if (viewerVisible) return false;
      if (stitchProgress && !isBackgroundedStitch) return true;
      if (activeScreen === 'gallery' || activeScreen === 'camera') {
        setActiveScreen('home');
        return true;
      }
      return false;
    });
    return () => sub.remove();
  }, [activeScreen, isBackgroundedStitch, stitchProgress, viewerVisible]);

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
            {stitchProgress && !isBackgroundedStitch ? (
              <StitchingScreen
                frameCount={activeStitchFrameCount || frames.length}
                aiQuality={aiQuality}
                stitchProgress={stitchProgress}
                onContinueInBackground={handleContinueInBackground}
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
                autoSubmitted={autoSubmitted}
                onAutoSubmit={handleAutoSubmit}
                onCancelStitch={handleCancelStitch}
                onDismissError={() => setStitchError(null)}
                onExit={handleExitCamera}
              />
            ) : activeScreen === 'gallery' ? (
              <GalleryScreen
                items={savedPanoramas}
                captureDisabled={Boolean(stitchProgress)}
                onBack={() => setActiveScreen('home')}
                onOpen={(saved) => {
                  setActivePanorama(savedItemToViewerItem(saved));
                  setViewerVisible(true);
                }}
                onDelete={handleDeleteFromGallery}
                onStartCapture={handleStartGuidedCapture}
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
                onResumeStitchView={() => setIsBackgroundedStitch(false)}
                onCancelStitch={handleCancelStitch}
                onDismissError={() => setStitchError(null)}
                onOpenSavedPanorama={(saved) => {
                  setActivePanorama(savedItemToViewerItem(saved));
                  setViewerVisible(true);
                }}
                onOpenGallery={() => setActiveScreen('gallery')}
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
              galleryEntry={
                activePanorama
                  ? savedPanoramas.find(
                      (saved) => saved.jobId === activePanorama.job_id || saved.id === activePanorama.job_id
                    ) ?? null
                  : null
              }
              onDelete={handleDeleteFromGallery}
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
