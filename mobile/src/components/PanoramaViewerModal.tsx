import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Modal,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from 'react-native';
import { WebView, type WebViewMessageEvent } from 'react-native-webview';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { File, Paths } from 'expo-file-system';
import { DeviceMotion, type DeviceMotionMeasurement } from 'expo-sensors';
import { downloadPanoramaWithRetry, fetchViewerCopy, qualityLabelForWidth } from '../services/collectionStorage';
import { confirmDeletePanorama, saveToPhoneGallery } from '../services/galleryActions';
import type { SharePanoramaInput } from '../services/shareLinks';
import { getViewerPreviewUri } from '../services/viewerPreview';
import { buildViewerHtml } from './panoramaViewerHtml';
import { ShareSheetModal } from './ShareSheetModal';
import { colors, monoFont, radii } from '../theme';
import type { PanoramaHistoryItem, SavedPanoramaItem } from '../types';

interface PanoramaViewerModalProps {
  visible: boolean;
  item: PanoramaHistoryItem | null;
  /** The in-app gallery entry for this panorama (on-device JPEG), once saved. */
  galleryEntry?: SavedPanoramaItem | null;
  onDelete?: (id: string) => void;
  onClose: () => void;
}

/** In-page texture-load timeout; React Native keeps its own watchdog a little longer than this. */
const VIEWER_LOAD_TIMEOUT_MS = 25000;
/** Starts only once the image is on the device: download time never counts against it. */
const NATIVE_WATCHDOG_MS = VIEWER_LOAD_TIMEOUT_MS + 5000;
/** Separate, generous limit for fetching the image on slow mobile data (prod is in us-east). */
const DOWNLOAD_TIMEOUT_MS = 120000;
/** Texture width the viewer upgrades to once the full file is on the device (if the GPU allows). */
const UPGRADE_TEXTURE_WIDTH = 4096;

function wrapAngleRad(diff: number): number {
  let a = diff;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

export function PanoramaViewerModal({
  visible,
  item,
  galleryEntry = null,
  onDelete,
  onClose,
}: PanoramaViewerModalProps) {
  const insets = useSafeAreaInsets();
  const webViewRef = useRef<WebView<object>>(null);
  const localCacheRef = useRef<Map<string, string>>(new Map());
  const nativeGyroSubRef = useRef<{ remove: () => void } | null>(null);
  const prevRotRef = useRef<{ alpha: number; beta: number } | null>(null);

  const [resolvedImageUrl, setResolvedImageUrl] = useState<string | null>(null);
  const [viewerLoading, setViewerLoading] = useState(true);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [gyroActive, setGyroActive] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);
  const [tinyPlanetMode, setTinyPlanetMode] = useState(false);
  const [busyAction, setBusyAction] = useState<'save' | null>(null);
  const [shareSheetOpen, setShareSheetOpen] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const { width: windowWidth } = useWindowDimensions();
  const compactHud = windowWidth < 420;

  const stopNativeGyro = useCallback(() => {
    if (nativeGyroSubRef.current) {
      nativeGyroSubRef.current.remove();
      nativeGyroSubRef.current = null;
    }
    prevRotRef.current = null;
  }, []);

  const startNativeGyro = useCallback(async () => {
    stopNativeGyro();
    try {
      const available = await DeviceMotion.isAvailableAsync();
      if (!available) {
        setGyroActive(false);
        Alert.alert('Motion Unavailable', 'Motion sensors are not available on this device.');
        return;
      }

      DeviceMotion.setUpdateInterval(33);
      nativeGyroSubRef.current = DeviceMotion.addListener((data: DeviceMotionMeasurement) => {
        if (!data.rotation) return;
        const { alpha, beta } = data.rotation;
        if (prevRotRef.current === null) {
          prevRotRef.current = { alpha, beta };
          return;
        }

        const dAlpha = wrapAngleRad(alpha - prevRotRef.current.alpha);
        const dBeta = wrapAngleRad(beta - prevRotRef.current.beta);
        prevRotRef.current = { alpha, beta };

        const RAD_TO_DEG = 180 / Math.PI;
        const dYaw = -dAlpha * RAD_TO_DEG;
        const dPitch = dBeta * RAD_TO_DEG;

        if (Math.abs(dYaw) > 0.02 || Math.abs(dPitch) > 0.02) {
          webViewRef.current?.injectJavaScript(
            `window.__applyNativeGyroDelta && window.__applyNativeGyroDelta(${dYaw.toFixed(3)}, ${dPitch.toFixed(3)}); true;`
          );
        }
      });
      setGyroActive(true);
    } catch {
      setGyroActive(false);
      Alert.alert('Motion Sensor Error', 'Unable to start device motion sensor.');
    }
  }, [stopNativeGyro]);

  useEffect(() => {
    if (!visible) {
      stopNativeGyro();
      setGyroActive(false);
      setAutoRotate(false);
      setTinyPlanetMode(false);
      setBusyAction(null);
      setShareSheetOpen(false);
      setResolvedImageUrl(null);
      return;
    }
    setViewerLoading(true);
    setViewerError(null);
    setGyroActive(false);
    setAutoRotate(false);
    setTinyPlanetMode(false);
  }, [visible, item?.job_id, stopNativeGyro]);

  /** Full-resolution JPEG on this device (downloaded to the cache for remote results). */
  const ensureLocalJpeg = useCallback(async (): Promise<string> => {
    if (!item) throw new Error('No panorama selected.');
    if (item.fullImageUrl.startsWith('file://')) {
      const savedFile = new File(item.fullImageUrl);
      if (savedFile.exists) {
        return item.fullImageUrl;
      }
      throw new Error('Saved panorama file is missing from device storage.');
    }

    const cached = localCacheRef.current.get(item.fullImageUrl);
    if (cached) {
      const existing = new File(cached);
      if (existing.exists) {
        return cached;
      }
    }

    const safeName = item.filename || `pano_${item.job_id}.jpg`;
    const targetFile = new File(Paths.cache, safeName);
    const downloaded = await downloadPanoramaWithRetry(item.fullImageUrl, targetFile);
    localCacheRef.current.set(item.fullImageUrl, downloaded.uri);
    return downloaded.uri;
  }, [item]);

  // Prefer the gallery's on-device copy; fall back to the item's own file or a download.
  // Read through a ref: the gallery save finishing in the background must not reload a viewer
  // that is already showing the scan (see the auto-retry effect below for the error case).
  const galleryFileUri = galleryEntry?.fileUri ?? null;
  const galleryFileUriRef = useRef<string | null>(galleryFileUri);
  galleryFileUriRef.current = galleryFileUri;
  const localFileUri = useCallback(async (): Promise<string> => {
    const galleryUri = galleryFileUriRef.current;
    if (galleryUri?.startsWith('file://')) {
      try {
        if (new File(galleryUri).exists) return galleryUri;
      } catch {
        // fall through to the item's own file / a fresh download
      }
    }
    return ensureLocalJpeg();
  }, [ensureLocalJpeg]);

  /**
   * What the viewer shows: an on-device copy if there is one, else the server's small viewing copy
   * (<= 2048 px, ~4x smaller than a 4K original), else the full original. The gallery keeps
   * downloading the original in the background for Save / Share.
   */
  const viewerSource = useCallback(async (): Promise<{ uri: string; width: number | null | undefined }> => {
    const onDevice =
      item?.fullImageUrl.startsWith('file://') || galleryFileUriRef.current?.startsWith('file://');
    if (!onDevice && item?.previewImageUrl) {
      // Shared with the gallery save, so the small copy is downloaded once and before the 4K file.
      const viewerCopy = await fetchViewerCopy(item);
      if (viewerCopy) return { uri: viewerCopy, width: item.preview_width ?? 2048 };
      // no viewer copy: fall back to the full-resolution original
    }
    return { uri: await localFileUri(), width: item?.width };
  }, [item, localFileUri]);

  // Sharper view: the viewer opens on the small copy (<= 2048 px) so it appears fast. Once the
  // full file is on the device (the gallery save, or an on-device scan) and the GPU can hold it,
  // hand the page a 4096 px texture: twice the detail, swapped in without reloading the view.
  const [loadedTexture, setLoadedTexture] = useState<{ width: number; max: number } | null>(null);
  const upgradedForRef = useRef<string | null>(null);
  useEffect(() => {
    setLoadedTexture(null);
  }, [item?.job_id, reloadNonce, visible]);
  useEffect(() => {
    if (!visible || !item || !loadedTexture || Platform.OS === 'web') return;
    const target = Math.min(UPGRADE_TEXTURE_WIDTH, loadedTexture.max);
    if (loadedTexture.width >= target || (item.width ?? 0) <= loadedTexture.width) return;
    const fullUri = galleryFileUri?.startsWith('file://')
      ? galleryFileUri
      : item.fullImageUrl.startsWith('file://')
        ? item.fullImageUrl
        : null;
    if (!fullUri) return;
    const key = `${item.job_id}:${reloadNonce}`;
    if (upgradedForRef.current === key) return;
    upgradedForRef.current = key;
    (async () => {
      try {
        const file = new File(fullUri);
        if (!file.exists) return;
        const b64 = await file.base64();
        // still the same scan and load (closing or retrying changes the key)
        if (upgradedForRef.current !== key) return;
        webViewRef.current?.injectJavaScript(
          `window.__upgradeImage && window.__upgradeImage(${JSON.stringify(`data:image/jpeg;base64,${b64}`)}); true;`
        );
      } catch (err) {
        if (__DEV__) console.warn('[PanoramaViewer] sharp copy not loaded', err);
      }
    })();
  }, [visible, item, loadedTexture, galleryFileUri, reloadNonce]);
  useEffect(() => {
    if (!visible) upgradedForRef.current = null;
  }, [visible]);

  // If the viewer gave up while downloading and the gallery copy has since arrived, try again
  // with it automatically.
  const viewerErrorRef = useRef<string | null>(null);
  viewerErrorRef.current = viewerError;
  useEffect(() => {
    if (galleryFileUri && viewerErrorRef.current) handleRetry();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [galleryFileUri]);

  // Resolve what the WebGL viewer renders: a display-safe (<= 2048 px wide) copy of the panorama.
  // The original 2.5K/4K file is left untouched and is what Download / Share use.
  useEffect(() => {
    let active = true;
    if (!visible || !item) {
      setResolvedImageUrl(null);
      return;
    }
    setResolvedImageUrl(null);

    const remoteUrl = () => {
      const separator = item.fullImageUrl.includes('?') ? '&' : '?';
      return `${item.fullImageUrl}${separator}t=${item.createdAt}`;
    };

    if (Platform.OS === 'web') {
      // No native file system / image manipulator here; the page resamples to a GPU-safe size.
      setResolvedImageUrl(item.fullImageUrl.startsWith('file://') ? item.fullImageUrl : remoteUrl());
      return;
    }

    (async () => {
      let sourceUri: string;
      let sourceWidth: number | null | undefined;
      try {
        let downloadTimer: ReturnType<typeof setTimeout> | null = null;
        const timeout = new Promise<never>((_, reject) => {
          downloadTimer = setTimeout(
            () => reject(new Error('Downloading this 360° is taking too long. Check your connection and tap Retry.')),
            DOWNLOAD_TIMEOUT_MS
          );
        });
        try {
          const source = await Promise.race([viewerSource(), timeout]);
          sourceUri = source.uri;
          sourceWidth = source.width;
        } finally {
          if (downloadTimer) clearTimeout(downloadTimer);
        }
      } catch (err) {
        if (!active) return;
        if (err instanceof Error && err.message.startsWith('Downloading this 360°')) {
          setViewerLoading(false);
          setViewerError(err.message);
          return;
        }
        if (!active) return;
        if (item.fullImageUrl.startsWith('file://')) {
          setViewerLoading(false);
          setViewerError(
            err instanceof Error ? err.message : 'Saved panorama file could not be found on this device.'
          );
        } else {
          // Download failed: stream the remote URL; the page still resamples it to a GPU-safe size.
          setResolvedImageUrl(remoteUrl());
        }
        return;
      }

      let displayUri = sourceUri;
      try {
        displayUri = await getViewerPreviewUri(sourceUri, item.job_id, sourceWidth);
      } catch (err) {
        // Keep the original; the page downsamples to a power-of-two texture itself.
        if (__DEV__) console.warn('[PanoramaViewer] preview copy failed, using original', err);
      }

      const b64 = await new File(displayUri).base64();
      if (!active) return;
      setResolvedImageUrl(`data:image/jpeg;base64,${b64}`);
    })().catch(() => {
      if (!active) return;
      setViewerLoading(false);
      setViewerError('Unable to read the panorama from device storage.');
    });

    return () => {
      active = false;
    };
    // reloadNonce re-runs this on Retry.
  }, [visible, item, viewerSource, reloadNonce]);

  useEffect(() => {
    return () => stopNativeGyro();
  }, [stopNativeGyro]);

  const html = useMemo(() => {
    if (!item || !resolvedImageUrl) return '';
    return buildViewerHtml(
      resolvedImageUrl,
      item.width,
      item.height,
      item.haov,
      item.vaov,
      VIEWER_LOAD_TIMEOUT_MS
    );
  }, [item, resolvedImageUrl]);

  // Native watchdog: if the page never reports back (e.g. the WebView bridge or JS stalled), show
  // the error/retry overlay instead of an endless spinner over a black sphere.
  // Armed only once the image is on the device (resolvedImageUrl set), so a slow download is
  // never mistaken for a stalled viewer; the download has its own DOWNLOAD_TIMEOUT_MS.
  useEffect(() => {
    if (!visible || !viewerLoading || viewerError || !resolvedImageUrl) return;
    const timer = setTimeout(() => {
      setViewerLoading(false);
      setViewerError('The 360° viewer did not finish loading this panorama.');
    }, NATIVE_WATCHDOG_MS);
    return () => clearTimeout(timer);
  }, [visible, viewerLoading, viewerError, resolvedImageUrl, reloadNonce]);

  const handleRetry = () => {
    setViewerError(null);
    setViewerLoading(true);
    setTinyPlanetMode(false);
    setAutoRotate(false);
    stopNativeGyro();
    setGyroActive(false);
    setReloadNonce((n) => n + 1);
  };

  const handleWebViewMessage = (event: WebViewMessageEvent) => {
    try {
      const msg = JSON.parse(event.nativeEvent.data) as {
        type: string;
        code?: string;
        message?: string;
        active?: boolean;
        textureWidth?: number;
        textureHeight?: number;
        sourceWidth?: number;
        sourceHeight?: number;
        maxTextureSize?: number;
      };
      if (msg.type === 'upgraded' || msg.type === 'upgradeFailed') {
        if (__DEV__) console.log(`[PanoramaViewer] ${msg.type} ${msg.textureWidth ?? ''} ${msg.message ?? ''}`);
        return;
      }
      if (msg.type === 'loaded') {
        setLoadedTexture({ width: msg.textureWidth ?? 0, max: msg.maxTextureSize ?? 0 });
        if (__DEV__) {
          console.log(
            `[PanoramaViewer] texture ${msg.textureWidth}x${msg.textureHeight} ` +
              `(source ${msg.sourceWidth}x${msg.sourceHeight}, MAX_TEXTURE_SIZE ${msg.maxTextureSize})`
          );
        }
        setViewerLoading(false);
        setViewerError(null);
      } else if (msg.type === 'error') {
        if (__DEV__) console.warn(`[PanoramaViewer] load error (${msg.code ?? 'unknown'}): ${msg.message}`);
        setViewerLoading(false);
        setViewerError(msg.message || 'Unable to load panorama in 360° viewer.');
      } else if (msg.type === 'retrying') {
        setViewerError(null);
        setViewerLoading(true);
      } else if (msg.type === 'needNativeGyro') {
        startNativeGyro();
      } else if (msg.type === 'gyroState') {
        setGyroActive(Boolean(msg.active));
      }
    } catch {
      // Ignore malformed messages
    }
  };

  const handleToggleTinyPlanet = () => {
    const next = !tinyPlanetMode;
    setTinyPlanetMode(next);
    webViewRef.current?.injectJavaScript(
      `window.__setTinyPlanet && window.__setTinyPlanet(${next ? 'true' : 'false'}); true;`
    );
  };

  const handleToggleGyro = () => {
    const next = !gyroActive;
    if (!next) {
      stopNativeGyro();
      setGyroActive(false);
      webViewRef.current?.injectJavaScript('window.__setGyro && window.__setGyro(false); true;');
    } else {
      setGyroActive(true);
      webViewRef.current?.injectJavaScript('window.__setGyro && window.__setGyro(true); true;');
    }
  };

  const handleToggleAutoRotate = () => {
    const next = !autoRotate;
    setAutoRotate(next);
    webViewRef.current?.injectJavaScript(
      `window.__setAutoRotate && window.__setAutoRotate(${next ? 'true' : 'false'}); true;`
    );
  };

  const handleResetView = () => {
    webViewRef.current?.injectJavaScript('window.__resetView && window.__resetView(); true;');
  };

  // Download / Share always use the full-resolution original (never the viewer preview copy).
  const handleSaveToPhone = async () => {
    if (!item || busyAction) return;
    setBusyAction('save');
    try {
      await saveToPhoneGallery(await localFileUri());
    } catch (err) {
      Alert.alert('Save Failed', err instanceof Error ? err.message : 'Unable to save the panorama.');
    } finally {
      setBusyAction(null);
    }
  };

  const shareInput = useMemo<SharePanoramaInput | null>(() => {
    if (!item) return null;
    return {
      jobId: item.job_id,
      title: galleryEntry?.title ?? (item.is_full_360 === false ? 'Wide Panorama' : '360° Room'),
      haov: item.haov,
      vaov: item.vaov,
      getLocalFileUri: localFileUri,
    };
  }, [item, galleryEntry?.title, localFileUri]);

  const handleShare = () => {
    if (!item || busyAction) return;
    setShareSheetOpen(true);
  };

  const handleDelete = () => {
    if (!galleryEntry || !onDelete) return;
    const id = galleryEntry.id;
    confirmDeletePanorama(() => onDelete(id));
  };

  if (!item) return null;

  const isHugin = item.engine === 'hugin';

  return (
    <Modal
      visible={visible}
      animationType="fade"
      presentationStyle="fullScreen"
      statusBarTranslucent
      onRequestClose={onClose}
    >
      <View style={styles.container}>
        {html ? (
          <WebView<object>
            key={`${item.job_id}:${reloadNonce}`}
            ref={webViewRef}
            source={{ html, baseUrl: 'https://localhost/' }}
            style={styles.webview}
            originWhitelist={['*']}
            javaScriptEnabled
            domStorageEnabled
            allowFileAccess
            mixedContentMode="always"
            bounces={false}
            scrollEnabled={false}
            overScrollMode="never"
            onMessage={handleWebViewMessage}
            onError={() => {
              setViewerLoading(false);
              setViewerError('WebView failed to initialize 360° viewer.');
            }}
          />
        ) : (
          <View style={styles.webview} />
        )}

        {viewerLoading ? (
          <View style={styles.centerOverlay} pointerEvents="none">
            <ActivityIndicator size="large" color={colors.accent} />
            <Text style={styles.loadingText}>
              {resolvedImageUrl ? 'Loading 360° Panorama…' : 'Downloading your 360°…'}
            </Text>
          </View>
        ) : null}

        {viewerError ? (
          <View style={styles.centerOverlay}>
            <Ionicons name="warning-outline" size={32} color={colors.danger} />
            <Text style={styles.errorTitle}>360° Render Error</Text>
            <Text style={styles.errorCopy}>{viewerError}</Text>
            <View style={styles.errorActions}>
              <Pressable
                onPress={handleRetry}
                style={styles.errorBtn}
                accessibilityLabel="Retry loading the panorama"
              >
                <Text style={styles.errorBtnText}>Retry</Text>
              </Pressable>
              <Pressable onPress={onClose} style={[styles.errorBtn, styles.errorBtnSecondary]}>
                <Text style={[styles.errorBtnText, styles.errorBtnTextSecondary]}>Back to Studio</Text>
              </Pressable>
            </View>
          </View>
        ) : null}

        {/* Floating Top HUD */}
        <View
          style={[styles.topHud, { paddingTop: Math.max(insets.top, 12) + 6 }]}
          pointerEvents="box-none"
        >
          <Pressable
            onPress={onClose}
            style={styles.hudIconBtn}
            accessibilityLabel="Close 360 viewer"
          >
            <Ionicons name="arrow-back" size={20} color={colors.textPrimary} />
          </Pressable>

          <View style={styles.telemetryCluster}>
            {/* The quality badge never shrinks; the pixel-size badge is the one that gives way. */}
            <View style={[styles.badge, styles.badgeFixed]}>
              <View style={[styles.badgeDot, { backgroundColor: isHugin ? colors.ok : colors.warn }]} />
              <Text style={styles.badgeText} numberOfLines={1}>
                {qualityLabelForWidth(item.width)} {item.is_full_360 === false ? 'Wide' : '360°'}
              </Text>
            </View>

            {item.width && item.height && !compactHud ? (
              <View style={[styles.badge, styles.badgeShrinkable]}>
                <Text style={styles.badgeMono} numberOfLines={1} ellipsizeMode="clip">
                  {item.width}×{item.height}
                </Text>
              </View>
            ) : null}
          </View>

          <View style={styles.hudRightControls}>
            <Pressable
              onPress={handleToggleGyro}
              style={[
                compactHud ? styles.hudIconBtn : styles.hudPillBtn,
                gyroActive && styles.hudPillActive,
              ]}
              accessibilityLabel="Toggle motion look-around"
              accessibilityState={{ selected: gyroActive }}
            >
              <Ionicons
                name="compass-outline"
                size={17}
                color={gyroActive ? colors.accentInk : colors.textPrimary}
              />
              {compactHud ? null : (
                <Text
                  style={[styles.hudPillText, gyroActive && styles.hudPillTextActive]}
                  numberOfLines={1}
                >
                  Motion
                </Text>
              )}
            </Pressable>

            <Pressable
              onPress={handleToggleAutoRotate}
              style={[styles.hudIconBtn, autoRotate && styles.hudIconBtnActive]}
              accessibilityLabel="Toggle auto-rotate"
              accessibilityState={{ selected: autoRotate }}
            >
              <Ionicons
                name={autoRotate ? 'pause' : 'play'}
                size={16}
                color={autoRotate ? colors.accentInk : colors.textPrimary}
              />
            </Pressable>

            <Pressable
              onPress={handleResetView}
              style={styles.hudIconBtn}
              accessibilityLabel="Reset 360 view"
            >
              <Ionicons name="refresh" size={17} color={colors.textPrimary} />
            </Pressable>
          </View>
        </View>

        {/* Header actions: save to phone gallery, share, delete from in-app gallery */}
        <View
          style={[styles.actionHud, { top: Math.max(insets.top, 12) + 56 }]}
          pointerEvents="box-none"
        >
          <Pressable
            onPress={handleSaveToPhone}
            disabled={busyAction !== null}
            style={styles.hudIconBtn}
            accessibilityLabel="Save to phone gallery"
          >
            {busyAction === 'save' ? (
              <ActivityIndicator size="small" color={colors.textPrimary} />
            ) : (
              <Ionicons name="download-outline" size={18} color={colors.textPrimary} />
            )}
          </Pressable>
          <Pressable
            onPress={handleShare}
            disabled={busyAction !== null}
            style={styles.hudIconBtn}
            accessibilityLabel="Share panorama"
          >
            <Ionicons name="share-social-outline" size={18} color={colors.textPrimary} />
          </Pressable>
          {galleryEntry && onDelete ? (
            <Pressable onPress={handleDelete} style={styles.hudIconBtn} accessibilityLabel="Delete panorama">
              <Ionicons name="trash-outline" size={18} color={colors.danger} />
            </Pressable>
          ) : null}
        </View>

        {/* Floating Bottom Projection Mode & Export Bar */}
        <View
          style={[styles.bottomHud, { paddingBottom: Math.max(insets.bottom, 14) + 6 }]}
          pointerEvents="box-none"
        >
          <View style={styles.projectionRow}>
            <Pressable
              onPress={handleToggleTinyPlanet}
              style={[styles.planetToggleBtn, tinyPlanetMode && styles.planetToggleBtnActive]}
              accessibilityLabel={
                tinyPlanetMode ? 'Switch to Normal 360 sphere view' : 'Switch to Tiny Planet projection'
              }
              accessibilityState={{ selected: tinyPlanetMode }}
            >
              <Ionicons
                name={tinyPlanetMode ? 'globe-outline' : 'planet-outline'}
                size={17}
                color={tinyPlanetMode ? colors.accentInk : colors.textPrimary}
              />
              <Text
                style={[
                  styles.planetToggleText,
                  tinyPlanetMode && styles.planetToggleTextActive,
                ]}
              >
                {tinyPlanetMode ? 'Normal 360°' : 'Tiny Planet'}
              </Text>
            </Pressable>
          </View>

        </View>

        <ShareSheetModal
          visible={shareSheetOpen}
          input={shareInput}
          onClose={() => setShareSheetOpen(false)}
        />
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  webview: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  centerOverlay: {
    ...StyleSheet.absoluteFill,
    backgroundColor: colors.overlay,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 28,
    gap: 12,
  },
  loadingText: {
    color: colors.textSecondary,
    fontSize: 14,
    fontWeight: '500',
  },
  errorTitle: {
    color: colors.textPrimary,
    fontSize: 17,
    fontWeight: '700',
  },
  errorCopy: {
    color: colors.textSecondary,
    fontSize: 13.5,
    textAlign: 'center',
    lineHeight: 20,
  },
  errorBtn: {
    marginTop: 6,
    paddingHorizontal: 18,
    paddingVertical: 11,
    borderRadius: radii.md,
    backgroundColor: colors.accent,
  },
  errorBtnText: {
    color: colors.accentInk,
    fontSize: 14,
    fontWeight: '700',
  },
  errorActions: {
    flexDirection: 'row',
    gap: 10,
  },
  errorBtnSecondary: {
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
  },
  errorBtnTextSecondary: {
    color: colors.textPrimary,
  },
  topHud: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 14,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  actionHud: {
    position: 'absolute',
    right: 14,
    flexDirection: 'row',
    gap: 8,
  },
  hudIconBtn: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  hudIconBtnActive: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  telemetryCluster: {
    flex: 1,
    minWidth: 0,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    overflow: 'hidden',
  },
  badgeFixed: {
    flexShrink: 0,
  },
  badgeShrinkable: {
    flexShrink: 1,
    minWidth: 0,
  },
  badge: {
    height: 30,
    paddingHorizontal: 10,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  badgeDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  badgeText: {
    fontSize: 11.5,
    fontWeight: '600',
    color: colors.textPrimary,
  },
  badgeMono: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  hudRightControls: {
    flexShrink: 0,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  hudPillBtn: {
    height: 38,
    paddingHorizontal: 12,
    borderRadius: 19,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  hudPillActive: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  hudPillText: {
    color: colors.textPrimary,
    fontSize: 12.5,
    fontWeight: '600',
  },
  hudPillTextActive: {
    color: colors.accentInk,
  },
  bottomHud: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 16,
    gap: 10,
  },
  projectionRow: {
    flexDirection: 'row',
    justifyContent: 'center',
  },
  planetToggleBtn: {
    height: 40,
    paddingHorizontal: 16,
    borderRadius: 20,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  planetToggleBtnActive: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  planetToggleText: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '700',
  },
  planetToggleTextActive: {
    color: colors.accentInk,
  },
  exportRow: {
    flexDirection: 'row',
    gap: 10,
  },
  saveBtn: {
    flex: 1,
    height: 48,
    borderRadius: radii.sm,
    backgroundColor: colors.accent,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  saveBtnDone: {
    backgroundColor: colors.ok,
  },
  saveBtnText: {
    color: colors.accentInk,
    fontSize: 14,
    fontWeight: '700',
  },
  shareBtn: {
    height: 48,
    paddingHorizontal: 18,
    borderRadius: radii.sm,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  shareBtnText: {
    color: colors.textPrimary,
    fontSize: 14.5,
    fontWeight: '600',
  },
});
