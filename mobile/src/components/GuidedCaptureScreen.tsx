import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  type LayoutChangeEvent,
  Modal,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { CameraView, type FocusMode, useCameraPermissions } from 'expo-camera';
import { File } from 'expo-file-system';
import * as Haptics from 'expo-haptics';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import {
  Accelerometer,
  type AccelerometerMeasurement,
  DeviceMotion,
  type DeviceMotionMeasurement,
} from 'expo-sensors';
import { decode as decodeJpeg } from 'jpeg-js';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Svg, { Line, Polygon } from 'react-native-svg';
import { CircularProgressRing } from './CircularProgressRing';
import { PostureGuideModal } from './PostureGuideModal';
import { prewarmCloudStudio } from '../services/api';
import { colors, monoFont, radii } from '../theme';
import { SPHERE_LAYOUTS, ultraWideHfovFromExif } from '../constants/sphereTargets';
import type {
  CaptureLens,
  SelectedFrame,
  SphereTarget,
  StitchProgress,
} from '../types';
import {
  angularDistanceDeg,
  attenuateRollAtHighPitch,
  type CameraBasis,
  computeTargetGuidance,
  evaluateImageSharpness,
  evaluateTargetAlignment,
  getAdjacentRowTargets,
  getCameraBasis,
  type GuidanceDelta,
  isFrameTooCloseToCaptured,
  isTargetStrictlyInsideBox,
  LINEAR_SHAKE_THRESHOLD_G,
  type ProjectedTarget,
  projectTargetToScreen,
  safeFinite,
  type SharpnessEvaluation,
  TARGET_APPROACH_THRESHOLD_DEG,
  TARGET_DWELL_MS,
  TARGET_LOCK_THRESHOLD_DEG,
  TARGET_POLE_STABILITY_DEG_PER_SEC,
  TARGET_STABILITY_DEG_PER_SEC,
  type TargetAlignmentState,
  type Vec3,
  wrapAngleDeg,
} from '../utils/sphereMath';

interface GuidedCaptureScreenProps {
  isActive?: boolean;
  serverUrl: string;
  frames: SelectedFrame[];
  stitchProgress: StitchProgress | null;
  stitchError: string | null;
  onCaptureFrame: (frame: SelectedFrame) => void;
  onResetCapture: () => void;
  onOpenServerSettings: () => void;
  onStitch: () => void;
  /**
   * Whether this capture session has already auto-submitted. Owned by App so it survives this
   * screen unmounting while the Processing screen is shown (a local ref reset on remount and
   * re-fired the stitch after every "Cancel Processing").
   */
  autoSubmitted: boolean;
  onAutoSubmit: () => void;
  /** Capture lens; '0.5x' uses the 16-target ultra-wide layout. */
  lens: CaptureLens;
  /** Switch lens. Only offered before the first frame (the target layout changes with it). */
  onChangeLens: (lens: CaptureLens) => void;
  onCancelStitch: () => void;
  onDismissError: () => void;
  onExit: () => void;
}

const DEFAULT_BASIS = getCameraBasis(0, Math.PI / 2, 0);
const RAD_TO_DEG = 180 / Math.PI;

function formatElapsed(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

async function verifyCapturedSharpness(photoUri: string): Promise<SharpnessEvaluation> {
  const rendered = await ImageManipulator.manipulate(photoUri, {
    maxWidth: 640,
    maxHeight: 640,
  })
    .resize({ width: 200 })
    .renderAsync();

  let tempUri: string | null = null;
  try {
    const saved = await rendered.saveAsync({
      compress: 0.92,
      format: SaveFormat.JPEG,
    });
    tempUri = saved.uri;
    const jpegBytes = await new File(saved.uri).bytes();
    const decoded = decodeJpeg(jpegBytes, {
      useTArray: true,
      formatAsRGBA: true,
    });

    const cropW = Math.min(160, decoded.width);
    const cropH = Math.min(160, decoded.height);
    const startX = Math.floor((decoded.width - cropW) / 2);
    const startY = Math.floor((decoded.height - cropH) / 2);
    const patch = new Uint8Array(cropW * cropH * 4);
    for (let y = 0; y < cropH; y++) {
      const srcOffset = ((startY + y) * decoded.width + startX) * 4;
      patch.set(decoded.data.subarray(srcOffset, srcOffset + cropW * 4), y * cropW * 4);
    }
    return evaluateImageSharpness(patch, cropW, cropH);
  } finally {
    rendered.release();
    if (tempUri) {
      try {
        new File(tempUri).delete();
      } catch {
        // Ignore temporary crop cleanup failures
      }
    }
  }
}

interface CaptureErrorBoundaryState {
  hasError: boolean;
}

class CaptureErrorBoundary extends React.Component<
  { onExit: () => void; children: React.ReactNode },
  CaptureErrorBoundaryState
> {
  state: CaptureErrorBoundaryState = { hasError: false };

  static getDerivedStateFromError(): CaptureErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: unknown): void {
    console.error('GuidedCaptureScreen crashed:', error);
  }

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <View style={styles.permissionRoot}>
          <View style={styles.permissionPanel}>
            <Ionicons name="warning-outline" size={28} color={colors.accent} />
            <Text style={styles.permissionTitle}>Camera Capture Interrupted</Text>
            <Pressable
              onPress={() => this.setState({ hasError: false })}
              style={({ pressed }) => [styles.permissionBtn, pressed && styles.pressed]}
            >
              <Text style={styles.permissionBtnText}>Retry Camera</Text>
            </Pressable>
            <Pressable
              onPress={this.props.onExit}
              style={({ pressed }) => [styles.permissionSecondary, pressed && styles.pressed]}
            >
              <Text style={styles.permissionSecondaryText}>Back to Home</Text>
            </Pressable>
          </View>
        </View>
      );
    }
    return this.props.children;
  }
}

export function GuidedCaptureScreen(props: GuidedCaptureScreenProps) {
  return (
    <CaptureErrorBoundary onExit={props.onExit}>
      <GuidedCaptureScreenInner {...props} />
    </CaptureErrorBoundary>
  );
}

function GuidedCaptureScreenInner({
  isActive = true,
  serverUrl,
  frames,
  stitchProgress,
  stitchError,
  onCaptureFrame,
  onResetCapture,
  onOpenServerSettings,
  onStitch,
  autoSubmitted,
  onAutoSubmit,
  lens,
  onChangeLens,
  onCancelStitch,
  onDismissError,
  onExit,
}: GuidedCaptureScreenProps) {
  const insets = useSafeAreaInsets();
  const [permission, requestPermission] = useCameraPermissions();
  const cameraRef = useRef<CameraView | null>(null);

  // Target layout + preview FOV for the selected lens. Read through a ref inside the sensor loop.
  const layout = SPHERE_LAYOUTS[lens];
  const layoutRef = useRef(layout);
  layoutRef.current = layout;
  const lensRef = useRef(lens);
  lensRef.current = lens;
  // iOS: physical ultra-wide via expo-camera `selectedLens`. Android: expo-camera clamps zoom to
  // >= 1x and has no lens selection, so 0.5x is offered only where an ultra-wide is reachable.
  const [ultraWideLensId, setUltraWideLensId] = useState<string | null>(null);
  const ultraWideAvailable = Platform.OS === 'ios' && ultraWideLensId !== null;

  const [cameraReady, setCameraReady] = useState(false);
  const [motionSensorAvailable, setMotionSensorAvailable] = useState<boolean | null>(null);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [shutterFlash, setShutterFlash] = useState(false);
  const [guideVisible, setGuideVisible] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [focusMode, setFocusMode] = useState<FocusMode>('off');
  const [cameraZoom, setCameraZoom] = useState(0);
  const [isHoldingStable, setIsHoldingStable] = useState(false);
  const [steadyBanner, setSteadyBanner] = useState<'steady' | 'refocusing' | 'outside_box' | null>(null);

  const [referenceLocked, setReferenceLocked] = useState(false);
  const [projectedTargets, setProjectedTargets] = useState<ProjectedTarget[]>([]);
  const [nearestUncaptured, setNearestUncaptured] = useState<ProjectedTarget | null>(null);
  const [guidanceDelta, setGuidanceDelta] = useState<GuidanceDelta | null>(null);
  const [holdProgress, setHoldProgress] = useState(0);
  const [pitchDeg, setPitchDeg] = useState(0);
  const [rollDeg, setRollDeg] = useState(0);
  const [alignmentState, setAlignmentState] = useState<TargetAlignmentState | null>(null);

  const refYawRef = useRef<number>(0);
  const referenceLockedRef = useRef<boolean>(false);
  const latestBasisRef = useRef<CameraBasis>(DEFAULT_BASIS);
  const latestWorldYawRef = useRef<number>(0);
  const latestPitchRef = useRef<number>(0);
  const latestRollRef = useRef<number>(0);
  const alignmentStateRef = useRef<TargetAlignmentState | null>(null);
  const prevForwardRef = useRef<Vec3 | null>(null);
  const prevMotionTsRef = useRef<number | null>(null);
  const angularVelRef = useRef<number>(0);
  const linearShakeRef = useRef<number>(0);
  const activeTargetIndexRef = useRef<number>(0);
  const consecutiveBlurRetriesRef = useRef<Record<string, number>>({});
  const prewarmedEntryRef = useRef<boolean>(false);
  const prewarmedHalfwayRef = useRef<boolean>(false);
  const steadyWarningUntilRef = useRef<number>(0);
  const refocusBannerUntilRef = useRef<number>(0);
  const steadyBannerRef = useRef<'steady' | 'refocusing' | 'outside_box' | null>(null);
  const guideVisibleRef = useRef<boolean>(false);
  const viewportRef = useRef(viewport);
  const framesRef = useRef<SelectedFrame[]>(frames);
  const capturedIdsRef = useRef<Set<string>>(new Set());
  const cameraReadyRef = useRef(false);
  const stitchActiveRef = useRef(false);
  const isCapturingRef = useRef(false);
  const holdTargetIdRef = useRef<string | null>(null);
  const holdAccumulatedMsRef = useRef<number>(0);
  const holdLastTickMsRef = useRef<number | null>(null);
  const holdDriftStartMsRef = useRef<number | null>(null);
  const stillSinceMsRef = useRef<number | null>(null);
  const cooldownUntilRef = useRef<number>(0);
  const flashTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const focusPulseTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const refocusBannerTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const capturedTargetIds = useMemo(() => {
    const ids = new Set<string>();
    for (const f of frames) {
      if (f.targetId) ids.add(f.targetId);
    }
    return ids;
  }, [frames]);

  useEffect(() => {
    framesRef.current = frames;
    capturedIdsRef.current = capturedTargetIds;
  }, [capturedTargetIds, frames]);

  useEffect(() => {
    if (isActive && !prewarmedEntryRef.current) {
      prewarmedEntryRef.current = true;
      void prewarmCloudStudio(true);
    }
    if (!isActive) {
      prewarmedEntryRef.current = false;
    }
  }, [isActive]);

  useEffect(() => {
    if (capturedTargetIds.size < 15) {
      prewarmedHalfwayRef.current = false;
    } else if (isActive && capturedTargetIds.size >= 15 && !prewarmedHalfwayRef.current) {
      prewarmedHalfwayRef.current = true;
      void prewarmCloudStudio(true);
    }
  }, [capturedTargetIds.size, isActive]);

  // Auto-submit at most once per capture session (flag lives in App; only Reset / a new
  // session clears it). After "Cancel Processing" the manual Create button is used instead.
  useEffect(() => {
    if (
      capturedTargetIds.size < layout.targets.length ||
      autoSubmitted ||
      !isActive ||
      stitchProgress !== null ||
      stitchError
    ) {
      return;
    }
    const t = setTimeout(onAutoSubmit, 220);
    return () => clearTimeout(t);
  }, [autoSubmitted, capturedTargetIds.size, isActive, layout.targets.length, onAutoSubmit, stitchError, stitchProgress]);

  useEffect(() => {
    viewportRef.current = viewport;
  }, [viewport]);

  useEffect(() => {
    cameraReadyRef.current = cameraReady;
  }, [cameraReady]);

  useEffect(() => {
    stitchActiveRef.current = stitchProgress !== null;
  }, [stitchProgress]);

  useEffect(() => {
    guideVisibleRef.current = guideVisible || menuOpen || !isActive;
  }, [guideVisible, isActive, menuOpen]);

  useEffect(() => {
    const stale =
      projectedTargets.length === 0 || projectedTargets.length !== layout.targets.length ||
      !layout.targets.some((t) => t.id === projectedTargets[0]?.target.id);
    if (viewport.width > 0 && viewport.height > 0 && stale) {
      const initialProjected = layout.targets.map((target) =>
        projectTargetToScreen(
          target, DEFAULT_BASIS, 0, viewport.width, viewport.height, layout.previewHfovDeg, layout.previewVfovDeg
        )
      );
      setProjectedTargets(initialProjected);
      const firstSeq = layout.sequence[0];
      const firstProjected = firstSeq
        ? initialProjected.find((item) => item.target.id === firstSeq.id)
        : null;
      setNearestUncaptured(firstProjected ?? initialProjected[0] ?? null);
    }
  }, [layout, projectedTargets, viewport.height, viewport.width]);

  useEffect(() => {
    return () => {
      if (flashTimerRef.current) clearTimeout(flashTimerRef.current);
      if (focusPulseTimerRef.current) clearTimeout(focusPulseTimerRef.current);
      if (refocusBannerTimerRef.current) clearTimeout(refocusBannerTimerRef.current);
    };
  }, []);

  const setSteadyBannerSafe = useCallback(
    (next: 'steady' | 'refocusing' | 'outside_box' | null) => {
      if (steadyBannerRef.current === next) return;
      steadyBannerRef.current = next;
      setSteadyBanner(next);
    },
    []
  );

  const clearFocusPulseTimer = useCallback(() => {
    if (focusPulseTimerRef.current) {
      clearTimeout(focusPulseTimerRef.current);
      focusPulseTimerRef.current = null;
    }
    setCameraZoom(0);
  }, []);

  const triggerRefocusPulse = useCallback(() => {
    clearFocusPulseTimer();
    const camWithFocus = cameraRef.current as
      | (CameraView & { focus?: (point: { x: number; y: number }) => Promise<void> | void })
      | null;
    if (typeof camWithFocus?.focus === 'function') {
      try {
        void camWithFocus.focus({ x: 0.5, y: 0.5 });
      } catch {
        // Ignore if native focus point is unsupported on device
      }
    }
    // Micro-zoom + autofocus cycle resets Android CameraX ROI metering before focus lock
    setFocusMode('off');
    setCameraZoom(0.001);
    focusPulseTimerRef.current = setTimeout(() => {
      focusPulseTimerRef.current = null;
      setCameraZoom(0);
      setFocusMode('on');
    }, 120);
  }, [clearFocusPulseTimer]);

  const showRefocusBanner = useCallback(() => {
    if (refocusBannerTimerRef.current) clearTimeout(refocusBannerTimerRef.current);
    refocusBannerUntilRef.current = Date.now() + 1500;
    setSteadyBannerSafe('refocusing');
    refocusBannerTimerRef.current = setTimeout(() => {
      refocusBannerTimerRef.current = null;
      if (steadyBannerRef.current === 'refocusing') {
        setSteadyBannerSafe(
          Date.now() < steadyWarningUntilRef.current ? 'steady' : null
        );
      }
    }, 1500);
  }, [setSteadyBannerSafe]);

  const showOutsideBoxBanner = useCallback(() => {
    if (refocusBannerTimerRef.current) clearTimeout(refocusBannerTimerRef.current);
    refocusBannerUntilRef.current = Date.now() + 1200;
    setSteadyBannerSafe('outside_box');
    refocusBannerTimerRef.current = setTimeout(() => {
      refocusBannerTimerRef.current = null;
      if (steadyBannerRef.current === 'outside_box') {
        setSteadyBannerSafe(null);
      }
    }, 1200);
  }, [setSteadyBannerSafe]);

  const lockReferenceYaw = useCallback((yawRad?: number) => {
    refYawRef.current = yawRad ?? latestWorldYawRef.current;
    referenceLockedRef.current = true;
    setReferenceLocked(true);
  }, []);

  const snapPhoto = useCallback(
    async (target?: SphereTarget) => {
      if (
        !isActive ||
        isCapturingRef.current ||
        !cameraRef.current ||
        !cameraReadyRef.current ||
        stitchActiveRef.current
      ) {
        return;
      }

      isCapturingRef.current = true;
      holdTargetIdRef.current = null;
      holdAccumulatedMsRef.current = 0;
      holdLastTickMsRef.current = null;
      holdDriftStartMsRef.current = null;
      setHoldProgress(0);

      if (!referenceLockedRef.current) {
        lockReferenceYaw(latestWorldYawRef.current);
      }

      // Mandatory pre-shutter 3D great-circle bounds check: never allow capture if drifted outside cone
      if (
        !target ||
        !isTargetStrictlyInsideBox(
          target,
          latestBasisRef.current,
          refYawRef.current
        )
      ) {
        isCapturingRef.current = false;
        setIsHoldingStable(false);
        clearFocusPulseTimer();
        setFocusMode('off');
        cooldownUntilRef.current = Date.now() + 350;
        Haptics.notificationAsync(Haptics.NotificationFeedbackType.Warning).catch(() => {});
        showOutsideBoxBanner();
        return;
      }

      const relYaw = wrapAngleDeg((latestWorldYawRef.current - refYawRef.current) * RAD_TO_DEG);
      const livePitch = Math.round(latestPitchRef.current * 10) / 10;
      const isPolar = Math.abs(target.pitchDeg) >= 70;

      // Minimum spherical separation guard: prevent duplicate overlapping captures
      if (
        isFrameTooCloseToCaptured(
          relYaw,
          livePitch,
          framesRef.current,
          isPolar,
          target.id
        )
      ) {
        isCapturingRef.current = false;
        setIsHoldingStable(false);
        cooldownUntilRef.current = Date.now() + 650;
        return;
      }

      Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium).catch(() => {});

      setShutterFlash(true);
      if (flashTimerRef.current) clearTimeout(flashTimerRef.current);
      flashTimerRef.current = setTimeout(() => setShutterFlash(false), 110);

      let shouldUnlockFocus = true;
      const targetKey = target.id;
      let captureTimeoutId: ReturnType<typeof setTimeout> | null = null;
      try {
        const photo = await Promise.race([
          cameraRef.current.takePictureAsync({
            quality: 0.92,
            exif: true,
            skipProcessing: true,
          }),
          new Promise<null>((resolve) => {
            captureTimeoutId = setTimeout(() => resolve(null), 1500);
          }),
        ]);
        if (captureTimeoutId) {
          clearTimeout(captureTimeoutId);
          captureTimeoutId = null;
        }
        if (photo?.uri) {
          // Re-verify 3D cone bounds after shutter latency before accepting frame
          if (
            !isTargetStrictlyInsideBox(
              target,
              latestBasisRef.current,
              refYawRef.current
            )
          ) {
            try {
              new File(photo.uri).delete();
            } catch {
              // Ignore temp deletion error
            }
            Haptics.notificationAsync(Haptics.NotificationFeedbackType.Warning).catch(() => {});
            showOutsideBoxBanner();
            return;
          }

          let sharpness: SharpnessEvaluation | null = null;
          try {
            sharpness = await verifyCapturedSharpness(photo.uri);
          } catch {
            sharpness = null;
          }

          if (sharpness && !sharpness.isSharp) {
            const retries = (consecutiveBlurRetriesRef.current[targetKey] ?? 0) + 1;
            consecutiveBlurRetriesRef.current[targetKey] = retries;
            if (retries <= 2) {
              try {
                new File(photo.uri).delete();
              } catch {
                // Ignore temp deletion error
              }
              shouldUnlockFocus = false;
              Haptics.notificationAsync(Haptics.NotificationFeedbackType.Warning).catch(() => {});
              holdTargetIdRef.current = null;
              holdAccumulatedMsRef.current = 0;
              holdLastTickMsRef.current = null;
              holdDriftStartMsRef.current = null;
              setHoldProgress(0);
              setIsHoldingStable(false);
              cooldownUntilRef.current = Date.now() + 750;
              showRefocusBanner();
              triggerRefocusPulse();
              return;
            }
          }

          consecutiveBlurRetriesRef.current[targetKey] = 0;
          const postRelYaw = wrapAngleDeg((latestWorldYawRef.current - refYawRef.current) * RAD_TO_DEG);
          const postLivePitch = Math.round(latestPitchRef.current * 10) / 10;
          // At extreme zenith/nadir poles (|pitch| >= 85°), sensor roll degenerates with yaw; keep 0°
          const postLiveRoll =
            Math.abs(postLivePitch) >= 85 ? 0 : Math.round(latestRollRef.current * 10) / 10;
          const fileName = `sphere_${target.id}.jpg`;
          onCaptureFrame({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
            uri: photo.uri,
            fileName,
            mimeType: 'image/jpeg',
            width: photo.width,
            height: photo.height,
            source: 'camera',
            targetId: target.id,
            angles: {
              yaw: Math.round(postRelYaw * 10) / 10,
              pitch: postLivePitch,
              roll: postLiveRoll,
              targetId: target.id,
            },
            // The server's FOV is locked during alignment, so ultra-wide frames carry their own.
            hfovDeg:
              lensRef.current === '0.5x'
                ? ultraWideHfovFromExif(
                    photo.exif as Record<string, unknown> | undefined,
                    (photo.height ?? 1) >= (photo.width ?? 0)
                  )
                : undefined,
          });
        }
      } catch {
        // Keep capture loop resilient if a frame fails transiently
      } finally {
        if (captureTimeoutId) {
          clearTimeout(captureTimeoutId);
        }
        if (shouldUnlockFocus) {
          cooldownUntilRef.current = Date.now() + 450;
          clearFocusPulseTimer();
          setFocusMode('off');
        }
        isCapturingRef.current = false;
        setIsHoldingStable(false);
      }
    },
    [
      clearFocusPulseTimer,
      isActive,
      lockReferenceYaw,
      onCaptureFrame,
      showOutsideBoxBanner,
      showRefocusBanner,
      triggerRefocusPulse,
    ]
  );

  const snapPhotoRef = useRef(snapPhoto);
  useEffect(() => {
    snapPhotoRef.current = snapPhoto;
  }, [snapPhoto]);

  const triggerRefocusPulseRef = useRef(triggerRefocusPulse);
  useEffect(() => {
    triggerRefocusPulseRef.current = triggerRefocusPulse;
  }, [triggerRefocusPulse]);

  const clearFocusPulseTimerRef = useRef(clearFocusPulseTimer);
  useEffect(() => {
    clearFocusPulseTimerRef.current = clearFocusPulseTimer;
  }, [clearFocusPulseTimer]);

  useEffect(() => {
    if (!isActive || !permission?.granted) return;

    let active = true;
    let subscription: { remove: () => void } | null = null;
    let accelSubscription: { remove: () => void } | null = null;

    (async () => {
      try {
        const [available, accelAvailable] = await Promise.all([
          DeviceMotion.isAvailableAsync(),
          Accelerometer.isAvailableAsync().catch(() => false),
        ]);
        if (!active) return;
        setMotionSensorAvailable(available);
        if (!available) return;

        if (accelAvailable) {
          Accelerometer.setUpdateInterval(32);
          accelSubscription = Accelerometer.addListener((accel: AccelerometerMeasurement) => {
            const mag = Math.hypot(accel.x, accel.y, accel.z);
            const instantShake = Math.abs(mag - 1.0);
            const smoothed = linearShakeRef.current * 0.45 + instantShake * 0.55;
            linearShakeRef.current = Math.max(instantShake * 0.85, smoothed);
          });
        } else {
          linearShakeRef.current = 0;
        }

        DeviceMotion.setUpdateInterval(16);
        subscription = DeviceMotion.addListener((data: DeviceMotionMeasurement) => {
          try {
          if (!data.rotation) return;
          // Anchor directly to Android hardware-fused TYPE_ROTATION_VECTOR attitude (alpha, beta, gamma)
          const basis = getCameraBasis(
            data.rotation.alpha,
            data.rotation.beta,
            data.rotation.gamma
          );
          const now = Date.now();
          if (prevForwardRef.current && prevMotionTsRef.current !== null) {
            const dtSec = Math.max(0.008, (now - prevMotionTsRef.current) / 1000);
            const stepDeg = angularDistanceDeg(prevForwardRef.current, basis.forward);
            const instantVel = stepDeg / dtSec;
            angularVelRef.current = angularVelRef.current * 0.65 + instantVel * 0.35;
          }
          prevForwardRef.current = basis.forward;
          prevMotionTsRef.current = now;

          latestBasisRef.current = basis;
          latestWorldYawRef.current = basis.worldYawRad;
          latestPitchRef.current = basis.pitchDeg;
          latestRollRef.current = basis.rollDeg;
          setPitchDeg(basis.pitchDeg);
          setRollDeg(basis.rollDeg);

          if (!referenceLockedRef.current) {
            refYawRef.current = basis.worldYawRad;
          }

          const effectiveRefYaw = refYawRef.current;

          const { width, height } = viewportRef.current;
          if (width <= 0 || height <= 0) return;

          const lay = layoutRef.current;
          const projected = lay.targets.map((target) =>
            projectTargetToScreen(target, basis, effectiveRefYaw, width, height, lay.previewHfovDeg, lay.previewVfovDeg)
          );
          setProjectedTargets(projected);

          // Deterministically advance activeTargetIndex through the layout's capture sequence
          const captured = capturedIdsRef.current;
          const nextIdx = lay.sequence.findIndex((t) => !captured.has(t.id));
          if (nextIdx >= 0) {
            activeTargetIndexRef.current = nextIdx;
          }
          const activeTarget = nextIdx >= 0 ? lay.sequence[nextIdx] : null;
          const closest = activeTarget
            ? projected.find((item) => item.target.id === activeTarget.id) ?? null
            : null;
          setNearestUncaptured(closest);

          const align = closest
            ? evaluateTargetAlignment(
                closest.target,
                basis,
                effectiveRefYaw,
                angularVelRef.current
              )
            : null;
          alignmentStateRef.current = align;
          setAlignmentState(align);

          const isLinearSteady = linearShakeRef.current <= LINEAR_SHAKE_THRESHOLD_G;
          const isInsideBoxNow = Boolean(
            closest && isTargetStrictlyInsideBox(closest.target, basis, effectiveRefYaw)
          );
          const isAlignedNow = Boolean(closest && align?.is3AxisAligned);
          const wasHolding =
            holdTargetIdRef.current !== null && holdAccumulatedMsRef.current > 0;

          if (
            closest &&
            align &&
            isAlignedNow &&
            !isLinearSteady
          ) {
            setGuidanceDelta({
              yawDeltaDeg: align.yawDiffDeg,
              pitchDeltaDeg: align.pitchDiffDeg,
              text: 'HOLD STEADY',
            });
          } else {
            setGuidanceDelta(
              closest && align
                ? computeTargetGuidance(
                    closest.target,
                    basis,
                    effectiveRefYaw,
                    align
                  )
                : null
            );
          }

          const maxAngularSpeed = align?.isPoleTarget
            ? TARGET_POLE_STABILITY_DEG_PER_SEC
            : TARGET_STABILITY_DEG_PER_SEC;
          const hasMotionSpike =
            !isLinearSteady || angularVelRef.current > maxAngularSpeed;
          if (
            isAlignedNow &&
            hasMotionSpike &&
            !guideVisibleRef.current &&
            !stitchActiveRef.current &&
            !isCapturingRef.current &&
            (wasHolding || !isLinearSteady || angularVelRef.current > maxAngularSpeed)
          ) {
            steadyWarningUntilRef.current = now + 900;
          }

          if (now >= refocusBannerUntilRef.current) {
            if (
              now < steadyWarningUntilRef.current &&
              !guideVisibleRef.current &&
              !stitchActiveRef.current
            ) {
              setSteadyBannerSafe('steady');
            } else {
              setSteadyBannerSafe(null);
            }
          }

          // Require true gyroscope stillness (not just angular alignment) sustained for 350ms
          // before the dwell countdown can start or continue, so sweeping through a target's
          // acceptance cone mid-pan never accumulates hold progress or triggers a blurry capture.
          const isCurrentlyStill = !hasMotionSpike;
          if (isCurrentlyStill) {
            if (stillSinceMsRef.current === null) {
              stillSinceMsRef.current = now;
            }
          } else {
            stillSinceMsRef.current = null;
          }
          const isSteadyLongEnough =
            stillSinceMsRef.current !== null && now - stillSinceMsRef.current >= 350;

          const canAdvanceDwell =
            Boolean(closest) &&
            isInsideBoxNow &&
            isSteadyLongEnough &&
            !guideVisibleRef.current &&
            cameraReadyRef.current &&
            !stitchActiveRef.current &&
            !isCapturingRef.current &&
            now >= cooldownUntilRef.current;

          if (canAdvanceDwell && closest) {
            if (holdTargetIdRef.current !== closest.target.id) {
              holdTargetIdRef.current = closest.target.id;
              holdAccumulatedMsRef.current = 0;
              holdLastTickMsRef.current = now;
              holdDriftStartMsRef.current = null;
              setHoldProgress(0);
              setIsHoldingStable(true);
              triggerRefocusPulseRef.current();
            } else {
              holdDriftStartMsRef.current = null;
              const dt =
                holdLastTickMsRef.current !== null
                  ? Math.min(120, Math.max(0, now - holdLastTickMsRef.current))
                  : 0;
              holdLastTickMsRef.current = now;
              holdAccumulatedMsRef.current += dt;
              if (holdAccumulatedMsRef.current >= 280 && now >= refocusBannerUntilRef.current) {
                steadyWarningUntilRef.current = 0;
                setSteadyBannerSafe(null);
              }
              const progress = Math.min(1, holdAccumulatedMsRef.current / TARGET_DWELL_MS);
              setHoldProgress(progress);
              setIsHoldingStable(true);
              if (progress >= 1) {
                void snapPhotoRef.current(closest.target);
              }
            }
          } else if (
            holdTargetIdRef.current !== null &&
            holdAccumulatedMsRef.current > 0 &&
            !guideVisibleRef.current &&
            !stitchActiveRef.current &&
            !isCapturingRef.current &&
            now >= cooldownUntilRef.current
          ) {
            // Pause briefly on <450ms micro-drifts rather than resetting accumulated progress
            holdLastTickMsRef.current = null;
            if (holdDriftStartMsRef.current === null) {
              holdDriftStartMsRef.current = now;
            } else if (now - holdDriftStartMsRef.current >= 450) {
              holdTargetIdRef.current = null;
              holdAccumulatedMsRef.current = 0;
              holdDriftStartMsRef.current = null;
              setHoldProgress(0);
              setIsHoldingStable(false);
              if (now >= refocusBannerUntilRef.current) {
                clearFocusPulseTimerRef.current();
                setFocusMode('off');
              }
            }
          } else if (
            holdTargetIdRef.current !== null ||
            holdAccumulatedMsRef.current > 0 ||
            holdLastTickMsRef.current !== null ||
            holdDriftStartMsRef.current !== null
          ) {
            holdTargetIdRef.current = null;
            holdAccumulatedMsRef.current = 0;
            holdLastTickMsRef.current = null;
            holdDriftStartMsRef.current = null;
            setHoldProgress(0);
            setIsHoldingStable(false);
            if (!isCapturingRef.current && now >= refocusBannerUntilRef.current) {
              clearFocusPulseTimerRef.current();
              setFocusMode('off');
            }
          }
          } catch {
            // Ignore transient malformed sensor frames
          }
        });
      } catch {
        if (active) setMotionSensorAvailable(false);
      }
    })();

    return () => {
      active = false;
      subscription?.remove();
      accelSubscription?.remove();
    };
  }, [isActive, permission?.granted, setSteadyBannerSafe]);

  const handleLayout = useCallback((event: LayoutChangeEvent) => {
    const { width, height } = event.nativeEvent.layout;
    setViewport((prev) =>
      prev.width === width && prev.height === height ? prev : { width, height }
    );
  }, []);

  const handleReset = useCallback(() => {
    holdTargetIdRef.current = null;
    holdAccumulatedMsRef.current = 0;
    holdLastTickMsRef.current = null;
    holdDriftStartMsRef.current = null;
    cooldownUntilRef.current = 0;
    activeTargetIndexRef.current = 0;
    consecutiveBlurRetriesRef.current = {};
    prewarmedHalfwayRef.current = false;
    steadyWarningUntilRef.current = 0;
    refocusBannerUntilRef.current = 0;
    if (refocusBannerTimerRef.current) {
      clearTimeout(refocusBannerTimerRef.current);
      refocusBannerTimerRef.current = null;
    }
    clearFocusPulseTimer();
    setFocusMode('off');
    setSteadyBannerSafe(null);
    referenceLockedRef.current = false;
    setReferenceLocked(false);
    setHoldProgress(0);
    onResetCapture();
  }, [clearFocusPulseTimer, onResetCapture, setSteadyBannerSafe]);

  const handleReticlePress = useCallback(() => {
    if (
      !isActive ||
      isCapturingRef.current ||
      !cameraReadyRef.current ||
      stitchActiveRef.current ||
      guideVisibleRef.current
    ) {
      return;
    }
    const basis = latestBasisRef.current;
    const refYaw = refYawRef.current;
    const captured = capturedIdsRef.current;
    const candidate =
      nearestUncaptured &&
      !captured.has(nearestUncaptured.target.id) &&
      isTargetStrictlyInsideBox(nearestUncaptured.target, basis, refYaw)
        ? nearestUncaptured.target
        : layoutRef.current.sequence.find(
            (t) => !captured.has(t.id) && isTargetStrictlyInsideBox(t, basis, refYaw)
          );
    if (candidate) {
      void snapPhoto(candidate);
    }
  }, [isActive, nearestUncaptured, snapPhoto]);

  const capturedSphereCount = capturedTargetIds.size;
  const coveragePct = Math.round((capturedSphereCount / layout.targets.length) * 100);
  const isHorizonComplete = layout.horizonIds.every((id) => capturedTargetIds.has(id));
  const isSphereComplete = capturedSphereCount === layout.targets.length;
  const isReadyOptimal = isHorizonComplete || isSphereComplete;

  const isStitching = stitchProgress !== null;
  const canStitch = !isStitching && frames.length >= 3;

  const isPositionAligned = alignmentState?.isPositionAligned ?? false;
  const isLevelAligned = alignmentState?.isLevelAligned ?? true;
  const is3AxisAligned = alignmentState?.is3AxisAligned ?? false;
  const isTiltedWarning = isPositionAligned && !isLevelAligned;
  const isAlignedOnTarget = is3AxisAligned;
  const isApproachingTarget =
    nearestUncaptured !== null &&
    nearestUncaptured.angularErrorDeg <= TARGET_APPROACH_THRESHOLD_DEG &&
    !isAlignedOnTarget;

  // Compute SVG directional vector track from center reticle toward nearest uncaptured target
  const guidanceVector = useMemo(() => {
    if (!nearestUncaptured || isAlignedOnTarget) return null;
    if (viewport.width <= 0 || viewport.height <= 0) return null;

    const cx = viewport.width * 0.5;
    const cy = viewport.height * 0.5;

    let angle = nearestUncaptured.edgeAngleRad;
    let targetDist = 118;
    if (nearestUncaptured.isInFront) {
      const dx = nearestUncaptured.screenX - cx;
      const dy = nearestUncaptured.screenY - cy;
      const dist = Math.hypot(dx, dy);
      if (dist > 1) {
        angle = Math.atan2(dy, dx);
        targetDist = Math.min(Math.max(60, dist - 22), 124);
      }
    }

    const startR = 44;
    if (targetDist <= startR + 10) return null;

    const cos = Math.cos(angle);
    const sin = Math.sin(angle);
    const x1 = cx + cos * startR;
    const y1 = cy + sin * startR;
    const x2 = cx + cos * targetDist;
    const y2 = cy + sin * targetDist;

    // Arrowhead triangle at tip (x2, y2)
    const headLen = 11;
    const headHalfW = 5.5;
    const bx = x2 - cos * headLen;
    const by = y2 - sin * headLen;
    const px = -sin * headHalfW;
    const py = cos * headHalfW;
    const arrowPoints = `${x2.toFixed(1)},${y2.toFixed(1)} ${(bx + px).toFixed(1)},${(by + py).toFixed(1)} ${(bx - px).toFixed(1)},${(by - py).toFixed(1)}`;

    return { x1, y1, x2, y2, bx, by, arrowPoints };
  }, [isAlignedOnTarget, nearestUncaptured, viewport.height, viewport.width]);

  // Screen-edge directional chevron when nearest uncaptured target is off-screen
  const edgeIndicator = useMemo(() => {
    if (!nearestUncaptured || nearestUncaptured.isVisible) return null;
    if (viewport.width <= 0 || viewport.height <= 0) return null;

    const minX = 30;
    const maxX = viewport.width - 30;
    const minY = insets.top + 88;
    const maxY = viewport.height - (insets.bottom + 150);
    const cx = viewport.width * 0.5;
    const cy = viewport.height * 0.5;

    const cos = Math.cos(nearestUncaptured.edgeAngleRad);
    const sin = Math.sin(nearestUncaptured.edgeAngleRad);

    const tx = cos > 0 ? (maxX - cx) / cos : cos < 0 ? (minX - cx) / cos : Number.POSITIVE_INFINITY;
    const ty = sin > 0 ? (maxY - cy) / sin : sin < 0 ? (minY - cy) / sin : Number.POSITIVE_INFINITY;
    const t = Math.min(Math.abs(tx), Math.abs(ty));

    return {
      x: cx + cos * t,
      y: cy + sin * t,
      deg: (nearestUncaptured.edgeAngleRad * 180) / Math.PI,
    };
  }, [insets.bottom, insets.top, nearestUncaptured, viewport.height, viewport.width]);

  if (!isActive || stitchProgress !== null) {
    return <View style={styles.container} />;
  }

  if (!permission) {
    return (
      <View style={styles.permissionRoot}>
        <ActivityIndicator size="small" color={colors.accent} />
      </View>
    );
  }

  if (!permission.granted) {
    return (
      <View style={[styles.permissionRoot, { paddingTop: insets.top, paddingBottom: insets.bottom }]}>
        <View style={styles.permissionPanel}>
          <Ionicons name="aperture-outline" size={28} color={colors.accent} />
          <Text style={styles.permissionTitle}>Camera Access Required</Text>
          <Pressable
            onPress={requestPermission}
            style={({ pressed }) => [styles.permissionBtn, pressed && styles.pressed]}
          >
            <Text style={styles.permissionBtnText}>Enable Camera</Text>
          </Pressable>
          <Pressable
            onPress={onExit}
            style={({ pressed }) => [styles.permissionSecondary, pressed && styles.pressed]}
          >
            <Text style={styles.permissionSecondaryText}>Back to Home</Text>
          </Pressable>
        </View>
      </View>
    );
  }

  const reticleColor = is3AxisAligned ? colors.ok : colors.accent;
  const adjacentEdges = nearestUncaptured
    ? getAdjacentRowTargets(nearestUncaptured.target, layout.rowGroups)
    : { leftId: null, rightId: null };
  const hasLeftAdjacent = Boolean(adjacentEdges.leftId && capturedTargetIds.has(adjacentEdges.leftId));
  const hasRightAdjacent = Boolean(adjacentEdges.rightId && capturedTargetIds.has(adjacentEdges.rightId));
  const isPolarTarget = nearestUncaptured ? Math.abs(nearestUncaptured.target.pitchDeg) >= 70 : false;
  const attenuatedVisualRoll = attenuateRollAtHighPitch(rollDeg, pitchDeg);
  const clampedVisualRoll = isPolarTarget
    ? 0
    : safeFinite(Math.max(-45, Math.min(45, attenuatedVisualRoll)), 0);
  return (
    <View style={styles.container} onLayout={handleLayout}>
      <CameraView
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        facing="back"
        mode="picture"
        autofocus={focusMode}
        zoom={cameraZoom}
        animateShutter={false}
        selectedLens={lens === '0.5x' && ultraWideLensId ? ultraWideLensId : undefined}
        onAvailableLensesChanged={({ lenses }) => {
          const uw = lenses.find((l) => /UltraWide/i.test(l.deviceType));
          setUltraWideLensId(uw ? uw.deviceType : null);
        }}
        onCameraReady={() => {
          setCameraReady(true);
          if (Platform.OS === 'ios') {
            cameraRef.current
              ?.getAvailableLensesAsync()
              .then((lenses) => {
                const uw = lenses.find((l) => /UltraWide/i.test(l.deviceType));
                setUltraWideLensId(uw ? uw.deviceType : null);
              })
              .catch(() => {});
          }
        }}
      />

      {/* Subtle Shutter Snap Frame */}
      {shutterFlash ? <View style={[StyleSheet.absoluteFill, styles.shutterFlash]} pointerEvents="none" /> : null}

      {/* 3D Spherical Target & Vector Guidance Overlay */}
      <View style={StyleSheet.absoluteFill} pointerEvents="none">
        {/* Level Horizon Reference Ticks */}
        {Math.abs(pitchDeg) < 12 ? (
          <View style={styles.horizonLineWrap}>
            <View style={styles.horizonTick} />
            <View style={styles.horizonTick} />
          </View>
        ) : null}

        {/* High-Visibility Directional Vector Track */}
        {guidanceVector && viewport.width > 0 && viewport.height > 0 ? (
          <Svg
            width={viewport.width}
            height={viewport.height}
            style={StyleSheet.absoluteFill}
          >
            <Line
              x1={guidanceVector.x1}
              y1={guidanceVector.y1}
              x2={guidanceVector.bx}
              y2={guidanceVector.by}
              stroke={colors.canvas}
              strokeOpacity={0.78}
              strokeWidth={5.5}
              strokeLinecap="round"
            />
            <Line
              x1={guidanceVector.x1}
              y1={guidanceVector.y1}
              x2={guidanceVector.bx}
              y2={guidanceVector.by}
              stroke={colors.accent}
              strokeWidth={2.5}
              strokeDasharray="6 5"
              strokeLinecap="round"
            />
            <Polygon
              points={guidanceVector.arrowPoints}
              fill={colors.accent}
              stroke={colors.canvas}
              strokeWidth={1.5}
            />
          </Svg>
        ) : null}

        {/* Projected Spherical Anchor Dots */}
        {projectedTargets.map((item) => {
          if (!item.isVisible) return null;
          const isCaptured = capturedTargetIds.has(item.target.id);
          const isNearest = nearestUncaptured?.target.id === item.target.id;
          const isLockedNow = isNearest && item.angularErrorDeg <= TARGET_LOCK_THRESHOLD_DEG;
          const isApproachingNow = isNearest && item.angularErrorDeg <= TARGET_APPROACH_THRESHOLD_DEG && !isLockedNow;

          const size = isNearest ? 36 : 26;
          const half = size / 2;

          return (
            <View
              key={item.target.id}
              style={[
                styles.targetDotWrap,
                {
                  width: size,
                  height: size,
                  borderRadius: half,
                  left: item.screenX - half,
                  top: item.screenY - half,
                  transform: [{ scale: isLockedNow ? 1.15 : isApproachingNow ? 1.1 : 1 }],
                },
              ]}
            >
              {isCaptured ? (
                <View style={styles.targetDotCaptured}>
                  <Ionicons name="checkmark" size={14} color={colors.accentInk} />
                </View>
              ) : isNearest ? (
                <View
                  style={[
                    styles.targetDotNearestOuter,
                    isLockedNow && styles.targetDotLockedOuter,
                  ]}
                >
                  <View
                    style={[
                      styles.targetDotNearestInner,
                      isLockedNow && styles.targetDotLockedInner,
                      isApproachingNow && styles.targetDotApproachingInner,
                    ]}
                  >
                    <View
                      style={[
                        styles.targetPipNearest,
                        isLockedNow && styles.targetPipLocked,
                      ]}
                    />
                  </View>
                </View>
              ) : (
                <View style={styles.targetDotPendingOuter}>
                  <View style={styles.targetDotPendingInner}>
                    <View style={styles.targetPipPending} />
                  </View>
                </View>
              )}
            </View>
          );
        })}

        {/* Fixed Upright (0° Roll) Outer White Plumb Framing Reference at Center */}
        {!isSphereComplete ? (
          <View style={styles.plumbReferenceLayer}>
            <View style={styles.plumbReferenceFrame}>
              <View style={[styles.plumbCorner, styles.frameCornerTL]} />
              <View style={[styles.plumbCorner, styles.frameCornerTR]} />
              <View style={[styles.plumbCorner, styles.frameCornerBL]} />
              <View style={[styles.plumbCorner, styles.frameCornerBR]} />
            </View>
          </View>
        ) : null}

        {/* 3D-Projected Inner Target Card (0° for poles, live -rollDeg for rings) + Flanking Green Strips */}
        {nearestUncaptured && nearestUncaptured.isInFront && !isSphereComplete ? (
          <View
            style={[
              styles.targetFrameBox,
              {
                left: nearestUncaptured.screenX - 66,
                top: nearestUncaptured.screenY - 88,
                transform: [{ rotate: isPolarTarget ? '0deg' : `${(-clampedVisualRoll).toFixed(1)}deg` }],
              },
              isTiltedWarning && styles.targetFrameBoxTilted,
              is3AxisAligned && styles.targetFrameBoxAligned,
              isHoldingStable && styles.targetFrameBoxHolding,
            ]}
          >
            {hasLeftAdjacent ? <View style={[styles.edgeOverlapStrip, styles.edgeOverlapLeft]} /> : null}
            {hasRightAdjacent ? <View style={[styles.edgeOverlapStrip, styles.edgeOverlapRight]} /> : null}
            <View
              style={[
                styles.frameCorner,
                styles.frameCornerTL,
                isTiltedWarning && styles.frameCornerWarn,
                is3AxisAligned && styles.frameCornerActive,
              ]}
            />
            <View
              style={[
                styles.frameCorner,
                styles.frameCornerTR,
                isTiltedWarning && styles.frameCornerWarn,
                is3AxisAligned && styles.frameCornerActive,
              ]}
            />
            <View
              style={[
                styles.frameCorner,
                styles.frameCornerBL,
                isTiltedWarning && styles.frameCornerWarn,
                is3AxisAligned && styles.frameCornerActive,
              ]}
            />
            <View
              style={[
                styles.frameCorner,
                styles.frameCornerBR,
                isTiltedWarning && styles.frameCornerWarn,
                is3AxisAligned && styles.frameCornerActive,
              ]}
            />
          </View>
        ) : null}

        {/* Off-screen Edge Directional Chevron */}
        {edgeIndicator ? (
          <View
            style={[
              styles.edgeArrow,
              {
                left: edgeIndicator.x - 18,
                top: edgeIndicator.y - 18,
                transform: [{ rotate: `${edgeIndicator.deg}deg` }],
              },
            ]}
          >
            <Ionicons name="chevron-forward" size={18} color={colors.accentInk} />
          </View>
        ) : null}

        {/* Fixed Center High-Contrast Precision Reticle + HOLD Ring (tap to capture immediately when aligned) */}
        <View style={[StyleSheet.absoluteFill, styles.reticleLayer]} pointerEvents="box-none">
          <View
            onTouchEnd={handleReticlePress}
            accessibilityRole="button"
            accessibilityLabel="Capture aligned target"
            style={styles.reticleBox}
          >
            <View style={styles.reticleHaloRing} />
            {/* Center-pivot ring: the lens should stay on this point while the phone rotates */}
            <View style={styles.pivotRing} />
            <CircularProgressRing
              size={78}
              strokeWidth={4}
              progress={isHoldingStable ? Math.max(0.08, holdProgress) : holdProgress}
              color={reticleColor}
              trackColor={
                isAlignedOnTarget
                  ? 'rgba(160, 234, 61, 0.35)'
                  : isApproachingTarget
                    ? 'rgba(242, 183, 5, 0.42)'
                    : 'rgba(250, 250, 250, 0.40)'
              }
            />

            {/* Dark outer contrast casing behind bright crosshairs */}
            <View style={[styles.crosshairHCasing, styles.crosshairLeft]} />
            <View style={[styles.crosshairHCasing, styles.crosshairRight]} />
            <View style={[styles.crosshairVCasing, styles.crosshairTop]} />
            <View style={[styles.crosshairVCasing, styles.crosshairBottom]} />

            <View style={[styles.crosshairH, styles.crosshairLeft]} />
            <View style={[styles.crosshairH, styles.crosshairRight]} />
            <View style={[styles.crosshairV, styles.crosshairTop]} />
            <View style={[styles.crosshairV, styles.crosshairBottom]} />

            {isHoldingStable ? (
              <View style={styles.holdBadge}>
                <Text style={styles.holdBadgeText}>HOLD</Text>
              </View>
            ) : (
              <View
                style={[
                  styles.reticleCenterPip,
                  isAlignedOnTarget && styles.reticleCenterPipLocked,
                  isApproachingTarget && styles.reticleCenterPipApproaching,
                ]}
              />
            )}
          </View>
        </View>

        {/* Floating Steadiness / Refocus / Inside-Box Banner */}
        {steadyBanner && !isSphereComplete ? (
          <View style={styles.steadyBannerWrap}>
            <View
              style={[
                styles.steadyBannerPill,
                steadyBanner === 'refocusing' || steadyBanner === 'outside_box'
                  ? styles.steadyBannerRefocus
                  : styles.steadyBannerWarn,
              ]}
            >
              <Ionicons
                name={
                  steadyBanner === 'outside_box'
                    ? 'crop-outline'
                    : steadyBanner === 'refocusing'
                      ? 'scan-outline'
                      : 'hand-left-outline'
                }
                size={14}
                color={
                  steadyBanner === 'refocusing' || steadyBanner === 'outside_box'
                    ? '#FCA5A5'
                    : colors.accent
                }
              />
              <Text
                style={[
                  styles.steadyBannerText,
                  (steadyBanner === 'refocusing' || steadyBanner === 'outside_box') &&
                    styles.steadyBannerTextRefocus,
                ]}
              >
                {steadyBanner === 'outside_box'
                  ? 'ALIGN INSIDE BOX'
                  : steadyBanner === 'refocusing'
                    ? 'KEEP YOUR CAMERA STEADY · REFOCUSING'
                    : 'KEEP YOUR CAMERA STEADY'}
              </Text>
            </View>
          </View>
        ) : null}

        {/* Center-pivot stability hint: parallax (doubled lights, broken edges) comes from the lens
            moving between shots, so coach rotating the phone around its camera, not the body. */}
        {!isPolarTarget && !isSphereComplete && !steadyBanner && frames.length < 3 ? (
          <View style={styles.pivotHintWrap} pointerEvents="none">
            <View style={styles.pivotHintPill}>
              <Ionicons name="sync-outline" size={13} color={colors.accent} />
              <Text style={styles.pivotHintText}>Pivot around the camera lens · keep it on one spot</Text>
            </View>
          </View>
        ) : null}

        {/* Polar Capture Guidance: overhead/floor shots need a different stance than ring shots */}
        {isPolarTarget && !isSphereComplete ? (
          <View style={styles.polarTipWrap} pointerEvents="none">
            <View style={styles.polarTipPill}>
              <Text style={styles.polarTipText}>Extend arm & step back slightly from center</Text>
            </View>
          </View>
        ) : null}

        {/* Live Yaw / Pitch Delta Guidance Pill */}
        {guidanceDelta && !isSphereComplete ? (
          <View style={styles.guidanceWrap}>
            <View
              style={[
                styles.guidancePill,
                isAlignedOnTarget && styles.guidancePillLocked,
              ]}
            >
              <Text
                style={[
                  styles.guidanceText,
                  isAlignedOnTarget && styles.guidanceTextLocked,
                ]}
              >
                {guidanceDelta.text}
              </Text>
            </View>
          </View>
        ) : null}
      </View>

      {/* Decluttered Consumer Top HUD: Exit (X), Progress Counter, Pro Tips (?) */}
      <View style={[styles.topHud, { paddingTop: insets.top + 8 }]}>
        <Pressable
          onPress={onExit}
          style={({ pressed }) => [styles.helpBtn, pressed && styles.pressed]}
          accessibilityLabel="Exit guided capture"
        >
          <Ionicons name="close" size={18} color={colors.textPrimary} />
        </Pressable>

        <View style={[styles.hudPill, styles.coveragePill]}>
          <Text style={[styles.coverageText, isReadyOptimal && styles.coverageTextReady]}>
            {capturedSphereCount} / {layout.targets.length}
          </Text>
          <View style={styles.pillDivider} />
          <Text style={[styles.coveragePct, isReadyOptimal && styles.coverageTextReady]}>
            {coveragePct}%
          </Text>
        </View>

        <View style={styles.topRightCluster}>
          {frames.length > 0 || referenceLocked ? (
            <Pressable
              onPress={handleReset}
              disabled={isStitching}
              style={({ pressed }) => [
                styles.hudPill,
                styles.actionPill,
                pressed && styles.pressed,
                isStitching && styles.disabled,
              ]}
              accessibilityLabel="Reset capture"
            >
              <Text style={styles.actionPillText}>Reset</Text>
            </Pressable>
          ) : null}

          <Pressable
            onPress={() => setGuideVisible(true)}
            style={({ pressed }) => [styles.helpBtn, pressed && styles.pressed]}
            accessibilityLabel="Open Pro Capture Tips"
          >
            <Ionicons name="help" size={16} color={colors.textPrimary} />
          </Pressable>

          <Pressable
            onPress={() => setMenuOpen(true)}
            style={({ pressed }) => [styles.helpBtn, pressed && styles.pressed]}
            accessibilityLabel="Open studio menu"
          >
            <Ionicons name="ellipsis-vertical" size={16} color={colors.textPrimary} />
          </Pressable>
        </View>
      </View>

      {/* 0.5x / 1x lens toggle: only before the first frame, since the target layout changes */}
      {frames.length === 0 && !referenceLocked && !isStitching ? (
        <View style={[styles.lensToggleWrap, { top: insets.top + 58 }]}>
          <View style={styles.lensToggle} accessibilityRole="radiogroup">
            {(['0.5x', '1x'] as CaptureLens[]).map((option) => {
              const selected = lens === option;
              const unavailable = option === '0.5x' && !ultraWideAvailable;
              return (
                <Pressable
                  key={option}
                  onPress={() => {
                    if (unavailable) {
                      Alert.alert(
                        'Ultra-wide not available',
                        Platform.OS === 'android'
                          ? 'The 0.5x lens needs the upcoming camera update on Android. 1x capture is used for now.'
                          : 'This device has no ultra-wide camera, so 1x capture is used.'
                      );
                      return;
                    }
                    if (!selected) onChangeLens(option);
                  }}
                  style={[styles.lensOption, selected && styles.lensOptionSelected, unavailable && styles.disabled]}
                  accessibilityRole="radio"
                  accessibilityState={{ selected, disabled: unavailable }}
                  accessibilityLabel={
                    option === '0.5x' ? 'Ultra-wide lens, 16 shots' : `Main lens, ${SPHERE_LAYOUTS['1x'].targets.length} shots`
                  }
                >
                  <Text style={[styles.lensOptionText, selected && styles.lensOptionTextSelected]}>{option}</Text>
                </Pressable>
              );
            })}
          </View>
          <Text style={styles.lensCaption}>
            {lens === '0.5x' ? `${layout.targets.length} shots · ultra-wide` : `${layout.targets.length} shots · main lens`}
          </Text>
        </View>
      ) : null}

      {/* Floating Stitch Error Bar (stitch progress is shown on full-screen StitchingScreen) */}
      {stitchError ? (
        <View style={[styles.floatingBar, styles.errorBar, { bottom: Math.max(18, insets.bottom + 12) + 142 }]}>
          <View style={styles.floatingRow}>
            <Ionicons name="alert-circle-outline" size={16} color={colors.danger} />
            <Text style={styles.errorText} numberOfLines={2}>
              {stitchError}
            </Text>
            <Pressable onPress={onDismissError} hitSlop={8}>
              <Ionicons name="close" size={16} color={colors.textSecondary} />
            </Pressable>
          </View>
        </View>
      ) : null}

      {/* Clean Bottom 5-Row (2 - 10 - 10 - 10 - 2) Progress Matrix & Create CTA */}
      <View style={[styles.cleanBottomArea, { paddingBottom: Math.max(18, insets.bottom + 12) }]}>
        {motionSensorAvailable === false ? (
          <View style={styles.sensorWarnPill}>
            <Text style={styles.sensorWarnText}>Motion sensor unavailable</Text>
          </View>
        ) : null}

        <View style={styles.dotMatrixWrapClean} pointerEvents="none">
          {layout.rowGroups.map((group) => (
            <View key={group.row} style={styles.dotMatrixRow}>
              {group.targets.map((target) => {
                const isCaptured = capturedTargetIds.has(target.id);
                const isActiveTarget = nearestUncaptured?.target.id === target.id && !isCaptured;
                return (
                  <View
                    key={target.id}
                    style={[
                      styles.matrixDot,
                      isCaptured && styles.matrixDotCaptured,
                      isActiveTarget && styles.matrixDotActive,
                    ]}
                  />
                );
              })}
            </View>
          ))}
        </View>

        {canStitch ? (
          <Pressable
            onPress={onStitch}
            style={({ pressed }) => [
              styles.createPanoBtn,
              isReadyOptimal && styles.createPanoBtnReady,
              pressed && styles.pressed,
            ]}
            accessibilityLabel="Create 360 panorama"
          >
            <Ionicons name="sparkles-outline" size={16} color={colors.accentInk} />
            <Text style={styles.createPanoBtnText}>
              Create 360° Panorama ({frames.length}/{layout.targets.length})
            </Text>
          </Pressable>
        ) : null}
      </View>

      <PostureGuideModal
        visible={guideVisible}
        onDismiss={() => setGuideVisible(false)}
      />

      <Modal
        visible={menuOpen}
        animationType="fade"
        transparent
        onRequestClose={() => setMenuOpen(false)}
      >
        <Pressable style={styles.captureMenuBackdrop} onPress={() => setMenuOpen(false)}>
          <Pressable
            style={[styles.captureMenuCard, { top: insets.top + 48 }]}
            onPress={(e) => e.stopPropagation()}
          >
            <Pressable
              onPress={() => {
                setMenuOpen(false);
                onOpenServerSettings();
              }}
              style={({ pressed }) => [styles.captureMenuItem, pressed && styles.captureMenuItemPressed]}
            >
              <Ionicons name="cloud-outline" size={19} color={colors.accent} />
              <View style={styles.captureMenuTextCol}>
                <Text style={styles.captureMenuItemTitle}>Studio Server URL</Text>
                <Text style={styles.captureMenuItemSub} numberOfLines={1}>
                  {serverUrl.replace(/^https?:\/\//i, '')}
                </Text>
              </View>
            </Pressable>

            <View style={styles.captureMenuDivider} />

            <Pressable
              onPress={() => {
                setMenuOpen(false);
                setGuideVisible(true);
              }}
              style={({ pressed }) => [styles.captureMenuItem, pressed && styles.captureMenuItemPressed]}
            >
              <Ionicons name="compass-outline" size={19} color={colors.textPrimary} />
              <View style={styles.captureMenuTextCol}>
                <Text style={styles.captureMenuItemTitle}>Pro Capture Tips</Text>
                <Text style={styles.captureMenuItemSub}>4-step posture & alignment guide</Text>
              </View>
            </Pressable>
          </Pressable>
        </Pressable>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  permissionRoot: {
    flex: 1,
    backgroundColor: colors.canvas,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
  },
  permissionPanel: {
    width: '100%',
    maxWidth: 320,
    padding: 22,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    gap: 14,
  },
  permissionTitle: {
    color: colors.textPrimary,
    fontSize: 16,
    fontWeight: '600',
  },
  permissionBtn: {
    width: '100%',
    height: 44,
    borderRadius: radii.sm,
    backgroundColor: colors.accent,
    alignItems: 'center',
    justifyContent: 'center',
  },
  permissionBtnText: {
    color: colors.accentInk,
    fontSize: 14,
    fontWeight: '700',
  },
  permissionSecondary: {
    paddingVertical: 6,
  },
  permissionSecondaryText: {
    color: colors.textSecondary,
    fontSize: 13,
    fontWeight: '500',
  },
  shutterFlash: {
    borderWidth: 3,
    borderColor: colors.textPrimary,
    backgroundColor: 'rgba(244, 244, 246, 0.14)',
  },
  horizonLineWrap: {
    position: 'absolute',
    top: '50%',
    left: 16,
    right: 16,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginTop: -0.5,
  },
  horizonTick: {
    width: 24,
    height: 1.5,
    backgroundColor: 'rgba(244, 244, 246, 0.35)',
  },
  targetDotWrap: {
    position: 'absolute',
    alignItems: 'center',
    justifyContent: 'center',
  },
  targetDotPendingOuter: {
    width: 26,
    height: 26,
    borderRadius: 13,
    borderWidth: 2,
    borderColor: 'rgba(8, 9, 12, 0.72)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  targetDotPendingInner: {
    width: 22,
    height: 22,
    borderRadius: 11,
    borderWidth: 1.8,
    borderColor: colors.textPrimary,
    backgroundColor: 'rgba(8, 9, 12, 0.38)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  targetDotNearestOuter: {
    width: 36,
    height: 36,
    borderRadius: 18,
    borderWidth: 2,
    borderColor: 'rgba(8, 9, 12, 0.85)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  targetDotLockedOuter: {
    borderColor: 'rgba(8, 9, 12, 0.92)',
  },
  targetDotNearestInner: {
    width: 32,
    height: 32,
    borderRadius: 16,
    borderWidth: 2.5,
    borderColor: colors.accent,
    backgroundColor: 'rgba(160, 234, 61, 0.16)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  targetDotApproachingInner: {
    borderWidth: 3.5,
    backgroundColor: 'rgba(242, 183, 5, 0.24)',
  },
  targetDotLockedInner: {
    borderWidth: 3.5,
    borderColor: colors.ok,
    backgroundColor: 'rgba(160, 234, 61, 0.30)',
  },
  targetDotCaptured: {
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: colors.ok,
    borderWidth: 1.5,
    borderColor: colors.canvas,
    alignItems: 'center',
    justifyContent: 'center',
  },
  targetPipPending: {
    width: 4,
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.textPrimary,
  },
  targetPipNearest: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: colors.accent,
  },
  targetPipLocked: {
    backgroundColor: colors.ok,
  },
  edgeArrow: {
    position: 'absolute',
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: colors.accent,
    borderWidth: 2,
    borderColor: colors.canvas,
    alignItems: 'center',
    justifyContent: 'center',
  },
  reticleLayer: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  reticleBox: {
    width: 74,
    height: 74,
    alignItems: 'center',
    justifyContent: 'center',
  },
  reticleHaloRing: {
    position: 'absolute',
    width: 78,
    height: 78,
    borderRadius: 39,
    borderWidth: 2,
    borderColor: 'rgba(8, 9, 12, 0.65)',
  },
  crosshairHCasing: {
    position: 'absolute',
    width: 10,
    height: 3.5,
    borderRadius: 2,
    backgroundColor: 'rgba(8, 9, 12, 0.78)',
  },
  crosshairVCasing: {
    position: 'absolute',
    width: 3.5,
    height: 10,
    borderRadius: 2,
    backgroundColor: 'rgba(8, 9, 12, 0.78)',
  },
  crosshairH: {
    position: 'absolute',
    width: 8,
    height: 1.5,
    borderRadius: 1,
    backgroundColor: colors.textPrimary,
  },
  crosshairLeft: {
    left: 10,
  },
  crosshairRight: {
    right: 10,
  },
  crosshairV: {
    position: 'absolute',
    width: 1.5,
    height: 8,
    borderRadius: 1,
    backgroundColor: colors.textPrimary,
  },
  crosshairTop: {
    top: 10,
  },
  crosshairBottom: {
    bottom: 10,
  },
  reticleCenterPip: {
    position: 'absolute',
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: colors.textPrimary,
    borderWidth: 1.5,
    borderColor: colors.canvas,
  },
  reticleCenterPipApproaching: {
    backgroundColor: colors.accent,
    transform: [{ scale: 1.2 }],
  },
  reticleCenterPipLocked: {
    backgroundColor: colors.ok,
    transform: [{ scale: 1.35 }],
  },
  pivotRing: {
    position: 'absolute',
    width: 30,
    height: 30,
    borderRadius: 15,
    borderWidth: 1,
    borderStyle: 'dashed',
    borderColor: 'rgba(160, 234, 61, 0.55)',
  },
  pivotHintWrap: {
    position: 'absolute',
    top: '50%',
    left: 16,
    right: 16,
    marginTop: 64,
    alignItems: 'center',
  },
  pivotHintPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  pivotHintText: {
    color: colors.textPrimary,
    fontSize: 12,
    fontWeight: '600',
  },
  lensToggleWrap: {
    position: 'absolute',
    left: 0,
    right: 0,
    alignItems: 'center',
    gap: 4,
  },
  lensToggle: {
    flexDirection: 'row',
    padding: 3,
    gap: 2,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  lensOption: {
    minWidth: 44,
    height: 30,
    paddingHorizontal: 10,
    borderRadius: radii.pill,
    alignItems: 'center',
    justifyContent: 'center',
  },
  lensOptionSelected: {
    backgroundColor: colors.accent,
  },
  lensOptionText: {
    color: colors.textPrimary,
    fontSize: 13,
    fontWeight: '800',
  },
  lensOptionTextSelected: {
    color: colors.accentInk,
  },
  lensCaption: {
    color: colors.textSecondary,
    fontSize: 11,
    fontWeight: '600',
  },
  polarTipWrap: {
    position: 'absolute',
    top: '50%',
    left: 16,
    right: 16,
    marginTop: -180,
    alignItems: 'center',
  },
  polarTipPill: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.accentBorder,
  },
  polarTipText: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '600',
    letterSpacing: 0.2,
    textAlign: 'center',
  },
  guidanceWrap: {
    position: 'absolute',
    top: '50%',
    left: 0,
    right: 0,
    marginTop: 54,
    alignItems: 'center',
  },
  guidancePill: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.accentBorder,
  },
  guidancePillLocked: {
    borderColor: colors.ok,
  },
  guidanceText: {
    color: colors.accent,
    fontFamily: monoFont,
    fontSize: 11.5,
    fontWeight: '700',
    letterSpacing: 0.6,
    fontVariant: ['tabular-nums'],
  },
  guidanceTextLocked: {
    color: colors.ok,
  },
  topHud: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 6,
  },
  topLeftCluster: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    flexShrink: 1,
  },
  avatarBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  avatarBtnAuth: {
    borderColor: colors.accentBorder,
  },
  avatarText: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 12.5,
    fontWeight: '700',
  },
  hudPill: {
    height: 34,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 10,
  },
  serverPill: {
    maxWidth: 128,
    gap: 6,
  },
  statusDot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
  },
  serverText: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 11.5,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  coveragePill: {
    gap: 8,
  },
  coverageText: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 12,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
  pillDivider: {
    width: 1,
    height: 12,
    backgroundColor: colors.borderSubtle,
  },
  coveragePct: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 11.5,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  coverageTextReady: {
    color: colors.accent,
  },
  actionPill: {
    paddingHorizontal: 13,
  },
  actionPillText: {
    color: colors.textPrimary,
    fontSize: 12.5,
    fontWeight: '600',
  },
  radarSlot: {
    position: 'absolute',
    right: 12,
  },
  floatingBar: {
    position: 'absolute',
    left: 14,
    right: 14,
    borderRadius: radii.md,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    paddingHorizontal: 12,
    paddingVertical: 10,
    gap: 8,
  },
  errorBar: {
    borderColor: colors.dangerBorder,
  },
  floatingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 9,
  },
  floatingTitle: {
    flex: 1,
    color: colors.textPrimary,
    fontSize: 12.5,
    fontWeight: '600',
  },
  floatingTimer: {
    color: colors.accent,
    fontFamily: monoFont,
    fontSize: 12,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
  progressTrack: {
    height: 3,
    borderRadius: 2,
    backgroundColor: 'rgba(255, 255, 255, 0.12)',
    overflow: 'hidden',
  },
  progressFill: {
    height: '100%',
    backgroundColor: colors.accent,
  },
  errorText: {
    flex: 1,
    color: colors.textPrimary,
    fontSize: 12,
  },
  bottomDock: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 16,
    paddingTop: 12,
    backgroundColor: colors.hudGlass,
    borderTopWidth: 1,
    borderTopColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  dockLeft: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  dockIconBtn: {
    width: 42,
    height: 42,
    borderRadius: 21,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  thumbCountPill: {
    height: 42,
    borderRadius: 21,
    paddingLeft: 4,
    paddingRight: 11,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
  },
  miniThumb: {
    width: 32,
    height: 32,
    borderRadius: 16,
  },
  miniThumbPlaceholder: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: colors.elevated,
    alignItems: 'center',
    justifyContent: 'center',
  },
  thumbCountText: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 12.5,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
  shutterWrap: {
    width: 74,
    height: 74,
    alignItems: 'center',
    justifyContent: 'center',
    position: 'relative',
  },
  shutterCore: {
    position: 'absolute',
    width: 56,
    height: 56,
    borderRadius: 28,
    backgroundColor: colors.textPrimary,
    alignItems: 'center',
    justifyContent: 'center',
  },
  shutterCoreAligned: {
    backgroundColor: colors.accent,
  },
  shutterCoreLocked: {
    backgroundColor: colors.ok,
  },
  shutterCoreDisabledLock: {
    backgroundColor: 'rgba(24, 27, 34, 0.85)',
    borderWidth: 1.5,
    borderColor: colors.borderStrong,
  },
  shutterCorePressed: {
    transform: [{ scale: 0.92 }],
  },
  dockRight: {
    flex: 1,
    alignItems: 'flex-end',
  },
  stitchBtn: {
    minWidth: 84,
    height: 42,
    paddingHorizontal: 16,
    borderRadius: 21,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  stitchBtnOptimal: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  stitchBtnDisabled: {
    opacity: 0.36,
  },
  stitchBtnText: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '700',
  },
  stitchBtnTextOptimal: {
    color: colors.accentInk,
  },
  pressed: {
    opacity: 0.72,
  },
  disabled: {
    opacity: 0.4,
  },
  topRightCluster: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  helpBtn: {
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  plumbReferenceLayer: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    alignItems: 'center',
    justifyContent: 'center',
  },
  plumbReferenceFrame: {
    width: 144,
    height: 192,
    borderRadius: 12,
    borderWidth: 1,
    borderColor: 'rgba(244, 244, 246, 0.36)',
  },
  plumbCorner: {
    position: 'absolute',
    width: 16,
    height: 16,
    borderColor: 'rgba(244, 244, 246, 0.88)',
  },
  targetFrameBox: {
    position: 'absolute',
    width: 132,
    height: 176,
    borderRadius: 10,
    borderWidth: 1.5,
    borderColor: 'rgba(244, 244, 246, 0.52)',
    backgroundColor: 'rgba(8, 9, 12, 0.14)',
    overflow: 'hidden',
  },
  targetFrameBoxTilted: {
    borderWidth: 2,
    borderColor: colors.warn,
    backgroundColor: 'rgba(242, 183, 5, 0.14)',
  },
  targetFrameBoxAligned: {
    borderWidth: 2,
    borderColor: colors.ok,
    backgroundColor: 'rgba(160, 234, 61, 0.18)',
  },
  targetFrameBoxHolding: {
    borderWidth: 2.5,
    borderColor: colors.ok,
    backgroundColor: 'rgba(160, 234, 61, 0.34)',
  },
  edgeOverlapStrip: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    width: 10,
    backgroundColor: 'rgba(160, 234, 61, 0.45)',
  },
  edgeOverlapLeft: {
    left: 0,
  },
  edgeOverlapRight: {
    right: 0,
  },
  frameCorner: {
    position: 'absolute',
    width: 14,
    height: 14,
    borderColor: colors.textPrimary,
  },
  frameCornerWarn: {
    borderColor: colors.accent,
  },
  frameCornerActive: {
    borderColor: colors.ok,
  },
  frameCornerTL: {
    top: -1,
    left: -1,
    borderTopWidth: 3,
    borderLeftWidth: 3,
    borderTopLeftRadius: 8,
  },
  frameCornerTR: {
    top: -1,
    right: -1,
    borderTopWidth: 3,
    borderRightWidth: 3,
    borderTopRightRadius: 8,
  },
  frameCornerBL: {
    bottom: -1,
    left: -1,
    borderBottomWidth: 3,
    borderLeftWidth: 3,
    borderBottomLeftRadius: 8,
  },
  frameCornerBR: {
    bottom: -1,
    right: -1,
    borderBottomWidth: 3,
    borderRightWidth: 3,
    borderBottomRightRadius: 8,
  },
  holdBadge: {
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(160, 234, 61, 0.94)',
  },
  holdBadgeText: {
    color: colors.accentInk,
    fontFamily: monoFont,
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 0.9,
  },
  dotMatrixWrap: {
    position: 'absolute',
    alignSelf: 'center',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: radii.md,
    backgroundColor: 'rgba(8, 9, 12, 0.72)',
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    gap: 3.5,
    alignItems: 'center',
  },
  dotMatrixRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
  },
  matrixDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: 'rgba(255, 255, 255, 0.24)',
  },
  matrixDotCaptured: {
    backgroundColor: colors.ok,
  },
  matrixDotActive: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: colors.ok,
  },
  steadyBannerWrap: {
    position: 'absolute',
    top: '50%',
    left: 16,
    right: 16,
    marginTop: -136,
    alignItems: 'center',
  },
  steadyBannerPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1.5,
  },
  steadyBannerWarn: {
    borderColor: colors.accent,
  },
  steadyBannerRefocus: {
    borderColor: colors.danger,
    backgroundColor: 'rgba(24, 10, 12, 0.92)',
  },
  steadyBannerText: {
    color: colors.accent,
    fontFamily: monoFont,
    fontSize: 11.5,
    fontWeight: '800',
    letterSpacing: 0.7,
  },
  steadyBannerTextRefocus: {
    color: '#FCA5A5',
  },
  cleanBottomArea: {
    position: 'absolute',
    left: 16,
    right: 16,
    bottom: 0,
    alignItems: 'center',
    gap: 10,
  },
  sensorWarnPill: {
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(24, 10, 12, 0.88)',
    borderWidth: 1,
    borderColor: colors.dangerBorder,
  },
  sensorWarnText: {
    color: '#FCA5A5',
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '600',
  },
  dotMatrixWrapClean: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: radii.md,
    backgroundColor: 'rgba(8, 9, 12, 0.74)',
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    gap: 3.5,
    alignItems: 'center',
  },
  createPanoBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 18,
    height: 44,
    borderRadius: radii.pill,
    backgroundColor: colors.ok,
  },
  createPanoBtnReady: {
    borderWidth: 1.5,
    borderColor: '#FFFFFF',
  },
  createPanoBtnText: {
    color: colors.accentInk,
    fontSize: 13.5,
    fontWeight: '800',
    letterSpacing: -0.2,
  },
  captureMenuBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.45)',
  },
  captureMenuCard: {
    position: 'absolute',
    right: 16,
    width: 248,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    overflow: 'hidden',
    shadowColor: '#000',
    shadowOpacity: 0.45,
    shadowRadius: 16,
    elevation: 12,
  },
  captureMenuItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  captureMenuItemPressed: {
    backgroundColor: colors.elevated,
  },
  captureMenuTextCol: {
    flex: 1,
    gap: 1,
  },
  captureMenuItemTitle: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  captureMenuItemSub: {
    color: colors.textSecondary,
    fontSize: 11,
  },
  captureMenuDivider: {
    height: 1,
    backgroundColor: colors.borderSubtle,
  },
});
