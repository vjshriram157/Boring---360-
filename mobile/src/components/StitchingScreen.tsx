import React, { useEffect, useRef, useState } from 'react';
import {
  Animated,
  Easing,
  Image,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Svg, { Circle, Path } from 'react-native-svg';
import { accentAlpha, colors, monoFont, radii, spacing } from '../theme';
import type { AiQualityPreset, StitchProgress } from '../types';

const BORING360_LOGO = require('../../assets/icon.png');

interface StitchingScreenProps {
  frameCount: number;
  aiQuality: AiQualityPreset;
  stitchProgress: StitchProgress;
  onContinueInBackground?: () => void;
  onCancel: () => void;
}

function formatElapsed(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function deriveConsumerStage(
  progress: StitchProgress,
  frameCount: number,
  aiQuality: AiQualityPreset
): { title: string; subtitle: string; pct: number } {
  if (progress.stageLabel && progress.stageLabel.toLowerCase().includes('waking')) {
    return {
      title: 'Waking up cloud studio...',
      subtitle: 'Starting processing studio and automatically retrying upload',
      pct: Math.max(8, Math.round(progress.serverProgress ?? 12)),
    };
  }

  // Busy cloud: the server reports the place in line ("In line: #3 · about 4 min").
  if (progress.stageLabel && progress.stageLabel.toLowerCase().startsWith('in line')) {
    return {
      title: progress.stageLabel,
      subtitle: 'Many scans right now. Yours starts automatically; you can continue in the background.',
      pct: Math.max(5, Math.min(100, Math.round(progress.serverProgress ?? 5))),
    };
  }

  if (progress.phase === 'uploading') {
    const pct = Math.max(4, Math.min(100, Math.round(progress.uploadProgress * 100)));
    const title =
      progress.stageLabel && progress.stageLabel.trim().length > 0
        ? progress.stageLabel
        : progress.uploadProgress < 0.16
          ? `Optimizing ${frameCount} frames...`
          : `Uploading ${frameCount} frames...`;
    return {
      title,
      subtitle: 'Sending compressed sphere captures reliably in small parallel chunks',
      pct,
    };
  }

  const serverPct = Math.max(8, Math.min(100, Math.round(progress.serverProgress ?? 18)));
  if (progress.phase === 'enhancing' || serverPct >= 70) {
    return {
      title: aiQuality === '2k' ? 'Enhancing 2.5K detail...' : 'Enhancing 4K detail...',
      subtitle: 'Refining crisp indoor edges & balanced lighting',
      pct: serverPct,
    };
  }

  if (serverPct >= 48) {
    return {
      title: 'Blending seamless walls...',
      subtitle: 'Harmonizing exposure across every wall & ceiling transition',
      pct: serverPct,
    };
  }

  return {
    title: 'Aligning 360° room view...',
    subtitle: 'Matching upright walls, floors & full-sphere perspective',
    pct: serverPct,
  };
}

export function StitchingScreen({
  frameCount,
  aiQuality,
  stitchProgress,
  onContinueInBackground,
  onCancel,
}: StitchingScreenProps) {
  const insets = useSafeAreaInsets();
  const outerSpin = useRef(new Animated.Value(0)).current;
  const glowPulse = useRef(new Animated.Value(0.92)).current;

  useEffect(() => {
    const spinAnim = Animated.loop(
      Animated.timing(outerSpin, {
        toValue: 1,
        duration: 3400,
        easing: Easing.linear,
        useNativeDriver: true,
      })
    );
    const pulseAnim = Animated.loop(
      Animated.sequence([
        Animated.timing(glowPulse, {
          toValue: 1.07,
          duration: 1300,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
        Animated.timing(glowPulse, {
          toValue: 0.92,
          duration: 1300,
          easing: Easing.inOut(Easing.ease),
          useNativeDriver: true,
        }),
      ])
    );

    spinAnim.start();
    pulseAnim.start();

    return () => {
      spinAnim.stop();
      pulseAnim.stop();
    };
  }, [glowPulse, outerSpin]);

  const spinRotate = outerSpin.interpolate({
    inputRange: [0, 1],
    outputRange: ['0deg', '360deg'],
  });

  const stage = deriveConsumerStage(stitchProgress, frameCount, aiQuality);
  const isUploadedToCloud = stitchProgress.phase !== 'uploading';

  // Smoothly eases the displayed percentage toward each new backend poll result instead of
  // jumping between the sparse real milestones, and keeps trickling upward on a soft ceiling
  // between polls so the bar never looks frozen while a slow pipeline step (e.g. feature
  // matching, blending) is still running between updates.
  const [displayedPct, setDisplayedPct] = useState(stage.pct);
  const displayedPctRef = useRef(stage.pct);
  const serverPctRef = useRef(stage.pct);
  serverPctRef.current = stage.pct;

  useEffect(() => {
    const interval = setInterval(() => {
      const serverPct = serverPctRef.current;
      const current = displayedPctRef.current;
      const softCeiling = serverPct >= 100 ? 100 : Math.min(99, serverPct + 6);
      let next = current;
      if (current < serverPct) {
        next = current + (serverPct - current) * 0.35;
        if (serverPct - next < 0.3) next = serverPct;
      } else if (current < softCeiling) {
        next = current + 0.25;
      }
      next = Math.min(next, softCeiling);
      if (Math.abs(next - current) > 0.01) {
        displayedPctRef.current = next;
        setDisplayedPct(next);
      }
    }, 250);
    return () => clearInterval(interval);
  }, []);

  const roundedPct = Math.round(displayedPct);
  const ringSize = 184;
  const ringStroke = 5;
  const ringRadius = (ringSize - ringStroke * 2) / 2;
  const circumference = 2 * Math.PI * ringRadius;
  const dashOffset = circumference * (1 - displayedPct / 100);

  return (
    <View
      style={[
        styles.root,
        {
          paddingTop: Math.max(24, insets.top + 16),
          paddingBottom: Math.max(24, insets.bottom + 18),
        },
      ]}
    >
      {/* Top Clarity Badge & Elapsed Timer */}
      <View style={styles.topRow}>
        <View style={styles.qualityPill}>
          <View style={styles.yellowDot} />
          <Text style={styles.qualityText}>
            {aiQuality === '2k' ? '2.5K STANDARD CLARITY' : '4K ULTRA CLARITY'}
          </Text>
        </View>
        <Text style={styles.timerText}>{formatElapsed(stitchProgress.elapsedSeconds)}</Text>
      </View>

      {/* Center Branded Boring360 Logo + Yellow/Black Circular Progress Ring */}
      <View style={styles.centerStage}>
        <View style={styles.orbitalBox}>
          {/* Pulsing soft yellow ambient aura */}
          <Animated.View style={[styles.auraRing, { transform: [{ scale: glowPulse }] }]} />

          {/* Determinate Yellow Progress Circle */}
          <Svg width={ringSize} height={ringSize} style={styles.progressSvg}>
            <Circle
              cx={ringSize / 2}
              cy={ringSize / 2}
              r={ringRadius}
              stroke="#1E3F28"
              strokeWidth={ringStroke}
              fill="none"
            />
            <Circle
              cx={ringSize / 2}
              cy={ringSize / 2}
              r={ringRadius}
              stroke={colors.accent}
              strokeWidth={ringStroke}
              strokeLinecap="round"
              fill="none"
              strokeDasharray={`${circumference} ${circumference}`}
              strokeDashoffset={dashOffset}
              transform={`rotate(-90 ${ringSize / 2} ${ringSize / 2})`}
            />
          </Svg>

          {/* Subtle orbiting specular highlight arc */}
          <Animated.View style={[styles.orbitHighlight, { transform: [{ rotate: spinRotate }] }]}>
            <Svg width={ringSize} height={ringSize} viewBox={`0 0 ${ringSize} ${ringSize}`}>
              <Path
                d={`M ${ringSize / 2} ${ringStroke} A ${ringRadius} ${ringRadius} 0 0 1 ${ringSize - ringStroke} ${ringSize / 2}`}
                fill="none"
                stroke="rgba(242, 183, 5, 0.55)"
                strokeWidth={2}
                strokeLinecap="round"
              />
            </Svg>
          </Animated.View>

          {/* Center Circular Boring360 App Logo */}
          <View style={styles.logoCircle}>
            <Image source={BORING360_LOGO} style={styles.logoImage} resizeMode="cover" />
          </View>
        </View>

        <View style={styles.stageTextBlock}>
          <Text style={styles.stageTitle}>{stage.title}</Text>
          <Text style={styles.stageSub}>{stage.subtitle}</Text>
        </View>

        {/* Smooth Yellow Progress Bar */}
        <View style={styles.progressWrap}>
          <View style={styles.progressTrack}>
            <View style={[styles.progressFill, { width: `${displayedPct}%` }]} />
          </View>
          <View style={styles.metaRow}>
            <Text style={styles.metaLabel}>{frameCount} sphere photos</Text>
            <Text style={styles.metaPct}>{roundedPct}%</Text>
          </View>
        </View>

        {isUploadedToCloud ? (
          <View style={styles.reassuranceCard}>
            <View style={styles.reassuranceHeader}>
              <Ionicons name="cloud-done-outline" size={18} color={colors.accent} />
              <Text style={styles.reassuranceTitle}>Stitching in the Cloud</Text>
            </View>
            <Text style={styles.reassuranceBody}>
              Your frames are safely uploaded. Feel free to leave or close the app; we'll notify you on your phone as soon as your 360° panorama is ready.
            </Text>
          </View>
        ) : null}
      </View>

      {/* Bottom Background / Cancel Actions */}
      <View style={styles.bottomActions}>
        {isUploadedToCloud && onContinueInBackground ? (
          <Pressable
            onPress={onContinueInBackground}
            style={({ pressed }) => [styles.backgroundBtn, pressed && styles.pressed]}
            accessibilityLabel="Continue stitching in background"
          >
            <Ionicons name="notifications-outline" size={18} color={colors.accent} />
            <Text style={styles.backgroundBtnText}>Continue in Background</Text>
          </Pressable>
        ) : null}

        <Pressable
          onPress={onCancel}
          style={({ pressed }) => [styles.cancelBtn, pressed && styles.pressed]}
          accessibilityLabel="Cancel stitching"
        >
          <Ionicons name="close-circle-outline" size={18} color={colors.textSecondary} />
          <Text style={styles.cancelText}>Cancel Processing</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
    paddingHorizontal: spacing.xl,
    justifyContent: 'space-between',
  },
  topRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  qualityPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: radii.pill,
    backgroundColor: accentAlpha(0.14),
    borderWidth: 1,
    borderColor: accentAlpha(0.45),
  },
  yellowDot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: colors.accent,
  },
  qualityText: {
    color: '#F2B705',
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.7,
  },
  timerText: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 13,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  centerStage: {
    alignItems: 'center',
    gap: 24,
  },
  orbitalBox: {
    width: 184,
    height: 184,
    alignItems: 'center',
    justifyContent: 'center',
  },
  auraRing: {
    position: 'absolute',
    width: 158,
    height: 158,
    borderRadius: 79,
    backgroundColor: accentAlpha(0.08),
    borderWidth: 1,
    borderColor: 'rgba(242, 183, 5, 0.18)',
  },
  progressSvg: {
    position: 'absolute',
  },
  orbitHighlight: {
    position: 'absolute',
    width: 184,
    height: 184,
  },
  logoCircle: {
    width: 114,
    height: 114,
    borderRadius: 57,
    backgroundColor: colors.panel,
    borderWidth: 2,
    borderColor: '#1E3F28',
    overflow: 'hidden',
    alignItems: 'center',
    justifyContent: 'center',
  },
  logoImage: {
    width: 114,
    height: 114,
  },
  stageTextBlock: {
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
  },
  stageTitle: {
    color: '#F6FAF1',
    fontSize: 21,
    fontWeight: '800',
    letterSpacing: -0.4,
    textAlign: 'center',
  },
  stageSub: {
    color: colors.textSecondary,
    fontSize: 13.5,
    lineHeight: 20,
    textAlign: 'center',
  },
  progressWrap: {
    width: '100%',
    maxWidth: 320,
    gap: 8,
  },
  progressTrack: {
    height: 6,
    borderRadius: 3,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: '#1E3F28',
    overflow: 'hidden',
  },
  progressFill: {
    height: '100%',
    borderRadius: 3,
    backgroundColor: colors.accent,
  },
  metaRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  metaLabel: {
    color: colors.textMuted,
    fontSize: 12,
    fontWeight: '500',
  },
  metaPct: {
    color: colors.accent,
    fontFamily: monoFont,
    fontSize: 12,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
  reassuranceCard: {
    width: '100%',
    maxWidth: 340,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: accentAlpha(0.30),
    paddingHorizontal: 16,
    paddingVertical: 14,
    gap: 6,
  },
  reassuranceHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  reassuranceTitle: {
    color: '#F2B705',
    fontSize: 14,
    fontWeight: '700',
  },
  reassuranceBody: {
    color: colors.textSecondary,
    fontSize: 12.5,
    lineHeight: 18,
  },
  bottomActions: {
    alignItems: 'center',
    gap: 10,
  },
  backgroundBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingHorizontal: 22,
    height: 46,
    borderRadius: radii.pill,
    backgroundColor: accentAlpha(0.14),
    borderWidth: 1,
    borderColor: accentAlpha(0.45),
  },
  backgroundBtnText: {
    color: '#F2B705',
    fontSize: 14,
    fontWeight: '700',
  },
  cancelBtn: {
    alignSelf: 'center',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 18,
    height: 44,
    borderRadius: radii.pill,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: '#1E3F28',
  },
  cancelText: {
    color: colors.textSecondary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  pressed: {
    opacity: 0.72,
  },
});
