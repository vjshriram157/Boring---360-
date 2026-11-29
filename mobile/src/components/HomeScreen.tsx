import React, { useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { SphereLogo } from './SphereLogo';
import { colors, monoFont, radii, spacing } from '../theme';
import type {
  AiQualityPreset,
  AppUserSession,
  PanoramaHistoryItem,
  StitchProgress,
} from '../types';

interface HomeScreenProps {
  user: AppUserSession;
  aiQuality: AiQualityPreset;
  serverUrl: string;
  history: PanoramaHistoryItem[];
  stitchProgress: StitchProgress | null;
  stitchError: string | null;
  onStartCapture: () => void;
  onUploadGallery: () => void;
  onOpenAccount: () => void;
  onOpenServerSettings: () => void;
  onOpenProTips: () => void;
  onChangeAiQuality: (quality: AiQualityPreset) => void;
  onCancelStitch: () => void;
  onDismissError: () => void;
  onOpenPanorama: (item: PanoramaHistoryItem) => void;
}

function formatElapsed(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function HomeScreen({
  user,
  aiQuality,
  serverUrl,
  history,
  stitchProgress,
  stitchError,
  onStartCapture,
  onUploadGallery,
  onOpenAccount,
  onOpenServerSettings,
  onOpenProTips,
  onChangeAiQuality,
  onCancelStitch,
  onDismissError,
  onOpenPanorama,
}: HomeScreenProps) {
  const insets = useSafeAreaInsets();
  const [menuOpen, setMenuOpen] = useState(false);
  const [qualityModalOpen, setQualityModalOpen] = useState(false);
  const [aboutModalOpen, setAboutModalOpen] = useState(false);

  const isStitching = stitchProgress !== null;

  const progressPct = stitchProgress
    ? stitchProgress.phase === 'uploading'
      ? Math.max(6, Math.round(stitchProgress.uploadProgress * 100))
      : Math.max(12, Math.min(100, Math.round(stitchProgress.serverProgress ?? 20)))
    : 0;

  return (
    <View style={[styles.root, { paddingTop: insets.top + 8, paddingBottom: Math.max(16, insets.bottom + 12) }]}>
      {/* Clean Header with Boring360 branding + Three-Dot Menu */}
      <View style={styles.header}>
        <View style={styles.brandRow}>
          <View style={styles.logoFrame}>
            <SphereLogo size={26} />
          </View>
          <View>
            <Text style={styles.brandName}>Boring360</Text>
            <Text style={styles.brandTag}>Boring360 360° Studio</Text>
          </View>
        </View>

        <Pressable
          onPress={() => setMenuOpen(true)}
          style={({ pressed }) => [styles.menuBtn, pressed && styles.pressed]}
          accessibilityLabel="Open menu"
          hitSlop={8}
        >
          <Ionicons name="ellipsis-vertical" size={20} color={colors.textPrimary} />
        </Pressable>
      </View>

      <ScrollView
        contentContainerStyle={styles.scrollContent}
        showsVerticalScrollIndicator={false}
      >
        {/* Active Cloud Stitch Progress / Error Card */}
        {stitchProgress ? (
          <View style={styles.statusCard}>
            <View style={styles.statusHeader}>
              <ActivityIndicator size="small" color={colors.ok} />
              <Text style={styles.statusTitle} numberOfLines={1}>
                {stitchProgress.phase === 'uploading'
                  ? `Uploading photos (${Math.round(stitchProgress.uploadProgress * 100)}%)...`
                  : stitchProgress.stageLabel || 'Preparing cloud studio...'}
              </Text>
              <Text style={styles.statusTimer}>{formatElapsed(stitchProgress.elapsedSeconds)}</Text>
              <Pressable onPress={onCancelStitch} hitSlop={8} accessibilityLabel="Cancel stitching">
                <Ionicons name="close" size={18} color={colors.textSecondary} />
              </Pressable>
            </View>
            <View style={styles.progressTrack}>
              <View style={[styles.progressFill, { width: `${progressPct}%` }]} />
            </View>
          </View>
        ) : stitchError ? (
          <View style={[styles.statusCard, styles.errorCard]}>
            <View style={styles.statusHeader}>
              <Ionicons name="alert-circle-outline" size={18} color={colors.danger} />
              <Text style={styles.errorText} numberOfLines={2}>
                {stitchError}
              </Text>
              <Pressable onPress={onDismissError} hitSlop={8} accessibilityLabel="Dismiss error">
                <Ionicons name="close" size={18} color={colors.textSecondary} />
              </Pressable>
            </View>
          </View>
        ) : null}

        {/* Hero Intro */}
        <View style={styles.heroBlock}>
          <View style={styles.qualityPill}>
            <View style={styles.qualityDot} />
            <Text style={styles.qualityPillText}>
              {aiQuality === '4k' ? '4K ULTRA CLARITY' : '2K STANDARD CLARITY'}
            </Text>
          </View>
          <Text style={styles.heroTitle}>Create lifelike 360° spheres.</Text>
          <Text style={styles.heroSubtitle}>
            Capture a guided 34-frame room sphere or upload existing photos for seamless 360° stitching and 4K clarity enhancement.
          </Text>
        </View>

        {/* Action Card 1: Capture 360° Panorama */}
        <Pressable
          onPress={onStartCapture}
          disabled={isStitching}
          style={({ pressed }) => [
            styles.primaryCard,
            pressed && !isStitching && styles.cardPressed,
            isStitching && styles.disabled,
          ]}
          accessibilityLabel="Capture 360 degree panorama"
        >
          <View style={styles.cardTopRow}>
            <View style={[styles.cardIconWrap, styles.primaryIconWrap]}>
              <Ionicons name="aperture-outline" size={24} color="#FACC15" />
            </View>
            <View style={styles.guidedBadge}>
              <Text style={styles.guidedBadgeText}>34-FRAME SPHERE</Text>
            </View>
          </View>

          <Text style={styles.cardTitle}>Capture 360° Panorama</Text>
          <Text style={styles.cardBody}>
            Guided room capture with automatic horizon leveling, optical focus lock, and blur guard.
          </Text>

          <View style={styles.primaryCtaPill}>
            <Text style={styles.primaryCtaText}>Launch Guided Camera</Text>
            <Ionicons name="arrow-forward" size={17} color="#09090B" />
          </View>
        </Pressable>

        {/* Action Card 2: Upload Photos to Stitch */}
        <Pressable
          onPress={onUploadGallery}
          disabled={isStitching}
          style={({ pressed }) => [
            styles.secondaryCard,
            pressed && !isStitching && styles.cardPressed,
            isStitching && styles.disabled,
          ]}
          accessibilityLabel="Upload photos to stitch"
        >
          <View style={styles.cardTopRow}>
            <View style={[styles.cardIconWrap, styles.secondaryIconWrap]}>
              <Ionicons name="images-outline" size={22} color={colors.textPrimary} />
            </View>
            <View style={styles.libraryBadge}>
              <Text style={styles.libraryBadgeText}>UP TO 30 PHOTOS</Text>
            </View>
          </View>

          <Text style={styles.cardTitle}>Upload Photos to Stitch</Text>
          <Text style={styles.cardBody}>
            Select overlapping shots from your photo library to automatically align, stitch, and enhance in 360°.
          </Text>

          <View style={styles.cardFooter}>
            <Text style={styles.secondaryCtaText}>Select from Gallery</Text>
            <Ionicons name="chevron-forward" size={17} color={colors.textSecondary} />
          </View>
        </Pressable>

        {/* Recent Stitched Panoramas */}
        {history.length > 0 ? (
          <View style={styles.recentSection}>
            <Text style={styles.sectionLabel}>RECENT PANORAMAS</Text>
            <View style={styles.recentList}>
              {history.slice(0, 4).map((item) => (
                <Pressable
                  key={item.job_id}
                  onPress={() => onOpenPanorama(item)}
                  style={({ pressed }) => [styles.recentCard, pressed && styles.cardPressed]}
                >
                  <Image source={{ uri: item.fullImageUrl }} style={styles.recentThumb} resizeMode="cover" />
                  <View style={styles.recentMeta}>
                    <Text style={styles.recentTitle}>
                      {item.is_full_360 ? 'Full 360° Sphere' : 'Wide Panorama'}
                    </Text>
                    <Text style={styles.recentSub}>
                      {item.width && item.height ? `${item.width}×${item.height}` : 'HD'} · {item.frameCount} photos
                    </Text>
                  </View>
                  <Ionicons name="globe-outline" size={18} color={colors.ok} />
                </Pressable>
              ))}
            </View>
          </View>
        ) : null}
      </ScrollView>

      {/* Three-Dot Consumer Menu */}
      <Modal
        visible={menuOpen}
        animationType="fade"
        transparent
        onRequestClose={() => setMenuOpen(false)}
      >
        <Pressable style={styles.menuBackdrop} onPress={() => setMenuOpen(false)}>
          <Pressable
            style={[styles.menuCard, { top: insets.top + 58 }]}
            onPress={(e) => e.stopPropagation()}
          >
            <Pressable
              onPress={() => {
                setMenuOpen(false);
                onOpenAccount();
              }}
              style={({ pressed }) => [styles.menuItem, pressed && styles.menuItemPressed]}
            >
              <Ionicons name="person-circle-outline" size={20} color={colors.textPrimary} />
              <View style={styles.menuTextCol}>
                <Text style={styles.menuItemTitle}>Account</Text>
                <Text style={styles.menuItemSub} numberOfLines={1}>
                  {user.mode === 'firebase' ? user.email || user.displayName || 'Signed in' : 'Guest session'}
                </Text>
              </View>
            </Pressable>

            <View style={styles.menuDivider} />

            <Pressable
              onPress={() => {
                setMenuOpen(false);
                setQualityModalOpen(true);
              }}
              style={({ pressed }) => [styles.menuItem, pressed && styles.menuItemPressed]}
            >
              <Ionicons name="sparkles-outline" size={20} color="#FACC15" />
              <View style={styles.menuTextCol}>
                <Text style={styles.menuItemTitle}>Output Clarity</Text>
                <Text style={styles.menuItemSub}>
                  {aiQuality === '4k' ? '4K Ultra Clarity' : '2K Standard Clarity'}
                </Text>
              </View>
            </Pressable>

            <View style={styles.menuDivider} />

            <Pressable
              onPress={() => {
                setMenuOpen(false);
                onOpenServerSettings();
              }}
              style={({ pressed }) => [styles.menuItem, pressed && styles.menuItemPressed]}
            >
              <Ionicons name="cloud-outline" size={20} color="#FACC15" />
              <View style={styles.menuTextCol}>
                <Text style={styles.menuItemTitle}>Studio Server URL</Text>
                <Text style={styles.menuItemSub} numberOfLines={1}>
                  {serverUrl.replace(/^https?:\/\//i, '')}
                </Text>
              </View>
            </Pressable>

            <View style={styles.menuDivider} />

            <Pressable
              onPress={() => {
                setMenuOpen(false);
                onOpenProTips();
              }}
              style={({ pressed }) => [styles.menuItem, pressed && styles.menuItemPressed]}
            >
              <Ionicons name="compass-outline" size={20} color={colors.textPrimary} />
              <View style={styles.menuTextCol}>
                <Text style={styles.menuItemTitle}>Pro Capture Tips</Text>
                <Text style={styles.menuItemSub}>4-step posture & nodal guide</Text>
              </View>
            </Pressable>

            <View style={styles.menuDivider} />

            <Pressable
              onPress={() => {
                setMenuOpen(false);
                setAboutModalOpen(true);
              }}
              style={({ pressed }) => [styles.menuItem, pressed && styles.menuItemPressed]}
            >
              <Ionicons name="information-circle-outline" size={20} color={colors.textPrimary} />
              <View style={styles.menuTextCol}>
                <Text style={styles.menuItemTitle}>About Boring360</Text>
                <Text style={styles.menuItemSub}>Version & privacy</Text>
              </View>
            </Pressable>
          </Pressable>
        </Pressable>
      </Modal>

      {/* AI Quality Picker Sheet */}
      <Modal
        visible={qualityModalOpen}
        animationType="slide"
        transparent
        onRequestClose={() => setQualityModalOpen(false)}
      >
        <View style={styles.sheetBackdrop}>
          <View style={[styles.sheetCard, { paddingBottom: Math.max(insets.bottom, 16) + 12 }]}>
            <View style={styles.sheetHeader}>
              <Text style={styles.sheetTitle}>Output Clarity</Text>
              <Pressable
                onPress={() => setQualityModalOpen(false)}
                style={({ pressed }) => [styles.sheetClose, pressed && styles.pressed]}
                hitSlop={8}
              >
                <Ionicons name="close" size={18} color={colors.textPrimary} />
              </Pressable>
            </View>

            <Text style={styles.sheetHint}>
              Choose resolution and detail level for your finished 360° panorama.
            </Text>

            <Pressable
              onPress={() => {
                onChangeAiQuality('4k');
                setQualityModalOpen(false);
              }}
              style={({ pressed }) => [
                styles.qualityOption,
                aiQuality === '4k' && styles.qualityOptionSelected,
                pressed && styles.cardPressed,
              ]}
            >
              <View style={styles.qualityOptionText}>
                <Text style={styles.qualityOptionTitle}>4K Ultra Clarity</Text>
                <Text style={styles.qualityOptionSub}>
                  4096×2048 full resolution · Maximum indoor detail & balanced lighting
                </Text>
              </View>
              <Ionicons
                name={aiQuality === '4k' ? 'checkmark-circle' : 'ellipse-outline'}
                size={22}
                color={aiQuality === '4k' ? colors.ok : colors.textMuted}
              />
            </Pressable>

            <Pressable
              onPress={() => {
                onChangeAiQuality('2k');
                setQualityModalOpen(false);
              }}
              style={({ pressed }) => [
                styles.qualityOption,
                aiQuality === '2k' && styles.qualityOptionSelected,
                pressed && styles.cardPressed,
              ]}
            >
              <View style={styles.qualityOptionText}>
                <Text style={styles.qualityOptionTitle}>2K Standard Clarity</Text>
                <Text style={styles.qualityOptionSub}>
                  2048×1024 crisp resolution · Faster processing & lighter file size
                </Text>
              </View>
              <Ionicons
                name={aiQuality === '2k' ? 'checkmark-circle' : 'ellipse-outline'}
                size={22}
                color={aiQuality === '2k' ? colors.ok : colors.textMuted}
              />
            </Pressable>
          </View>
        </View>
      </Modal>

      {/* About Boring360 Sheet */}
      <Modal
        visible={aboutModalOpen}
        animationType="slide"
        transparent
        onRequestClose={() => setAboutModalOpen(false)}
      >
        <View style={styles.sheetBackdrop}>
          <View style={[styles.sheetCard, { paddingBottom: Math.max(insets.bottom, 16) + 12 }]}>
            <View style={styles.sheetHeader}>
              <Text style={styles.sheetTitle}>About Boring360</Text>
              <Pressable
                onPress={() => setAboutModalOpen(false)}
                style={({ pressed }) => [styles.sheetClose, pressed && styles.pressed]}
                hitSlop={8}
              >
                <Ionicons name="close" size={18} color={colors.textPrimary} />
              </Pressable>
            </View>

            <View style={styles.aboutHero}>
              <SphereLogo size={42} />
              <View style={styles.aboutTextCol}>
                <Text style={styles.aboutAppName}>Boring360</Text>
                <Text style={styles.aboutVersion}>Version 1.0.0</Text>
              </View>
            </View>

            <View style={styles.aboutBox}>
              <Text style={styles.aboutBoxTitle}>Boring360 360° Studio</Text>
              <Text style={styles.aboutBoxBody}>
                Guided spatial alignment, automatic horizon leveling, optical focus verification, seamless light & wall blending, and 4K clarity enhancement for crisp indoor rooms and vistas.
              </Text>
            </View>

            <View style={styles.aboutBox}>
              <Text style={styles.aboutBoxTitle}>Privacy First</Text>
              <Text style={styles.aboutBoxBody}>
                Uploaded source photos are processed transiently only to build your panorama and discarded once your job completes. Only pan-ready panoramas you choose to save stay on your device.
              </Text>
            </View>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
    paddingHorizontal: spacing.xl,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: spacing.xl,
  },
  brandRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  logoFrame: {
    width: 42,
    height: 42,
    borderRadius: 12,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.okBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  brandName: {
    color: colors.textPrimary,
    fontSize: 20,
    fontWeight: '800',
    letterSpacing: -0.4,
  },
  brandTag: {
    color: colors.textSecondary,
    fontSize: 12,
    fontWeight: '500',
  },
  menuBtn: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  pressed: {
    opacity: 0.72,
  },
  cardPressed: {
    opacity: 0.88,
    transform: [{ scale: 0.99 }],
  },
  disabled: {
    opacity: 0.5,
  },
  scrollContent: {
    paddingBottom: 28,
    gap: 16,
  },
  statusCard: {
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.okBorder,
    padding: 14,
    gap: 10,
  },
  errorCard: {
    borderColor: colors.dangerBorder,
  },
  statusHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  statusTitle: {
    flex: 1,
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  statusTimer: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 12,
    fontVariant: ['tabular-nums'],
  },
  errorText: {
    flex: 1,
    color: '#FCA5A5',
    fontSize: 13,
    lineHeight: 18,
  },
  progressTrack: {
    height: 4,
    borderRadius: 2,
    backgroundColor: 'rgba(255,255,255,0.08)',
    overflow: 'hidden',
  },
  progressFill: {
    height: '100%',
    borderRadius: 2,
    backgroundColor: colors.ok,
  },
  heroBlock: {
    gap: 10,
    marginBottom: 4,
  },
  qualityPill: {
    alignSelf: 'flex-start',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 7,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: radii.pill,
    backgroundColor: colors.okTint,
    borderWidth: 1,
    borderColor: colors.okBorder,
  },
  qualityDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: colors.ok,
  },
  qualityPillText: {
    color: colors.ok,
    fontFamily: monoFont,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.7,
  },
  heroTitle: {
    color: colors.textPrimary,
    fontSize: 28,
    fontWeight: '800',
    letterSpacing: -0.7,
    lineHeight: 34,
  },
  heroSubtitle: {
    color: colors.textSecondary,
    fontSize: 14.5,
    lineHeight: 21,
  },
  primaryCard: {
    borderRadius: radii.lg,
    backgroundColor: '#141417',
    borderWidth: 1.5,
    borderColor: 'rgba(250, 204, 21, 0.45)',
    padding: 20,
    gap: 12,
  },
  secondaryCard: {
    borderRadius: radii.lg,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    padding: 20,
    gap: 12,
  },
  cardTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  cardIconWrap: {
    width: 46,
    height: 46,
    borderRadius: 13,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryIconWrap: {
    backgroundColor: 'rgba(250, 204, 21, 0.14)',
    borderWidth: 1,
    borderColor: 'rgba(250, 204, 21, 0.40)',
  },
  secondaryIconWrap: {
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  guidedBadge: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(250, 204, 21, 0.14)',
  },
  guidedBadgeText: {
    color: '#FEF08A',
    fontFamily: monoFont,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  libraryBadge: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: radii.pill,
    backgroundColor: colors.elevated,
  },
  libraryBadgeText: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.6,
  },
  cardTitle: {
    color: colors.textPrimary,
    fontSize: 19,
    fontWeight: '700',
    letterSpacing: -0.3,
  },
  cardBody: {
    color: colors.textSecondary,
    fontSize: 13.5,
    lineHeight: 20,
  },
  primaryCtaPill: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 6,
    paddingHorizontal: 16,
    height: 44,
    borderRadius: radii.pill,
    backgroundColor: '#FACC15',
  },
  cardFooter: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 4,
    paddingTop: 12,
    borderTopWidth: 1,
    borderTopColor: '#27272A',
  },
  primaryCtaText: {
    color: '#09090B',
    fontSize: 14.5,
    fontWeight: '800',
  },
  secondaryCtaText: {
    color: colors.textPrimary,
    fontSize: 14.5,
    fontWeight: '600',
  },
  recentSection: {
    marginTop: 6,
    gap: 10,
  },
  sectionLabel: {
    color: colors.textMuted,
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.9,
  },
  recentList: {
    gap: 10,
  },
  recentCard: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    padding: 10,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  recentThumb: {
    width: 68,
    height: 36,
    borderRadius: 6,
    backgroundColor: colors.elevated,
  },
  recentMeta: {
    flex: 1,
    gap: 2,
  },
  recentTitle: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  recentSub: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 11.5,
  },
  menuBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.45)',
  },
  menuCard: {
    position: 'absolute',
    right: spacing.xl,
    width: 248,
    borderRadius: radii.md,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    overflow: 'hidden',
    shadowColor: '#000',
    shadowOpacity: 0.45,
    shadowRadius: 16,
    elevation: 10,
  },
  menuItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    paddingHorizontal: 15,
    paddingVertical: 13,
  },
  menuItemPressed: {
    backgroundColor: colors.elevated,
  },
  menuTextCol: {
    flex: 1,
    gap: 1,
  },
  menuItemTitle: {
    color: colors.textPrimary,
    fontSize: 14,
    fontWeight: '600',
  },
  menuItemSub: {
    color: colors.textSecondary,
    fontSize: 11.5,
  },
  menuDivider: {
    height: 1,
    backgroundColor: colors.borderSubtle,
  },
  sheetBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.74)',
    justifyContent: 'flex-end',
  },
  sheetCard: {
    backgroundColor: colors.panel,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    borderTopWidth: 1,
    borderColor: colors.borderSubtle,
    padding: spacing.xl,
    gap: 14,
  },
  sheetHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  sheetTitle: {
    color: colors.textPrimary,
    fontSize: 18,
    fontWeight: '700',
  },
  sheetClose: {
    width: 32,
    height: 32,
    borderRadius: 16,
    backgroundColor: colors.elevated,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sheetHint: {
    color: colors.textSecondary,
    fontSize: 13,
    lineHeight: 19,
  },
  qualityOption: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
    padding: 15,
    borderRadius: radii.md,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  qualityOptionSelected: {
    backgroundColor: 'rgba(250, 204, 21, 0.12)',
    borderColor: colors.okBorder,
  },
  qualityOptionText: {
    flex: 1,
    gap: 3,
  },
  qualityOptionTitle: {
    color: colors.textPrimary,
    fontSize: 15,
    fontWeight: '700',
  },
  qualityOptionSub: {
    color: colors.textSecondary,
    fontSize: 12.5,
    lineHeight: 17,
  },
  aboutHero: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 14,
    paddingVertical: 4,
  },
  aboutTextCol: {
    gap: 2,
  },
  aboutAppName: {
    color: colors.textPrimary,
    fontSize: 19,
    fontWeight: '800',
  },
  aboutVersion: {
    color: colors.ok,
    fontFamily: monoFont,
    fontSize: 12,
    fontWeight: '600',
  },
  aboutBox: {
    padding: 14,
    borderRadius: radii.md,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    gap: 5,
  },
  aboutBoxTitle: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '700',
  },
  aboutBoxBody: {
    color: colors.textSecondary,
    fontSize: 13,
    lineHeight: 19,
  },
});
