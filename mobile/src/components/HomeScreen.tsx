import React, { useState } from 'react';
import {
  ActivityIndicator,
  Alert,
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
  SavedPanoramaItem,
  StitchProgress,
} from '../types';

interface HomeScreenProps {
  user: AppUserSession;
  aiQuality: AiQualityPreset;
  serverUrl: string;
  savedPanoramas: SavedPanoramaItem[];
  stitchProgress: StitchProgress | null;
  stitchError: string | null;
  onStartCapture: () => void;
  onUploadGallery: () => void;
  onOpenAccount: () => void;
  onOpenServerSettings: () => void;
  onOpenProTips: () => void;
  onChangeAiQuality: (quality: AiQualityPreset) => void;
  onResumeStitchView?: () => void;
  onCancelStitch: () => void;
  onDismissError: () => void;
  onOpenSavedPanorama: (item: SavedPanoramaItem) => void;
  onDeleteSavedPanorama: (id: string) => void;
}

function formatElapsed(totalSeconds: number): string {
  const mins = Math.floor(totalSeconds / 60);
  const secs = totalSeconds % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function formatSavedDate(timestamp: number): string {
  try {
    const d = new Date(timestamp);
    const now = new Date();
    const sameDay =
      d.getFullYear() === now.getFullYear() &&
      d.getMonth() === now.getMonth() &&
      d.getDate() === now.getDate();
    const timeStr = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    if (sameDay) {
      return `Today · ${timeStr}`;
    }
    const dateStr = d.toLocaleDateString([], { month: 'short', day: 'numeric' });
    return `${dateStr} · ${timeStr}`;
  } catch {
    return 'Saved locally';
  }
}

export function HomeScreen({
  user,
  aiQuality,
  serverUrl,
  savedPanoramas,
  stitchProgress,
  stitchError,
  onStartCapture,
  onUploadGallery,
  onOpenAccount,
  onOpenServerSettings,
  onOpenProTips,
  onChangeAiQuality,
  onResumeStitchView,
  onCancelStitch,
  onDismissError,
  onOpenSavedPanorama,
  onDeleteSavedPanorama,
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

  const confirmDelete = (item: SavedPanoramaItem) => {
    Alert.alert(
      'Remove from Collection?',
      'This deletes the saved panorama from your Boring360 Home collection (your Photos app copy remains untouched).',
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Delete',
          style: 'destructive',
          onPress: () => onDeleteSavedPanorama(item.id),
        },
      ]
    );
  };

  return (
    <View style={styles.root}>
      <View style={[styles.topContainer, { paddingTop: insets.top + 8 }]}>
        {/* Clean Header with Boring360 branding + Three-Dot Menu */}
        <View style={styles.header}>
          <View style={styles.brandRow}>
            <View style={styles.logoFrame}>
              <SphereLogo size={26} />
            </View>
            <View>
              <Text style={styles.brandName}>Boring360</Text>
              <Text style={styles.brandTag}>
                {aiQuality === '4k' ? '4K Studio · Saved 360° Gallery' : '2.5K Studio · Saved 360° Gallery'}
              </Text>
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
      </View>

      <ScrollView
        contentContainerStyle={[styles.scrollContent, { paddingBottom: Math.max(24, insets.bottom + 112) }]}
        showsVerticalScrollIndicator={false}
      >
        {/* Active Cloud Stitch Progress / Error Card */}
        {stitchProgress ? (
          <Pressable
            onPress={onResumeStitchView}
            disabled={!onResumeStitchView}
            style={({ pressed }) => [styles.statusCard, pressed && onResumeStitchView && styles.cardPressed]}
          >
            <View style={styles.statusHeader}>
              <ActivityIndicator size="small" color={colors.ok} />
              <View style={styles.statusTextCol}>
                <Text style={styles.statusTitle} numberOfLines={1}>
                  {stitchProgress.phase === 'uploading'
                    ? `Uploading photos (${Math.round(stitchProgress.uploadProgress * 100)}%)...`
                    : 'Cloud Stitch in Progress…'}
                </Text>
                {stitchProgress.phase !== 'uploading' ? (
                  <Text style={styles.statusSub} numberOfLines={1}>
                    {stitchProgress.stageLabel || 'We’ll notify you when your 360° view is ready'}
                  </Text>
                ) : null}
              </View>
              <Text style={styles.statusTimer}>{formatElapsed(stitchProgress.elapsedSeconds)}</Text>
              <Pressable
                onPress={(e) => {
                  e.stopPropagation();
                  onCancelStitch();
                }}
                hitSlop={8}
                accessibilityLabel="Cancel stitching"
              >
                <Ionicons name="close" size={18} color={colors.textSecondary} />
              </Pressable>
            </View>
            <View style={styles.progressTrack}>
              <View style={[styles.progressFill, { width: `${progressPct}%` }]} />
            </View>
          </Pressable>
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

        {/* Saved 360° Collection Header */}
        <View style={styles.collectionHeader}>
          <View style={styles.collectionTitleRow}>
            <Text style={styles.collectionHeading}>Saved 360° Collection</Text>
            <View style={styles.countPill}>
              <Text style={styles.countPillText}>{savedPanoramas.length}</Text>
            </View>
          </View>
          <Text style={styles.collectionSub}>
            Tap any saved panorama to explore in 360° or Tiny Planet mode.
          </Text>
        </View>

        {/* Saved 360° Collection Cards or Empty State */}
        {savedPanoramas.length === 0 ? (
          <View style={styles.emptyCard}>
            <View style={styles.emptyIconRing}>
              <Ionicons name="planet-outline" size={32} color="#A0EA3D" />
            </View>
            <Text style={styles.emptyTitle}>No saved panoramas yet</Text>
            <Text style={styles.emptyBody}>
              Capture a 46-frame sphere or import photos to stitch. When you tap{' '}
              <Text style={styles.emptyHighlight}>Save to Gallery</Text> in the 360° viewer, your panorama will appear here offline.
            </Text>
            <Pressable
              onPress={onStartCapture}
              disabled={isStitching}
              style={({ pressed }) => [
                styles.emptyCaptureBtn,
                pressed && !isStitching && styles.cardPressed,
                isStitching && styles.disabled,
              ]}
            >
              <Ionicons name="aperture-outline" size={18} color="#0A1F15" />
              <Text style={styles.emptyCaptureBtnText}>Start 46-Frame Capture</Text>
            </Pressable>
          </View>
        ) : (
          <View style={styles.galleryList}>
            {savedPanoramas.map((item) => (
              <Pressable
                key={item.id}
                onPress={() => onOpenSavedPanorama(item)}
                style={({ pressed }) => [styles.galleryCard, pressed && styles.cardPressed]}
                accessibilityLabel={`Open ${item.title} in 360 viewer`}
              >
                <View style={styles.thumbFrame}>
                  <Image
                    source={{ uri: item.localUri }}
                    style={styles.galleryThumb}
                    resizeMode="cover"
                  />
                  <View style={styles.thumbTopBadges}>
                    <View style={styles.thumbBadgeDark}>
                      <Ionicons name="globe-outline" size={12} color="#A0EA3D" />
                      <Text style={styles.thumbBadgeText}>360°</Text>
                    </View>
                    <View style={styles.thumbBadgeDark}>
                      <Text style={styles.thumbBadgeText}>
                        {item.aiQuality !== '2k'
                          ? '4K'
                          : item.width && item.width < 2560
                            ? '2K'
                            : '2.5K'}
                        {item.isEnhanced ? ' · AI' : ''}
                      </Text>
                    </View>
                  </View>

                  <Pressable
                    onPress={(e) => {
                      e.stopPropagation();
                      confirmDelete(item);
                    }}
                    hitSlop={10}
                    style={({ pressed }) => [styles.deleteBtn, pressed && styles.pressed]}
                    accessibilityLabel={`Delete ${item.title}`}
                  >
                    <Ionicons name="trash-outline" size={16} color="#FCA5A5" />
                  </Pressable>
                </View>

                <View style={styles.galleryMetaRow}>
                  <View style={styles.galleryMetaText}>
                    <Text style={styles.galleryTitle} numberOfLines={1}>
                      {item.title}
                    </Text>
                    <Text style={styles.gallerySub} numberOfLines={1}>
                      {formatSavedDate(item.createdAt)}
                      {item.width && item.height ? ` · ${item.width}×${item.height}` : ''}
                      {item.frameCount > 0 ? ` · ${item.frameCount} shots` : ''}
                    </Text>
                  </View>
                  <View style={styles.openPill}>
                    <Text style={styles.openPillText}>View 360°</Text>
                    <Ionicons name="chevron-forward" size={14} color="#0A1F15" />
                  </View>
                </View>
              </Pressable>
            ))}
          </View>
        )}
      </ScrollView>

      {/* Sticky Bottom Capture & Import Bar */}
      <View style={[styles.bottomBar, { paddingBottom: Math.max(16, insets.bottom + 10) }]}>
        <Pressable
          onPress={onStartCapture}
          disabled={isStitching}
          style={({ pressed }) => [
            styles.captureFab,
            pressed && !isStitching && styles.cardPressed,
            isStitching && styles.disabled,
          ]}
          accessibilityLabel="Capture new 360 panorama"
        >
          <Ionicons name="add" size={20} color="#0A1F15" />
          <Text style={styles.captureFabText}>Capture 360°</Text>
        </Pressable>

        <Pressable
          onPress={onUploadGallery}
          disabled={isStitching}
          style={({ pressed }) => [
            styles.importBtn,
            pressed && !isStitching && styles.cardPressed,
            isStitching && styles.disabled,
          ]}
          accessibilityLabel="Import photos to stitch"
        >
          <Ionicons name="images-outline" size={19} color={colors.textPrimary} />
          <Text style={styles.importBtnText}>Import</Text>
        </Pressable>
      </View>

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
              <Ionicons name="sparkles-outline" size={20} color="#A0EA3D" />
              <View style={styles.menuTextCol}>
                <Text style={styles.menuItemTitle}>Output Clarity</Text>
                <Text style={styles.menuItemSub}>
                  {aiQuality === '4k' ? '4K Ultra Clarity' : '2.5K Standard Clarity'}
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
              <Ionicons name="cloud-outline" size={20} color="#A0EA3D" />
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
                <Text style={styles.qualityOptionTitle}>2.5K Standard Clarity · Default</Text>
                <Text style={styles.qualityOptionSub}>
                  2560×1280 (2.5K) crisp resolution · Faster processing & lighter file size
                </Text>
              </View>
              <Ionicons
                name={aiQuality === '2k' ? 'checkmark-circle' : 'ellipse-outline'}
                size={22}
                color={aiQuality === '2k' ? colors.ok : colors.textMuted}
              />
            </Pressable>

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
  },
  topContainer: {
    paddingHorizontal: spacing.xl,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: spacing.md,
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
    paddingHorizontal: spacing.xl,
    paddingTop: 6,
    gap: 16,
  },
  collectionHeader: {
    gap: 4,
  },
  collectionTitleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  collectionHeading: {
    color: colors.textPrimary,
    fontSize: 22,
    fontWeight: '800',
    letterSpacing: -0.5,
  },
  countPill: {
    minWidth: 26,
    height: 24,
    paddingHorizontal: 8,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(160, 234, 61, 0.14)',
    borderWidth: 1,
    borderColor: 'rgba(160, 234, 61, 0.35)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  countPillText: {
    color: '#A0EA3D',
    fontFamily: monoFont,
    fontSize: 12,
    fontWeight: '700',
  },
  collectionSub: {
    color: colors.textSecondary,
    fontSize: 13.5,
    lineHeight: 19,
  },
  emptyCard: {
    marginTop: 12,
    borderRadius: radii.lg,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    padding: 26,
    alignItems: 'center',
    gap: 12,
  },
  emptyIconRing: {
    width: 68,
    height: 68,
    borderRadius: 34,
    backgroundColor: 'rgba(160, 234, 61, 0.10)',
    borderWidth: 1,
    borderColor: 'rgba(160, 234, 61, 0.32)',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 4,
  },
  emptyTitle: {
    color: colors.textPrimary,
    fontSize: 18,
    fontWeight: '700',
    letterSpacing: -0.3,
  },
  emptyBody: {
    color: colors.textSecondary,
    fontSize: 13.5,
    lineHeight: 20,
    textAlign: 'center',
  },
  emptyHighlight: {
    color: colors.textPrimary,
    fontWeight: '700',
  },
  emptyCaptureBtn: {
    marginTop: 6,
    height: 44,
    paddingHorizontal: 20,
    borderRadius: radii.pill,
    backgroundColor: '#A0EA3D',
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  emptyCaptureBtnText: {
    color: '#0A1F15',
    fontSize: 14,
    fontWeight: '800',
  },
  galleryList: {
    gap: 14,
  },
  galleryCard: {
    borderRadius: radii.lg,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    overflow: 'hidden',
  },
  thumbFrame: {
    position: 'relative',
    width: '100%',
    aspectRatio: 2,
    backgroundColor: colors.canvas,
  },
  galleryThumb: {
    width: '100%',
    height: '100%',
  },
  thumbTopBadges: {
    position: 'absolute',
    top: 10,
    left: 10,
    flexDirection: 'row',
    gap: 6,
  },
  thumbBadgeDark: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: radii.pill,
    backgroundColor: 'rgba(9, 9, 11, 0.78)',
    borderWidth: 1,
    borderColor: 'rgba(255, 255, 255, 0.14)',
  },
  thumbBadgeText: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.4,
  },
  deleteBtn: {
    position: 'absolute',
    top: 10,
    right: 10,
    width: 34,
    height: 34,
    borderRadius: 17,
    backgroundColor: 'rgba(9, 9, 11, 0.78)',
    borderWidth: 1,
    borderColor: 'rgba(252, 165, 165, 0.28)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  galleryMetaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
    paddingHorizontal: 14,
    paddingVertical: 13,
  },
  galleryMetaText: {
    flex: 1,
    gap: 3,
  },
  galleryTitle: {
    color: colors.textPrimary,
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.2,
  },
  gallerySub: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 11.5,
  },
  openPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    height: 32,
    paddingHorizontal: 12,
    borderRadius: radii.pill,
    backgroundColor: '#A0EA3D',
  },
  openPillText: {
    color: '#0A1F15',
    fontSize: 12.5,
    fontWeight: '800',
  },
  bottomBar: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    paddingHorizontal: spacing.xl,
    paddingTop: 12,
    backgroundColor: 'rgba(9, 9, 11, 0.94)',
    borderTopWidth: 1,
    borderTopColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  captureFab: {
    flex: 1,
    height: 50,
    borderRadius: radii.pill,
    backgroundColor: '#A0EA3D',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  captureFabText: {
    color: '#0A1F15',
    fontSize: 15,
    fontWeight: '800',
    letterSpacing: -0.2,
  },
  importBtn: {
    height: 50,
    paddingHorizontal: 16,
    borderRadius: radii.pill,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  importBtnText: {
    color: colors.textPrimary,
    fontSize: 14,
    fontWeight: '600',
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
  statusTextCol: {
    flex: 1,
    gap: 2,
  },
  statusTitle: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '700',
  },
  statusSub: {
    color: colors.textSecondary,
    fontSize: 11.5,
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
    backgroundColor: '#11291C',
    borderWidth: 1.5,
    borderColor: 'rgba(160, 234, 61, 0.45)',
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
    backgroundColor: 'rgba(160, 234, 61, 0.14)',
    borderWidth: 1,
    borderColor: 'rgba(160, 234, 61, 0.40)',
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
    backgroundColor: 'rgba(160, 234, 61, 0.14)',
  },
  guidedBadgeText: {
    color: '#F2B705',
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
    backgroundColor: '#A0EA3D',
  },
  cardFooter: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 4,
    paddingTop: 12,
    borderTopWidth: 1,
    borderTopColor: '#1E3F28',
  },
  primaryCtaText: {
    color: '#0A1F15',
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
    backgroundColor: 'rgba(160, 234, 61, 0.12)',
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
