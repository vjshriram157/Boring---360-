import React from 'react';
import { Image, Modal, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { colors, monoFont, radii } from '../theme';
import type { PanoramaHistoryItem, SelectedFrame } from '../types';
import { ALL_SPHERE_TARGETS as SPHERE_TARGETS } from '../constants/sphereTargets';

interface FrameTrayModalProps {
  visible: boolean;
  frames: SelectedFrame[];
  history: PanoramaHistoryItem[];
  disabled?: boolean;
  onClose: () => void;
  onRemoveFrame: (id: string) => void;
  onClearAll: () => void;
  onOpenPanorama: (item: PanoramaHistoryItem) => void;
}

const TARGET_LABELS = new Map(SPHERE_TARGETS.map((t) => [t.id, t.label]));

export function FrameTrayModal({
  visible,
  frames,
  history,
  disabled = false,
  onClose,
  onRemoveFrame,
  onClearAll,
  onOpenPanorama,
}: FrameTrayModalProps) {
  return (
    <Modal visible={visible} animationType="slide" transparent onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.sheet}>
          <View style={styles.header}>
            <View style={styles.headerLeft}>
              <Text style={styles.title}>Frames</Text>
              <Text style={styles.countMeta}>{frames.length}</Text>
            </View>

            <View style={styles.headerActions}>
              {frames.length > 0 ? (
                <Pressable
                  onPress={onClearAll}
                  disabled={disabled}
                  style={({ pressed }) => [
                    styles.resetBtn,
                    pressed && styles.pressed,
                    disabled && styles.disabled,
                  ]}
                >
                  <Text style={styles.resetText}>Clear All</Text>
                </Pressable>
              ) : null}

              <Pressable
                onPress={onClose}
                style={({ pressed }) => [styles.closeBtn, pressed && styles.pressed]}
                hitSlop={8}
                accessibilityLabel="Close frame tray"
              >
                <Ionicons name="close" size={18} color={colors.textPrimary} />
              </Pressable>
            </View>
          </View>

          <ScrollView contentContainerStyle={styles.body}>
            {frames.length === 0 ? (
              <View style={styles.emptyState}>
                <Ionicons name="aperture-outline" size={24} color={colors.textMuted} />
                <Text style={styles.emptyText}>No frames captured yet</Text>
              </View>
            ) : (
              <View style={styles.grid}>
                {frames.map((frame, index) => {
                  const targetLabel = frame.targetId ? TARGET_LABELS.get(frame.targetId) : null;
                  const tag = targetLabel ?? (frame.source === 'gallery' ? 'GAL' : 'MAN');
                  return (
                    <View key={frame.id} style={styles.tile}>
                      <Image source={{ uri: frame.uri }} style={styles.thumb} resizeMode="cover" />

                      <View style={styles.indexBadge}>
                        <Text style={styles.tagText}>{String(index + 1).padStart(2, '0')}</Text>
                      </View>

                      <View style={styles.indexTag}>
                        <Text style={styles.tagText}>{tag}</Text>
                      </View>

                      <Pressable
                        onPress={() => onRemoveFrame(frame.id)}
                        disabled={disabled}
                        hitSlop={6}
                        accessibilityLabel={
                          targetLabel ? `Retake target ${targetLabel}` : `Remove frame ${index + 1}`
                        }
                        style={({ pressed }) => [
                          styles.retakeBtn,
                          pressed && styles.pressed,
                          disabled && styles.disabled,
                        ]}
                      >
                        <Ionicons
                          name={targetLabel ? 'refresh' : 'close'}
                          size={13}
                          color={colors.textPrimary}
                        />
                      </Pressable>
                    </View>
                  );
                })}
              </View>
            )}

            {history.length > 0 ? (
              <View style={styles.historyBlock}>
                <Text style={styles.sectionLabel}>Session Panoramas</Text>
                {history.map((item) => (
                  <Pressable
                    key={item.job_id}
                    onPress={() => {
                      onClose();
                      onOpenPanorama(item);
                    }}
                    style={({ pressed }) => [styles.historyRow, pressed && styles.pressed]}
                  >
                    <Ionicons name="globe-outline" size={16} color={colors.accent} />
                    <Text style={styles.historyTitle}>#{item.job_id}</Text>
                    <Text style={styles.historyMeta}>
                      {item.width && item.height ? `${item.width}×${item.height}` : item.engine}
                    </Text>
                    <Ionicons name="chevron-forward" size={15} color={colors.textSecondary} />
                  </Pressable>
                ))}
              </View>
            ) : null}
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.72)',
    justifyContent: 'flex-end',
  },
  sheet: {
    backgroundColor: colors.panel,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    borderTopWidth: 1,
    borderColor: colors.borderSubtle,
    maxHeight: '78%',
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 14,
    borderBottomWidth: 1,
    borderBottomColor: colors.borderSubtle,
  },
  headerLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  title: {
    color: colors.textPrimary,
    fontSize: 15,
    fontWeight: '700',
  },
  countMeta: {
    color: colors.accent,
    fontFamily: monoFont,
    fontSize: 13,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
  headerActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  resetBtn: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: radii.sm,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  resetText: {
    color: colors.textSecondary,
    fontSize: 12,
    fontWeight: '600',
  },
  closeBtn: {
    width: 32,
    height: 32,
    borderRadius: radii.sm,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  body: {
    padding: 16,
    gap: 16,
    paddingBottom: 32,
  },
  emptyState: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 32,
    gap: 8,
  },
  emptyText: {
    color: colors.textSecondary,
    fontSize: 13,
  },
  grid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
  },
  tile: {
    width: '31%',
    aspectRatio: 1,
    borderRadius: radii.sm,
    overflow: 'hidden',
    backgroundColor: colors.canvas,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    position: 'relative',
  },
  thumb: {
    width: '100%',
    height: '100%',
  },
  indexBadge: {
    position: 'absolute',
    left: 6,
    top: 6,
    paddingHorizontal: 5,
    paddingVertical: 2,
    borderRadius: 4,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  indexTag: {
    position: 'absolute',
    left: 6,
    bottom: 6,
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 4,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  tagText: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 10,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  retakeBtn: {
    position: 'absolute',
    top: 6,
    right: 6,
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  historyBlock: {
    gap: 8,
    paddingTop: 12,
    borderTopWidth: 1,
    borderTopColor: colors.borderSubtle,
  },
  sectionLabel: {
    color: colors.textSecondary,
    fontSize: 12,
    fontWeight: '600',
    textTransform: 'uppercase',
    letterSpacing: 0.6,
  },
  historyRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderRadius: radii.sm,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  historyTitle: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 12.5,
    fontWeight: '600',
  },
  historyMeta: {
    flex: 1,
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 11.5,
    textAlign: 'right',
  },
  pressed: {
    opacity: 0.72,
  },
  disabled: {
    opacity: 0.4,
  },
});
