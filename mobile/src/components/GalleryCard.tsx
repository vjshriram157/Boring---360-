import React from 'react';
import { Image, Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { colors, radii } from '../theme';
import type { SavedPanoramaItem } from '../types';

export function formatGalleryDate(timestamp: number): string {
  try {
    const d = new Date(timestamp);
    const now = new Date();
    const sameDay =
      d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
    const time = d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    return sameDay ? `Today · ${time}` : `${d.toLocaleDateString([], { month: 'short', day: 'numeric' })} · ${time}`;
  } catch {
    return 'Saved on device';
  }
}

interface GalleryCardProps {
  item: SavedPanoramaItem;
  width: number;
  onPress: () => void;
  onOpenMenu?: () => void;
}

/** 2:1 panorama preview card used by the Home preview row and the Gallery grid. */
export function GalleryCard({ item, width, onPress, onOpenMenu }: GalleryCardProps) {
  return (
    <Pressable
      onPress={onPress}
      style={({ pressed }) => [styles.card, { width }, pressed && styles.pressed]}
      accessibilityRole="button"
      accessibilityLabel={`Open ${item.title} from ${formatGalleryDate(item.createdAt)} in the 360 viewer`}
    >
      <View style={[styles.thumbFrame, { height: Math.round(width / 2) }]}>
        <Image source={{ uri: item.thumbnailUri }} style={styles.thumb} resizeMode="cover" />
        <View style={styles.badgeRow} pointerEvents="none">
          <View style={styles.badge}>
            <Text style={styles.badgeText}>{item.qualityLabel}</Text>
          </View>
          {item.isPartial ? (
            <View style={styles.badge}>
              <Text style={styles.badgeText}>Wide</Text>
            </View>
          ) : null}
        </View>
      </View>
      <View style={styles.metaRow}>
        <View style={styles.metaText}>
          <Text style={styles.title} numberOfLines={1}>
            {item.title}
          </Text>
          <Text style={styles.sub} numberOfLines={1}>
            {formatGalleryDate(item.createdAt)}
          </Text>
        </View>
        {onOpenMenu ? (
          <Pressable
            onPress={onOpenMenu}
            hitSlop={10}
            style={({ pressed }) => [styles.menuBtn, pressed && styles.pressed]}
            accessibilityLabel={`More actions for ${item.title}`}
          >
            <Ionicons name="ellipsis-horizontal" size={18} color={colors.textSecondary} />
          </Pressable>
        ) : null}
      </View>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.panel,
    borderRadius: radii.md,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    overflow: 'hidden',
  },
  pressed: { opacity: 0.82 },
  thumbFrame: {
    width: '100%',
    backgroundColor: colors.elevated,
  },
  thumb: { width: '100%', height: '100%' },
  badgeRow: {
    position: 'absolute',
    top: 6,
    left: 6,
    flexDirection: 'row',
    gap: 4,
  },
  badge: {
    backgroundColor: colors.hudGlassStrong,
    borderColor: colors.accentBorder,
    borderWidth: 1,
    borderRadius: radii.pill,
    paddingHorizontal: 7,
    paddingVertical: 2,
  },
  badgeText: { color: colors.accent, fontSize: 11, fontWeight: '700' },
  metaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 10,
    paddingVertical: 8,
    gap: 6,
  },
  metaText: { flex: 1, minWidth: 0 },
  title: { color: colors.textPrimary, fontSize: 13, fontWeight: '700' },
  sub: { color: colors.textMuted, fontSize: 11, marginTop: 2 },
  menuBtn: {
    width: 28,
    height: 28,
    borderRadius: 14,
    alignItems: 'center',
    justifyContent: 'center',
  },
});
