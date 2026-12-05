import React, { useState } from 'react';
import { FlatList, Modal, Pressable, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { GalleryCard } from './GalleryCard';
import { confirmDeletePanorama, saveToPhoneGallery } from '../services/galleryActions';
import type { SharePanoramaInput } from '../services/shareLinks';
import { ShareSheetModal } from './ShareSheetModal';
import { colors, radii } from '../theme';
import type { SavedPanoramaItem } from '../types';

const H_PADDING = 16;
const GAP = 12;
const MAX_CONTENT_WIDTH = 900;

interface GalleryScreenProps {
  items: SavedPanoramaItem[];
  captureDisabled?: boolean;
  onBack: () => void;
  onOpen: (item: SavedPanoramaItem) => void;
  onDelete: (id: string) => void;
  onStartCapture: () => void;
}

/** Full in-app gallery: responsive 2-column grid of every saved stitch. */
export function GalleryScreen({ items, captureDisabled, onBack, onOpen, onDelete, onStartCapture }: GalleryScreenProps) {
  const insets = useSafeAreaInsets();
  const { width: windowWidth } = useWindowDimensions();
  const [menuItem, setMenuItem] = useState<SavedPanoramaItem | null>(null);
  const [shareItem, setShareItem] = useState<SharePanoramaInput | null>(null);

  const contentWidth = Math.min(windowWidth, MAX_CONTENT_WIDTH) - H_PADDING * 2;
  const cardWidth = Math.floor((contentWidth - GAP) / 2);

  const runMenuAction = (action: 'save' | 'share' | 'delete') => {
    const item = menuItem;
    setMenuItem(null);
    if (!item) return;
    if (action === 'save') void saveToPhoneGallery(item.fileUri);
    else if (action === 'share') {
      setShareItem({
        jobId: item.jobId,
        title: item.title,
        haov: item.haov,
        vaov: item.vaov,
        getLocalFileUri: async () => item.fileUri,
      });
    }
    else confirmDeletePanorama(() => onDelete(item.id));
  };

  return (
    <View style={styles.root}>
      <View style={[styles.header, { paddingTop: insets.top + 8 }]}>
        <Pressable
          onPress={onBack}
          hitSlop={10}
          style={({ pressed }) => [styles.backBtn, pressed && styles.pressed]}
          accessibilityLabel="Back to Home"
        >
          <Ionicons name="arrow-back" size={20} color={colors.textPrimary} />
        </Pressable>
        <Text style={styles.headerTitle}>My 360° Gallery</Text>
        <View style={styles.countPill}>
          <Text style={styles.countPillText}>{items.length}</Text>
        </View>
      </View>

      {items.length === 0 ? (
        <View style={styles.empty}>
          <View style={styles.emptyIcon}>
            <Ionicons name="planet-outline" size={34} color={colors.accent} />
          </View>
          <Text style={styles.emptyTitle}>No 360° rooms yet</Text>
          <Text style={styles.emptyBody}>
            Every panorama you stitch is saved here automatically, ready to explore offline.
          </Text>
          <Pressable
            onPress={onStartCapture}
            disabled={captureDisabled}
            style={({ pressed }) => [styles.ctaBtn, pressed && styles.pressed, captureDisabled && styles.disabled]}
          >
            <Ionicons name="aperture-outline" size={18} color={colors.accentInk} />
            <Text style={styles.ctaText}>Capture Your First 360° Room</Text>
          </Pressable>
        </View>
      ) : (
        <FlatList
          data={items}
          key="grid-2"
          numColumns={2}
          keyExtractor={(item) => item.id}
          columnWrapperStyle={styles.column}
          contentContainerStyle={[
            styles.list,
            { paddingBottom: insets.bottom + 24, width: contentWidth + H_PADDING * 2 },
          ]}
          style={styles.listOuter}
          renderItem={({ item }) => (
            <GalleryCard item={item} width={cardWidth} onPress={() => onOpen(item)} onOpenMenu={() => setMenuItem(item)} />
          )}
        />
      )}

      <Modal visible={menuItem !== null} transparent animationType="fade" onRequestClose={() => setMenuItem(null)}>
        <Pressable style={styles.sheetBackdrop} onPress={() => setMenuItem(null)}>
          <View style={[styles.sheet, { paddingBottom: insets.bottom + 12 }]}>
            <Text style={styles.sheetTitle} numberOfLines={1}>
              {menuItem?.title} · {menuItem?.qualityLabel}
            </Text>
            <SheetRow icon="download-outline" label="Save to Phone Gallery" onPress={() => runMenuAction('save')} />
            <SheetRow icon="share-social-outline" label="Share…" onPress={() => runMenuAction('share')} />
            <SheetRow icon="trash-outline" label="Delete" danger onPress={() => runMenuAction('delete')} />
          </View>
        </Pressable>
      </Modal>

      <ShareSheetModal visible={shareItem !== null} input={shareItem} onClose={() => setShareItem(null)} />
    </View>
  );
}

function SheetRow({
  icon,
  label,
  danger,
  onPress,
}: {
  icon: React.ComponentProps<typeof Ionicons>['name'];
  label: string;
  danger?: boolean;
  onPress: () => void;
}) {
  return (
    <Pressable onPress={onPress} style={({ pressed }) => [styles.sheetRow, pressed && styles.sheetRowPressed]}>
      <Ionicons name={icon} size={20} color={danger ? colors.danger : colors.textPrimary} />
      <Text style={[styles.sheetRowText, danger && { color: colors.danger }]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.canvas },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingHorizontal: H_PADDING,
    paddingBottom: 12,
    borderBottomWidth: 1,
    borderBottomColor: colors.borderSubtle,
  },
  backBtn: {
    width: 36,
    height: 36,
    borderRadius: 18,
    backgroundColor: colors.interactive,
    alignItems: 'center',
    justifyContent: 'center',
  },
  headerTitle: { color: colors.textPrimary, fontSize: 18, fontWeight: '800', flex: 1 },
  countPill: {
    minWidth: 28,
    paddingHorizontal: 8,
    height: 24,
    borderRadius: radii.pill,
    backgroundColor: colors.accentTint,
    borderWidth: 1,
    borderColor: colors.accentBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  countPillText: { color: colors.accent, fontWeight: '800', fontSize: 12 },
  listOuter: { flex: 1, alignSelf: 'center' },
  list: { paddingHorizontal: H_PADDING, paddingTop: 16, gap: GAP },
  column: { gap: GAP },
  pressed: { opacity: 0.8 },
  disabled: { opacity: 0.45 },
  empty: { flex: 1, alignItems: 'center', justifyContent: 'center', padding: 32, gap: 12 },
  emptyIcon: {
    width: 72,
    height: 72,
    borderRadius: 36,
    backgroundColor: colors.accentTint,
    borderWidth: 1,
    borderColor: colors.accentBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  emptyTitle: { color: colors.textPrimary, fontSize: 18, fontWeight: '800' },
  emptyBody: { color: colors.textSecondary, fontSize: 14, textAlign: 'center', lineHeight: 20, maxWidth: 320 },
  ctaBtn: {
    marginTop: 8,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: colors.accent,
    borderRadius: radii.pill,
    paddingHorizontal: 20,
    paddingVertical: 13,
  },
  ctaText: { color: colors.accentInk, fontWeight: '800', fontSize: 15 },
  sheetBackdrop: { flex: 1, backgroundColor: 'rgba(0,0,0,0.55)', justifyContent: 'flex-end' },
  sheet: {
    backgroundColor: colors.panel,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    paddingTop: 14,
    paddingHorizontal: 8,
    borderTopWidth: 1,
    borderColor: colors.borderSubtle,
  },
  sheetTitle: { color: colors.textSecondary, fontSize: 13, fontWeight: '700', paddingHorizontal: 12, paddingBottom: 8 },
  sheetRow: { flexDirection: 'row', alignItems: 'center', gap: 14, paddingHorizontal: 12, paddingVertical: 14, borderRadius: radii.sm },
  sheetRowPressed: { backgroundColor: colors.interactive },
  sheetRowText: { color: colors.textPrimary, fontSize: 15, fontWeight: '600' },
});
