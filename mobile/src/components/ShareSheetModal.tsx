import React, { useCallback, useEffect, useState } from 'react';
import { ActivityIndicator, Alert, Modal, Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { sharePanorama } from '../services/galleryActions';
import {
  formatShareExpiry,
  getActiveShareLink,
  getOrCreateShareLink,
  shareLinkNatively,
  shareVideo,
  stopSharing,
  type ShareLinkRecord,
  type SharePanoramaInput,
} from '../services/shareLinks';
import { colors, radii } from '../theme';

type BusyAction = 'link' | 'video' | 'file' | 'stop' | null;

interface ShareSheetModalProps {
  visible: boolean;
  /** What to share; null closes the sheet's content. */
  input: SharePanoramaInput | null;
  onClose: () => void;
}

function confirmStop(onConfirm: () => void): void {
  const message = 'People who already have the link will no longer be able to open it. You can share again later.';
  if (Platform.OS === 'web') {
    if (typeof window !== 'undefined' && window.confirm(`Stop sharing this 360° link?\n\n${message}`)) onConfirm();
    return;
  }
  Alert.alert('Stop sharing this link?', message, [
    { text: 'Cancel', style: 'cancel' },
    { text: 'Stop sharing', style: 'destructive', onPress: onConfirm },
  ]);
}

/**
 * Share options for one panorama. Messengers flatten photos (and strip the 360° metadata), so the
 * recommended option is a link that opens an interactive sphere in the recipient's browser.
 */
export function ShareSheetModal({ visible, input, onClose }: ShareSheetModalProps) {
  const insets = useSafeAreaInsets();
  const [busy, setBusy] = useState<BusyAction>(null);
  const [activeLink, setActiveLink] = useState<ShareLinkRecord | null>(null);

  const jobId = input?.jobId ?? null;
  const refreshLink = useCallback(async () => {
    setActiveLink(jobId ? await getActiveShareLink(jobId) : null);
  }, [jobId]);

  useEffect(() => {
    if (visible) void refreshLink();
    else setBusy(null);
  }, [visible, refreshLink]);

  const run = async (action: Exclude<BusyAction, null>, fn: () => Promise<void>, failTitle: string) => {
    if (busy) return;
    setBusy(action);
    try {
      await fn();
    } catch (err) {
      Alert.alert(failTitle, err instanceof Error ? err.message : 'Something went wrong. Please try again.');
    } finally {
      setBusy(null);
      void refreshLink();
    }
  };

  if (!input) return null;

  const handleLink = () =>
    run('link', async () => {
      const rec = await getOrCreateShareLink(input);
      setActiveLink(rec);
      await shareLinkNatively(rec, input.title);
    }, 'Could Not Share Link');

  const handleVideo = () => run('video', () => shareVideo(input), 'Could Not Share Video');

  const handleFile = () =>
    run('file', async () => {
      await sharePanorama(await input.getLocalFileUri(), input.title);
    }, 'Share Failed');

  const handleStop = () =>
    confirmStop(() =>
      void run('stop', async () => {
        await stopSharing(input.jobId);
        setActiveLink(null);
        Alert.alert('Sharing Stopped', 'The 360° link no longer opens for anyone.');
      }, 'Could Not Stop Sharing')
    );

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={busy ? () => {} : onClose}>
      <Pressable style={styles.backdrop} onPress={busy ? undefined : onClose} accessibilityLabel="Close share options">
        <Pressable style={[styles.sheet, { paddingBottom: insets.bottom + 14 }]} onPress={() => {}}>
          <View style={styles.grabber} />
          <Text style={styles.title} numberOfLines={1}>
            Share {input.title}
          </Text>

          <ShareRow
            icon="link-outline"
            label="Share 360° link"
            badge="Recommended"
            detail="Opens as an interactive 360° view in WhatsApp, Messenger and any browser"
            busy={busy === 'link'}
            disabled={busy !== null}
            onPress={handleLink}
          />
          <ShareRow
            icon="videocam-outline"
            label="Share video"
            detail={busy === 'video' ? 'Making an 8-second 360° pan video…' : '8-second pan video for WhatsApp Status, Reels and chats'}
            busy={busy === 'video'}
            disabled={busy !== null}
            onPress={handleVideo}
          />
          <ShareRow
            icon="image-outline"
            label="Share 360° file"
            detail="Original photo for Facebook and Google Photos. Messengers show it flat."
            busy={busy === 'file'}
            disabled={busy !== null}
            onPress={handleFile}
          />
          {activeLink ? (
            <ShareRow
              icon="close-circle-outline"
              label="Stop sharing"
              detail={formatShareExpiry(activeLink)}
              danger
              busy={busy === 'stop'}
              disabled={busy !== null}
              onPress={handleStop}
            />
          ) : null}

          <View style={styles.privacy}>
            <Ionicons name="lock-closed-outline" size={14} color={colors.textSecondary} />
            <Text style={styles.privacyText}>
              Only people with the link can open it. Links expire after 30 days, and you can stop sharing at any time.
            </Text>
          </View>
        </Pressable>
      </Pressable>
    </Modal>
  );
}

function ShareRow({
  icon,
  label,
  detail,
  badge,
  danger,
  busy,
  disabled,
  onPress,
}: {
  icon: React.ComponentProps<typeof Ionicons>['name'];
  label: string;
  detail: string;
  badge?: string;
  danger?: boolean;
  busy?: boolean;
  disabled?: boolean;
  onPress: () => void;
}) {
  const tint = danger ? colors.danger : colors.textPrimary;
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      style={({ pressed }) => [styles.row, pressed && styles.rowPressed, disabled && !busy && styles.rowDisabled]}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityHint={detail}
      accessibilityState={{ disabled, busy }}
    >
      <View style={[styles.iconWrap, badge ? styles.iconWrapAccent : null]}>
        {busy ? (
          <ActivityIndicator size="small" color={badge ? colors.accentInk : tint} />
        ) : (
          <Ionicons name={icon} size={20} color={badge ? colors.accentInk : tint} />
        )}
      </View>
      <View style={styles.rowText}>
        <View style={styles.labelLine}>
          <Text style={[styles.label, { color: tint }]}>{label}</Text>
          {badge ? (
            <View style={styles.badge}>
              <Text style={styles.badgeText}>{badge}</Text>
            </View>
          ) : null}
        </View>
        <Text style={styles.detail}>{detail}</Text>
      </View>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  backdrop: { flex: 1, backgroundColor: 'rgba(0,0,0,0.55)', justifyContent: 'flex-end' },
  sheet: {
    backgroundColor: colors.panel,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    paddingTop: 10,
    paddingHorizontal: 10,
    borderTopWidth: 1,
    borderColor: colors.borderSubtle,
    width: '100%',
    maxWidth: 640,
    alignSelf: 'center',
  },
  grabber: {
    alignSelf: 'center',
    width: 38,
    height: 4,
    borderRadius: 2,
    backgroundColor: colors.borderStrong,
    marginBottom: 12,
  },
  title: { color: colors.textPrimary, fontSize: 16, fontWeight: '800', paddingHorizontal: 10, paddingBottom: 8 },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 14,
    paddingHorizontal: 10,
    paddingVertical: 12,
    borderRadius: radii.sm,
  },
  rowPressed: { backgroundColor: colors.interactive },
  rowDisabled: { opacity: 0.5 },
  iconWrap: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: colors.interactive,
    alignItems: 'center',
    justifyContent: 'center',
  },
  iconWrapAccent: { backgroundColor: colors.accent },
  rowText: { flex: 1, minWidth: 0, gap: 2 },
  labelLine: { flexDirection: 'row', alignItems: 'center', gap: 8, flexWrap: 'wrap' },
  label: { fontSize: 15, fontWeight: '700' },
  badge: {
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: radii.pill,
    backgroundColor: colors.accentTint,
    borderWidth: 1,
    borderColor: colors.accentBorder,
  },
  badgeText: { color: colors.accent, fontSize: 10.5, fontWeight: '800', letterSpacing: 0.3 },
  detail: { color: colors.textSecondary, fontSize: 12.5, lineHeight: 17 },
  privacy: {
    flexDirection: 'row',
    gap: 8,
    alignItems: 'flex-start',
    paddingHorizontal: 12,
    paddingTop: 10,
    paddingBottom: 4,
    marginTop: 4,
    borderTopWidth: 1,
    borderTopColor: colors.borderSubtle,
  },
  privacyText: { flex: 1, color: colors.textSecondary, fontSize: 12, lineHeight: 17 },
});
