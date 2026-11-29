import React, { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import {
  DEFAULT_SERVER_URL,
  normalizeServerUrl,
  testStudioConnection,
} from '../services/api';
import { colors, monoFont, radii, spacing } from '../theme';

interface StudioServerModalProps {
  visible: boolean;
  currentUrl: string;
  onClose: () => void;
  onSaveUrl: (nextUrl: string) => Promise<string>;
  onResetDefault: () => Promise<string>;
}

export function StudioServerModal({
  visible,
  currentUrl,
  onClose,
  onSaveUrl,
  onResetDefault,
}: StudioServerModalProps) {
  const insets = useSafeAreaInsets();
  const [draftUrl, setDraftUrl] = useState(currentUrl);
  const [testing, setTesting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [statusState, setStatusState] = useState<{
    kind: 'ok' | 'error';
    message: string;
  } | null>(null);

  useEffect(() => {
    if (visible) {
      setDraftUrl(currentUrl);
      setStatusState(null);
      setTesting(false);
      setSaving(false);
    }
  }, [currentUrl, visible]);

  const handleTest = async () => {
    if (testing || saving) return;
    setTesting(true);
    setStatusState(null);
    const result = await testStudioConnection(draftUrl);
    if (result.normalizedUrl) {
      setDraftUrl(result.normalizedUrl);
    }
    setStatusState({
      kind: result.ok ? 'ok' : 'error',
      message: result.message,
    });
    setTesting(false);
  };

  const handleSave = async () => {
    if (saving || testing) return;
    setSaving(true);
    setStatusState(null);
    try {
      const normalized = normalizeServerUrl(draftUrl);
      await onSaveUrl(normalized);
      setDraftUrl(normalized);
      onClose();
    } catch (err) {
      setStatusState({
        kind: 'error',
        message: err instanceof Error ? err.message : 'Please enter a valid web address.',
      });
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    if (saving || testing) return;
    setSaving(true);
    setStatusState(null);
    try {
      const fallback = await onResetDefault();
      setDraftUrl(fallback);
      setStatusState({
        kind: 'ok',
        message: 'Restored default Studio Server URL.',
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal
      visible={visible}
      animationType="slide"
      transparent
      onRequestClose={onClose}
    >
      <KeyboardAvoidingView
        style={styles.backdrop}
        behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      >
        <Pressable style={StyleSheet.absoluteFill} onPress={onClose} />
        <View style={[styles.sheetCard, { paddingBottom: Math.max(insets.bottom, 16) + 12 }]}>
          <View style={styles.sheetHeader}>
            <View style={styles.titleRow}>
              <View style={styles.iconBadge}>
                <Ionicons name="cloud-outline" size={18} color={colors.accent} />
              </View>
              <Text style={styles.sheetTitle}>Studio Server URL</Text>
            </View>
            <Pressable
              onPress={onClose}
              style={({ pressed }) => [styles.closeBtn, pressed && styles.pressed]}
              hitSlop={8}
              accessibilityLabel="Close Studio Server settings"
            >
              <Ionicons name="close" size={18} color={colors.textPrimary} />
            </Pressable>
          </View>

          <Text style={styles.sheetHint}>
            Paste your live HTTPS studio link or local Wi-Fi studio address to switch servers immediately without rebuilding the app.
          </Text>

          <View style={styles.inputGroup}>
            <Text style={styles.inputLabel}>STUDIO ADDRESS</Text>
            <View style={styles.inputWrap}>
              <TextInput
                value={draftUrl}
                onChangeText={(text) => {
                  setDraftUrl(text);
                  if (statusState) setStatusState(null);
                }}
                placeholder={DEFAULT_SERVER_URL}
                placeholderTextColor={colors.textMuted}
                autoCapitalize="none"
                autoCorrect={false}
                keyboardType="url"
                selectTextOnFocus
                returnKeyType="done"
                style={styles.input}
              />
              {draftUrl.length > 0 ? (
                <Pressable
                  onPress={() => {
                    setDraftUrl('');
                    setStatusState(null);
                  }}
                  hitSlop={8}
                  accessibilityLabel="Clear URL"
                >
                  <Ionicons name="close-circle" size={18} color={colors.textMuted} />
                </Pressable>
              ) : null}
            </View>
          </View>

          {statusState ? (
            <View
              style={[
                styles.statusPill,
                statusState.kind === 'ok' ? styles.statusPillOk : styles.statusPillError,
              ]}
            >
              <Ionicons
                name={statusState.kind === 'ok' ? 'checkmark-circle' : 'alert-circle'}
                size={16}
                color={statusState.kind === 'ok' ? colors.accent : colors.danger}
              />
              <Text
                style={[
                  styles.statusText,
                  statusState.kind === 'ok' ? styles.statusTextOk : styles.statusTextError,
                ]}
              >
                {statusState.message}
              </Text>
            </View>
          ) : null}

          <View style={styles.actionRow}>
            <Pressable
              onPress={() => void handleTest()}
              disabled={testing || saving}
              style={({ pressed }) => [
                styles.testBtn,
                pressed && !testing && styles.pressed,
                (testing || saving) && styles.disabled,
              ]}
            >
              {testing ? (
                <ActivityIndicator size="small" color={colors.accent} />
              ) : (
                <Ionicons name="pulse-outline" size={16} color={colors.textPrimary} />
              )}
              <Text style={styles.testBtnText}>
                {testing ? 'Testing...' : 'Test Connection'}
              </Text>
            </Pressable>

            <Pressable
              onPress={() => void handleSave()}
              disabled={testing || saving}
              style={({ pressed }) => [
                styles.saveBtn,
                pressed && !saving && styles.pressed,
                (testing || saving) && styles.disabled,
              ]}
            >
              {saving ? (
                <ActivityIndicator size="small" color={colors.accentInk} />
              ) : (
                <Ionicons name="checkmark" size={17} color={colors.accentInk} />
              )}
              <Text style={styles.saveBtnText}>
                {saving ? 'Saving...' : 'Save URL'}
              </Text>
            </Pressable>
          </View>

          <Pressable
            onPress={() => void handleReset()}
            disabled={testing || saving || draftUrl.trim() === DEFAULT_SERVER_URL}
            style={({ pressed }) => [
              styles.resetRow,
              pressed && styles.pressed,
              (testing || saving || draftUrl.trim() === DEFAULT_SERVER_URL) && styles.disabled,
            ]}
          >
            <Text style={styles.resetText}>Reset to Default Studio</Text>
          </Pressable>
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.76)',
    justifyContent: 'flex-end',
  },
  sheetCard: {
    backgroundColor: colors.panel,
    borderTopLeftRadius: radii.lg,
    borderTopRightRadius: radii.lg,
    borderTopWidth: 1,
    borderColor: colors.borderStrong,
    padding: spacing.xl,
    gap: 14,
  },
  sheetHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  titleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  iconBadge: {
    width: 32,
    height: 32,
    borderRadius: 10,
    backgroundColor: colors.accentTint,
    borderWidth: 1,
    borderColor: colors.accentBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  sheetTitle: {
    color: colors.textPrimary,
    fontSize: 18,
    fontWeight: '700',
  },
  closeBtn: {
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
  inputGroup: {
    gap: 6,
  },
  inputLabel: {
    color: colors.textMuted,
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  inputWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    minHeight: 46,
    borderRadius: radii.md,
    backgroundColor: colors.canvas,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
  },
  input: {
    flex: 1,
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 12.5,
    paddingVertical: 10,
  },
  statusPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    paddingHorizontal: 12,
    paddingVertical: 10,
    borderRadius: radii.md,
    borderWidth: 1,
  },
  statusPillOk: {
    backgroundColor: colors.accentTint,
    borderColor: colors.accentBorder,
  },
  statusPillError: {
    backgroundColor: colors.dangerTint,
    borderColor: colors.dangerBorder,
  },
  statusText: {
    flex: 1,
    fontSize: 12.5,
    lineHeight: 17,
    fontWeight: '600',
  },
  statusTextOk: {
    color: colors.accent,
  },
  statusTextError: {
    color: '#FCA5A5',
  },
  actionRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 2,
  },
  testBtn: {
    flex: 1,
    height: 46,
    borderRadius: radii.md,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  testBtnText: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '700',
  },
  saveBtn: {
    flex: 1,
    height: 46,
    borderRadius: radii.md,
    backgroundColor: colors.accent,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  saveBtnText: {
    color: colors.accentInk,
    fontSize: 13.5,
    fontWeight: '800',
  },
  resetRow: {
    alignSelf: 'center',
    paddingVertical: 6,
    paddingHorizontal: 12,
  },
  resetText: {
    color: colors.textSecondary,
    fontSize: 12.5,
    fontWeight: '600',
  },
  pressed: {
    opacity: 0.8,
  },
  disabled: {
    opacity: 0.45,
  },
});
