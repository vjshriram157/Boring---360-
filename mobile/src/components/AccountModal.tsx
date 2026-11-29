import React, { useState } from 'react';
import { ActivityIndicator, Modal, Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { colors, monoFont, radii, spacing } from '../theme';
import type { AppUserSession } from '../types';

interface AccountModalProps {
  visible: boolean;
  user: AppUserSession | null;
  onClose: () => void;
  onSignOut: () => Promise<void>;
}

export function getUserInitial(user: AppUserSession | null): string {
  if (!user) return '?';
  const source = user.displayName || user.email || 'Guest';
  const char = source.trim().charAt(0).toUpperCase();
  return char || 'G';
}

export function AccountModal({ visible, user, onClose, onSignOut }: AccountModalProps) {
  const insets = useSafeAreaInsets();
  const [signingOut, setSigningOut] = useState(false);

  if (!user) return null;

  const isGuest = user.mode === 'guest';

  const handleSignOut = async () => {
    if (signingOut) return;
    setSigningOut(true);
    try {
      await onSignOut();
      onClose();
    } finally {
      setSigningOut(false);
    }
  };

  return (
    <Modal visible={visible} animationType="slide" transparent onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={[styles.sheet, { paddingBottom: Math.max(insets.bottom, 16) + 12 }]}>
          <View style={styles.header}>
            <Text style={styles.title}>Account</Text>
            <Pressable
              onPress={onClose}
              style={({ pressed }) => [styles.closeBtn, pressed && styles.pressed]}
              hitSlop={8}
              accessibilityLabel="Close account sheet"
            >
              <Ionicons name="close" size={18} color={colors.textPrimary} />
            </Pressable>
          </View>

          <View style={styles.identityRow}>
            <View style={[styles.avatarCircle, !isGuest && styles.avatarCircleAuth]}>
              <Text style={styles.avatarInitial}>{getUserInitial(user)}</Text>
            </View>

            <View style={styles.identityText}>
              <Text style={styles.nameText} numberOfLines={1}>
                {user.displayName || (isGuest ? 'Guest Operator' : 'Boring360 Account')}
              </Text>
              <Text style={styles.emailText} numberOfLines={1}>
                {user.email || 'Offline demo session'}
              </Text>
            </View>
          </View>

          <View style={styles.metaTable}>
            <View style={styles.metaRow}>
              <Text style={styles.metaKey}>Provider</Text>
              <Text style={styles.metaValue}>{user.providerLabel}</Text>
            </View>
            <View style={styles.metaDivider} />
            <View style={styles.metaRow}>
              <Text style={styles.metaKey}>Session ID</Text>
              <Text style={styles.metaValue} numberOfLines={1}>
                {user.uid.slice(0, 16)}
              </Text>
            </View>
          </View>

          <Pressable
            onPress={() => void handleSignOut()}
            disabled={signingOut}
            style={({ pressed }) => [
              styles.signOutBtn,
              pressed && styles.pressed,
              signingOut && styles.disabled,
            ]}
          >
            {signingOut ? (
              <ActivityIndicator size="small" color={colors.danger} />
            ) : (
              <>
                <Ionicons name="log-out-outline" size={17} color={colors.danger} />
                <Text style={styles.signOutText}>
                  {isGuest ? 'Sign Out of Guest Mode' : 'Sign Out'}
                </Text>
              </>
            )}
          </Pressable>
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
    paddingHorizontal: spacing.lg,
    gap: spacing.lg,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingTop: spacing.lg,
    paddingBottom: spacing.md,
    borderBottomWidth: 1,
    borderBottomColor: colors.borderSubtle,
  },
  title: {
    color: colors.textPrimary,
    fontSize: 15,
    fontWeight: '700',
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
  identityRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.md,
  },
  avatarCircle: {
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    alignItems: 'center',
    justifyContent: 'center',
  },
  avatarCircleAuth: {
    borderColor: colors.accent,
  },
  avatarInitial: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 16,
    fontWeight: '700',
  },
  identityText: {
    flex: 1,
    gap: 2,
  },
  nameText: {
    color: colors.textPrimary,
    fontSize: 15,
    fontWeight: '600',
  },
  emailText: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 12,
  },
  metaTable: {
    borderTopWidth: 1,
    borderBottomWidth: 1,
    borderColor: colors.borderSubtle,
  },
  metaRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: 11,
  },
  metaDivider: {
    height: 1,
    backgroundColor: colors.borderSubtle,
  },
  metaKey: {
    color: colors.textSecondary,
    fontSize: 13,
  },
  metaValue: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 12.5,
    fontVariant: ['tabular-nums'],
  },
  signOutBtn: {
    height: 46,
    borderRadius: radii.sm,
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.dangerBorder,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: spacing.sm,
  },
  signOutText: {
    color: colors.danger,
    fontSize: 14,
    fontWeight: '600',
  },
  pressed: {
    opacity: 0.72,
  },
  disabled: {
    opacity: 0.48,
  },
});
