import React from 'react';
import { Modal, Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { colors, radii } from '../theme';

/** Boring360 Lab: one plain screen instead of the 4-slide technical posture guide. */
const STEPS: Array<{ icon: React.ComponentProps<typeof Ionicons>['name']; text: string }> = [
  { icon: 'locate-outline', text: 'Hold your phone in one spot and walk around it' },
  { icon: 'resize-outline', text: 'Stand in open space — keep chairs and desks an arm’s length away' },
  { icon: 'ellipse', text: 'Point the circle at the orange dot' },
  { icon: 'hand-left-outline', text: 'Hold still — the photo is taken for you' },
];

export function SimpleScanGuide({ visible, onDismiss }: { visible: boolean; onDismiss: () => void }) {
  const insets = useSafeAreaInsets();
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onDismiss}>
      <View style={[styles.backdrop, { paddingBottom: insets.bottom + 24, paddingTop: insets.top + 24 }]}>
        <View style={styles.card}>
          <Text style={styles.title}>How to scan</Text>
          {STEPS.map((step) => (
            <View key={step.text} style={styles.row}>
              <View style={styles.iconWrap}>
                <Ionicons
                  name={step.icon}
                  size={step.icon === 'ellipse' ? 14 : 20}
                  color={step.icon === 'ellipse' ? colors.highlight : colors.textPrimary}
                />
              </View>
              <Text style={styles.rowText}>{step.text}</Text>
            </View>
          ))}
          <Pressable
            onPress={onDismiss}
            style={({ pressed }) => [styles.startBtn, pressed && { opacity: 0.85 }]}
            accessibilityRole="button"
          >
            <Text style={styles.startText}>Start</Text>
          </Pressable>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: colors.overlay,
    justifyContent: 'flex-end',
    paddingHorizontal: 20,
  },
  card: {
    backgroundColor: colors.panel,
    borderRadius: radii.lg,
    padding: 24,
    gap: 18,
  },
  title: {
    color: colors.textPrimary,
    fontSize: 22,
    fontWeight: '700',
    marginBottom: 4,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 14,
  },
  iconWrap: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: colors.elevated,
    alignItems: 'center',
    justifyContent: 'center',
  },
  rowText: {
    flex: 1,
    color: colors.textPrimary,
    fontSize: 16,
    lineHeight: 22,
  },
  startBtn: {
    marginTop: 8,
    height: 54,
    borderRadius: radii.pill,
    backgroundColor: colors.accent,
    alignItems: 'center',
    justifyContent: 'center',
  },
  startText: {
    color: colors.accentInk,
    fontSize: 17,
    fontWeight: '700',
  },
});
