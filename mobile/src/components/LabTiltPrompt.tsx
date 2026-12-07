import React, { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { colors } from '../theme';

/**
 * Boring360 Lab: shown when the phone is tilted sideways near a shot.
 *
 * "Fit this area": a dashed orange box the size of the white capture box, drawn level with the
 * room (so on screen it leans by -roll, like the horizon does). It turns live as the phone turns;
 * when it fits the white box the phone is straight and the normal hold-still loader takes over.
 * In the middle, a phone icon keeps turning from the tilted side back to upright ("hold it like
 * this"), with the degrees left to turn.
 */
export function LabTiltPrompt({
  rollDeg,
  boxWidth,
  boxHeight,
  corner = 18,
}: {
  rollDeg: number;
  boxWidth?: number;
  boxHeight?: number;
  corner?: number;
}) {
  const t = useRef(new Animated.Value(0)).current;
  const side = rollDeg >= 0 ? 1 : -1;
  const shownRoll = Math.max(-45, Math.min(45, Number.isFinite(rollDeg) ? rollDeg : 0));

  useEffect(() => {
    const loop = Animated.loop(
      Animated.sequence([
        Animated.timing(t, { toValue: 1, duration: 650, easing: Easing.out(Easing.cubic), useNativeDriver: true }),
        Animated.delay(450),
        Animated.timing(t, { toValue: 0, duration: 0, useNativeDriver: true }),
        Animated.delay(150),
      ])
    );
    loop.start();
    return () => loop.stop();
  }, [t]);

  const rotate = t.interpolate({ inputRange: [0, 1], outputRange: [`${side * 28}deg`, '0deg'] });
  const hasBox = Boolean(boxWidth && boxHeight);

  return (
    <View
      style={hasBox ? { width: boxWidth, height: boxHeight, alignItems: 'center', justifyContent: 'center' } : null}
      pointerEvents="none"
    >
      {hasBox ? (
        <View
          style={[
            styles.fitBox,
            {
              width: boxWidth,
              height: boxHeight,
              borderRadius: corner,
              transform: [{ rotate: `${(-shownRoll).toFixed(1)}deg` }],
            },
          ]}
        />
      ) : null}
      <View style={styles.card}>
        <Animated.View style={{ transform: [{ rotate }] }}>
          <Ionicons name="phone-portrait-outline" size={52} color="#FFFFFF" />
        </Animated.View>
        <Text style={styles.text}>Hold your phone straight</Text>
        {hasBox ? (
          <Text style={styles.sub}>
            Turn it {Math.round(Math.abs(shownRoll))}° until the orange box fits the white box
          </Text>
        ) : null}
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  fitBox: {
    position: 'absolute',
    borderWidth: 3,
    borderStyle: 'dashed',
    borderColor: colors.highlight,
  },
  card: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    maxWidth: 260,
    paddingVertical: 14,
    paddingHorizontal: 18,
    borderRadius: 18,
    backgroundColor: 'rgba(0, 0, 0, 0.55)',
  },
  text: {
    color: colors.textPrimary,
    fontSize: 16,
    fontWeight: '600',
  },
  sub: {
    color: colors.textPrimary,
    fontSize: 13,
    textAlign: 'center',
    opacity: 0.9,
  },
});
