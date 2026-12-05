import React, { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { colors } from '../theme';

/**
 * Boring360 Lab: when the phone is tilted sideways near a shot, a phone icon keeps rotating from
 * the tilted side back to upright, with one line of text. Nothing else.
 */
export function LabTiltPrompt({ rollDeg }: { rollDeg: number }) {
  const t = useRef(new Animated.Value(0)).current;
  const side = rollDeg >= 0 ? 1 : -1;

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

  return (
    <View style={styles.wrap} pointerEvents="none">
      <Animated.View style={{ transform: [{ rotate }] }}>
        <Ionicons name="phone-portrait-outline" size={58} color="#FFFFFF" />
      </Animated.View>
      <Text style={styles.text}>Hold your phone straight</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  wrap: {
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
    paddingVertical: 16,
    paddingHorizontal: 20,
    borderRadius: 18,
    backgroundColor: 'rgba(0, 0, 0, 0.55)',
  },
  text: {
    color: colors.textPrimary,
    fontSize: 16,
    fontWeight: '600',
  },
});
