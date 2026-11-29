import React, { useEffect, useRef } from 'react';
import { Animated, Easing, StyleSheet, Text, View } from 'react-native';
import { SphereLogo } from './SphereLogo';
import { colors, monoFont } from '../theme';

interface SplashOverlayProps {
  readyToDismiss: boolean;
  onDismissed: () => void;
}

/**
 * Matte carbon animated launch overlay featuring the bespoke geometric sphere emblem
 * and tracked BORING360 wordmark before transitioning into auth or guided capture.
 */
export function SplashOverlay({ readyToDismiss, onDismissed }: SplashOverlayProps) {
  const containerOpacity = useRef(new Animated.Value(1)).current;
  const containerScale = useRef(new Animated.Value(1)).current;
  const logoScale = useRef(new Animated.Value(0.9)).current;
  const logoOpacity = useRef(new Animated.Value(0)).current;
  const wordmarkOpacity = useRef(new Animated.Value(0)).current;
  const wordmarkTranslateY = useRef(new Animated.Value(6)).current;
  const ruleScaleX = useRef(new Animated.Value(0)).current;
  const dismissedRef = useRef(false);
  const minTimeDoneRef = useRef(false);
  const readyRef = useRef(readyToDismiss);

  useEffect(() => {
    readyRef.current = readyToDismiss;
  }, [readyToDismiss]);

  const runExit = () => {
    if (dismissedRef.current) return;
    dismissedRef.current = true;
    Animated.parallel([
      Animated.timing(containerOpacity, {
        toValue: 0,
        duration: 280,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
      Animated.timing(containerScale, {
        toValue: 1.04,
        duration: 280,
        easing: Easing.out(Easing.cubic),
        useNativeDriver: true,
      }),
    ]).start(({ finished }) => {
      if (finished) onDismissed();
    });
  };

  useEffect(() => {
    Animated.sequence([
      Animated.parallel([
        Animated.spring(logoScale, {
          toValue: 1,
          tension: 65,
          friction: 9,
          useNativeDriver: true,
        }),
        Animated.timing(logoOpacity, {
          toValue: 1,
          duration: 320,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        }),
      ]),
      Animated.parallel([
        Animated.timing(wordmarkOpacity, {
          toValue: 1,
          duration: 240,
          easing: Easing.out(Easing.quad),
          useNativeDriver: true,
        }),
        Animated.timing(wordmarkTranslateY, {
          toValue: 0,
          duration: 240,
          easing: Easing.out(Easing.cubic),
          useNativeDriver: true,
        }),
        Animated.timing(ruleScaleX, {
          toValue: 1,
          duration: 280,
          easing: Easing.out(Easing.cubic),
          useNativeDriver: true,
        }),
      ]),
    ]).start();

    const timer = setTimeout(() => {
      minTimeDoneRef.current = true;
      if (readyRef.current) {
        runExit();
      }
    }, 3000);

    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (readyToDismiss && minTimeDoneRef.current) {
      runExit();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [readyToDismiss]);

  return (
    <Animated.View
      style={[
        StyleSheet.absoluteFill,
        styles.overlay,
        {
          opacity: containerOpacity,
          transform: [{ scale: containerScale }],
        },
      ]}
      pointerEvents="auto"
    >
      <View style={styles.center}>
        <Animated.View
          style={{
            opacity: logoOpacity,
            transform: [{ scale: logoScale }],
          }}
        >
          <SphereLogo size={80} />
        </Animated.View>

        <Animated.View
          style={[
            styles.wordmarkWrap,
            {
              opacity: wordmarkOpacity,
              transform: [{ translateY: wordmarkTranslateY }],
            },
          ]}
        >
          <Text style={styles.wordmark}>BORING360</Text>
          <Animated.View
            style={[
              styles.amberRule,
              {
                transform: [{ scaleX: ruleScaleX }],
              },
            ]}
          />
        </Animated.View>
      </View>
    </Animated.View>
  );
}

const styles = StyleSheet.create({
  overlay: {
    backgroundColor: colors.canvas,
    alignItems: 'center',
    justifyContent: 'center',
    zIndex: 100,
  },
  center: {
    alignItems: 'center',
    gap: 20,
  },
  wordmarkWrap: {
    alignItems: 'center',
    gap: 10,
  },
  wordmark: {
    color: colors.textPrimary,
    fontSize: 20,
    fontWeight: '700',
    letterSpacing: 5,
  },
  amberRule: {
    width: 48,
    height: 1.5,
    backgroundColor: colors.accent,
  },
  spec: {
    color: colors.textSecondary,
    fontFamily: monoFont,
    fontSize: 11,
    letterSpacing: 2.2,
  },
});
