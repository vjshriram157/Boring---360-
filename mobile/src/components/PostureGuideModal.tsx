import React, { useRef, useState } from 'react';
import {
  Modal,
  type NativeScrollEvent,
  type NativeSyntheticEvent,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  useWindowDimensions,
  View,
} from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Svg, { Circle, Line, Path, Rect } from 'react-native-svg';
import { Ionicons } from '@expo/vector-icons';
import { colors, monoFont, radii, spacing } from '../theme';

interface PostureGuideModalProps {
  visible: boolean;
  onDismiss: () => void;
}

interface SlideSpec {
  step: string;
  title: string;
  body: string;
}

const SLIDES: SlideSpec[] = [
  {
    step: '01 / 04',
    title: 'Keep Room Clearance',
    body: 'Stand 3-4 feet away from nearby objects or surfaces.',
  },
  {
    step: '02 / 04',
    title: 'Center Nodal Point',
    body: 'Keep phone close to your chest.',
  },
  {
    step: '03 / 04',
    title: 'Pivot Around Lens',
    body: 'Plant your feet and rotate in one spot.',
  },
  {
    step: '04 / 04',
    title: 'Clean Floor Capture',
    body: 'To capture floor, step back and extend your arm to align the camera directly over the target.',
  },
];

function SlideIllustration({ index }: { index: number }) {
  const accent = colors.ok;
  const ink = colors.textPrimary;
  const dim = 'rgba(244, 244, 246, 0.34)';

  if (index === 0) {
    // Person standing 3-4 ft away from wall/objects
    return (
      <Svg width={170} height={130} viewBox="0 0 170 130">
        <Line x1={20} y1={108} x2={150} y2={108} stroke={dim} strokeWidth={1.5} />
        {/* Wall / surface */}
        <Rect x={126} y={24} width={14} height={84} rx={2} fill="rgba(255,255,255,0.12)" stroke={dim} strokeWidth={1.5} />
        {/* Operator figure */}
        <Circle cx={52} cy={40} r={10} fill="none" stroke={ink} strokeWidth={2.2} />
        <Line x1={52} y1={50} x2={52} y2={84} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Line x1={52} y1={84} x2={44} y2={108} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Line x1={52} y1={84} x2={60} y2={108} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Line x1={52} y1={60} x2={66} y2={62} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Rect x={66} y={55} width={6} height={12} rx={1.5} fill={accent} />
        {/* 3-4 FT distance arrow */}
        <Line x1={76} y1={61} x2={122} y2={61} stroke={accent} strokeWidth={2} strokeDasharray="4 3" />
        <Path d="M 81 57 L 75 61 L 81 65" fill="none" stroke={accent} strokeWidth={2} strokeLinecap="round" />
        <Path d="M 117 57 L 123 61 L 117 65" fill="none" stroke={accent} strokeWidth={2} strokeLinecap="round" />
      </Svg>
    );
  }

  if (index === 1) {
    // Phone close to chest
    return (
      <Svg width={170} height={130} viewBox="0 0 170 130">
        <Circle cx={85} cy={32} r={12} fill="none" stroke={ink} strokeWidth={2.2} />
        <Path d="M 65 86 L 68 56 C 69 49 101 49 102 56 L 105 86" fill="none" stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        {/* Phone centered close to chest */}
        <Rect x={76} y={58} width={18} height={28} rx={3} fill="rgba(250, 204, 21, 0.18)" stroke={accent} strokeWidth={2.2} />
        <Circle cx={85} cy={66} r={2.5} fill={accent} />
        <Line x1={85} y1={16} x2={85} y2={114} stroke={accent} strokeWidth={1.2} strokeDasharray="3 4" />
      </Svg>
    );
  }

  if (index === 2) {
    // Plant feet & rotate in one spot
    return (
      <Svg width={170} height={130} viewBox="0 0 170 130">
        {/* Horizontal orbit ring */}
        <Path
          d="M 42 78 C 42 96 128 96 128 78"
          fill="none"
          stroke={accent}
          strokeWidth={2.2}
          strokeLinecap="round"
        />
        <Path d="M 122 74 L 129 77 L 125 84" fill="none" stroke={accent} strokeWidth={2.2} strokeLinecap="round" />
        {/* Planted feet */}
        <Rect x={73} y={66} width={9} height={17} rx={4} fill="rgba(255,255,255,0.16)" stroke={ink} strokeWidth={1.8} />
        <Rect x={88} y={66} width={9} height={17} rx={4} fill="rgba(255,255,255,0.16)" stroke={ink} strokeWidth={1.8} />
        <Circle cx={85} cy={42} r={10} fill="none" stroke={ink} strokeWidth={2} />
        <Rect x={92} y={40} width={6} height={11} rx={1.5} fill={accent} />
        <Circle cx={85} cy={74} r={3} fill={accent} />
      </Svg>
    );
  }

  // Step back & extend arm down over floor target
  return (
    <Svg width={170} height={130} viewBox="0 0 170 130">
      <Line x1={22} y1={108} x2={148} y2={108} stroke={dim} strokeWidth={1.5} />
      <Circle cx={54} cy={36} r={10} fill="none" stroke={ink} strokeWidth={2.2} />
      <Line x1={54} y1={46} x2={54} y2={82} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      <Line x1={54} y1={82} x2={44} y2={108} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      <Line x1={54} y1={82} x2={64} y2={108} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      {/* Extended arm holding phone horizontally above floor dot */}
      <Line x1={54} y1={56} x2={108} y2={62} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      <Rect x={105} y={60} width={16} height={6} rx={2} fill={accent} />
      <Line x1={113} y1={68} x2={113} y2={102} stroke={accent} strokeWidth={1.8} strokeDasharray="3 3" />
      <Circle cx={113} cy={108} r={6} fill="rgba(250, 204, 21, 0.25)" stroke={accent} strokeWidth={2} />
      <Circle cx={113} cy={108} r={2.2} fill={accent} />
    </Svg>
  );
}

export function PostureGuideModal({ visible, onDismiss }: PostureGuideModalProps) {
  const insets = useSafeAreaInsets();
  const { width } = useWindowDimensions();
  const scrollRef = useRef<React.ComponentRef<typeof ScrollView> | null>(null);
  const [page, setPage] = useState(0);

  const cardWidth = Math.min(Math.max(width - 40, 280), 420);

  const handleScrollEnd = (event: NativeSyntheticEvent<NativeScrollEvent>) => {
    const idx = Math.round(event.nativeEvent.contentOffset.x / cardWidth);
    if (idx >= 0 && idx < SLIDES.length) {
      setPage(idx);
    }
  };

  const goToPage = (targetIdx: number) => {
    setPage(targetIdx);
    scrollRef.current?.scrollTo({ x: targetIdx * cardWidth, animated: true });
  };

  const handleClose = () => {
    setPage(0);
    onDismiss();
  };

  const isLast = page === SLIDES.length - 1;

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={handleClose}>
      <View
        style={[
          styles.backdrop,
          { paddingTop: insets.top + 16, paddingBottom: Math.max(20, insets.bottom + 12) },
        ]}
      >
        <View style={[styles.card, { width: cardWidth }]}>
          <View style={styles.header}>
            <View style={styles.badge}>
              <View style={styles.badgeDot} />
              <Text style={styles.badgeText}>NODAL CAPTURE GUIDE</Text>
            </View>
            <Pressable
              onPress={handleClose}
              style={({ pressed }) => [styles.skipBtn, pressed && styles.pressed]}
              hitSlop={10}
            >
              <Text style={styles.skipText}>Skip</Text>
            </Pressable>
          </View>

          <ScrollView
            ref={scrollRef}
            horizontal
            pagingEnabled
            showsHorizontalScrollIndicator={false}
            onMomentumScrollEnd={handleScrollEnd}
            style={{ width: cardWidth }}
          >
            {SLIDES.map((slide, idx) => (
              <View key={slide.step} style={[styles.slide, { width: cardWidth }]}>
                <View style={styles.illustrationBox}>
                  <SlideIllustration index={idx} />
                </View>
                <Text style={styles.stepLabel}>{slide.step}</Text>
                <Text style={styles.slideTitle}>{slide.title}</Text>
                <Text style={styles.slideBody}>{slide.body}</Text>
              </View>
            ))}
          </ScrollView>

          <View style={styles.dotsRow}>
            {SLIDES.map((s, idx) => (
              <Pressable key={s.step} onPress={() => goToPage(idx)} hitSlop={8}>
                <View style={[styles.dot, idx === page && styles.dotActive]} />
              </Pressable>
            ))}
          </View>

          <View style={styles.footer}>
            {page > 0 ? (
              <Pressable
                onPress={() => goToPage(page - 1)}
                style={({ pressed }) => [styles.secondaryBtn, pressed && styles.pressed]}
              >
                <Ionicons name="chevron-back" size={16} color={colors.textPrimary} />
                <Text style={styles.secondaryBtnText}>Back</Text>
              </Pressable>
            ) : (
              <View style={styles.spacer} />
            )}

            <Pressable
              onPress={() => {
                if (isLast) {
                  handleClose();
                } else {
                  goToPage(page + 1);
                }
              }}
              style={({ pressed }) => [styles.primaryBtn, pressed && styles.pressed]}
            >
              <Text style={styles.primaryBtnText}>{isLast ? 'Start Capture' : 'Next'}</Text>
              <Ionicons
                name={isLast ? 'aperture-outline' : 'chevron-forward'}
                size={16}
                color={colors.accentInk}
              />
            </Pressable>
          </View>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(6, 7, 9, 0.88)',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 20,
  },
  card: {
    borderRadius: radii.lg,
    backgroundColor: '#0C0E12',
    borderWidth: 1,
    borderColor: colors.okBorder,
    overflow: 'hidden',
    paddingBottom: spacing.lg,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.lg,
    paddingBottom: spacing.sm,
  },
  badge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: radii.pill,
    backgroundColor: colors.okTint,
    borderWidth: 1,
    borderColor: colors.okBorder,
  },
  badgeDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: colors.ok,
  },
  badgeText: {
    color: colors.ok,
    fontFamily: monoFont,
    fontSize: 10.5,
    fontWeight: '700',
    letterSpacing: 0.8,
  },
  skipBtn: {
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  skipText: {
    color: colors.textSecondary,
    fontSize: 13,
    fontWeight: '600',
  },
  slide: {
    paddingHorizontal: spacing.xl,
    paddingVertical: spacing.md,
    alignItems: 'center',
    gap: 10,
  },
  illustrationBox: {
    width: '100%',
    height: 146,
    borderRadius: radii.md,
    backgroundColor: colors.canvas,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 4,
  },
  stepLabel: {
    color: colors.ok,
    fontFamily: monoFont,
    fontSize: 11.5,
    fontWeight: '700',
    letterSpacing: 1.2,
  },
  slideTitle: {
    color: colors.textPrimary,
    fontSize: 18,
    fontWeight: '700',
    textAlign: 'center',
  },
  slideBody: {
    color: colors.textSecondary,
    fontSize: 14,
    lineHeight: 20,
    textAlign: 'center',
    paddingHorizontal: 6,
  },
  dotsRow: {
    flexDirection: 'row',
    justifyContent: 'center',
    alignItems: 'center',
    gap: 8,
    marginTop: 4,
    marginBottom: spacing.md,
  },
  dot: {
    width: 7,
    height: 7,
    borderRadius: 3.5,
    backgroundColor: 'rgba(255, 255, 255, 0.22)',
  },
  dotActive: {
    width: 22,
    backgroundColor: colors.ok,
  },
  footer: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: spacing.lg,
    gap: 10,
  },
  spacer: {
    flex: 1,
  },
  secondaryBtn: {
    height: 42,
    paddingHorizontal: 14,
    borderRadius: radii.pill,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    backgroundColor: colors.panel,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
  },
  secondaryBtnText: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  primaryBtn: {
    flex: 1,
    maxWidth: 180,
    height: 42,
    paddingHorizontal: 18,
    borderRadius: radii.pill,
    backgroundColor: colors.ok,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
  },
  primaryBtnText: {
    color: colors.accentInk,
    fontSize: 13.5,
    fontWeight: '700',
  },
  pressed: {
    opacity: 0.78,
  },
});
