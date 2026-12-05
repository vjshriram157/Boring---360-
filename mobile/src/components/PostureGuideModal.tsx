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
import { accentAlpha, colors, monoFont, radii, spacing } from '../theme';
import { IS_LAB } from '../config/variant';
import { SimpleScanGuide } from './SimpleScanGuide';

interface PostureGuideModalProps {
  visible: boolean;
  onDismiss: () => void;
}

interface SlideSpec {
  step: string;
  title: string;
  body: string;
}

// Every tip serves one rule: the camera lens must stay at one point in space for every shot.
// When the lens moves between shots, near objects shift against far ones (parallax) and the
// stitch smears or ghosts them - twisting at the waist swings the lens ~20 cm, reaching out for
// the floor moves it even more.
const SLIDES: SlideSpec[] = [
  {
    step: '01 / 04',
    title: 'Keep Room Clearance',
    body: 'Stand near the middle of the room, 3-4 feet from furniture and walls. Close objects are what blur and ghost.',
  },
  {
    step: '02 / 04',
    title: 'Fix the Lens in Space',
    body: 'Hold the phone with both hands just in front of your face. Picture the lens pinned to one point in the air - it stays there for every shot.',
  },
  {
    step: '03 / 04',
    title: 'Walk Around the Phone',
    body: 'Turn by taking small steps around the phone, not by twisting your waist. The phone turns; the lens does not move.',
  },
  {
    step: '04 / 04',
    title: 'Floor: Lens Stays, Feet Move',
    body: 'Keep the phone where it was, step your feet back behind it, and point it straight down. Never move the phone out over the floor.',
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
    // Side view: phone held in front of the face, lens pinned to a fixed point (crosshair)
    return (
      <Svg width={170} height={130} viewBox="0 0 170 130">
        <Line x1={20} y1={112} x2={150} y2={112} stroke={dim} strokeWidth={1.5} />
        <Circle cx={60} cy={30} r={10} fill="none" stroke={ink} strokeWidth={2.2} />
        <Line x1={60} y1={40} x2={60} y2={80} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Line x1={60} y1={80} x2={52} y2={112} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Line x1={60} y1={80} x2={68} y2={112} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        {/* Both hands forward to the phone at eye level */}
        <Path d="M 60 50 L 80 44 L 88 34" fill="none" stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
        <Rect x={88} y={20} width={6} height={22} rx={1.5} fill={accent} />
        {/* Fixed lens point */}
        <Circle cx={97} cy={31} r={7} fill="none" stroke={accent} strokeWidth={1.6} />
        <Line x1={97} y1={18} x2={97} y2={44} stroke={accent} strokeWidth={1.2} strokeDasharray="2 3" />
        <Line x1={84} y1={31} x2={124} y2={31} stroke={accent} strokeWidth={1.2} strokeDasharray="2 3" />
        <Circle cx={97} cy={31} r={2.2} fill={accent} />
      </Svg>
    );
  }

  if (index === 2) {
    // Top view: lens fixed at the centre, the operator steps around it
    return (
      <Svg width={170} height={130} viewBox="0 0 170 130">
        {/* Circle the operator walks, centred on the lens */}
        <Path
          d="M 76 98 A 44 44 0 0 1 76 22"
          fill="none"
          stroke={dim}
          strokeWidth={1.6}
          strokeDasharray="4 4"
        />
        <Path d="M 68 22 L 76 22 L 72 29" fill="none" stroke={dim} strokeWidth={1.6} strokeLinecap="round" />
        {/* Earlier position (faded): same lens point, looking another way */}
        <Circle cx={67} cy={29} r={6} fill="none" stroke={dim} strokeWidth={1.8} />
        <Line x1={71} y1={33} x2={89} y2={51} stroke={dim} strokeWidth={1.6} strokeLinecap="round" />
        <Path d="M 98 60 L 141 76 M 98 60 L 114 103" stroke={dim} strokeWidth={1.2} strokeDasharray="3 3" />
        {/* Operator now (head from above), arms to the phone */}
        <Circle cx={54} cy={60} r={6} fill="none" stroke={ink} strokeWidth={2} />
        <Line x1={60} y1={60} x2={90} y2={60} stroke={ink} strokeWidth={1.8} strokeLinecap="round" />
        {/* Phone and its view; the lens point never moves */}
        <Path d="M 98 60 L 144 38 M 98 60 L 144 82" stroke={accent} strokeWidth={1.4} strokeDasharray="3 3" />
        <Rect x={92} y={52} width={6} height={16} rx={1.5} fill={accent} />
        <Circle cx={98} cy={60} r={7} fill="none" stroke={accent} strokeWidth={1.6} />
        <Circle cx={98} cy={60} r={2.2} fill={accent} />
      </Svg>
    );
  }

  // Side view: phone stays at the lens point and points down; the feet step back out of the shot
  return (
    <Svg width={170} height={130} viewBox="0 0 170 130">
      <Line x1={18} y1={112} x2={152} y2={112} stroke={dim} strokeWidth={1.5} />
      {/* Where the feet were (ghost) */}
      <Line x1={94} y1={112} x2={104} y2={112} stroke={dim} strokeWidth={3} strokeLinecap="round" strokeDasharray="2 3" />
      {/* Operator stepped back, leaning in */}
      <Circle cx={58} cy={30} r={10} fill="none" stroke={ink} strokeWidth={2.2} />
      <Line x1={56} y1={40} x2={50} y2={80} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      <Line x1={50} y1={80} x2={42} y2={112} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      <Line x1={50} y1={80} x2={58} y2={112} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      <Line x1={56} y1={50} x2={92} y2={34} stroke={ink} strokeWidth={2.2} strokeLinecap="round" />
      {/* Phone at the same lens point, now facing straight down */}
      <Rect x={89} y={28} width={16} height={6} rx={1.5} fill={accent} />
      <Circle cx={97} cy={31} r={7} fill="none" stroke={accent} strokeWidth={1.6} />
      <Line x1={97} y1={38} x2={97} y2={104} stroke={accent} strokeWidth={1.8} strokeDasharray="3 3" />
      <Circle cx={97} cy={112} r={6} fill={accentAlpha(0.25)} stroke={accent} strokeWidth={2} />
      <Circle cx={97} cy={112} r={2.2} fill={accent} />
    </Svg>
  );
}

export function PostureGuideModal(props: PostureGuideModalProps) {
  // IS_LAB is a build-time constant, so this never switches between renders.
  return IS_LAB ? <SimpleScanGuide {...props} /> : <NodalPostureGuideModal {...props} />;
}

function NodalPostureGuideModal({ visible, onDismiss }: PostureGuideModalProps) {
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
    backgroundColor: colors.overlay,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 20,
  },
  card: {
    borderRadius: radii.lg,
    backgroundColor: colors.panel,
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
