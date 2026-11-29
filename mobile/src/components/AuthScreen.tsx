import React, { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { GoogleSignin, statusCodes } from '@react-native-google-signin/google-signin';
import {
  createUserWithEmailAndPassword,
  GoogleAuthProvider,
  signInWithCredential,
  signInWithEmailAndPassword,
} from 'firebase/auth';
import { Ionicons } from '@expo/vector-icons';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Svg, { Path } from 'react-native-svg';
import { SphereLogo } from './SphereLogo';
import {
  getFirebaseAuthInstance,
  GOOGLE_WEB_CLIENT_ID,
  isFirebaseConfigured,
  isGoogleAuthConfigured,
} from '../config/firebase';
import { colors, monoFont, radii, spacing } from '../theme';

interface AuthScreenProps {
  onContinueGuest: () => void;
}

function GoogleMark() {
  return (
    <Svg width={18} height={18} viewBox="0 0 24 24">
      <Path
        fill="#EA4335"
        d="M12 5c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 1.19 14.97 0 12 0 7.31 0 3.26 2.69 1.29 6.6l3.66 2.84C5.81 6.86 8.65 5 12 5z"
      />
      <Path
        fill="#4285F4"
        d="M23.49 12.27c0-.79-.07-1.54-.19-2.27H12v4.51h6.47c-.29 1.48-1.14 2.73-2.4 3.58l3.71 2.88c2.17-2 3.71-4.95 3.71-8.7z"
      />
      <Path
        fill="#FBBC05"
        d="M4.95 14.56A7.19 7.19 0 0 1 4.58 12c0-.89.16-1.75.37-2.56L1.29 6.6A11.97 11.97 0 0 0 0 12c0 1.94.46 3.77 1.29 5.4l3.66-2.84z"
      />
      <Path
        fill="#34A853"
        d="M12 24c3.24 0 5.95-1.08 7.93-2.91l-3.71-2.88c-1.08.72-2.45 1.16-4.22 1.16-3.35 0-6.19-2.26-7.05-5.31l-3.66 2.84C3.26 21.31 7.31 24 12 24z"
      />
    </Svg>
  );
}

function mapFirebaseError(err: unknown): string {
  const code =
    typeof err === 'object' && err !== null && 'code' in err
      ? String((err as { code?: unknown }).code)
      : '';
  switch (code) {
    case 'auth/invalid-email':
      return 'Enter a valid email address.';
    case 'auth/invalid-credential':
    case 'auth/wrong-password':
    case 'auth/user-not-found':
      return 'Incorrect email or password.';
    case 'auth/email-already-in-use':
      return 'An account with this email already exists.';
    case 'auth/weak-password':
      return 'Password must be at least 6 characters.';
    case 'auth/too-many-requests':
      return 'Too many attempts. Try again shortly.';
    case 'auth/network-request-failed':
      return 'Network error. Check connection or continue as guest.';
    default:
      return err instanceof Error ? err.message : 'Authentication failed.';
  }
}

export function AuthScreen({ onContinueGuest }: AuthScreenProps) {
  const insets = useSafeAreaInsets();
  const [mode, setMode] = useState<'signin' | 'signup'>('signin');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [focusedField, setFocusedField] = useState<'email' | 'password' | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [googleLoading, setGoogleLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  useEffect(() => {
    if (isGoogleAuthConfigured) {
      GoogleSignin.configure({
        webClientId: GOOGLE_WEB_CLIENT_ID,
      });
    }
  }, []);

  const handleEmailAuth = async () => {
    if (submitting || googleLoading) return;
    setErrorMessage(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !trimmedEmail.includes('@')) {
      setErrorMessage('Enter a valid email address.');
      return;
    }
    if (password.length < 6) {
      setErrorMessage('Password must be at least 6 characters.');
      return;
    }

    const auth = getFirebaseAuthInstance();
    if (!auth) {
      setErrorMessage(
        'Firebase credentials are placeholders in src/config/firebase.ts. Use Guest Access below to test now.'
      );
      return;
    }

    setSubmitting(true);
    try {
      if (mode === 'signin') {
        await signInWithEmailAndPassword(auth, trimmedEmail, password);
      } else {
        await createUserWithEmailAndPassword(auth, trimmedEmail, password);
      }
    } catch (err) {
      setErrorMessage(mapFirebaseError(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleGooglePress = async () => {
    if (submitting || googleLoading) return;
    setErrorMessage(null);

    if (!isFirebaseConfigured || !isGoogleAuthConfigured) {
      setErrorMessage(
        'Set Firebase and Google Client IDs in src/config/firebase.ts, or continue as guest below.'
      );
      return;
    }
    const auth = getFirebaseAuthInstance();
    if (!auth) {
      setErrorMessage('Configure Firebase credentials in src/config/firebase.ts first.');
      return;
    }

    setGoogleLoading(true);
    try {
      await GoogleSignin.hasPlayServices({ showPlayServicesUpdateDialog: true });
      const userInfo = await GoogleSignin.signIn();
      if (userInfo.type === 'cancelled') {
        return;
      }
      const idToken = userInfo.data?.idToken ?? (userInfo as any).idToken;
      if (!idToken) {
        setErrorMessage('Google sign-in did not return an ID token.');
        return;
      }
      const credential = GoogleAuthProvider.credential(idToken);
      await signInWithCredential(auth, credential);
    } catch (err) {
      const code = (err as { code?: string })?.code;
      if (code === statusCodes.SIGN_IN_CANCELLED) {
        return;
      }
      if (code === statusCodes.IN_PROGRESS) {
        setErrorMessage('Google Sign-In is already in progress.');
      } else if (code === statusCodes.PLAY_SERVICES_NOT_AVAILABLE) {
        setErrorMessage('Google Play Services is unavailable or outdated on this device.');
      } else {
        setErrorMessage(mapFirebaseError(err));
      }
    } finally {
      setGoogleLoading(false);
    }
  };

  const busy = submitting || googleLoading;

  return (
    <KeyboardAvoidingView
      style={styles.root}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
    >
      <ScrollView
        contentContainerStyle={[
          styles.scrollContent,
          {
            paddingTop: Math.max(insets.top, 20) + 24,
            paddingBottom: Math.max(insets.bottom, 20) + 16,
          },
        ]}
        keyboardShouldPersistTaps="handled"
      >
        <View style={styles.brandBlock}>
          <SphereLogo size={52} />
          <Text style={styles.wordmark}>BORING360</Text>
        </View>

        <View style={styles.formBlock}>
          {/* Segmented Mode Switcher */}
          <View style={styles.tabRow}>
            <Pressable
              onPress={() => {
                setMode('signin');
                setErrorMessage(null);
              }}
              style={[styles.tabBtn, mode === 'signin' && styles.tabBtnActive]}
            >
              <Text style={[styles.tabText, mode === 'signin' && styles.tabTextActive]}>
                Sign In
              </Text>
            </Pressable>

            <Pressable
              onPress={() => {
                setMode('signup');
                setErrorMessage(null);
              }}
              style={[styles.tabBtn, mode === 'signup' && styles.tabBtnActive]}
            >
              <Text style={[styles.tabText, mode === 'signup' && styles.tabTextActive]}>
                Create Account
              </Text>
            </Pressable>
          </View>

          {/* Email Field */}
          <View style={styles.fieldGroup}>
            <Text style={styles.fieldLabel}>Email</Text>
            <View
              style={[
                styles.inputWell,
                focusedField === 'email' && styles.inputWellFocused,
              ]}
            >
              <TextInput
                value={email}
                onChangeText={setEmail}
                onFocus={() => setFocusedField('email')}
                onBlur={() => setFocusedField((prev) => (prev === 'email' ? null : prev))}
                placeholder="operator@domain.com"
                placeholderTextColor={colors.textMuted}
                autoCapitalize="none"
                autoCorrect={false}
                keyboardType="email-address"
                textContentType="emailAddress"
                returnKeyType="next"
                style={styles.input}
              />
            </View>
          </View>

          {/* Password Field */}
          <View style={styles.fieldGroup}>
            <Text style={styles.fieldLabel}>Password</Text>
            <View
              style={[
                styles.inputWell,
                focusedField === 'password' && styles.inputWellFocused,
              ]}
            >
              <TextInput
                value={password}
                onChangeText={setPassword}
                onFocus={() => setFocusedField('password')}
                onBlur={() => setFocusedField((prev) => (prev === 'password' ? null : prev))}
                placeholder="Minimum 6 characters"
                placeholderTextColor={colors.textMuted}
                secureTextEntry={!showPassword}
                autoCapitalize="none"
                autoCorrect={false}
                textContentType={mode === 'signin' ? 'password' : 'newPassword'}
                returnKeyType="done"
                onSubmitEditing={() => void handleEmailAuth()}
                style={styles.input}
              />
              <Pressable
                onPress={() => setShowPassword((prev) => !prev)}
                hitSlop={8}
                accessibilityLabel={showPassword ? 'Hide password' : 'Show password'}
              >
                <Ionicons
                  name={showPassword ? 'eye-off-outline' : 'eye-outline'}
                  size={18}
                  color={colors.textSecondary}
                />
              </Pressable>
            </View>
          </View>

          {/* Inline Error */}
          {errorMessage ? (
            <View style={styles.errorRow}>
              <Ionicons name="alert-circle-outline" size={16} color={colors.danger} />
              <Text style={styles.errorText}>{errorMessage}</Text>
            </View>
          ) : null}

          {/* Primary Action */}
          <Pressable
            onPress={() => void handleEmailAuth()}
            disabled={busy}
            style={({ pressed }) => [
              styles.primaryBtn,
              pressed && styles.primaryBtnPressed,
              busy && styles.disabled,
            ]}
          >
            {submitting ? (
              <ActivityIndicator size="small" color={colors.accentInk} />
            ) : (
              <Text style={styles.primaryBtnText}>
                {mode === 'signin' ? 'Sign In' : 'Create Account'}
              </Text>
            )}
          </Pressable>

          {/* Hairline Divider */}
          <View style={styles.dividerRow}>
            <View style={styles.dividerLine} />
            <Text style={styles.dividerText}>OR</Text>
            <View style={styles.dividerLine} />
          </View>

          {/* Google Sign-In */}
          <Pressable
            onPress={() => void handleGooglePress()}
            disabled={busy}
            style={({ pressed }) => [
              styles.googleBtn,
              pressed && styles.googleBtnPressed,
              busy && styles.disabled,
            ]}
          >
            {googleLoading ? (
              <ActivityIndicator size="small" color={colors.textPrimary} />
            ) : (
              <>
                <GoogleMark />
                <Text style={styles.googleBtnText}>Continue with Google</Text>
              </>
            )}
          </Pressable>
        </View>

        {/* Guest Access Footer */}
        <Pressable
          onPress={onContinueGuest}
          disabled={busy}
          style={({ pressed }) => [styles.guestBtn, pressed && styles.pressed]}
          accessibilityLabel="Continue as Guest or Offline Demo"
        >
          <Text style={styles.guestBtnText}>Continue as Guest / Offline Demo</Text>
          <Ionicons name="arrow-forward" size={14} color={colors.textSecondary} />
        </Pressable>
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  scrollContent: {
    flexGrow: 1,
    paddingHorizontal: spacing.xxl,
    justifyContent: 'space-between',
    gap: spacing.xxl,
  },
  brandBlock: {
    alignItems: 'center',
    gap: spacing.md,
    paddingTop: spacing.md,
  },
  wordmark: {
    color: colors.textPrimary,
    fontSize: 18,
    fontWeight: '700',
    letterSpacing: 4.5,
  },
  formBlock: {
    width: '100%',
    maxWidth: 380,
    alignSelf: 'center',
    gap: spacing.lg,
  },
  tabRow: {
    flexDirection: 'row',
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    borderRadius: radii.sm,
    padding: 3,
  },
  tabBtn: {
    flex: 1,
    height: 38,
    borderRadius: 6,
    alignItems: 'center',
    justifyContent: 'center',
  },
  tabBtnActive: {
    backgroundColor: colors.elevated,
    borderWidth: 1,
    borderColor: colors.borderStrong,
  },
  tabText: {
    color: colors.textSecondary,
    fontSize: 13.5,
    fontWeight: '600',
  },
  tabTextActive: {
    color: colors.accent,
  },
  fieldGroup: {
    gap: 6,
  },
  fieldLabel: {
    color: colors.textSecondary,
    fontSize: 12.5,
    fontWeight: '600',
  },
  inputWell: {
    height: 48,
    borderRadius: radii.sm,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    paddingHorizontal: spacing.md,
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
  },
  inputWellFocused: {
    borderColor: colors.accent,
  },
  input: {
    flex: 1,
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 13.5,
  },
  errorRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: 10,
    borderRadius: radii.sm,
    backgroundColor: colors.dangerTint,
    borderWidth: 1,
    borderColor: colors.dangerBorder,
  },
  errorText: {
    flex: 1,
    color: colors.textPrimary,
    fontSize: 12.5,
    lineHeight: 17,
  },
  primaryBtn: {
    height: 48,
    borderRadius: radii.sm,
    backgroundColor: colors.accent,
    alignItems: 'center',
    justifyContent: 'center',
  },
  primaryBtnPressed: {
    backgroundColor: colors.accentPressed,
  },
  primaryBtnText: {
    color: colors.accentInk,
    fontSize: 14.5,
    fontWeight: '700',
  },
  dividerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: spacing.md,
  },
  dividerLine: {
    flex: 1,
    height: 1,
    backgroundColor: colors.borderSubtle,
  },
  dividerText: {
    color: colors.textMuted,
    fontFamily: monoFont,
    fontSize: 11,
    letterSpacing: 1.4,
  },
  googleBtn: {
    height: 48,
    borderRadius: radii.sm,
    backgroundColor: colors.panel,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
  },
  googleBtnPressed: {
    backgroundColor: colors.elevated,
  },
  googleBtnText: {
    color: colors.textPrimary,
    fontSize: 14,
    fontWeight: '600',
  },
  guestBtn: {
    minHeight: 44,
    alignSelf: 'center',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingHorizontal: spacing.md,
  },
  guestBtnText: {
    color: colors.textSecondary,
    fontSize: 13.5,
    fontWeight: '500',
  },
  pressed: {
    opacity: 0.72,
  },
  disabled: {
    opacity: 0.48,
  },
});
