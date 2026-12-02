import { Alert, Platform } from 'react-native';
import { Asset, requestPermissionsAsync } from 'expo-media-library';
import * as Sharing from 'expo-sharing';

/** Copy a panorama JPEG (GPano XMP intact) into the phone's Photos / Gallery app. */
export async function saveToPhoneGallery(fileUri: string): Promise<boolean> {
  if (Platform.OS === 'web') {
    Alert.alert('Not Available', 'Saving to the phone gallery works in the Android / iOS app.');
    return false;
  }
  try {
    const permission = await requestPermissionsAsync(true, ['photo']);
    if (!permission.granted) {
      Alert.alert(
        'Permission Required',
        'Allow photo library access to save this 360° panorama to your phone gallery.'
      );
      return false;
    }
    await Asset.create(fileUri);
    Alert.alert('Saved to Phone', 'The 360° panorama was saved to your Photos. It opens as an interactive sphere in Google Photos.');
    return true;
  } catch (err) {
    Alert.alert('Save Failed', err instanceof Error ? err.message : 'Unable to save the panorama.');
    return false;
  }
}

/** Open the native share sheet for a panorama JPEG. */
export async function sharePanorama(fileUri: string, title: string): Promise<void> {
  try {
    if (!(await Sharing.isAvailableAsync())) {
      Alert.alert('Sharing Unavailable', 'File sharing is not supported on this device.');
      return;
    }
    await Sharing.shareAsync(fileUri, { mimeType: 'image/jpeg', dialogTitle: `Share ${title}`, UTI: 'public.jpeg' });
  } catch (err) {
    Alert.alert('Share Failed', err instanceof Error ? err.message : 'Unable to share the panorama.');
  }
}

/** Ask before permanently removing a panorama from the in-app gallery. */
export function confirmDeletePanorama(onConfirm: () => void): void {
  const message =
    'This removes the panorama from your Boring360 gallery and deletes it from app storage. Copies already saved to your phone gallery are not affected.';
  if (Platform.OS === 'web') {
    // Alert.alert has no buttons on react-native-web
    if (typeof window !== 'undefined' && window.confirm(`Delete this 360° panorama?\n\n${message}`)) onConfirm();
    return;
  }
  Alert.alert('Delete this 360° panorama?', message, [
    { text: 'Cancel', style: 'cancel' },
    { text: 'Delete', style: 'destructive', onPress: onConfirm },
  ]);
}
