import AsyncStorage from '@react-native-async-storage/async-storage';
import { Directory, File, Paths } from 'expo-file-system';
import type { PanoramaHistoryItem, SavedPanoramaItem } from '../types';

export const SAVED_PANORAMAS_STORAGE_KEY = '@boring360/saved_panoramas';

function getPanoramasDirectory(): Directory {
  return new Directory(Paths.document, 'panoramas');
}

function ensurePanoramasDirectory(): Directory {
  const dir = getPanoramasDirectory();
  if (!dir.exists) {
    dir.create({ intermediates: true, idempotent: true });
  }
  return dir;
}

function formatSavedTitle(item: PanoramaHistoryItem): string {
  return item.is_full_360 ? '360° Sphere' : 'Wide Panorama';
}

/**
 * Load all explicitly saved 360° panoramas from `@boring360/saved_panoramas`,
 * pruning any entries whose local JPEG file no longer exists on disk.
 */
export async function loadSavedPanoramas(): Promise<SavedPanoramaItem[]> {
  try {
    const raw = await AsyncStorage.getItem(SAVED_PANORAMAS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];

    const valid: SavedPanoramaItem[] = [];
    let pruned = false;

    for (const entry of parsed) {
      if (!entry || typeof entry !== 'object') {
        pruned = true;
        continue;
      }
      const item = entry as Partial<SavedPanoramaItem>;
      if (typeof item.id !== 'string' || typeof item.localUri !== 'string') {
        pruned = true;
        continue;
      }
      let exists = false;
      try {
        exists = new File(item.localUri).exists;
      } catch {
        exists = false;
      }
      if (!exists) {
        pruned = true;
        continue;
      }
      valid.push({
        id: item.id,
        jobId: typeof item.jobId === 'string' ? item.jobId : item.id,
        title: typeof item.title === 'string' ? item.title : '360° Sphere',
        localUri: item.localUri,
        createdAt: typeof item.createdAt === 'number' ? item.createdAt : Date.now(),
        frameCount: typeof item.frameCount === 'number' ? item.frameCount : 0,
        isEnhanced: Boolean(item.isEnhanced),
        width: typeof item.width === 'number' ? item.width : null,
        height: typeof item.height === 'number' ? item.height : null,
        haov: typeof item.haov === 'number' ? item.haov : undefined,
        vaov: typeof item.vaov === 'number' ? item.vaov : undefined,
        isFull360: typeof item.isFull360 === 'boolean' ? item.isFull360 : undefined,
        engine: typeof item.engine === 'string' ? item.engine : undefined,
        aiQuality: typeof item.aiQuality === 'string' ? item.aiQuality : undefined,
      });
    }

    valid.sort((a, b) => b.createdAt - a.createdAt);
    if (pruned) {
      await AsyncStorage.setItem(SAVED_PANORAMAS_STORAGE_KEY, JSON.stringify(valid)).catch(() => {});
    }
    return valid;
  } catch {
    return [];
  }
}

/**
 * Persist a stitched panorama into `documentDirectory/panoramas/` and `@boring360/saved_panoramas`
 * ONLY when the user explicitly taps "Save to Gallery". Prevents duplicate entries per jobId.
 */
export async function savePanoramaToCollection(
  item: PanoramaHistoryItem,
  sourceLocalUri: string
): Promise<SavedPanoramaItem> {
  const existing = await loadSavedPanoramas();
  const match = existing.find((entry) => entry.jobId === item.job_id || entry.id === item.job_id);
  if (match) {
    return match;
  }

  const dir = ensurePanoramasDirectory();
  const safeName = `pano_${item.job_id}.jpg`;
  const destFile = new File(dir, safeName);

  if (sourceLocalUri !== destFile.uri) {
    if (destFile.exists) {
      try {
        destFile.delete();
      } catch {
        // Ignore stale overwrite cleanup error
      }
    }
    const srcFile = new File(sourceLocalUri);
    await srcFile.copy(destFile);
  }

  const savedItem: SavedPanoramaItem = {
    id: item.job_id,
    jobId: item.job_id,
    title: formatSavedTitle(item),
    localUri: destFile.uri,
    createdAt: item.createdAt || Date.now(),
    frameCount: item.frameCount || 0,
    isEnhanced: Boolean(item.ai_enhanced),
    width: item.width ?? null,
    height: item.height ?? null,
    haov: item.haov,
    vaov: item.vaov,
    isFull360: item.is_full_360,
    engine: item.engine,
    aiQuality: item.ai_quality,
  };

  const next = [savedItem, ...existing.filter((e) => e.id !== savedItem.id)];
  await AsyncStorage.setItem(SAVED_PANORAMAS_STORAGE_KEY, JSON.stringify(next));
  return savedItem;
}

/**
 * Remove a saved panorama from `@boring360/saved_panoramas` and delete its local file.
 */
export async function deleteSavedPanorama(id: string): Promise<SavedPanoramaItem[]> {
  const existing = await loadSavedPanoramas();
  const target = existing.find((entry) => entry.id === id);
  const next = existing.filter((entry) => entry.id !== id);
  await AsyncStorage.setItem(SAVED_PANORAMAS_STORAGE_KEY, JSON.stringify(next));

  if (target?.localUri) {
    try {
      const f = new File(target.localUri);
      if (f.exists) {
        f.delete();
      }
    } catch {
      // Ignore file deletion error
    }
  }
  return next;
}

/** Convert a persisted `SavedPanoramaItem` into viewer-ready `PanoramaHistoryItem`. */
export function savedItemToViewerItem(saved: SavedPanoramaItem): PanoramaHistoryItem {
  return {
    job_id: saved.jobId,
    engine: saved.engine || 'hugin',
    output_url: saved.localUri,
    filename: `pano_${saved.jobId}.jpg`,
    width: saved.width,
    height: saved.height,
    haov: saved.haov,
    vaov: saved.vaov,
    is_full_360: saved.isFull360,
    ai_enhanced: saved.isEnhanced,
    ai_quality: saved.aiQuality || '4k',
    fullImageUrl: saved.localUri,
    createdAt: saved.createdAt,
    frameCount: saved.frameCount,
    elapsedSeconds: 0,
  };
}
