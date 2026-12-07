import AsyncStorage from '@react-native-async-storage/async-storage';
import { Directory, File, Paths } from 'expo-file-system';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import { Platform } from 'react-native';
import type { PanoramaHistoryItem, SavedPanoramaItem } from '../types';
import { renderAndRelease } from '../utils/imageManip';

/** In-app gallery of every finished stitch (auto-saved on completion). */
export const GALLERY_STORAGE_KEY = '@boring360/gallery_v1';
/** Pre-v1 store, only written by an explicit "Save to Gallery" tap; migrated on first load. */
const LEGACY_STORAGE_KEY = '@boring360/saved_panoramas';

const THUMB_WIDTH = 640;
const IS_WEB = Platform.OS === 'web';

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

/** Resolution badge from the real pixel width, so old 2048px items still read "2K". */
export function qualityLabelForWidth(width: number | null | undefined): string {
  if (!width) return '360°';
  if (width >= 3800) return '4K';
  if (width >= 2400) return '2.5K';
  return '2K';
}

/**
 * Download a finished panorama, retrying while the server answers 503 (it does that for a moment
 * after completion if the stored file is still the pre-final version on its replica).
 */
export async function downloadPanoramaWithRetry(
  url: string,
  dest: File,
  attempts = 4,
  attemptTimeoutMs = DOWNLOAD_ATTEMPT_TIMEOUT_MS
): Promise<File> {
  let lastError: unknown;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    let timer: ReturnType<typeof setTimeout> | null = null;
    try {
      // A stalled connection never errors on its own: give each attempt a time limit.
      const timeout = new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error('Panorama download timed out.')), attemptTimeoutMs);
      });
      return await Promise.race([File.downloadFileAsync(url, dest, { idempotent: true }), timeout]);
    } catch (error) {
      lastError = error;
      if (attempt < attempts - 1) {
        await new Promise((resolve) => setTimeout(resolve, 2000 * (attempt + 1)));
      }
    } finally {
      if (timer) clearTimeout(timer);
    }
  }
  throw lastError instanceof Error ? lastError : new Error('Panorama download failed.');
}

/** Per-attempt limit for one panorama download (a 4K JPEG is ~2.3 MB; prod is in us-east). */
const DOWNLOAD_ATTEMPT_TIMEOUT_MS = 180000;

/**
 * Finished scans whose full JPEG is not on the device yet. An entry is added before the gallery
 * download starts and removed only once the file is fully saved, so a stalled download, a killed
 * app or a reinstall never loses a scan: retryPendingGallerySaves() finishes it on the next open.
 */
const PENDING_SAVES_KEY = '@boring360/pending_gallery_saves_v1';
const savesInFlight = new Map<string, Promise<SavedPanoramaItem>>();
const viewerCopiesInFlight = new Map<string, Promise<string | null>>();

async function loadPendingSaves(): Promise<PanoramaHistoryItem[]> {
  try {
    const raw = await AsyncStorage.getItem(PENDING_SAVES_KEY);
    const parsed = raw ? (JSON.parse(raw) as unknown) : [];
    return Array.isArray(parsed)
      ? (parsed as PanoramaHistoryItem[]).filter((p) => p && typeof p.job_id === 'string' && typeof p.fullImageUrl === 'string')
      : [];
  } catch {
    return [];
  }
}

async function setPendingSave(item: PanoramaHistoryItem, pending: boolean): Promise<void> {
  const current = await loadPendingSaves();
  const next = current.filter((p) => p.job_id !== item.job_id);
  if (pending) next.push(item);
  await AsyncStorage.setItem(PENDING_SAVES_KEY, JSON.stringify(next.slice(-20))).catch(() => {});
}

/** Finish gallery saves that did not complete earlier; returns the entries saved now. */
export async function retryPendingGallerySaves(): Promise<SavedPanoramaItem[]> {
  if (IS_WEB) return [];
  const saved: SavedPanoramaItem[] = [];
  for (const item of await loadPendingSaves()) {
    try {
      saved.push(await savePanoramaToGallery(item));
    } catch {
      // still pending: tried again on the next app open
    }
  }
  return saved;
}

function fileExists(uri: string): boolean {
  if (IS_WEB || !uri.startsWith('file://')) return true;
  try {
    return new File(uri).exists;
  } catch {
    return false;
  }
}

function deleteFileQuietly(uri: string | undefined): void {
  if (!uri || IS_WEB || !uri.startsWith('file://')) return;
  try {
    const f = new File(uri);
    if (f.exists) f.delete();
  } catch {
    // Ignore cleanup failures
  }
}

function normalizeEntry(raw: unknown): SavedPanoramaItem | null {
  if (!raw || typeof raw !== 'object') return null;
  const item = raw as Partial<SavedPanoramaItem> & { localUri?: string };
  const fileUri = typeof item.fileUri === 'string' ? item.fileUri : item.localUri;
  if (typeof item.id !== 'string' || typeof fileUri !== 'string') return null;
  const width = typeof item.width === 'number' ? item.width : null;
  const isFull360 = typeof item.isFull360 === 'boolean' ? item.isFull360 : undefined;
  return {
    id: item.id,
    jobId: typeof item.jobId === 'string' ? item.jobId : item.id,
    title: typeof item.title === 'string' ? item.title : '360° Sphere',
    fileUri,
    thumbnailUri: typeof item.thumbnailUri === 'string' ? item.thumbnailUri : fileUri,
    qualityLabel: typeof item.qualityLabel === 'string' ? item.qualityLabel : qualityLabelForWidth(width),
    isPartial: typeof item.isPartial === 'boolean' ? item.isPartial : isFull360 === false,
    createdAt: typeof item.createdAt === 'number' ? item.createdAt : Date.now(),
    frameCount: typeof item.frameCount === 'number' ? item.frameCount : 0,
    isEnhanced: Boolean(item.isEnhanced),
    width,
    height: typeof item.height === 'number' ? item.height : null,
    haov: typeof item.haov === 'number' ? item.haov : undefined,
    vaov: typeof item.vaov === 'number' ? item.vaov : undefined,
    isFull360,
    engine: typeof item.engine === 'string' ? item.engine : undefined,
    aiQuality: typeof item.aiQuality === 'string' ? item.aiQuality : undefined,
  };
}

async function writeGallery(items: SavedPanoramaItem[]): Promise<void> {
  await AsyncStorage.setItem(GALLERY_STORAGE_KEY, JSON.stringify(items));
}

/**
 * Load the gallery, migrating the legacy store on first run, and prune any entry whose JPEG
 * no longer exists on disk (e.g. cleared app storage). Newest first.
 */
export async function loadGallery(): Promise<SavedPanoramaItem[]> {
  try {
    let raw = await AsyncStorage.getItem(GALLERY_STORAGE_KEY);
    let migrated = false;
    if (raw === null) {
      raw = await AsyncStorage.getItem(LEGACY_STORAGE_KEY);
      migrated = raw !== null;
    }
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];

    const valid: SavedPanoramaItem[] = [];
    let changed = migrated;
    for (const entry of parsed) {
      const item = normalizeEntry(entry);
      if (!item || !fileExists(item.fileUri)) {
        changed = true;
        continue;
      }
      if (item.thumbnailUri !== item.fileUri && !fileExists(item.thumbnailUri)) {
        item.thumbnailUri = item.fileUri;
        changed = true;
      }
      valid.push(item);
    }
    valid.sort((a, b) => b.createdAt - a.createdAt);
    if (changed) {
      await writeGallery(valid).catch(() => {});
      if (migrated) await AsyncStorage.removeItem(LEGACY_STORAGE_KEY).catch(() => {});
    }
    return valid;
  } catch {
    return [];
  }
}

async function makeThumbnail(sourceUri: string, dir: Directory, jobId: string): Promise<string> {
  try {
    const saved = await renderAndRelease(
      ImageManipulator.manipulate(sourceUri).resize({ width: THUMB_WIDTH }),
      (rendered) => rendered.saveAsync({ compress: 0.78, format: SaveFormat.JPEG })
    );
    const thumb = new File(dir, `${jobId}_thumb.jpg`);
    if (thumb.exists) thumb.delete();
    await new File(saved.uri).copy(thumb);
    return thumb.uri;
  } catch {
    return sourceUri; // fall back to the full JPEG
  }
}

/**
 * Persist a finished panorama into the in-app gallery: the stitched JPEG is stored byte-for-byte
 * as `documentDirectory/panoramas/<job_id>.jpg` (so its GPano XMP survives), plus a small
 * thumbnail. Returns the existing entry if this job is already saved.
 */
export function savePanoramaToGallery(
  item: PanoramaHistoryItem,
  sourceLocalUri?: string
): Promise<SavedPanoramaItem> {
  // One save per scan at a time: a second caller (e.g. the pending-save retry when the app comes
  // back to the foreground) shares the running save instead of downloading the 4K file again.
  // Registered synchronously, so two calls in the same tick cannot both start a download.
  const running = savesInFlight.get(item.job_id);
  if (running) return running;
  const save = savePanoramaToGalleryOnce(item, sourceLocalUri).finally(() => {
    savesInFlight.delete(item.job_id);
  });
  savesInFlight.set(item.job_id, save);
  return save;
}

/**
 * The 360 viewer's small copy (<= 2048 px) of a finished scan in the cache, downloaded at most
 * once per scan; null when the server made none. The gallery's full-size download waits for it,
 * so on slow data the viewer never competes with the 4K download.
 */
export function fetchViewerCopy(item: PanoramaHistoryItem): Promise<string | null> {
  if (IS_WEB || !item.previewImageUrl) return Promise.resolve(null);
  const target = new File(Paths.cache, `view_${item.job_id}.jpg`);
  try {
    if (target.exists && (target.size ?? 0) > 0) return Promise.resolve(target.uri);
  } catch {
    // fall through to a download
  }
  const running = viewerCopiesInFlight.get(item.job_id);
  if (running) return running;
  const download = downloadPanoramaWithRetry(item.previewImageUrl, target, 2, 90000)
    .then((file) => file.uri)
    .catch(() => null)
    .finally(() => viewerCopiesInFlight.delete(item.job_id));
  viewerCopiesInFlight.set(item.job_id, download);
  return download;
}

async function savePanoramaToGalleryOnce(
  item: PanoramaHistoryItem,
  sourceLocalUri?: string
): Promise<SavedPanoramaItem> {
  const existing = await loadGallery();
  const match = existing.find((entry) => entry.jobId === item.job_id || entry.id === item.job_id);
  if (match) {
    await setPendingSave(item, false);
    return match;
  }

  let fileUri = item.fullImageUrl;
  let thumbnailUri = item.fullImageUrl;
  if (!IS_WEB) {
    const remote = !item.fullImageUrl.startsWith('file://') && !sourceLocalUri;
    if (remote) {
      await setPendingSave(item, true);
      // Viewer copy first (~0.4 MB): the viewer opens in seconds, then the 4K file follows.
      await fetchViewerCopy(item);
    }
    const dir = ensurePanoramasDirectory();
    const dest = new File(dir, `${item.job_id}.jpg`);
    if (dest.exists) dest.delete();
    if (sourceLocalUri) {
      await new File(sourceLocalUri).copy(dest);
    } else {
      await downloadPanoramaWithRetry(item.fullImageUrl, dest);
    }
    fileUri = dest.uri;
    thumbnailUri = await makeThumbnail(dest.uri, dir, item.job_id);
  }

  const saved: SavedPanoramaItem = {
    id: item.job_id,
    jobId: item.job_id,
    title: item.is_full_360 === false ? 'Wide Panorama' : '360° Room',
    fileUri,
    thumbnailUri,
    qualityLabel: qualityLabelForWidth(item.width),
    isPartial: item.is_full_360 === false,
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
  const latest = await loadGallery();
  await writeGallery([saved, ...latest.filter((e) => e.id !== saved.id)]);
  await setPendingSave(item, false);
  return saved;
}

/** Remove an entry from the gallery and delete its JPEG + thumbnail from the device. */
export async function deleteFromGallery(id: string): Promise<SavedPanoramaItem[]> {
  const existing = await loadGallery();
  const target = existing.find((entry) => entry.id === id);
  const next = existing.filter((entry) => entry.id !== id);
  await writeGallery(next);
  if (target) {
    deleteFileQuietly(target.fileUri);
    if (target.thumbnailUri !== target.fileUri) deleteFileQuietly(target.thumbnailUri);
  }
  return next;
}

/** Convert a gallery entry into the viewer's `PanoramaHistoryItem`. */
export function savedItemToViewerItem(saved: SavedPanoramaItem): PanoramaHistoryItem {
  return {
    job_id: saved.jobId,
    engine: saved.engine || 'hugin',
    output_url: saved.fileUri,
    filename: `${saved.jobId}.jpg`,
    width: saved.width,
    height: saved.height,
    haov: saved.haov,
    vaov: saved.vaov,
    is_full_360: saved.isFull360,
    ai_enhanced: saved.isEnhanced,
    ai_quality: saved.aiQuality || (saved.qualityLabel === '4K' ? '4k' : '2k'),
    fullImageUrl: saved.fileUri,
    createdAt: saved.createdAt,
    frameCount: saved.frameCount,
    elapsedSeconds: 0,
  };
}
