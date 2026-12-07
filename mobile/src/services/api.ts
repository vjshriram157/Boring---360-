import AsyncStorage from '@react-native-async-storage/async-storage';
import { File } from 'expo-file-system';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import { getFirebaseAuthInstance } from '../config/firebase';
import type { AiQualityPreset, PanoramaHistoryItem, SelectedFrame, StitchResponse } from '../types';
import { renderAndRelease } from '../utils/imageManip';

/**
 * `Authorization: Bearer <Firebase ID token>` for the signed-in user (empty for guests). The server
 * requires it on uploads, stitching and share-link creation. getIdToken() refreshes expired tokens.
 */
async function authHeaders(): Promise<Record<string, string>> {
  try {
    const current = getFirebaseAuthInstance()?.currentUser;
    if (!current) return {};
    const token = await current.getIdToken();
    return token ? { Authorization: `Bearer ${token}` } : {};
  } catch {
    return {};
  }
}

/** Merge the auth header into a fetch init's headers. */
async function withAuth(init: RequestInit): Promise<RequestInit> {
  const auth = await authHeaders();
  if (!auth.Authorization) return init;
  return { ...init, headers: { ...((init.headers as Record<string, string>) || {}), ...auth } };
}

// Production by default; the "lab" EAS profile bakes in the staging server instead.
export const DEFAULT_SERVER_URL =
  process.env.EXPO_PUBLIC_SERVER_URL || 'https://vijay-shriram157--boring360-web.us-east.modal.run';
const AI_QUALITY_STORAGE_KEY = '@boring360/ai_quality';
const SERVER_URL_STORAGE_KEY = '@boring360/server_url';

const ALLOWED_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.bmp']);
// Pre-upload frame width per output preset: 2.5K ('2k') -> 1600px, 4K -> 1920px. The server keeps
// up to a 2560px long edge, so portrait frames arrive at full detail (no second downscale).
const UPLOAD_WIDTH_BY_QUALITY: Record<AiQualityPreset, number> = { '2k': 1600, '4k': 1920 };
const UPLOAD_JPEG_COMPRESS = 0.88;
const SESSION_START_TIMEOUT_MS = 35000;
const FRAME_UPLOAD_TIMEOUT_MS = 60000;
const SESSION_STITCH_TIMEOUT_MS = 45000;
const HEALTH_CHECK_TIMEOUT_MS = 12000;
const FRAME_UPLOAD_CONCURRENCY = 4;
const COLD_START_BACKOFF_MS = [2000, 4000, 8000] as const;
const FRAME_RETRY_BACKOFF_MS = [1500, 3000, 5000] as const;

let lastPrewarmAtMs = 0;
let activeServerUrl = DEFAULT_SERVER_URL;
let serverUrlLoaded = false;

/** Normalize and validate a user-entered Studio Server URL (`https://` or local `http://`). */
export function normalizeServerUrl(rawUrl: string): string {
  const trimmed = (rawUrl || '').trim().replace(/\/+$/, '');
  if (!trimmed) {
    throw new Error('Please enter a Studio Server URL.');
  }
  let candidate = trimmed;
  if (!/^https?:\/\//i.test(candidate)) {
    const isLocalHost = /^(localhost|127\.0\.0\.1|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/i.test(
      candidate
    );
    candidate = `${isLocalHost ? 'http' : 'https'}://${candidate}`;
  }

  let parsed: URL;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new Error('Enter a valid URL such as https://example.trycloudflare.com');
  }
  if ((parsed.protocol !== 'https:' && parsed.protocol !== 'http:') || !parsed.hostname) {
    throw new Error('URL must start with https:// or http://');
  }
  return candidate.replace(/\/+$/, '');
}

/** Synchronously return the active Studio Server URL currently held in memory. */
export function getServerUrl(): string {
  return activeServerUrl;
}

/** Load the persisted Studio Server URL from AsyncStorage, falling back to DEFAULT_SERVER_URL. */
export async function loadServerUrl(): Promise<string> {
  try {
    const stored = await AsyncStorage.getItem(SERVER_URL_STORAGE_KEY);
    if (stored && stored.trim()) {
      activeServerUrl = normalizeServerUrl(stored);
    } else {
      activeServerUrl = DEFAULT_SERVER_URL;
    }
  } catch {
    activeServerUrl = DEFAULT_SERVER_URL;
  }
  serverUrlLoaded = true;
  return activeServerUrl;
}

/** Validate and save a new Studio Server URL immediately in AsyncStorage. */
export async function saveServerUrl(nextUrl: string): Promise<string> {
  if (!nextUrl || !nextUrl.trim()) {
    return resetServerUrl();
  }
  const normalized = normalizeServerUrl(nextUrl);
  await AsyncStorage.setItem(SERVER_URL_STORAGE_KEY, normalized);
  activeServerUrl = normalized;
  serverUrlLoaded = true;
  lastPrewarmAtMs = 0;
  return normalized;
}

/** Reset the Studio Server URL back to the default endpoint. */
export async function resetServerUrl(): Promise<string> {
  await AsyncStorage.removeItem(SERVER_URL_STORAGE_KEY).catch(() => {});
  activeServerUrl = DEFAULT_SERVER_URL;
  serverUrlLoaded = true;
  lastPrewarmAtMs = 0;
  return DEFAULT_SERVER_URL;
}

/** Probe `GET /health` against a candidate Studio Server URL and return user-friendly diagnostics. */
export async function testStudioConnection(candidateUrl: string): Promise<{
  ok: boolean;
  normalizedUrl: string;
  latencyMs: number;
  message: string;
}> {
  let normalizedUrl = '';
  try {
    normalizedUrl = normalizeServerUrl(candidateUrl);
  } catch (err) {
    return {
      ok: false,
      normalizedUrl: candidateUrl.trim(),
      latencyMs: 0,
      message: err instanceof Error ? err.message : 'Enter a valid Studio Server URL.',
    };
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), HEALTH_CHECK_TIMEOUT_MS);
  const startedAt = Date.now();
  try {
    const resp = await fetch(`${normalizedUrl}/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });
    const latencyMs = Math.max(1, Date.now() - startedAt);
    if (!resp.ok) {
      const errInfo = await parseErrorResponse(resp, 'Studio responded with an error');
      return {
        ok: false,
        normalizedUrl,
        latencyMs,
        message: errInfo.message,
      };
    }
    return {
      ok: true,
      normalizedUrl,
      latencyMs,
      message: `Connected · Studio ready in ${latencyMs} ms`,
    };
  } catch (err) {
    const latencyMs = Math.max(1, Date.now() - startedAt);
    const isTimeout = err instanceof Error && err.name === 'AbortError';
    return {
      ok: false,
      normalizedUrl,
      latencyMs,
      message: isTimeout
        ? 'Connection timed out. Make sure the studio server and tunnel are running.'
        : 'Could not reach this address. Check the URL and network connection.',
    };
  } finally {
    clearTimeout(timer);
  }
}

/** Silent background wake-up ping so the studio server stays warm during capture. */
export async function prewarmCloudStudio(force: boolean = false): Promise<void> {
  const now = Date.now();
  if (!force && now - lastPrewarmAtMs < 20000) {
    return;
  }
  lastPrewarmAtMs = now;

  if (!serverUrlLoaded) {
    await loadServerUrl();
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 25000);
  try {
    await fetch(`${activeServerUrl}/health`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });
  } catch {
    // Silent best-effort warm-up ping; ignore errors
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Load the persisted clarity preset. `'2k'` (2560×1280 / 2.5K) is the default; `'4k'`
 * (4096×2048) only when the user explicitly picked it.
 */
export async function loadAiQuality(): Promise<AiQualityPreset> {
  try {
    const stored = await AsyncStorage.getItem(AI_QUALITY_STORAGE_KEY);
    return stored === '4k' ? '4k' : '2k';
  } catch {
    return '2k';
  }
}

/** Persist the selected clarity preset to AsyncStorage. */
export async function saveAiQuality(quality: AiQualityPreset): Promise<AiQualityPreset> {
  const normalized: AiQualityPreset = quality === '4k' ? '4k' : '2k';
  await AsyncStorage.setItem(AI_QUALITY_STORAGE_KEY, normalized).catch(() => {});
  return normalized;
}

/** Resolve a relative or absolute output_url against the active studio server URL. */
export function resolveOutputUrl(outputUrl: string, baseUrl: string = activeServerUrl): string {
  if (/^https?:\/\//i.test(outputUrl)) {
    return outputUrl;
  }
  const normalizedBase = baseUrl.replace(/\/+$/, '');
  const path = outputUrl.startsWith('/') ? outputUrl : `/${outputUrl}`;
  return `${normalizedBase}${path}`;
}

/** Map processing status updates into clean consumer-facing progress copy. */
export function formatConsumerStageLabel(rawLabel?: string, status?: string): string {
  const normalized = (rawLabel || '').toLowerCase();
  // Server queue message ("In line: #3 · about 4 min"), shown as is while the job waits for a worker.
  if (status === 'queued' && rawLabel && normalized.startsWith('in line')) {
    return rawLabel;
  }
  if (normalized.includes('waking')) {
    return 'Waking up cloud studio...';
  }
  if (status === 'completed' || normalized === 'ready' || normalized.includes('panorama ready')) {
    return 'Ready';
  }
  if (
    status === 'enhancing' ||
    normalized.includes('ai') ||
    normalized.includes('clarity') ||
    normalized.includes('detail') ||
    normalized.includes('sharpen') ||
    normalized.includes('enhanc')
  ) {
    if (normalized.includes('2.5k')) return 'Enhancing 2.5K detail...';
    return normalized.includes('2k') ? 'Enhancing 2K detail...' : 'Enhancing 4K detail...';
  }
  if (
    status === 'stitching' ||
    normalized.includes('align') ||
    normalized.includes('seam') ||
    normalized.includes('floor') ||
    normalized.includes('blend') ||
    normalized.includes('stitch') ||
    normalized.includes('normaliz')
  ) {
    if (normalized.includes('floor') || normalized.includes('blend') || normalized.includes('normaliz')) {
      return 'Blending seamless walls...';
    }
    return 'Aligning 360° room view...';
  }
  return 'Preparing cloud studio...';
}

function normalizeFileUri(rawUri: string): string {
  const trimmed = (rawUri || '').trim();
  if (!trimmed) return trimmed;
  if (/^(file|content|http|https):\/\//i.test(trimmed)) {
    return trimmed;
  }
  return trimmed.startsWith('/') ? `file://${trimmed}` : `file:///${trimmed}`;
}

function assertReadableFrameUri(rawUri: string, index: number): string {
  const normalized = normalizeFileUri(rawUri);
  if (!normalized) {
    throw new Error(`Captured frame ${index + 1} is missing a file path.`);
  }
  if (normalized.startsWith('file://')) {
    let exists = false;
    let size = 0;
    try {
      const file = new File(normalized);
      exists = file.exists;
      size = typeof file.size === 'number' ? file.size : 0;
    } catch {
      exists = false;
    }
    if (!exists || size === 0) {
      throw new Error(`Captured frame ${index + 1} could not be read from device storage.`);
    }
  }
  return normalized;
}

function buildUploadFilePart(frame: SelectedFrame, verifiedUri: string, index: number): {
  uri: string;
  name: string;
  type: string;
} {
  const rawName = frame.fileName || `frame_${index + 1}.jpg`;
  const dotIdx = rawName.lastIndexOf('.');
  const ext = dotIdx >= 0 ? rawName.slice(dotIdx).toLowerCase() : '';

  let safeName = rawName;
  let safeType = frame.mimeType || 'image/jpeg';

  if (!ALLOWED_EXTENSIONS.has(ext)) {
    let fallbackExt = '.jpg';
    if (safeType === 'image/png') fallbackExt = '.png';
    else if (safeType === 'image/webp') fallbackExt = '.webp';
    else if (safeType === 'image/tiff') fallbackExt = '.tiff';
    else safeType = 'image/jpeg';

    const stem = dotIdx >= 0 ? rawName.slice(0, dotIdx) : rawName;
    safeName = `${stem || `frame_${index + 1}`}${fallbackExt}`;
  }

  return {
    uri: verifiedUri,
    name: safeName,
    type: safeType,
  };
}

/** Downscale each frame to <= 1600px (2.5K) / 1920px (4K) wide JPEG at `compress=0.88` before upload. */
async function prepareOptimizedUploadPart(
  frame: SelectedFrame,
  index: number,
  aiQuality: AiQualityPreset
): Promise<{ uri: string; name: string; type: string; isTemp: boolean }> {
  const UPLOAD_MAX_WIDTH = UPLOAD_WIDTH_BY_QUALITY[aiQuality] ?? 1600;
  const verifiedUri = assertReadableFrameUri(frame.uri, index);
  const basePart = buildUploadFilePart(frame, verifiedUri, index);
  const jpgName = basePart.name.replace(/\.[^.]+$/, '') + '.jpg';

  try {
    const context =
      frame.width && frame.width > UPLOAD_MAX_WIDTH
        ? ImageManipulator.manipulate(verifiedUri, { maxWidth: UPLOAD_MAX_WIDTH }).resize({
            width: UPLOAD_MAX_WIDTH,
          })
        : frame.width && frame.width > 0
          ? ImageManipulator.manipulate(verifiedUri)
          : ImageManipulator.manipulate(verifiedUri, { maxWidth: UPLOAD_MAX_WIDTH }).resize({
              width: UPLOAD_MAX_WIDTH,
            });

    const saved = await renderAndRelease(context, (rendered) =>
      rendered.saveAsync({ compress: UPLOAD_JPEG_COMPRESS, format: SaveFormat.JPEG })
    );
    const savedUri = normalizeFileUri(saved.uri);
    let savedExists = true;
    if (savedUri.startsWith('file://')) {
      try {
        const outFile = new File(savedUri);
        savedExists = outFile.exists && (outFile.size ?? 0) > 0;
      } catch {
        savedExists = false;
      }
    }
    if (savedExists) {
      return {
        uri: savedUri,
        name: jpgName,
        type: 'image/jpeg',
        isTemp: savedUri !== verifiedUri,
      };
    }
  } catch {
    // Fall back cleanly to original verified file
  }

  return {
    ...basePart,
    isTemp: false,
  };
}

export interface StitchUploadHandle {
  promise: Promise<StitchResponse>;
  abort: () => void;
}

export interface PoseMetadataEntry {
  filename: string;
  yaw: number;
  pitch: number;
  roll: number;
  target_id?: string;
}

/**
 * Build the JSON `poses` array for guided sphere frames that carry yaw/pitch/roll angles.
 * Returns an empty array when frames have no pose metadata (e.g., manual gallery uploads).
 */
export function buildPosesPayload(
  frames: SelectedFrame[],
  fileNames?: string[]
): PoseMetadataEntry[] {
  const poses: PoseMetadataEntry[] = [];
  for (let i = 0; i < frames.length; i++) {
    const frame = frames[i];
    if (!frame.angles) continue;
    const filename = fileNames?.[i] || frame.fileName || `frame_${i + 1}.jpg`;
    poses.push({
      filename,
      yaw: frame.angles.yaw,
      pitch: frame.angles.pitch,
      roll: frame.angles.roll,
      ...(frame.angles.targetId ? { target_id: frame.angles.targetId } : {}),
    });
  }
  return poses;
}

/**
 * Assemble a `multipart/form-data` payload for `POST /stitch`, appending `images`
 * and an optional JSON `poses` array when guided capture metadata is present.
 */
export function buildStitchMultipartFormData(
  frames: SelectedFrame[],
  parts: Array<{ uri: string; name: string; type: string }>,
  aiQuality: AiQualityPreset = '2k'
): FormData {
  const formData = new FormData();
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    formData.append(
      'images',
      {
        uri: part.uri,
        name: part.name,
        type: part.type,
      } as unknown as Blob
    );
  }

  const poses = buildPosesPayload(
    frames,
    parts.map((p) => p.name)
  );
  if (poses.length > 0) {
    formData.append('poses', JSON.stringify(poses));
  }
  formData.append('ai_quality', aiQuality);
  formData.append('stitch_mode', 'auto');
  return formData;
}

const POLL_INTERVAL_MS = 2500;
const POLL_MAX_BACKOFF_MS = 12000;
const POLL_REQUEST_TIMEOUT_MS = 15000;
// Covers a long wait in line on a busy day; the server fails a job that waits 40 min in line or
// stops reporting progress for 16 min, so the app always gets a definite answer first.
export const MAX_POLL_WAIT_MS = 45 * 60 * 1000;

export interface StitchStatusPayload {
  job_id?: string;
  status?: 'queued' | 'stitching' | 'enhancing' | 'completed' | 'failed' | string;
  progress?: number;
  stage_label?: string;
  error?: string;
  output_url?: string;
  result?: StitchResponse;
  /** Only while queued and waiting for a free worker: 1-based place in line and wait estimate. */
  queue_position?: number;
  queue_eta_min?: number;
}

/** Build a viewer-ready PanoramaHistoryItem from a completed cloud StitchResponse. */
export function resolveStitchResponseToHistoryItem(
  result: StitchResponse,
  serverUrl: string,
  frameCount: number,
  elapsedSeconds: number
): PanoramaHistoryItem {
  return {
    ...result,
    fullImageUrl: resolveOutputUrl(result.output_url, serverUrl),
    previewImageUrl: result.preview_url ? resolveOutputUrl(result.preview_url, serverUrl) : undefined,
    createdAt: Date.now(),
    frameCount,
    elapsedSeconds,
  };
}

/**
 * Perform a single status poll against `GET /status/{jobId}` (falling back cleanly to
 * `GET /stitch/status/{jobId}` if a server does not expose the `/status` alias).
 */
export async function fetchStitchStatusOnce(
  serverUrl: string,
  jobId: string,
  parentSignal?: AbortSignal
): Promise<StitchStatusPayload> {
  const base = serverUrl.replace(/\/+$/, '');
  const signal = parentSignal ?? new AbortController().signal;
  const encodedId = encodeURIComponent(jobId);

  let resp = await fetchWithTimeout(
    `${base}/status/${encodedId}`,
    {
      method: 'GET',
      headers: { Accept: 'application/json' },
    },
    POLL_REQUEST_TIMEOUT_MS,
    signal
  );

  if (resp.status === 404 || resp.status === 405) {
    resp = await fetchWithTimeout(
      `${base}/stitch/status/${encodedId}`,
      {
        method: 'GET',
        headers: { Accept: 'application/json' },
      },
      POLL_REQUEST_TIMEOUT_MS,
      signal
    );
  }

  let payload: StitchStatusPayload | null = null;
  try {
    payload = (await resp.json()) as StitchStatusPayload;
  } catch {
    payload = null;
  }

  if (!resp.ok) {
    const errInfo = formatHttpErrorDetail(
      resp.status,
      payload ? JSON.stringify(payload) : '',
      'Cloud studio status check failed'
    );
    throw new UploadRequestError(errInfo.message, errInfo.retryable);
  }

  return payload ?? { job_id: jobId, status: 'stitching' };
}

class UploadRequestError extends Error {
  readonly retryable: boolean;

  constructor(message: string, retryable: boolean) {
    super(message);
    this.retryable = retryable;
  }
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  parentSignal: AbortSignal
): Promise<Response> {
  const timeoutController = new AbortController();
  let timedOut = false;
  const timeoutId = setTimeout(() => {
    timedOut = true;
    timeoutController.abort();
  }, timeoutMs);
  const onParentAbort = () => timeoutController.abort();
  parentSignal.addEventListener('abort', onParentAbort, { once: true });

  try {
    const authedInit = await withAuth(init);
    return await fetch(url, {
      ...authedInit,
      signal: timeoutController.signal,
    });
  } catch (err) {
    if (parentSignal.aborted) {
      throw new UploadRequestError('Stitching request cancelled.', false);
    }
    if (timedOut || (err instanceof Error && err.name === 'AbortError')) {
      throw new UploadRequestError(
        'Upload request timed out reaching cloud studio. Your photos are still saved—tap to retry.',
        true
      );
    }
    const reason = err instanceof Error && err.message ? err.message : 'Network connection failed';
    throw new UploadRequestError(
      `Network error reaching cloud studio (${reason}). Your photos are still saved—tap to retry.`,
      true
    );
  } finally {
    clearTimeout(timeoutId);
    parentSignal.removeEventListener('abort', onParentAbort);
  }
}

function formatHttpErrorDetail(
  status: number,
  rawText: string,
  fallbackContext: string
): {
  message: string;
  retryable: boolean;
} {
  let parsedError = '';
  if (rawText) {
    try {
      const parsed = JSON.parse(rawText) as Record<string, unknown>;
      if (typeof parsed.error === 'string' && parsed.error.trim()) {
        parsedError = parsed.error.trim();
      } else if (typeof parsed.message === 'string' && parsed.message.trim()) {
        parsedError = parsed.message.trim();
      }
    } catch {
      parsedError = rawText.replace(/\s+/g, ' ').trim().slice(0, 160);
    }
  }

  const isTransientHttp =
    status === 408 ||
    status === 429 ||
    status === 502 ||
    status === 503 ||
    status === 504;

  // Not signed in / session expired (401) or daily scan limit reached (403): show the server's message as is.
  if ((status === 401 || status === 403) && parsedError) {
    return { message: parsedError, retryable: false };
  }

  if (isTransientHttp) {
    return {
      message:
        parsedError ||
        `Cloud studio is waking up (HTTP ${status}). Please retry in a moment.`,
      retryable: true,
    };
  }

  return {
    message: parsedError
      ? `${fallbackContext} (${status}): ${parsedError}`
      : `${fallbackContext} (HTTP ${status}).`,
    retryable: false,
  };
}

async function parseErrorResponse(response: Response, fallbackContext: string): Promise<{
  message: string;
  retryable: boolean;
}> {
  let rawText = '';
  try {
    rawText = await response.text();
  } catch {
    rawText = '';
  }
  return formatHttpErrorDetail(response.status, rawText, fallbackContext);
}

/**
 * Send a multipart FormData payload via React Native XMLHttpRequest so Android OkHttp
 * streams `{ uri, name, type }` file parts natively without `Unsupported FormDataPart implementation`.
 */
function xhrMultipartPost(
  url: string,
  formData: FormData,
  timeoutMs: number,
  parentSignal: AbortSignal,
  fallbackContext: string
): Promise<Record<string, unknown>> {
  return authHeaders().then((auth) => xhrMultipartPostWithHeaders(url, formData, timeoutMs, parentSignal, fallbackContext, auth));
}

function xhrMultipartPostWithHeaders(
  url: string,
  formData: FormData,
  timeoutMs: number,
  parentSignal: AbortSignal,
  fallbackContext: string,
  extraHeaders: Record<string, string>
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    if (parentSignal.aborted) {
      reject(new UploadRequestError('Stitching request cancelled.', false));
      return;
    }

    const xhr = new XMLHttpRequest();
    let settled = false;

    const cleanup = () => {
      settled = true;
      parentSignal.removeEventListener('abort', onAbort);
    };

    const onAbort = () => {
      if (
        !settled &&
        xhr.readyState !== XMLHttpRequest.DONE &&
        xhr.readyState !== XMLHttpRequest.UNSENT
      ) {
        xhr.abort();
      }
    };
    parentSignal.addEventListener('abort', onAbort, { once: true });

    xhr.open('POST', url);
    xhr.timeout = timeoutMs;
    // Only set Accept; omit manual Content-Type so Android OkHttp generates the multipart boundary
    xhr.setRequestHeader('Accept', 'application/json');
    Object.entries(extraHeaders).forEach(([name, value]) => xhr.setRequestHeader(name, value));

    xhr.onload = () => {
      if (settled) return;
      cleanup();
      if (parentSignal.aborted) {
        reject(new UploadRequestError('Stitching request cancelled.', false));
        return;
      }
      const rawText = typeof xhr.responseText === 'string' ? xhr.responseText : '';
      if (xhr.status >= 200 && xhr.status < 300) {
        if (!rawText.trim()) {
          resolve({});
          return;
        }
        try {
          resolve(JSON.parse(rawText) as Record<string, unknown>);
        } catch {
          resolve({});
        }
        return;
      }
      const errInfo = formatHttpErrorDetail(xhr.status, rawText, fallbackContext);
      reject(new UploadRequestError(errInfo.message, errInfo.retryable));
    };

    xhr.onerror = () => {
      if (settled) return;
      cleanup();
      reject(
        new UploadRequestError(
          'Network error reaching cloud studio. Your photos are still saved—tap to retry.',
          true
        )
      );
    };

    xhr.ontimeout = () => {
      if (settled) return;
      cleanup();
      reject(
        new UploadRequestError(
          'Upload request timed out reaching cloud studio. Your photos are still saved—tap to retry.',
          true
        )
      );
    };

    xhr.onabort = () => {
      if (settled) return;
      cleanup();
      reject(new UploadRequestError('Stitching request cancelled.', false));
    };

    try {
      xhr.send(formData);
    } catch (sendErr) {
      if (!settled) {
        cleanup();
        const reason = sendErr instanceof Error ? sendErr.message : 'Unable to start upload';
        reject(new UploadRequestError(`${fallbackContext}: ${reason}`, true));
      }
    }
  });
}

/**
 * Compress frames (`<= 1600px`, JPEG `0.85`), open an upload session (`POST /session/start`),
 * upload individual frames via a 4-worker concurrent queue (`POST /session/<id>/frame`),
 * start async stitching (`POST /session/<id>/stitch`), and poll `GET /stitch/status/<job_id>`.
 */
export function stitchPanorama(
  frames: SelectedFrame[],
  callbacks: {
    aiQuality?: AiQualityPreset;
    onUploadProgress?: (fraction: number, stageLabel?: string) => void;
    onUploadComplete?: () => void;
    onJobQueued?: (jobInfo: {
      jobId: string;
      serverUrl: string;
      aiQuality: AiQualityPreset;
    }) => void;
    onProgress?: (stageLabel: string, progress: number, status?: string) => void;
    /**
     * Optional: return the id of a session that already holds exactly these frames (uploaded while
     * scanning), waiting for its last uploads and reporting progress. Null => normal full upload.
     */
    resolveSessionId?: (
      base: string,
      onProgress: (uploaded: number, total: number) => void
    ) => Promise<string | null>;
  } = {}
): StitchUploadHandle {
  let base = activeServerUrl;
  const masterAbortController = new AbortController();
  let cancelled = false;
  let pollTimer: ReturnType<typeof setTimeout> | null = null;
  let sleepTimer: ReturnType<typeof setTimeout> | null = null;
  let cancelReject: ((err: Error) => void) | null = null;
  const tempUris: string[] = [];

  const cleanupTempUploads = () => {
    while (tempUris.length > 0) {
      const uri = tempUris.pop();
      if (uri) {
        try {
          new File(uri).delete();
        } catch {
          // Ignore temporary upload file cleanup failure
        }
      }
    }
  };

  const sleepCancellable = (ms: number) =>
    new Promise<void>((res, rej) => {
      if (cancelled) {
        rej(new UploadRequestError('Stitching request cancelled.', false));
        return;
      }
      sleepTimer = setTimeout(() => {
        sleepTimer = null;
        if (cancelled) {
          rej(new UploadRequestError('Stitching request cancelled.', false));
        } else {
          res();
        }
      }, ms);
    });

  const promise = new Promise<StitchResponse>((resolve, reject) => {
    cancelReject = reject;

    const startSessionWithRetry = async (
      totalFrames: number,
      aiQuality: AiQualityPreset
    ): Promise<string> => {
      const totalAttempts = 1 + COLD_START_BACKOFF_MS.length;
      for (let attempt = 0; attempt < totalAttempts; attempt++) {
        if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
        try {
          const resp = await fetchWithTimeout(
            `${base}/session/start`,
            {
              method: 'POST',
              headers: {
                Accept: 'application/json',
                'Content-Type': 'application/json',
              },
              body: JSON.stringify({
                total_frames: totalFrames,
                ai_quality: aiQuality,
                stitch_mode: 'auto',
              }),
            },
            SESSION_START_TIMEOUT_MS,
            masterAbortController.signal
          );

          if (!resp.ok) {
            const errInfo = await parseErrorResponse(resp, 'Cloud studio rejected session start');
            throw new UploadRequestError(errInfo.message, errInfo.retryable);
          }

          const data = (await resp.json()) as { session_id?: string };
          if (!data || typeof data.session_id !== 'string' || !data.session_id) {
            throw new UploadRequestError('Cloud studio did not return a session ID.', false);
          }
          return data.session_id;
        } catch (err) {
          if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
          const isRetryable = err instanceof UploadRequestError ? err.retryable : true;
          const hasMoreRetries = attempt < COLD_START_BACKOFF_MS.length;
          if (!isRetryable || !hasMoreRetries) {
            throw err;
          }
          callbacks.onProgress?.('Waking up cloud studio...', 6, 'queued');
          await sleepCancellable(COLD_START_BACKOFF_MS[attempt]);
        }
      }
      throw new UploadRequestError('Unable to reach cloud studio.', true);
    };

    const uploadSingleFrameWithRetry = async (
      sessionId: string,
      frameIndex: number,
      part: { uri: string; name: string; type: string },
      frame: SelectedFrame
    ): Promise<void> => {
      const maxAttempts = 1 + FRAME_RETRY_BACKOFF_MS.length;
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
        try {
          const verifiedUri = assertReadableFrameUri(part.uri, frameIndex);
          const formData = new FormData();
          formData.append(
            'file',
            {
              uri: verifiedUri,
              name: part.name,
              type: part.type,
            } as unknown as Blob
          );
          formData.append('index', String(frameIndex));
          if (frame.angles) {
            formData.append('yaw', String(frame.angles.yaw));
            formData.append('pitch', String(frame.angles.pitch));
            formData.append('roll', String(frame.angles.roll));
            if (frame.angles.targetId) {
              formData.append('target_id', frame.angles.targetId);
            }
          }
          if (frame.lens?.focal35mm) formData.append('focal_35mm', String(frame.lens.focal35mm));
          if (frame.lens?.focalMm) formData.append('focal_mm', String(frame.lens.focalMm));

          await xhrMultipartPost(
            `${base}/session/${encodeURIComponent(sessionId)}/frame`,
            formData,
            FRAME_UPLOAD_TIMEOUT_MS,
            masterAbortController.signal,
            `Failed uploading frame ${frameIndex + 1}`
          );
          return;
        } catch (err) {
          if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
          const isRetryable = err instanceof UploadRequestError ? err.retryable : true;
          const hasMoreRetries = attempt < FRAME_RETRY_BACKOFF_MS.length;
          if (!isRetryable || !hasMoreRetries) {
            throw err;
          }
          await sleepCancellable(FRAME_RETRY_BACKOFF_MS[attempt]);
        }
      }
    };

    const triggerSessionStitchWithRetry = async (
      sessionId: string,
      aiQuality: AiQualityPreset,
      poses: PoseMetadataEntry[]
    ): Promise<{ jobId: string; stageLabel?: string; progress?: number }> => {
      const maxAttempts = 3;
      for (let attempt = 0; attempt < maxAttempts; attempt++) {
        if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
        try {
          const bodyPayload: Record<string, unknown> = {
            ai_quality: aiQuality,
            stitch_mode: 'auto',
          };
          if (poses.length > 0) {
            bodyPayload.poses = poses;
          }

          const resp = await fetchWithTimeout(
            `${base}/session/${encodeURIComponent(sessionId)}/stitch`,
            {
              method: 'POST',
              headers: {
                Accept: 'application/json',
                'Content-Type': 'application/json',
              },
              body: JSON.stringify(bodyPayload),
            },
            SESSION_STITCH_TIMEOUT_MS,
            masterAbortController.signal
          );

          if (!resp.ok) {
            const errInfo = await parseErrorResponse(resp, 'Cloud studio could not start stitching');
            throw new UploadRequestError(errInfo.message, errInfo.retryable);
          }

          const data = (await resp.json()) as {
            job_id?: string;
            stage_label?: string;
            progress?: number;
          };
          if (!data || typeof data.job_id !== 'string' || !data.job_id) {
            throw new UploadRequestError('Cloud studio did not return a stitch job ID.', false);
          }
          return {
            jobId: data.job_id,
            stageLabel: data.stage_label,
            progress: data.progress,
          };
        } catch (err) {
          if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
          const isRetryable = err instanceof UploadRequestError ? err.retryable : true;
          if (!isRetryable || attempt >= maxAttempts - 1) {
            throw err;
          }
          await sleepCancellable(FRAME_RETRY_BACKOFF_MS[attempt]);
        }
      }
      throw new UploadRequestError('Cloud studio could not start stitching.', true);
    };

    const startPollingJob = (jobId: string, initialLabel?: string, initialProgress?: number) => {
      const deadline = Date.now() + MAX_POLL_WAIT_MS;
      let consecutiveNetworkErrors = 0;

      callbacks.onProgress?.(
        formatConsumerStageLabel(initialLabel, 'queued'),
        typeof initialProgress === 'number' ? initialProgress : 5,
        'queued'
      );

      const pollOnce = async () => {
        if (cancelled) return;
        if (Date.now() >= deadline) {
          reject(new Error('Processing took longer than 45 minutes. Please try again.'));
          return;
        }

        try {
          const payload = await fetchStitchStatusOnce(base, jobId, masterAbortController.signal);
          if (cancelled) return;

          consecutiveNetworkErrors = 0;
          const status = payload.status || 'stitching';
          const progress = typeof payload.progress === 'number' ? payload.progress : 25;
          const stageLabel = formatConsumerStageLabel(payload.stage_label, status);
          callbacks.onProgress?.(stageLabel, progress, status);

          if (status === 'completed') {
            const finalResult = (payload.result ?? payload) as StitchResponse | null;
            if (finalResult && typeof finalResult.output_url === 'string') {
              resolve(finalResult);
            } else {
              reject(new Error('Panorama finished without a valid image URL.'));
            }
            return;
          }

          if (status === 'failed') {
            reject(new Error(payload.error || 'Could not stitch panorama from these photos.'));
            return;
          }

          pollTimer = setTimeout(() => {
            void pollOnce();
          }, POLL_INTERVAL_MS);
        } catch (pollErr) {
          if (cancelled) return;
          const isRetryable = pollErr instanceof UploadRequestError ? pollErr.retryable : true;
          consecutiveNetworkErrors += 1;
          if (!isRetryable || consecutiveNetworkErrors >= 60 || Date.now() >= deadline) {
            const msg =
              pollErr instanceof Error && pollErr.message
                ? pollErr.message
                : 'Connection interrupted while processing your panorama.';
            reject(new Error(msg));
            return;
          }
          const retryDelayMs = Math.min(
            POLL_MAX_BACKOFF_MS,
            POLL_INTERVAL_MS * Math.min(5, 1 + Math.floor(consecutiveNetworkErrors / 3))
          );
          pollTimer = setTimeout(() => {
            void pollOnce();
          }, retryDelayMs);
        }
      };

      pollTimer = setTimeout(() => {
        void pollOnce();
      }, POLL_INTERVAL_MS);
    };

    (async () => {
      try {
        base = await loadServerUrl();
        const aiQuality: AiQualityPreset = callbacks.aiQuality === '4k' ? '4k' : '2k';
        const total = Math.max(1, frames.length);

        // Frames already uploaded while scanning: only the stitch call is left.
        if (callbacks.resolveSessionId) {
          let readySessionId: string | null = null;
          try {
            callbacks.onUploadProgress?.(0.15, 'Finishing background upload...');
            readySessionId = await callbacks.resolveSessionId(base, (uploaded, count) => {
              const n = Math.max(1, count);
              callbacks.onUploadProgress?.(0.15 + (uploaded / n) * 0.8, `Uploading ${uploaded}/${n} frames...`);
            });
          } catch {
            readySessionId = null;
          }
          if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
          if (readySessionId) {
            try {
              callbacks.onUploadProgress?.(0.97, `Starting 360° studio...`);
              const early = await triggerSessionStitchWithRetry(
                readySessionId,
                aiQuality,
                buildPosesPayload(frames)
              );
              callbacks.onUploadProgress?.(1, `Uploaded ${total}/${total} frames`);
              callbacks.onJobQueued?.({ jobId: early.jobId, serverUrl: base, aiQuality });
              callbacks.onUploadComplete?.();
              startPollingJob(early.jobId, early.stageLabel, early.progress);
              return;
            } catch (earlyErr) {
              if (cancelled) throw earlyErr;
              // fall through to the full upload below
            }
          }
        }

        const preparedParts: Array<{ uri: string; name: string; type: string }> = [];

        callbacks.onUploadProgress?.(0.02, `Optimizing ${total} frames...`);
        for (let i = 0; i < frames.length; i++) {
          if (cancelled) throw new UploadRequestError('Stitching request cancelled.', false);
          const optimized = await prepareOptimizedUploadPart(frames[i], i, aiQuality);
          if (optimized.isTemp) {
            tempUris.push(optimized.uri);
          }
          preparedParts.push({
            uri: optimized.uri,
            name: optimized.name,
            type: optimized.type,
          });
          callbacks.onUploadProgress?.(
            ((i + 1) / total) * 0.14,
            `Optimizing ${i + 1}/${total} frames...`
          );
        }

        const poses = buildPosesPayload(
          frames,
          preparedParts.map((p) => p.name)
        );

        let queued: { jobId: string; stageLabel?: string; progress?: number };
        try {
          callbacks.onUploadProgress?.(0.15, `Connecting to cloud studio...`);
          const sessionId = await startSessionWithRetry(frames.length, aiQuality);

          let nextIndex = 0;
          let completedFrames = 0;
          let firstWorkerError: unknown = null;
          const workerCount = Math.min(FRAME_UPLOAD_CONCURRENCY, preparedParts.length);

          const runWorker = async () => {
            while (!cancelled && !firstWorkerError) {
              const idx = nextIndex++;
              if (idx >= preparedParts.length) {
                return;
              }
              try {
                await uploadSingleFrameWithRetry(sessionId, idx, preparedParts[idx], frames[idx]);
                completedFrames += 1;
                const fraction = 0.15 + (completedFrames / total) * 0.80;
                callbacks.onUploadProgress?.(
                  fraction,
                  `Uploading ${completedFrames}/${total} frames...`
                );
              } catch (err) {
                if (!firstWorkerError) {
                  firstWorkerError = err;
                  masterAbortController.abort();
                }
                return;
              }
            }
          };

          callbacks.onUploadProgress?.(0.16, `Uploading 0/${total} frames...`);
          await Promise.all(Array.from({ length: workerCount }, () => runWorker()));

          if (firstWorkerError) {
            throw firstWorkerError;
          }
          if (cancelled) {
            throw new UploadRequestError('Stitching request cancelled.', false);
          }

          callbacks.onUploadProgress?.(0.97, `Starting 360° studio...`);
          queued = await triggerSessionStitchWithRetry(sessionId, aiQuality, poses);
        } catch (sessionErr) {
          // Fall back to direct multipart `POST /stitch` (images + optional poses) if `/session/start` is unavailable
          const isUnsupportedSession =
            sessionErr instanceof UploadRequestError &&
            !sessionErr.retryable &&
            /\((404|405)\)/.test(sessionErr.message);
          if (!isUnsupportedSession || cancelled) {
            throw sessionErr;
          }
          callbacks.onUploadProgress?.(0.35, `Uploading ${total} frames...`);
          const multipartBody = buildStitchMultipartFormData(frames, preparedParts, aiQuality);
          const directResp = await xhrMultipartPost(
            `${base}/stitch`,
            multipartBody,
            FRAME_UPLOAD_TIMEOUT_MS * 2,
            masterAbortController.signal,
            'Cloud studio rejected stitch upload'
          );
          const directJobId = typeof directResp.job_id === 'string' ? directResp.job_id : '';
          if (!directJobId) {
            throw new UploadRequestError('Cloud studio did not return a stitch job ID.', false);
          }
          queued = {
            jobId: directJobId,
            stageLabel: typeof directResp.stage_label === 'string' ? directResp.stage_label : undefined,
            progress: typeof directResp.progress === 'number' ? directResp.progress : undefined,
          };
        }

        cleanupTempUploads();
        callbacks.onUploadProgress?.(1, `Uploaded ${total}/${total} frames`);
        callbacks.onJobQueued?.({ jobId: queued.jobId, serverUrl: base, aiQuality });
        callbacks.onUploadComplete?.();
        startPollingJob(queued.jobId, queued.stageLabel, queued.progress);
      } catch (err) {
        cleanupTempUploads();
        reject(err instanceof Error ? err : new Error('Unable to upload frames to cloud studio.'));
      }
    })();
  });

  return {
    promise,
    abort: () => {
      if (cancelled) return;
      cancelled = true;
      if (sleepTimer) {
        clearTimeout(sleepTimer);
        sleepTimer = null;
      }
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
      masterAbortController.abort();
      cleanupTempUploads();
      cancelReject?.(new Error('Stitching request cancelled.'));
    },
  };
}

export const startStitchUpload = stitchPanorama;

/* ---------------------------------------------------------------------------------------------
 * Building blocks for uploading frames WHILE the user is still scanning (see eagerUpload.ts).
 * They mirror the session calls inside stitchPanorama, which stays the full-upload fallback.
 * ------------------------------------------------------------------------------------------- */

/** Open an upload session on `base`; returns its id. */
export async function startUploadSession(
  base: string,
  totalFrames: number,
  aiQuality: AiQualityPreset,
  signal: AbortSignal
): Promise<string> {
  let lastErr: unknown = null;
  for (let attempt = 0; attempt <= COLD_START_BACKOFF_MS.length; attempt++) {
    if (signal.aborted) throw new UploadRequestError('Upload session cancelled.', false);
    try {
      const resp = await fetchWithTimeout(
        `${base}/session/start`,
        {
          method: 'POST',
          headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
          body: JSON.stringify({ total_frames: totalFrames, ai_quality: aiQuality, stitch_mode: 'auto' }),
        },
        SESSION_START_TIMEOUT_MS,
        signal
      );
      if (!resp.ok) {
        const errInfo = await parseErrorResponse(resp, 'Cloud studio rejected session start');
        throw new UploadRequestError(errInfo.message, errInfo.retryable);
      }
      const data = (await resp.json()) as { session_id?: string };
      if (!data || typeof data.session_id !== 'string' || !data.session_id) {
        throw new UploadRequestError('Cloud studio did not return a session ID.', false);
      }
      return data.session_id;
    } catch (err) {
      lastErr = err;
      const retryable = err instanceof UploadRequestError ? err.retryable : true;
      if (!retryable || signal.aborted || attempt >= COLD_START_BACKOFF_MS.length) break;
      await new Promise((r) => setTimeout(r, COLD_START_BACKOFF_MS[attempt]));
    }
  }
  throw lastErr instanceof Error ? lastErr : new UploadRequestError('Unable to reach cloud studio.', true);
}

/** Resize one captured frame for upload (temp file when `isTemp`; the caller deletes it). */
export function prepareFrameForUpload(
  frame: SelectedFrame,
  index: number,
  aiQuality: AiQualityPreset
): Promise<{ uri: string; name: string; type: string; isTemp: boolean }> {
  return prepareOptimizedUploadPart(frame, index, aiQuality);
}

/** Upload one prepared frame into slot `frameIndex` of a session (re-uploading a slot overwrites it). */
export function uploadSessionFrame(
  base: string,
  sessionId: string,
  frameIndex: number,
  part: { uri: string; name: string; type: string },
  frame: SelectedFrame,
  timeoutMs: number,
  signal: AbortSignal
): Promise<Record<string, unknown>> {
  const verifiedUri = assertReadableFrameUri(part.uri, frameIndex);
  const formData = new FormData();
  formData.append('file', { uri: verifiedUri, name: part.name, type: part.type } as unknown as Blob);
  formData.append('index', String(frameIndex));
  if (frame.angles) {
    formData.append('yaw', String(frame.angles.yaw));
    formData.append('pitch', String(frame.angles.pitch));
    formData.append('roll', String(frame.angles.roll));
    if (frame.angles.targetId) formData.append('target_id', frame.angles.targetId);
  }
  if (frame.lens?.focal35mm) formData.append('focal_35mm', String(frame.lens.focal35mm));
  if (frame.lens?.focalMm) formData.append('focal_mm', String(frame.lens.focalMm));
  return xhrMultipartPost(
    `${base}/session/${encodeURIComponent(sessionId)}/frame`,
    formData,
    timeoutMs,
    signal,
    `Failed uploading frame ${frameIndex + 1}`
  );
}

/**
 * Resume polling an already-queued cloud stitch job (e.g. after app reopen or resume).
 * Shares the 45-minute window and resilient transient network backoff.
 */
export function pollStitchJobUntilDone(
  jobId: string,
  serverUrl: string,
  callbacks: {
    startedAt?: number;
    onProgress?: (stageLabel: string, progress: number, status?: string) => void;
  } = {}
): StitchUploadHandle {
  const masterAbortController = new AbortController();
  let cancelled = false;
  let pollTimer: ReturnType<typeof setTimeout> | null = null;
  let cancelReject: ((err: Error) => void) | null = null;

  const promise = new Promise<StitchResponse>((resolve, reject) => {
    cancelReject = reject;
    const baseTime = callbacks.startedAt ?? Date.now();
    const deadline = baseTime + MAX_POLL_WAIT_MS;
    let consecutiveNetworkErrors = 0;

    const pollOnce = async () => {
      if (cancelled) return;
      if (Date.now() >= deadline) {
        reject(new Error('Processing took longer than 45 minutes. Please try again.'));
        return;
      }

      try {
        const payload = await fetchStitchStatusOnce(serverUrl, jobId, masterAbortController.signal);
        if (cancelled) return;

        consecutiveNetworkErrors = 0;
        const status = payload.status || 'stitching';
        const progress = typeof payload.progress === 'number' ? payload.progress : 25;
        const stageLabel = formatConsumerStageLabel(payload.stage_label, status);
        callbacks.onProgress?.(stageLabel, progress, status);

        if (status === 'completed') {
          const finalResult = (payload.result ?? payload) as StitchResponse | null;
          if (finalResult && typeof finalResult.output_url === 'string') {
            resolve(finalResult);
          } else {
            reject(new Error('Panorama finished without a valid image URL.'));
          }
          return;
        }

        if (status === 'failed') {
          reject(new Error(payload.error || 'Could not stitch panorama from these photos.'));
          return;
        }

        pollTimer = setTimeout(() => {
          void pollOnce();
        }, POLL_INTERVAL_MS);
      } catch (pollErr) {
        if (cancelled) return;
        const isRetryable = pollErr instanceof UploadRequestError ? pollErr.retryable : true;
        consecutiveNetworkErrors += 1;
        if (!isRetryable || consecutiveNetworkErrors >= 60 || Date.now() >= deadline) {
          const msg =
            pollErr instanceof Error && pollErr.message
              ? pollErr.message
              : 'Connection interrupted while processing your panorama.';
          reject(new Error(msg));
          return;
        }
        const retryDelayMs = Math.min(
          POLL_MAX_BACKOFF_MS,
          POLL_INTERVAL_MS * Math.min(5, 1 + Math.floor(consecutiveNetworkErrors / 3))
        );
        pollTimer = setTimeout(() => {
          void pollOnce();
        }, retryDelayMs);
      }
    };

    void pollOnce();
  });

  return {
    promise,
    abort: () => {
      if (cancelled) return;
      cancelled = true;
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
      masterAbortController.abort();
      cancelReject?.(new Error('Stitching request cancelled.'));
    },
  };
}

// ---------------------------------------------------------------------------------------------
// Shared 360° links (POST /share/<job_id>, DELETE /share/<share_id>, POST /share/<id>/video)
// ---------------------------------------------------------------------------------------------

const SHARE_REQUEST_TIMEOUT_MS = 60000;
const SHARE_UPLOAD_TIMEOUT_MS = 120000;
const SHARE_VIDEO_TIMEOUT_MS = 180000;

export interface ShareLinkResponse {
  share_id: string;
  job_id: string;
  url: string;
  og_image_url: string;
  image_url: string;
  title: string;
  /** Unix seconds. */
  expires_at: number;
  /** Shown once; needed to revoke the link or render its video. */
  revoke_token: string;
}

export interface CreateShareLinkOptions {
  title?: string;
  expiresInDays?: number;
  haov?: number;
  vaov?: number;
  /** On-device JPEG, uploaded only if the server no longer has this job's output. */
  localFileUri?: () => Promise<string>;
  serverUrl?: string;
}

async function fetchJsonWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number
): Promise<{ status: number; body: Record<string, unknown> }> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, { ...(await withAuth(init)), signal: controller.signal });
    let body: Record<string, unknown> = {};
    try {
      body = (await resp.json()) as Record<string, unknown>;
    } catch {
      body = {};
    }
    return { status: resp.status, body };
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error('The studio server took too long to answer. Please try again.');
    }
    throw new Error('Could not reach the studio server. Check your connection and try again.');
  } finally {
    clearTimeout(timer);
  }
}

function shareErrorMessage(body: Record<string, unknown>, status: number, fallback: string): string {
  const msg = typeof body.error === 'string' ? body.error : '';
  return msg || `${fallback} (HTTP ${status}).`;
}

/** Create an expiring, unguessable 360° viewer link for a finished panorama. */
export async function createShareLink(jobId: string, options: CreateShareLinkOptions = {}): Promise<ShareLinkResponse> {
  if (!serverUrlLoaded) await loadServerUrl();
  const base = (options.serverUrl || activeServerUrl).replace(/\/+$/, '');
  const url = `${base}/share/${encodeURIComponent(jobId)}`;
  const fields: Record<string, string> = {
    expires_in_days: String(options.expiresInDays ?? 30),
  };
  if (options.title) fields.title = options.title;
  if (typeof options.haov === 'number') fields.haov = String(options.haov);
  if (typeof options.vaov === 'number') fields.vaov = String(options.vaov);

  const first = await fetchJsonWithTimeout(
    url,
    {
      method: 'POST',
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: JSON.stringify(fields),
    },
    SHARE_REQUEST_TIMEOUT_MS
  );
  if (first.status === 201 || first.status === 200) return first.body as unknown as ShareLinkResponse;
  if (!(first.status === 404 && first.body.code === 'upload_required' && options.localFileUri)) {
    throw new Error(shareErrorMessage(first.body, first.status, 'Could not create the share link'));
  }

  // The server no longer keeps this panorama (old capture or another server): upload our copy.
  const fileUri = await options.localFileUri();
  const form = new FormData();
  Object.entries(fields).forEach(([k, v]) => form.append(k, v));
  form.append('file', { uri: fileUri, name: `${jobId}.jpg`, type: 'image/jpeg' } as unknown as Blob);
  const controller = new AbortController();
  try {
    const body = await xhrMultipartPost(url, form, SHARE_UPLOAD_TIMEOUT_MS, controller.signal, 'Share upload failed');
    if (typeof body.share_id !== 'string') throw new Error('The server did not return a share link.');
    return body as unknown as ShareLinkResponse;
  } catch (err) {
    if (err instanceof UploadRequestError && err.retryable) {
      throw new Error('Uploading the panorama for sharing failed. Check your connection and try again.');
    }
    throw err instanceof Error ? err : new Error('Could not create the share link.');
  }
}

/** Revoke a share link. Resolves true when it is gone (also if it had already expired). */
export async function revokeShareLink(shareId: string, revokeToken: string, serverUrl?: string): Promise<boolean> {
  if (!serverUrlLoaded) await loadServerUrl();
  const base = (serverUrl || activeServerUrl).replace(/\/+$/, '');
  const { status, body } = await fetchJsonWithTimeout(
    `${base}/share/${encodeURIComponent(shareId)}`,
    { method: 'DELETE', headers: { Accept: 'application/json', 'X-Share-Token': revokeToken } },
    SHARE_REQUEST_TIMEOUT_MS
  );
  if (status === 200 || status === 404 || status === 410) return true;
  throw new Error(shareErrorMessage(body, status, 'Could not stop sharing'));
}

export interface ShareVideoResponse {
  video_url: string;
  width?: number;
  height?: number;
  seconds?: number;
  bytes?: number;
}

/** Render (or fetch the cached) H.264 pan video for a share link. */
export async function requestShareVideo(
  shareId: string,
  revokeToken: string,
  opts: { aspect?: 'portrait' | 'landscape' | 'square'; style?: 'pan' | 'planet'; serverUrl?: string } = {}
): Promise<ShareVideoResponse> {
  if (!serverUrlLoaded) await loadServerUrl();
  const base = (opts.serverUrl || activeServerUrl).replace(/\/+$/, '');
  const { status, body } = await fetchJsonWithTimeout(
    `${base}/share/${encodeURIComponent(shareId)}/video`,
    {
      method: 'POST',
      headers: { Accept: 'application/json', 'Content-Type': 'application/json', 'X-Share-Token': revokeToken },
      body: JSON.stringify({ aspect: opts.aspect ?? 'portrait', style: opts.style ?? 'pan', seconds: 8 }),
    },
    SHARE_VIDEO_TIMEOUT_MS
  );
  if (status === 200 && typeof body.video_url === 'string') return body as unknown as ShareVideoResponse;
  if (status === 404) throw new Error('This share link has expired. Create a new link and try again.');
  throw new Error(shareErrorMessage(body, status, 'Could not make the video'));
}
