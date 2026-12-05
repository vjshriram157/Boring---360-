import { File } from 'expo-file-system';
import type { AiQualityPreset, SelectedFrame } from '../types';
import { SPHERE_TARGETS } from '../utils/sphereMath';
import { MAX_GAP_SHOTS } from '../utils/gapFill';
import {
  loadServerUrl,
  prepareFrameForUpload,
  startUploadSession,
  uploadSessionFrame,
} from './api';

/**
 * Upload-while-scanning.
 *
 * Every guided frame is uploaded in the background as soon as it is captured, into a fixed slot
 * (its target's index), so a retake simply overwrites its slot. When the user stitches,
 * `takeEagerSession` waits for the last uploads and hands back the session id - but only if the
 * server holds EXACTLY the final frames (same ids, same quality, same server). Anything else
 * (deleted shot, quality switched, an upload that kept failing) returns null and the app does the
 * normal full upload, so this can only ever save time, never change the result.
 */

const WORKERS = 2; // leave bandwidth/CPU for the camera while the user is still scanning
const FRAME_TIMEOUT_MS = 90000;
const MAX_ATTEMPTS = 3;
const RETRY_DELAY_MS = [2000, 5000];
const MAX_SESSION_AGE_MS = 50 * 60 * 1000; // server keeps sessions 60 min

interface SlotState {
  desired: SelectedFrame | null; // latest frame for this slot
  uploadedId: string | null; // frame id the server holds in this slot
  inFlight: boolean;
  failures: number;
}

interface EagerState {
  base: string;
  aiQuality: AiQualityPreset;
  createdAt: number;
  abort: AbortController;
  sessionPromise: Promise<string>;
  sessionId: string | null;
  sessionFailed: boolean;
  slots: Map<number, SlotState>;
  activeWorkers: number;
  idleWaiters: Array<() => void>;
}

let state: EagerState | null = null;

const slotIndexByTarget = new Map(SPHERE_TARGETS.map((t, i) => [t.id, i]));

function slotFor(frame: SelectedFrame): number | null {
  if (frame.source !== 'camera' || !frame.targetId) return null;
  const idx = slotIndexByTarget.get(frame.targetId);
  if (typeof idx === 'number') return idx;
  // Lab gap-fill shots ("x-0", "x-1", ...) go after the fixed dots.
  const gap = /^x-(\d+)$/.exec(frame.targetId);
  if (gap && Number(gap[1]) < MAX_GAP_SHOTS) return SPHERE_TARGETS.length + Number(gap[1]);
  return null;
}

function reset(): void {
  if (!state) return;
  state.abort.abort();
  state.idleWaiters.splice(0).forEach((w) => w());
  state = null;
}

function deleteQuietly(uri: string): void {
  try {
    const f = new File(uri);
    if (f.exists) f.delete();
  } catch {
    // ignore temp cleanup failures
  }
}

function hasPendingWork(s: EagerState): boolean {
  for (const slot of s.slots.values()) {
    if (slot.inFlight) return true;
    if (slot.desired && slot.uploadedId !== slot.desired.id && slot.failures < MAX_ATTEMPTS) return true;
  }
  return false;
}

function nextDirtySlot(s: EagerState): number | null {
  for (const [idx, slot] of s.slots) {
    if (!slot.inFlight && slot.desired && slot.uploadedId !== slot.desired.id && slot.failures < MAX_ATTEMPTS) {
      return idx;
    }
  }
  return null;
}

function notifyIfIdle(s: EagerState): void {
  if (s.activeWorkers === 0 && (s.sessionFailed || !hasPendingWork(s))) {
    s.idleWaiters.splice(0).forEach((w) => w());
  }
}

async function runWorker(s: EagerState): Promise<void> {
  s.activeWorkers += 1;
  try {
    const sessionId = await s.sessionPromise;
    while (state === s && !s.abort.signal.aborted) {
      const idx = nextDirtySlot(s);
      if (idx === null) break;
      const slot = s.slots.get(idx)!;
      const frame = slot.desired!;
      slot.inFlight = true;
      let tempUri: string | null = null;
      try {
        const part = await prepareFrameForUpload(frame, idx, s.aiQuality);
        if (part.isTemp) tempUri = part.uri;
        await uploadSessionFrame(s.base, sessionId, idx, part, frame, FRAME_TIMEOUT_MS, s.abort.signal);
        slot.uploadedId = frame.id;
        slot.failures = 0;
      } catch {
        slot.failures += 1;
        if (slot.failures < MAX_ATTEMPTS && !s.abort.signal.aborted) {
          await new Promise((r) => setTimeout(r, RETRY_DELAY_MS[Math.min(slot.failures - 1, RETRY_DELAY_MS.length - 1)]));
        }
      } finally {
        slot.inFlight = false;
        if (tempUri) deleteQuietly(tempUri);
      }
    }
  } catch {
    s.sessionFailed = true; // could not open a session: the stitch will do a full upload
  } finally {
    s.activeWorkers -= 1;
    notifyIfIdle(s);
  }
}

function pump(s: EagerState): void {
  while (s.activeWorkers < WORKERS && nextDirtySlot(s) !== null && !s.sessionFailed) {
    void runWorker(s);
  }
}

/**
 * Call whenever the captured frame list (or the quality preset) changes. Frames that are not
 * guided camera frames are ignored; an empty list ends the current background session.
 */
export function syncEagerUploads(frames: SelectedFrame[], aiQuality: AiQualityPreset): void {
  const guided = frames.filter((f) => slotFor(f) !== null);
  if (guided.length === 0) {
    reset();
    return;
  }
  if (state && (state.aiQuality !== aiQuality || Date.now() - state.createdAt > MAX_SESSION_AGE_MS)) {
    reset();
  }
  if (!state) {
    const abort = new AbortController();
    const created: EagerState = {
      base: '',
      aiQuality,
      createdAt: Date.now(),
      abort,
      sessionPromise: Promise.resolve(''),
      sessionId: null,
      sessionFailed: false,
      slots: new Map(),
      activeWorkers: 0,
      idleWaiters: [],
    };
    created.sessionPromise = (async () => {
      created.base = await loadServerUrl();
      const id = await startUploadSession(created.base, SPHERE_TARGETS.length, aiQuality, abort.signal);
      created.sessionId = id;
      return id;
    })();
    created.sessionPromise.catch(() => {
      created.sessionFailed = true;
      notifyIfIdle(created);
    });
    state = created;
  }
  const s = state;
  const wanted = new Map<number, SelectedFrame>();
  for (const f of guided) wanted.set(slotFor(f)!, f);
  for (const [idx, frame] of wanted) {
    const slot = s.slots.get(idx) ?? { desired: null, uploadedId: null, inFlight: false, failures: 0 };
    if (slot.desired?.id !== frame.id) slot.failures = 0;
    slot.desired = frame;
    s.slots.set(idx, slot);
  }
  // Slots whose shot was deleted keep their server copy; takeEagerSession will see it as stale.
  for (const [idx, slot] of s.slots) {
    if (!wanted.has(idx)) slot.desired = null;
  }
  pump(s);
}

/**
 * For the stitch: wait for background uploads to settle, then return the session id if the server
 * holds exactly `frames`; otherwise null (caller does a normal full upload). Either way the
 * background session is handed over / dropped, so it is used at most once.
 */
export async function takeEagerSession(
  frames: SelectedFrame[],
  aiQuality: AiQualityPreset,
  base: string,
  onProgress?: (uploaded: number, total: number) => void
): Promise<string | null> {
  const s = state;
  if (!s) return null;
  const total = frames.length;
  const finalSlots = new Map<number, string>();
  for (const f of frames) {
    const idx = slotFor(f);
    if (idx === null) {
      reset();
      return null; // gallery/manual frames mixed in
    }
    finalSlots.set(idx, f.id);
  }
  // Give earlier failures another round now that the user is waiting anyway.
  for (const slot of s.slots.values()) {
    if (slot.desired && slot.uploadedId !== slot.desired.id) slot.failures = Math.min(slot.failures, MAX_ATTEMPTS - 1);
  }
  pump(s);

  const countUploaded = () =>
    [...finalSlots].filter(([idx, id]) => s.slots.get(idx)?.uploadedId === id).length;
  onProgress?.(countUploaded(), total);
  const ticker = setInterval(() => onProgress?.(countUploaded(), total), 500);
  try {
    if (s.activeWorkers > 0 || (!s.sessionFailed && hasPendingWork(s))) {
      await new Promise<void>((resolve) => s.idleWaiters.push(resolve));
    }
  } finally {
    clearInterval(ticker);
  }
  if (state !== s) return null; // reset while waiting

  const ok =
    !s.sessionFailed &&
    s.sessionId !== null &&
    s.aiQuality === aiQuality &&
    s.base === base &&
    Date.now() - s.createdAt <= MAX_SESSION_AGE_MS &&
    countUploaded() === total &&
    // no stale server copies of shots that are no longer in the final set
    [...s.slots].every(([idx, slot]) => slot.uploadedId === null || finalSlots.get(idx) === slot.uploadedId);
  const sessionId = ok ? s.sessionId : null;
  onProgress?.(countUploaded(), total);
  // Hand over (the stitch deletes the session server-side) or abandon it (expires on the server).
  state = null;
  if (!ok) s.abort.abort();
  return sessionId;
}
