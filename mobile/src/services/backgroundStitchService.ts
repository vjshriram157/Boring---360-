import { Platform } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import * as BackgroundFetch from 'expo-background-fetch';
import * as Notifications from 'expo-notifications';
import * as TaskManager from 'expo-task-manager';
import type { AiQualityPreset, StitchResponse } from '../types';
import {
  fetchStitchStatusOnce,
  formatConsumerStageLabel,
  MAX_POLL_WAIT_MS,
  resolveOutputUrl,
} from './api';

export const ACTIVE_STITCH_JOB_STORAGE_KEY = '@boring360/active_stitch_job';
export const BACKGROUND_STITCH_TASK_NAME = 'BORING360_BACKGROUND_STITCH_POLL';
const ANDROID_CHANNEL_ID = 'boring360-stitch';

export interface ActiveStitchJobRecord {
  jobId: string;
  serverUrl: string;
  enhance: boolean;
  aiQuality: AiQualityPreset;
  frameCount: number;
  startedAt: number;
  status: 'queued' | 'stitching' | 'enhancing' | 'completed' | 'failed';
  stageLabel?: string;
  serverProgress?: number;
  result?: StitchResponse;
  error?: string;
  notifiedCompleted?: boolean;
}

let notificationHandlerConfigured = false;

/** Configure foreground notification presentation so background-to-foreground alerts stay clean. */
export function configureNotificationHandler(): void {
  if (notificationHandlerConfigured) return;
  notificationHandlerConfigured = true;
  Notifications.setNotificationHandler({
    handleNotification: async () => ({
      shouldShowBanner: true,
      shouldShowList: true,
      shouldPlaySound: true,
      shouldSetBadge: false,
    }),
  });
}

/** Ensure Android notification channel and OS permission are granted cleanly. */
export async function requestNotificationPermission(): Promise<boolean> {
  configureNotificationHandler();
  try {
    if (Platform.OS === 'android') {
      await Notifications.setNotificationChannelAsync(ANDROID_CHANNEL_ID, {
        name: 'Cloud Stitching Alerts',
        importance: Notifications.AndroidImportance.HIGH,
        vibrationPattern: [0, 220, 140, 220],
        lightColor: '#A0EA3D',
      });
    }

    const existing = await Notifications.getPermissionsAsync();
    if (existing.granted) return true;
    const requested = await Notifications.requestPermissionsAsync();
    return Boolean(requested.granted);
  } catch {
    return false;
  }
}

export async function saveActiveStitchJob(job: ActiveStitchJobRecord): Promise<void> {
  try {
    await AsyncStorage.setItem(ACTIVE_STITCH_JOB_STORAGE_KEY, JSON.stringify(job));
  } catch {
    // Ignore storage write failure
  }
}

export async function loadActiveStitchJob(): Promise<ActiveStitchJobRecord | null> {
  try {
    const raw = await AsyncStorage.getItem(ACTIVE_STITCH_JOB_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<ActiveStitchJobRecord> | null;
    if (!parsed || typeof parsed.jobId !== 'string' || typeof parsed.serverUrl !== 'string') {
      return null;
    }
    return {
      jobId: parsed.jobId,
      serverUrl: parsed.serverUrl,
      enhance: parsed.enhance !== false,
      aiQuality: parsed.aiQuality === '4k' ? '4k' : '2k',
      frameCount: typeof parsed.frameCount === 'number' ? parsed.frameCount : 0,
      startedAt: typeof parsed.startedAt === 'number' ? parsed.startedAt : Date.now(),
      status: parsed.status || 'stitching',
      stageLabel: typeof parsed.stageLabel === 'string' ? parsed.stageLabel : undefined,
      serverProgress: typeof parsed.serverProgress === 'number' ? parsed.serverProgress : undefined,
      result: parsed.result,
      error: typeof parsed.error === 'string' ? parsed.error : undefined,
      notifiedCompleted: Boolean(parsed.notifiedCompleted),
    };
  } catch {
    return null;
  }
}

export async function updateActiveStitchJob(
  patch: Partial<ActiveStitchJobRecord>
): Promise<ActiveStitchJobRecord | null> {
  const current = await loadActiveStitchJob();
  if (!current) return null;
  const next: ActiveStitchJobRecord = { ...current, ...patch };
  await saveActiveStitchJob(next);
  return next;
}

export async function clearActiveStitchJob(): Promise<void> {
  try {
    await AsyncStorage.removeItem(ACTIVE_STITCH_JOB_STORAGE_KEY);
  } catch {
    // Ignore storage clear failure
  }
  await unregisterBackgroundStitchFetch();
}

/** Fire the local Android/iOS notification when a background cloud stitch completes. */
export async function sendPanoramaReadyNotification(
  jobId: string,
  fullImageUrl?: string
): Promise<void> {
  configureNotificationHandler();
  try {
    if (Platform.OS === 'android') {
      await Notifications.setNotificationChannelAsync(ANDROID_CHANNEL_ID, {
        name: 'Cloud Stitching Alerts',
        importance: Notifications.AndroidImportance.HIGH,
        vibrationPattern: [0, 220, 140, 220],
        lightColor: '#A0EA3D',
      });
    }

    await Notifications.scheduleNotificationAsync({
      content: {
        title: 'Your 360° Panorama is Ready',
        body: 'Tap to explore your stitched 360° scene.',
        data: {
          jobId,
          fullImageUrl: fullImageUrl ?? '',
        },
        sound: true,
      },
      trigger: null,
    });
  } catch {
    // Best-effort notification delivery
  }
}

/** Fire a local notification if the cloud job fails while backgrounded. */
async function sendStitchFailedNotification(errorMessage: string): Promise<void> {
  configureNotificationHandler();
  try {
    await Notifications.scheduleNotificationAsync({
      content: {
        title: 'Boring360 Stitch Issue',
        body: errorMessage || 'Unable to finish stitching in the cloud. Tap to inspect.',
        sound: true,
      },
      trigger: null,
    });
  } catch {
    // Ignore failure alert errors
  }
}

async function pollAndPersistJobOnce(job: ActiveStitchJobRecord): Promise<ActiveStitchJobRecord> {
  if (job.status === 'completed' && job.result) {
    return job;
  }
  if (Date.now() - job.startedAt >= MAX_POLL_WAIT_MS + 60_000) {
    const expired: ActiveStitchJobRecord = {
      ...job,
      status: 'failed',
      error: 'Cloud stitch timed out after 15 minutes.',
    };
    await saveActiveStitchJob(expired);
    return expired;
  }

  const payload = await fetchStitchStatusOnce(job.serverUrl, job.jobId);
  const status = (payload.status || 'stitching') as ActiveStitchJobRecord['status'];
  const stageLabel = formatConsumerStageLabel(payload.stage_label, status);
  const serverProgress =
    typeof payload.progress === 'number' ? payload.progress : job.serverProgress ?? 20;

  if (status === 'completed') {
    const finalResult = (payload.result ?? payload) as StitchResponse | undefined;
    if (finalResult && typeof finalResult.output_url === 'string') {
      const completedRecord: ActiveStitchJobRecord = {
        ...job,
        status: 'completed',
        stageLabel: 'Ready',
        serverProgress: 100,
        result: finalResult,
        notifiedCompleted: job.notifiedCompleted,
      };
      await saveActiveStitchJob(completedRecord);
      return completedRecord;
    }
  }

  if (status === 'failed') {
    const failedRecord: ActiveStitchJobRecord = {
      ...job,
      status: 'failed',
      stageLabel: 'Stitch failed',
      error: payload.error || 'Could not stitch panorama from these photos.',
    };
    await saveActiveStitchJob(failedRecord);
    return failedRecord;
  }

  const runningRecord: ActiveStitchJobRecord = {
    ...job,
    status: status === 'enhancing' ? 'enhancing' : status === 'queued' ? 'queued' : 'stitching',
    stageLabel,
    serverProgress,
  };
  await saveActiveStitchJob(runningRecord);
  return runningRecord;
}

/** Register Expo TaskManager task in global/module scope for background polling. */
export function defineBackgroundStitchTask(): void {
  configureNotificationHandler();
  if (TaskManager.isTaskDefined(BACKGROUND_STITCH_TASK_NAME)) {
    return;
  }

  TaskManager.defineTask(BACKGROUND_STITCH_TASK_NAME, async () => {
    try {
      const activeJob = await loadActiveStitchJob();
      if (!activeJob) {
        await unregisterBackgroundStitchFetch();
        return BackgroundFetch.BackgroundFetchResult.NoData;
      }

      if (activeJob.status === 'completed' && activeJob.result) {
        if (!activeJob.notifiedCompleted) {
          const fullUrl = resolveOutputUrl(activeJob.result.output_url, activeJob.serverUrl);
          await sendPanoramaReadyNotification(activeJob.jobId, fullUrl);
          await saveActiveStitchJob({ ...activeJob, notifiedCompleted: true });
        }
        await unregisterBackgroundStitchFetch();
        return BackgroundFetch.BackgroundFetchResult.NewData;
      }

      const updated = await pollAndPersistJobOnce(activeJob);
      if (updated.status === 'completed' && updated.result) {
        if (!updated.notifiedCompleted) {
          const fullUrl = resolveOutputUrl(updated.result.output_url, updated.serverUrl);
          await sendPanoramaReadyNotification(updated.jobId, fullUrl);
          await saveActiveStitchJob({ ...updated, notifiedCompleted: true });
        }
        await unregisterBackgroundStitchFetch();
        return BackgroundFetch.BackgroundFetchResult.NewData;
      }

      if (updated.status === 'failed') {
        await sendStitchFailedNotification(updated.error || 'Cloud stitching failed.');
        await unregisterBackgroundStitchFetch();
        return BackgroundFetch.BackgroundFetchResult.NewData;
      }

      return BackgroundFetch.BackgroundFetchResult.NewData;
    } catch {
      return BackgroundFetch.BackgroundFetchResult.Failed;
    }
  });
}

export async function registerBackgroundStitchFetch(): Promise<void> {
  try {
    const status = await BackgroundFetch.getStatusAsync();
    if (status === BackgroundFetch.BackgroundFetchStatus.Denied) {
      return;
    }
    const alreadyRegistered = await TaskManager.isTaskRegisteredAsync(BACKGROUND_STITCH_TASK_NAME);
    if (!alreadyRegistered) {
      await BackgroundFetch.registerTaskAsync(BACKGROUND_STITCH_TASK_NAME, {
        minimumInterval: 60,
        stopOnTerminate: false,
        startOnBoot: true,
      });
    }
  } catch {
    // BackgroundFetch may be unavailable on some emulators; foreground AppState resume still works
  }
}

export async function unregisterBackgroundStitchFetch(): Promise<void> {
  try {
    const registered = await TaskManager.isTaskRegisteredAsync(BACKGROUND_STITCH_TASK_NAME);
    if (registered) {
      await BackgroundFetch.unregisterTaskAsync(BACKGROUND_STITCH_TASK_NAME);
    }
  } catch {
    // Ignore unregister errors
  }
}

/**
 * Check persisted stitch job status on app launch / foreground resume.
 * Refreshes once from the backend if still running.
 */
export async function checkPersistedStitchJobStatus(): Promise<ActiveStitchJobRecord | null> {
  const existing = await loadActiveStitchJob();
  if (!existing) return null;
  if (existing.status === 'completed' && existing.result) {
    return existing;
  }
  if (existing.status === 'failed') {
    return existing;
  }

  try {
    return await pollAndPersistJobOnce(existing);
  } catch {
    return existing;
  }
}
