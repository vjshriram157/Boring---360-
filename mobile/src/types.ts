export type SphereRow = 'zenith' | 'upper' | 'horizon' | 'lower' | 'nadir';

export type AiQualityPreset = '4k' | '2k';

export interface SphereTarget {
  id: string;
  label: string;
  row: SphereRow;
  yawDeg: number;
  pitchDeg: number;
  index: number;
}

export interface FrameAngles {
  yaw: number;
  pitch: number;
  roll: number;
  targetId?: string;
}

export interface SelectedFrame {
  id: string;
  uri: string;
  fileName: string;
  mimeType: string;
  width?: number;
  height?: number;
  fileSize?: number;
  source: 'camera' | 'gallery';
  targetId?: string;
  angles?: FrameAngles;
  /** Lens data from the camera's EXIF (lost when the frame is re-encoded for upload). */
  lens?: FrameLens;
}

export interface FrameLens {
  /** EXIF FocalLengthIn35mmFilm (mm); lets the server compute the real field of view. */
  focal35mm?: number;
  /** EXIF FocalLength (mm, physical); diagnostic only. */
  focalMm?: number;
}

export interface HealthResponse {
  status: string;
  hugin_ready: boolean;
  hugin_tools: Record<string, boolean>;
  opencv_version: string;
  ai_enhanced?: boolean;
  ai_ready?: boolean;
  ai_model?: string;
  ai_backend?: string;
}

export interface StitchResponse {
  job_id: string;
  engine: 'hugin' | 'opencv' | string;
  output_url: string;
  filename: string;
  width: number | null;
  height: number | null;
  haov?: number;
  vaov?: number;
  is_full_360?: boolean;
  ai_enhanced?: boolean;
  ai_model?: string;
  ai_backend?: string;
  ai_quality?: AiQualityPreset | string;
  ai_duration_ms?: number;
  fallback_reason?: string;
  /** Small (<= 2048 px wide) viewing copy for the 360 viewer; absent for older jobs / small outputs. */
  preview_url?: string;
  preview_width?: number;
  preview_height?: number;
}

export interface PanoramaHistoryItem extends StitchResponse {
  fullImageUrl: string;
  /** Absolute URL of the server's small viewing copy, when the server made one. */
  previewImageUrl?: string;
  createdAt: number;
  frameCount: number;
  elapsedSeconds: number;
}

export interface SavedPanoramaItem {
  id: string;
  jobId: string;
  title: string;
  /** On-device JPEG (`documentDirectory/panoramas/<job_id>.jpg`, GPano XMP intact). */
  fileUri: string;
  /** Small 2:1 preview JPEG for gallery grids (falls back to `fileUri`). */
  thumbnailUri: string;
  /** Derived from the actual pixel width: `2K` / `2.5K` / `4K`. */
  qualityLabel: string;
  /** True for wide (non-360°) panoramas. */
  isPartial: boolean;
  createdAt: number;
  frameCount: number;
  isEnhanced: boolean;
  width: number | null;
  height: number | null;
  haov?: number;
  vaov?: number;
  isFull360?: boolean;
  engine?: string;
  aiQuality?: AiQualityPreset | string;
}

export type ConnectionState = 'idle' | 'checking' | 'ready' | 'opencv_only' | 'offline';

export interface StitchProgress {
  phase: 'uploading' | 'stitching' | 'enhancing';
  uploadProgress: number; // 0..1
  serverProgress?: number; // 0..100
  stageLabel?: string;
  elapsedSeconds: number;
}

export interface AppUserSession {
  mode: 'firebase' | 'guest';
  uid: string;
  email: string | null;
  displayName: string | null;
  providerLabel: string;
}
