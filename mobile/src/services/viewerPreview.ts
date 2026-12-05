import { Directory, File, Paths } from 'expo-file-system';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import { renderAndRelease } from '../utils/imageManip';

/**
 * Widest image the in-app 360° WebGL viewer is handed. 2048×1024 is a power-of-two equirect that
 * every Android WebView can upload and wrap (REPEAT) as a WebGL1 texture, and it keeps the base64
 * data URI embedded in the viewer HTML to a size the WebView bridge handles reliably.
 */
export const VIEWER_MAX_WIDTH = 2048;

const PREVIEW_DIR_NAME = 'viewer_previews';

function previewDirectory(): Directory {
  const dir = new Directory(Paths.cache, PREVIEW_DIR_NAME);
  if (!dir.exists) {
    dir.create({ intermediates: true, idempotent: true });
  }
  return dir;
}

function safeKey(key: string): string {
  return key.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 96) || 'pano';
}

/**
 * Return a local JPEG URI that is safe to render in the WebGL viewer: the original when it is
 * already at most {@link VIEWER_MAX_WIDTH} wide, otherwise a downscaled copy cached under
 * `Paths.cache/viewer_previews/`. The original file is never modified, so Download and Share keep
 * using the full-resolution 2.5K/4K JPEG.
 */
export async function getViewerPreviewUri(
  sourceUri: string,
  cacheKey: string,
  knownWidth?: number | null
): Promise<string> {
  if (typeof knownWidth === 'number' && knownWidth > 0 && knownWidth <= VIEWER_MAX_WIDTH) {
    return sourceUri;
  }

  const target = new File(previewDirectory(), `${safeKey(cacheKey)}_w${VIEWER_MAX_WIDTH}.jpg`);
  if (target.exists && (target.size ?? 0) > 0) {
    return target.uri;
  }

  if (!(typeof knownWidth === 'number' && knownWidth > 0)) {
    // Width unknown (older gallery entries): decode once to find out.
    const width = await renderAndRelease(ImageManipulator.manipulate(sourceUri), (probe) => probe.width);
    if (width <= VIEWER_MAX_WIDTH) {
      return sourceUri;
    }
  }

  const saved = await renderAndRelease(
    ImageManipulator.manipulate(sourceUri).resize({ width: VIEWER_MAX_WIDTH }),
    (resized) => resized.saveAsync({ compress: 0.9, format: SaveFormat.JPEG })
  );
  if (target.exists) target.delete();
  await new File(saved.uri).copy(target);
  return target.uri;
}
