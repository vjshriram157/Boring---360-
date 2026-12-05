import type { ImageManipulatorContext, ImageRef } from 'expo-image-manipulator';

/**
 * Render an ImageManipulator context, hand the result to `use`, then free BOTH native objects.
 *
 * The context holds the decoded source bitmap (a 12 MP camera frame is ~48 MB; a 4K pano ~32 MB)
 * and the rendered ImageRef holds the output bitmap. Left to the JS garbage collector they pile up
 * across the 34 blur checks of a capture, the 34 upload resizes and every viewer open, until
 * Android kills the app for memory — the "sometimes closes by itself" crash.
 */
export async function renderAndRelease<T>(
  context: ImageManipulatorContext,
  use: (image: ImageRef) => Promise<T> | T
): Promise<T> {
  try {
    const image = await context.renderAsync();
    try {
      return await use(image);
    } finally {
      image.release();
    }
  } finally {
    context.release();
  }
}
