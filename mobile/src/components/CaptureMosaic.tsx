import React, { useMemo } from 'react';
import { StyleSheet, View } from 'react-native';
import { Canvas, ClipOp, PaintStyle, Picture, Skia, type SkImage } from '@shopify/react-native-skia';
import { File } from 'expo-file-system';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';
import { renderAndRelease } from '../utils/imageManip';
import type { CameraBasis, Vec3 } from '../utils/sphereMath';

/**
 * Live capture mosaic: every accepted photo is redrawn where it really sits around the user, with
 * true perspective, so the panorama visibly builds up while scanning and gaps are obvious.
 *
 * Each tile keeps the camera basis (world right/up/forward) from the moment it was shot. Mapping a
 * tile pixel to the current screen is a single homography:
 *   H = K_screen · R_current^T · [right_c up_c forward_c] · A_tile
 * where A_tile turns tile pixels into the capture camera's normalized image plane. Tiles are split
 * into cells and only cells fully in front of the current camera are drawn, so frames that swing
 * behind the user never fold over.
 */

export interface MosaicTile {
  id: string;
  image: SkImage;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
}

/** Width of the in-memory tile textures (34 tiles × ~256×341 RGBA ≈ 12 MB). */
const TILE_WIDTH = 256;
const GRID = 4;
const MIN_DEPTH = 0.06;

/**
 * Decode a small, upright copy of a captured photo for the mosaic. Freed by the caller with
 * `image.dispose()` when the tile goes away. Returns null if anything fails (the mosaic is a
 * visual aid only and must never block capture).
 */
export async function loadMosaicTileImage(
  photoUri: string,
  exifOrientation: number | undefined,
  viewportIsPortrait: boolean
): Promise<SkImage | null> {
  const temps: string[] = [];
  try {
    let saved = await renderAndRelease(
      ImageManipulator.manipulate(photoUri).resize({ width: TILE_WIDTH }),
      (r) => r.saveAsync({ compress: 0.8, format: SaveFormat.JPEG })
    );
    temps.push(saved.uri);
    // skipProcessing captures can be stored sideways with only an EXIF rotation flag; if the
    // decoder did not apply it, the thumbnail comes out landscape on a portrait screen.
    if (viewportIsPortrait && saved.width > saved.height) {
      const degrees = exifOrientation === 8 ? -90 : exifOrientation === 3 ? 180 : 90;
      const source = saved.uri;
      saved = await renderAndRelease(ImageManipulator.manipulate(source).rotate(degrees), (r) =>
        r.saveAsync({ compress: 0.8, format: SaveFormat.JPEG })
      );
      temps.push(saved.uri);
    }
    const data = await Skia.Data.fromURI(saved.uri);
    return Skia.Image.MakeImageFromEncoded(data);
  } catch {
    return null;
  } finally {
    for (const uri of temps) {
      try {
        const f = new File(uri);
        if (f.exists) f.delete();
      } catch {
        // ignore temp cleanup failures
      }
    }
  }
}

interface CaptureMosaicProps {
  tiles: MosaicTile[];
  basis: CameraBasis;
  width: number;
  height: number;
  /** Vertical (long-side) field of view of a portrait photo, which is also the live preview's. */
  photoVfovDeg: number;
  opacity?: number;
  /**
   * Dark-reveal mode: everything is black except a live-camera window (this rounded rectangle,
   * centred on cx/cy); captured photos fill in the black as they are taken.
   */
  reveal?: { cx: number; cy: number; w: number; h: number; corner: number } | null;
}

/** Portrait photo's vertical field of view from the EXIF 35mm-equivalent focal length (4:3 sensor). */
export function photoVfovFromFocal35(focal35mm: number | undefined, fallbackDeg: number): number {
  if (!focal35mm || !Number.isFinite(focal35mm) || focal35mm < 8 || focal35mm > 200) return fallbackDeg;
  // 35mm-equivalent is defined on the 43.27 mm diagonal; a 4:3 frame's long side is 4/5 of it.
  const halfLong = (43.27 * 0.8) / 2;
  return (2 * Math.atan(halfLong / focal35mm) * 180) / Math.PI;
}

const dotv = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;

export function CaptureMosaic({
  tiles,
  basis,
  width,
  height,
  photoVfovDeg,
  opacity: opacityProp,
  reveal = null,
}: CaptureMosaicProps) {
  // Over the live camera tiles stay see-through; on the black reveal canvas they are the image.
  const opacity = opacityProp ?? (reveal ? 1 : 0.82);
  const blackPaint = useMemo(() => {
    const p = Skia.Paint();
    p.setColor(Skia.Color('#000000'));
    return p;
  }, []);
  const recorder = useMemo(() => Skia.PictureRecorder(), []);
  const paint = useMemo(() => {
    const p = Skia.Paint();
    p.setAntiAlias(true);
    return p;
  }, []);
  const borderPaint = useMemo(() => {
    const p = Skia.Paint();
    p.setAntiAlias(true);
    p.setStyle(PaintStyle.Stroke);
    p.setStrokeWidth(2.5);
    p.setColor(Skia.Color('rgba(255,255,255,0.55)'));
    return p;
  }, []);

  const picture = useMemo(() => {
    const canvas = recorder.beginRecording(Skia.XYWHRect(0, 0, width, height));
    paint.setAlphaf(opacity);
    if (reveal) {
      // Everything outside the live window: black, then the captured photos on top.
      const hole = Skia.PathBuilder.Make()
        .addRRect(
          Skia.RRectXY(
            Skia.XYWHRect(reveal.cx - reveal.w / 2, reveal.cy - reveal.h / 2, reveal.w, reveal.h),
            reveal.corner,
            reveal.corner
          )
        )
        .detach();
      canvas.save();
      canvas.clipPath(hole, ClipOp.Difference, true);
      canvas.drawRect(Skia.XYWHRect(0, 0, width, height), blackPaint);
    }
    const cx = width * 0.5;
    const cy = height * 0.5;
    const tanV = Math.tan((photoVfovDeg * Math.PI) / 360);
    const { right: Rr, up: Ru, forward: Rf } = basis;

    for (const tile of tiles) {
      const iw = tile.image.width();
      const ih = tile.image.height();
      if (iw <= 0 || ih <= 0) continue;
      const tanH = tanV * (iw / ih);
      // The preview is the photo scaled to COVER the screen (sides cropped on a tall phone), so
      // the screen focal length is whichever axis fills.
      const fx = Math.max(cx / tanH, cy / tanV);
      // R[i][j] = current axis i · capture axis j  (i: right, up, forward; j: right_c, up_c, forward_c)
      const cap = [tile.right, tile.up, tile.forward];
      const cur = [Rr, Ru, Rf];
      const R = cur.map((ci) => cap.map((cj) => dotv(ci, cj)));
      // A: tile pixel (u, v, 1) -> capture normalized (a, b, 1), b pointing up
      const ax = (2 * tanH) / iw;
      const by = (-2 * tanV) / ih;
      // M = R · A  (3×3)
      const M = R.map((row) => [row[0] * ax, row[1] * by, row[0] * -tanH + row[1] * tanV + row[2]]);
      // H = K · M with K = [[fx,0,cx],[0,-fx,cy],[0,0,1]]
      const H = [
        fx * M[0][0] + cx * M[2][0], fx * M[0][1] + cx * M[2][1], fx * M[0][2] + cx * M[2][2],
        -fx * M[1][0] + cy * M[2][0], -fx * M[1][1] + cy * M[2][1], -fx * M[1][2] + cy * M[2][2],
        M[2][0], M[2][1], M[2][2],
      ];
      if (!H.every(Number.isFinite)) continue;
      const depth = (u: number, v: number) => M[2][0] * u + M[2][1] * v + M[2][2];

      const corners = [depth(0, 0), depth(iw, 0), depth(0, ih), depth(iw, ih)];
      if (corners.every((z) => z <= MIN_DEPTH)) continue; // entirely behind the camera

      canvas.save();
      canvas.concat(Skia.Matrix(H)); // row-major 3×3 (SkMatrix::MakeAll order)
      if (corners.every((z) => z > MIN_DEPTH)) {
        canvas.drawImage(tile.image, 0, 0, paint);
        // Outlines help over the live camera; on the black reveal canvas they are just clutter.
        if (!reveal) canvas.drawRect(Skia.XYWHRect(0, 0, iw, ih), borderPaint);
      } else {
        // Partly behind: draw only the cells that are fully in front.
        const cw = iw / GRID;
        const ch = ih / GRID;
        for (let gy = 0; gy < GRID; gy += 1) {
          for (let gx = 0; gx < GRID; gx += 1) {
            const u0 = gx * cw;
            const v0 = gy * ch;
            if (
              depth(u0, v0) > MIN_DEPTH &&
              depth(u0 + cw, v0) > MIN_DEPTH &&
              depth(u0, v0 + ch) > MIN_DEPTH &&
              depth(u0 + cw, v0 + ch) > MIN_DEPTH
            ) {
              const cell = Skia.XYWHRect(u0, v0, cw, ch);
              canvas.drawImageRect(tile.image, cell, cell, paint);
            }
          }
        }
      }
      canvas.restore();
    }
    if (reveal) canvas.restore();
    return recorder.finishRecordingAsPicture();
  }, [basis, blackPaint, borderPaint, height, opacity, paint, photoVfovDeg, recorder, reveal, tiles, width]);

  // Pictures are left to the JS garbage collector: disposing one the renderer may still be drawing
  // would be a native use-after-free.
  if (width <= 0 || height <= 0 || (tiles.length === 0 && !reveal)) return null;
  return (
    <View style={StyleSheet.absoluteFill} pointerEvents="none">
      <Canvas style={StyleSheet.absoluteFill}>
        <Picture picture={picture} />
      </Canvas>
    </View>
  );
}
