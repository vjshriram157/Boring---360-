import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Modal,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { WebView, type WebViewMessageEvent } from 'react-native-webview';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { File, Paths } from 'expo-file-system';
import { Asset, requestPermissionsAsync } from 'expo-media-library';
import * as Sharing from 'expo-sharing';
import { DeviceMotion, type DeviceMotionMeasurement } from 'expo-sensors';
import { savePanoramaToCollection } from '../services/collectionStorage';
import { colors, monoFont, radii } from '../theme';
import type { PanoramaHistoryItem, SavedPanoramaItem } from '../types';

interface PanoramaViewerModalProps {
  visible: boolean;
  item: PanoramaHistoryItem | null;
  isSavedToCollection?: boolean;
  onSavedToCollection?: (saved: SavedPanoramaItem) => void;
  onClose: () => void;
}

function wrapAngleRad(diff: number): number {
  let a = diff;
  while (a > Math.PI) a -= Math.PI * 2;
  while (a < -Math.PI) a += Math.PI * 2;
  return a;
}

/**
 * Build a self-contained WebGL 360° viewer supporting smooth transitions between
 * Normal Equirectangular Sphere navigation (rectilinear, k=0) and Stereographic
 * Nadir-facing Wide-FOV "Tiny Planet" projection (k=1).
 */
function buildViewerHtml(
  imageUrl: string,
  width: number | null,
  height: number | null,
  haov?: number,
  vaov?: number
): string {
  let effHaov = 360;
  let effVaov = 180;
  let minYaw = -180;
  let maxYaw = 180;
  let minPitch = -89.5;
  let maxPitch = 89.5;
  let initialHfov = 95;

  if (typeof haov === 'number' && typeof vaov === 'number' && haov > 0 && vaov > 0) {
    effHaov = Math.max(30, Math.min(360, haov));
    effVaov = Math.max(20, Math.min(180, vaov));
    if (effHaov < 350) {
      minYaw = -effHaov / 2;
      maxYaw = effHaov / 2;
      initialHfov = Math.min(95, Math.max(45, effHaov * 0.72));
    }
    if (effVaov < 178) {
      minPitch = -effVaov / 2;
      maxPitch = effVaov / 2;
    }
  } else if (width && height && width / height > 2.05) {
    effVaov = Math.max(30, Math.min(180, Math.round((360 * height) / width)));
    minPitch = -effVaov / 2;
    maxPitch = effVaov / 2;
  }

  const viewerConfig = JSON.stringify({
    imageUrl,
    haov: effHaov,
    vaov: effVaov,
    minYaw,
    maxYaw,
    minPitch,
    maxPitch,
    initialHfov,
  });

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    html, body, #glCanvas {
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #0A1F15;
      touch-action: none;
      -webkit-user-select: none;
      user-select: none;
      display: block;
    }
  </style>
</head>
<body>
  <canvas id="glCanvas"></canvas>
  <script>
    (function () {
      var CFG = ${viewerConfig};
      var post = function (payload) {
        if (window.ReactNativeWebView && window.ReactNativeWebView.postMessage) {
          window.ReactNativeWebView.postMessage(JSON.stringify(payload));
        }
      };

      var canvas = document.getElementById('glCanvas');
      var gl = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: false })
        || canvas.getContext('experimental-webgl', { antialias: true, alpha: false });

      if (!gl) {
        post({ type: 'error', message: 'WebGL is unavailable in this WebView.' });
        return;
      }

      var vsSource = [
        'attribute vec2 aPos;',
        'varying vec2 vUv;',
        'void main() {',
        '  vUv = aPos;',
        '  gl_Position = vec4(aPos, 0.0, 1.0);',
        '}'
      ].join('\\n');

      var fsSource = [
        'precision highp float;',
        'varying vec2 vUv;',
        'uniform sampler2D uTex;',
        'uniform float uAspect;',
        'uniform float uYaw;',
        'uniform float uPitch;',
        'uniform float uHfov;',
        'uniform float uStereo;',
        'uniform float uHaovRad;',
        'uniform float uVaovRad;',
        '',
        'const float PI = 3.14159265358979323846;',
        '',
        'void main() {',
        '  float k = clamp(uStereo, 0.0, 1.0);',
        '  float halfAngle = uHfov / (2.0 * (1.0 + k));',
        '  float scale = tan(halfAngle);',
        '  float px = vUv.x * scale;',
        '  float py = (vUv.y * scale) / max(0.25, uAspect);',
        '  float s2 = px * px + py * py;',
        '',
        '  // Generalized perspective (k=0) to stereographic (k=1) inverse projection on unit sphere',
        '  float disc = 1.0 + (1.0 - k * k) * s2;',
        '  float t = (k + sqrt(max(0.0, disc))) / (s2 + 1.0);',
        '  vec3 dCam = normalize(vec3(t * px, t * py, t - k));',
        '',
        '  // Rotate camera ray by pitch (around X) then yaw (around Y)',
        '  float cp = cos(uPitch);',
        '  float sp = sin(uPitch);',
        '  vec3 dPitch = vec3(dCam.x, dCam.y * cp + dCam.z * sp, -dCam.y * sp + dCam.z * cp);',
        '',
        '  float cy = cos(uYaw);',
        '  float sy = sin(uYaw);',
        '  vec3 dWorld = vec3(dPitch.x * cy + dPitch.z * sy, dPitch.y, -dPitch.x * sy + dPitch.z * cy);',
        '',
        '  float lon = atan(dWorld.x, dWorld.z);',
        '  float lat = asin(clamp(dWorld.y, -1.0, 1.0));',
        '',
        '  float u = 0.5 + (lon / uHaovRad);',
        '  float v = 0.5 - (lat / uVaovRad);',
        '',
        '  if (uHaovRad < 6.20 && (u < 0.0 || u > 1.0)) {',
        '    gl_FragColor = vec4(0.023, 0.027, 0.035, 1.0);',
        '    return;',
        '  }',
        '  if (uVaovRad < 3.12 && (v < 0.0 || v > 1.0)) {',
        '    gl_FragColor = vec4(0.023, 0.027, 0.035, 1.0);',
        '    return;',
        '  }',
        '',
        '  u = fract(u);',
        '  v = clamp(v, 0.001, 0.999);',
        '  gl_FragColor = texture2D(uTex, vec2(u, v));',
        '}'
      ].join('\\n');

      function compileShader(type, src) {
        var shader = gl.createShader(type);
        gl.shaderSource(shader, src);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
          throw new Error(gl.getShaderInfoLog(shader) || 'Shader compile error');
        }
        return shader;
      }

      var program;
      try {
        var vs = compileShader(gl.VERTEX_SHADER, vsSource);
        var fs = compileShader(gl.FRAGMENT_SHADER, fsSource);
        program = gl.createProgram();
        gl.attachShader(program, vs);
        gl.attachShader(program, fs);
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
          throw new Error(gl.getProgramInfoLog(program) || 'Program link error');
        }
      } catch (e) {
        post({ type: 'error', message: e && e.message ? e.message : 'Failed to initialize WebGL shader.' });
        return;
      }

      gl.useProgram(program);
      var quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      var aPosLoc = gl.getAttribLocation(program, 'aPos');
      gl.enableVertexAttribArray(aPosLoc);
      gl.vertexAttribPointer(aPosLoc, 2, gl.FLOAT, false, 0, 0);

      var uTexLoc = gl.getUniformLocation(program, 'uTex');
      var uAspectLoc = gl.getUniformLocation(program, 'uAspect');
      var uYawLoc = gl.getUniformLocation(program, 'uYaw');
      var uPitchLoc = gl.getUniformLocation(program, 'uPitch');
      var uHfovLoc = gl.getUniformLocation(program, 'uHfov');
      var uStereoLoc = gl.getUniformLocation(program, 'uStereo');
      var uHaovLoc = gl.getUniformLocation(program, 'uHaovRad');
      var uVaovLoc = gl.getUniformLocation(program, 'uVaovRad');

      var tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, CFG.haov >= 355 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

      var DEG2RAD = Math.PI / 180;
      var state = {
        yaw: 0,
        pitch: 0,
        hfov: CFG.initialHfov,
        stereo: 0,
        tinyPlanet: false,
        autoRotate: false,
        velYaw: 0,
        velPitch: 0,
        textureReady: false,
      };

      var anim = null;

      function clampYaw(y) {
        if (CFG.haov < 350) {
          return Math.max(CFG.minYaw, Math.min(CFG.maxYaw, y));
        }
        return ((y + 180) % 360 + 360) % 360 - 180;
      }

      function clampPitch(p) {
        if (state.tinyPlanet || (anim && anim.toStereo > 0.5) || state.stereo > 0.15) {
          return Math.max(-90, Math.min(90, p));
        }
        return Math.max(CFG.minPitch, Math.min(CFG.maxPitch, p));
      }

      function clampHfov(f) {
        var isPlanetView = state.tinyPlanet || state.stereo > 0.35 || (anim && anim.toStereo > 0.5);
        var minF = isPlanetView ? 120 : 35;
        var maxF = isPlanetView ? 315 : 125;
        return Math.max(minF, Math.min(maxF, f));
      }

      function easeInOutCubic(t) {
        return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      }

      function resizeCanvas() {
        var dpr = Math.min(window.devicePixelRatio || 1, 2);
        var w = Math.max(1, Math.floor(window.innerWidth * dpr));
        var h = Math.max(1, Math.floor(window.innerHeight * dpr));
        if (canvas.width !== w || canvas.height !== h) {
          canvas.width = w;
          canvas.height = h;
          gl.viewport(0, 0, w, h);
        }
      }

      function renderFrame() {
        if (!state.textureReady) return;
        resizeCanvas();
        gl.useProgram(program);
        gl.uniform1i(uTexLoc, 0);
        gl.uniform1f(uAspectLoc, canvas.width / Math.max(1, canvas.height));
        gl.uniform1f(uYawLoc, state.yaw * DEG2RAD);
        gl.uniform1f(uPitchLoc, state.pitch * DEG2RAD);
        gl.uniform1f(uHfovLoc, state.hfov * DEG2RAD);
        gl.uniform1f(uStereoLoc, state.stereo);
        gl.uniform1f(uHaovLoc, CFG.haov * DEG2RAD);
        gl.uniform1f(uVaovLoc, CFG.vaov * DEG2RAD);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      var lastTickMs = performance.now();
      function loop(nowMs) {
        var dt = Math.min(0.05, Math.max(0.001, (nowMs - lastTickMs) / 1000));
        lastTickMs = nowMs;

        if (anim) {
          var elapsed = nowMs - anim.startMs;
          var rawT = Math.min(1, elapsed / anim.durationMs);
          var e = easeInOutCubic(rawT);
          state.yaw = anim.fromYaw + anim.deltaYaw * e;
          state.pitch = anim.fromPitch + (anim.toPitch - anim.fromPitch) * e;
          state.hfov = anim.fromHfov + (anim.toHfov - anim.fromHfov) * e;
          state.stereo = anim.fromStereo + (anim.toStereo - anim.fromStereo) * e;
          if (rawT >= 1) {
            state.yaw = clampYaw(anim.fromYaw + anim.deltaYaw);
            state.pitch = anim.toPitch;
            state.hfov = anim.toHfov;
            state.stereo = anim.toStereo;
            anim = null;
          }
        } else {
          if (state.autoRotate && !touchState.dragging) {
            state.yaw = clampYaw(state.yaw + dt * 10.0);
          }
          if (!touchState.dragging && (Math.abs(state.velYaw) > 0.01 || Math.abs(state.velPitch) > 0.01)) {
            state.yaw = clampYaw(state.yaw + state.velYaw * dt);
            state.pitch = clampPitch(state.pitch + state.velPitch * dt);
            var damping = Math.exp(-6.5 * dt);
            state.velYaw *= damping;
            state.velPitch *= damping;
          }
        }

        renderFrame();
        requestAnimationFrame(loop);
      }

      var touchState = {
        dragging: false,
        pinching: false,
        lastX: 0,
        lastY: 0,
        lastMoveMs: 0,
        pinchStartDist: 0,
        pinchStartHfov: 95,
      };

      function getTouchDist(t1, t2) {
        var dx = t1.clientX - t2.clientX;
        var dy = t1.clientY - t2.clientY;
        return Math.sqrt(dx * dx + dy * dy);
      }

      canvas.addEventListener('touchstart', function (ev) {
        anim = null;
        if (ev.touches.length === 1) {
          touchState.dragging = true;
          touchState.pinching = false;
          touchState.lastX = ev.touches[0].clientX;
          touchState.lastY = ev.touches[0].clientY;
          touchState.lastMoveMs = performance.now();
          state.velYaw = 0;
          state.velPitch = 0;
        } else if (ev.touches.length >= 2) {
          touchState.dragging = false;
          touchState.pinching = true;
          touchState.pinchStartDist = getTouchDist(ev.touches[0], ev.touches[1]);
          touchState.pinchStartHfov = state.hfov;
        }
      }, { passive: false });

      canvas.addEventListener('touchmove', function (ev) {
        ev.preventDefault();
        if (ev.touches.length === 1 && touchState.dragging) {
          var now = performance.now();
          var dt = Math.max(0.004, (now - touchState.lastMoveMs) / 1000);
          var dx = ev.touches[0].clientX - touchState.lastX;
          var dy = ev.touches[0].clientY - touchState.lastY;
          touchState.lastX = ev.touches[0].clientX;
          touchState.lastY = ev.touches[0].clientY;
          touchState.lastMoveMs = now;

          var sens = (state.tinyPlanet ? 115 : state.hfov) / Math.max(320, window.innerWidth);
          var dYaw = -dx * sens;
          var dPitch = state.tinyPlanet ? dy * sens * 0.55 : dy * sens;
          state.yaw = clampYaw(state.yaw + dYaw);
          state.pitch = clampPitch(state.pitch + dPitch);
          state.velYaw = dYaw / dt;
          state.velPitch = dPitch / dt;
        } else if (ev.touches.length >= 2 && touchState.pinching) {
          var dist = getTouchDist(ev.touches[0], ev.touches[1]);
          if (touchState.pinchStartDist > 8) {
            var ratio = touchState.pinchStartDist / Math.max(8, dist);
            state.hfov = clampHfov(touchState.pinchStartHfov * ratio);
          }
        }
      }, { passive: false });

      canvas.addEventListener('touchend', function (ev) {
        if (ev.touches.length === 0) {
          touchState.dragging = false;
          touchState.pinching = false;
        } else if (ev.touches.length === 1) {
          touchState.pinching = false;
          touchState.dragging = true;
          touchState.lastX = ev.touches[0].clientX;
          touchState.lastY = ev.touches[0].clientY;
        }
      });

      var mouseDragging = false;
      canvas.addEventListener('mousedown', function (ev) {
        anim = null;
        mouseDragging = true;
        touchState.dragging = true;
        touchState.lastX = ev.clientX;
        touchState.lastY = ev.clientY;
        state.velYaw = 0;
        state.velPitch = 0;
      });
      window.addEventListener('mousemove', function (ev) {
        if (!mouseDragging) return;
        var dx = ev.clientX - touchState.lastX;
        var dy = ev.clientY - touchState.lastY;
        touchState.lastX = ev.clientX;
        touchState.lastY = ev.clientY;
        var sens = (state.tinyPlanet ? 115 : state.hfov) / Math.max(320, window.innerWidth);
        state.yaw = clampYaw(state.yaw - dx * sens);
        state.pitch = clampPitch(state.pitch + dy * sens);
      });
      window.addEventListener('mouseup', function () {
        mouseDragging = false;
        touchState.dragging = false;
      });
      canvas.addEventListener('wheel', function (ev) {
        ev.preventDefault();
        state.hfov = clampHfov(state.hfov + ev.deltaY * 0.08);
      }, { passive: false });

      function animateTo(targetPitch, targetHfov, targetStereo, durationMs, targetYaw) {
        state.velYaw = 0;
        state.velPitch = 0;
        var nextYaw = typeof targetYaw === 'number' ? targetYaw : state.yaw;
        var deltaYaw = ((nextYaw - state.yaw + 180) % 360 + 360) % 360 - 180;
        anim = {
          startMs: performance.now(),
          durationMs: durationMs || 700,
          fromYaw: state.yaw,
          deltaYaw: deltaYaw,
          fromPitch: state.pitch,
          toPitch: targetPitch,
          fromHfov: state.hfov,
          toHfov: targetHfov,
          fromStereo: state.stereo,
          toStereo: targetStereo,
        };
      }

      window.__setTinyPlanet = function (enabled) {
        state.tinyPlanet = Boolean(enabled);
        if (state.tinyPlanet) {
          // Smoothly transition into stereographic nadir-facing wide-FOV Little Planet projection
          animateTo(-90, 275, 1.0, 720);
        } else {
          // Smoothly animate back to normal equirectangular sphere navigation
          animateTo(0, CFG.initialHfov, 0.0, 720);
        }
      };

      window.__resetView = function () {
        if (state.tinyPlanet) {
          animateTo(-90, 275, 1.0, 480, 0);
        } else {
          animateTo(0, CFG.initialHfov, 0.0, 480, 0);
        }
      };

      window.__setAutoRotate = function (enabled) {
        state.autoRotate = Boolean(enabled);
      };

      window.__applyNativeGyroDelta = function (dYaw, dPitch) {
        anim = null;
        state.yaw = clampYaw(state.yaw + dYaw);
        if (!state.tinyPlanet) {
          state.pitch = clampPitch(state.pitch + dPitch);
        }
      };

      var gyroListener = null;
      var lastAlpha = null;
      var lastBeta = null;
      window.__setGyro = function (enabled) {
        if (gyroListener) {
          window.removeEventListener('deviceorientation', gyroListener);
          gyroListener = null;
        }
        lastAlpha = null;
        lastBeta = null;
        if (!enabled) {
          post({ type: 'gyroState', active: false, mode: 'off' });
          return;
        }
        // Let React Native DeviceMotion drive smooth 30Hz native gyro deltas across Android/iOS
        post({ type: 'needNativeGyro' });
      };

      var img = new Image();
      if (!/^data:/i.test(CFG.imageUrl)) {
        img.crossOrigin = 'anonymous';
      }
      img.onload = function () {
        try {
          var maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
          var sourceEl = img;
          if (img.naturalWidth > maxTex || img.naturalHeight > maxTex) {
            var ratio = Math.min(maxTex / img.naturalWidth, maxTex / img.naturalHeight);
            var off = document.createElement('canvas');
            off.width = Math.max(2, Math.floor(img.naturalWidth * ratio));
            off.height = Math.max(2, Math.floor(img.naturalHeight * ratio));
            var ctx = off.getContext('2d');
            ctx.drawImage(img, 0, 0, off.width, off.height);
            sourceEl = off;
          }
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceEl);
          state.textureReady = true;
          renderFrame();
          requestAnimationFrame(loop);
          post({ type: 'loaded' });
        } catch (err) {
          post({
            type: 'error',
            message: err && err.message ? err.message : 'Unable to upload panorama texture to GPU.',
          });
        }
      };
      img.onerror = function () {
        post({ type: 'error', message: 'Could not load panorama texture from studio server.' });
      };
      img.src = CFG.imageUrl;
    })();
  </script>
</body>
</html>`;
}

export function PanoramaViewerModal({
  visible,
  item,
  isSavedToCollection = false,
  onSavedToCollection,
  onClose,
}: PanoramaViewerModalProps) {
  const insets = useSafeAreaInsets();
  const webViewRef = useRef<WebView<object>>(null);
  const localCacheRef = useRef<Map<string, string>>(new Map());
  const nativeGyroSubRef = useRef<{ remove: () => void } | null>(null);
  const prevRotRef = useRef<{ alpha: number; beta: number } | null>(null);

  const [resolvedImageUrl, setResolvedImageUrl] = useState<string | null>(null);
  const [viewerLoading, setViewerLoading] = useState(true);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [gyroActive, setGyroActive] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);
  const [tinyPlanetMode, setTinyPlanetMode] = useState(false);
  const [savingToGallery, setSavingToGallery] = useState(false);
  const [savedSuccess, setSavedSuccess] = useState(false);
  const [sharingFile, setSharingFile] = useState(false);

  const stopNativeGyro = useCallback(() => {
    if (nativeGyroSubRef.current) {
      nativeGyroSubRef.current.remove();
      nativeGyroSubRef.current = null;
    }
    prevRotRef.current = null;
  }, []);

  const startNativeGyro = useCallback(async () => {
    stopNativeGyro();
    try {
      const available = await DeviceMotion.isAvailableAsync();
      if (!available) {
        setGyroActive(false);
        Alert.alert('Motion Unavailable', 'Motion sensors are not available on this device.');
        return;
      }

      DeviceMotion.setUpdateInterval(33);
      nativeGyroSubRef.current = DeviceMotion.addListener((data: DeviceMotionMeasurement) => {
        if (!data.rotation) return;
        const { alpha, beta } = data.rotation;
        if (prevRotRef.current === null) {
          prevRotRef.current = { alpha, beta };
          return;
        }

        const dAlpha = wrapAngleRad(alpha - prevRotRef.current.alpha);
        const dBeta = wrapAngleRad(beta - prevRotRef.current.beta);
        prevRotRef.current = { alpha, beta };

        const RAD_TO_DEG = 180 / Math.PI;
        const dYaw = -dAlpha * RAD_TO_DEG;
        const dPitch = dBeta * RAD_TO_DEG;

        if (Math.abs(dYaw) > 0.02 || Math.abs(dPitch) > 0.02) {
          webViewRef.current?.injectJavaScript(
            `window.__applyNativeGyroDelta && window.__applyNativeGyroDelta(${dYaw.toFixed(3)}, ${dPitch.toFixed(3)}); true;`
          );
        }
      });
      setGyroActive(true);
    } catch {
      setGyroActive(false);
      Alert.alert('Motion Sensor Error', 'Unable to start device motion sensor.');
    }
  }, [stopNativeGyro]);

  useEffect(() => {
    if (!visible) {
      stopNativeGyro();
      setGyroActive(false);
      setAutoRotate(false);
      setTinyPlanetMode(false);
      setSavedSuccess(false);
      setResolvedImageUrl(null);
      return;
    }
    setViewerLoading(true);
    setViewerError(null);
    setGyroActive(false);
    setAutoRotate(false);
    setTinyPlanetMode(false);
    setSavedSuccess(Boolean(isSavedToCollection));
  }, [visible, item?.job_id, isSavedToCollection, stopNativeGyro]);

  useEffect(() => {
    let active = true;
    if (!visible || !item) {
      setResolvedImageUrl(null);
      return;
    }

    if (item.fullImageUrl.startsWith('file://')) {
      setResolvedImageUrl(null);
      const localFile = new File(item.fullImageUrl);
      if (!localFile.exists) {
        setViewerLoading(false);
        setViewerError('Saved panorama file could not be found on this device.');
        return;
      }
      localFile
        .base64()
        .then((b64) => {
          if (!active) return;
          setResolvedImageUrl(`data:image/jpeg;base64,${b64}`);
        })
        .catch(() => {
          if (!active) return;
          setViewerLoading(false);
          setViewerError('Unable to read saved panorama from device storage.');
        });
    } else {
      const separator = item.fullImageUrl.includes('?') ? '&' : '?';
      setResolvedImageUrl(`${item.fullImageUrl}${separator}t=${item.createdAt}`);
    }

    return () => {
      active = false;
    };
  }, [visible, item]);

  useEffect(() => {
    return () => stopNativeGyro();
  }, [stopNativeGyro]);

  const html = useMemo(() => {
    if (!item || !resolvedImageUrl) return '';
    return buildViewerHtml(resolvedImageUrl, item.width, item.height, item.haov, item.vaov);
  }, [item, resolvedImageUrl]);

  const handleWebViewMessage = (event: WebViewMessageEvent) => {
    try {
      const msg = JSON.parse(event.nativeEvent.data) as {
        type: string;
        message?: string;
        active?: boolean;
      };
      if (msg.type === 'loaded') {
        setViewerLoading(false);
        setViewerError(null);
      } else if (msg.type === 'error') {
        setViewerLoading(false);
        setViewerError(msg.message || 'Unable to load panorama in 360° viewer.');
      } else if (msg.type === 'needNativeGyro') {
        startNativeGyro();
      } else if (msg.type === 'gyroState') {
        setGyroActive(Boolean(msg.active));
      }
    } catch {
      // Ignore malformed messages
    }
  };

  const handleToggleTinyPlanet = () => {
    const next = !tinyPlanetMode;
    setTinyPlanetMode(next);
    webViewRef.current?.injectJavaScript(
      `window.__setTinyPlanet && window.__setTinyPlanet(${next ? 'true' : 'false'}); true;`
    );
  };

  const handleToggleGyro = () => {
    const next = !gyroActive;
    if (!next) {
      stopNativeGyro();
      setGyroActive(false);
      webViewRef.current?.injectJavaScript('window.__setGyro && window.__setGyro(false); true;');
    } else {
      setGyroActive(true);
      webViewRef.current?.injectJavaScript('window.__setGyro && window.__setGyro(true); true;');
    }
  };

  const handleToggleAutoRotate = () => {
    const next = !autoRotate;
    setAutoRotate(next);
    webViewRef.current?.injectJavaScript(
      `window.__setAutoRotate && window.__setAutoRotate(${next ? 'true' : 'false'}); true;`
    );
  };

  const handleResetView = () => {
    webViewRef.current?.injectJavaScript('window.__resetView && window.__resetView(); true;');
  };

  const ensureLocalJpeg = async (): Promise<string> => {
    if (!item) throw new Error('No panorama selected.');
    if (item.fullImageUrl.startsWith('file://')) {
      const savedFile = new File(item.fullImageUrl);
      if (savedFile.exists) {
        return item.fullImageUrl;
      }
      throw new Error('Saved panorama file is missing from device storage.');
    }

    const cached = localCacheRef.current.get(item.fullImageUrl);
    if (cached) {
      const existing = new File(cached);
      if (existing.exists) {
        return cached;
      }
    }

    const safeName = item.filename || `pano_${item.job_id}.jpg`;
    const targetFile = new File(Paths.cache, safeName);
    const downloaded = await File.downloadFileAsync(item.fullImageUrl, targetFile, {
      idempotent: true,
    });
    localCacheRef.current.set(item.fullImageUrl, downloaded.uri);
    return downloaded.uri;
  };

  const isSaved = savedSuccess || Boolean(isSavedToCollection);

  const handleSaveToGallery = async () => {
    if (!item || savingToGallery || isSaved) return;
    setSavingToGallery(true);
    try {
      const permission = await requestPermissionsAsync(true, ['photo']);
      if (!permission.granted) {
        Alert.alert(
          'Permission Required',
          'Grant photo library permission to save the stitched 360° JPEG to your device.'
        );
        return;
      }

      const localUri = await ensureLocalJpeg();
      await Asset.create(localUri);
      const savedEntry = await savePanoramaToCollection(item, localUri);
      setSavedSuccess(true);
      onSavedToCollection?.(savedEntry);
      Alert.alert(
        'Saved to Gallery',
        `${item.filename} has been saved to your Photos and added to your Boring360 Collection.`
      );
    } catch (err) {
      Alert.alert(
        'Save Failed',
        err instanceof Error ? err.message : 'Unable to save panorama to gallery.'
      );
    } finally {
      setSavingToGallery(false);
    }
  };

  const handleShare = async () => {
    if (!item || sharingFile) return;
    setSharingFile(true);
    try {
      const isAvailable = await Sharing.isAvailableAsync();
      if (!isAvailable) {
        Alert.alert('Sharing Unavailable', 'Native file sharing is not supported on this device.');
        return;
      }

      const localUri = await ensureLocalJpeg();
      await Sharing.shareAsync(localUri, {
        mimeType: 'image/jpeg',
        dialogTitle: `Share ${item.filename}`,
        UTI: 'public.jpeg',
      });
    } catch (err) {
      Alert.alert(
        'Share Failed',
        err instanceof Error ? err.message : 'Unable to share 360° panorama.'
      );
    } finally {
      setSharingFile(false);
    }
  };

  if (!item) return null;

  const isHugin = item.engine === 'hugin';

  return (
    <Modal
      visible={visible}
      animationType="fade"
      presentationStyle="fullScreen"
      statusBarTranslucent
      onRequestClose={onClose}
    >
      <View style={styles.container}>
        {html ? (
          <WebView<object>
            ref={webViewRef}
            source={{ html, baseUrl: 'https://localhost/' }}
            style={styles.webview}
            originWhitelist={['*']}
            javaScriptEnabled
            domStorageEnabled
            allowFileAccess
            mixedContentMode="always"
            bounces={false}
            scrollEnabled={false}
            overScrollMode="never"
            onMessage={handleWebViewMessage}
            onError={() => {
              setViewerLoading(false);
              setViewerError('WebView failed to initialize 360° viewer.');
            }}
          />
        ) : (
          <View style={styles.webview} />
        )}

        {viewerLoading ? (
          <View style={styles.centerOverlay} pointerEvents="none">
            <ActivityIndicator size="large" color={colors.accent} />
            <Text style={styles.loadingText}>Loading 360° Panorama…</Text>
          </View>
        ) : null}

        {viewerError ? (
          <View style={styles.centerOverlay}>
            <Ionicons name="warning-outline" size={32} color={colors.danger} />
            <Text style={styles.errorTitle}>360° Render Error</Text>
            <Text style={styles.errorCopy}>{viewerError}</Text>
            <Pressable onPress={onClose} style={styles.errorBtn}>
              <Text style={styles.errorBtnText}>Back to Studio</Text>
            </Pressable>
          </View>
        ) : null}

        {/* Floating Top HUD */}
        <View
          style={[styles.topHud, { paddingTop: Math.max(insets.top, 12) + 6 }]}
          pointerEvents="box-none"
        >
          <Pressable
            onPress={onClose}
            style={styles.hudIconBtn}
            accessibilityLabel="Close 360 viewer"
          >
            <Ionicons name="arrow-back" size={20} color={colors.textPrimary} />
          </Pressable>

          <View style={styles.telemetryCluster}>
            <View style={styles.badge}>
              <View style={[styles.badgeDot, { backgroundColor: isHugin ? colors.ok : colors.warn }]} />
              <Text style={styles.badgeText}>
                {item.ai_quality !== '2k'
                  ? '4K 360°'
                  : item.width && item.width < 2560
                    ? '2K 360°'
                    : '2.5K 360°'}
              </Text>
            </View>

            {item.width && item.height ? (
              <View style={styles.badge}>
                <Text style={styles.badgeMono}>
                  {item.width}×{item.height}
                </Text>
              </View>
            ) : null}
          </View>

          <View style={styles.hudRightControls}>
            <Pressable
              onPress={handleToggleGyro}
              style={[styles.hudPillBtn, gyroActive && styles.hudPillActive]}
              accessibilityLabel="Toggle motion look-around"
              accessibilityState={{ selected: gyroActive }}
            >
              <Ionicons
                name="compass-outline"
                size={17}
                color={gyroActive ? colors.accentInk : colors.textPrimary}
              />
              <Text style={[styles.hudPillText, gyroActive && styles.hudPillTextActive]}>
                Motion
              </Text>
            </Pressable>

            <Pressable
              onPress={handleToggleAutoRotate}
              style={[styles.hudIconBtn, autoRotate && styles.hudIconBtnActive]}
              accessibilityLabel="Toggle auto-rotate"
              accessibilityState={{ selected: autoRotate }}
            >
              <Ionicons
                name={autoRotate ? 'pause' : 'play'}
                size={16}
                color={autoRotate ? colors.accentInk : colors.textPrimary}
              />
            </Pressable>

            <Pressable
              onPress={handleResetView}
              style={styles.hudIconBtn}
              accessibilityLabel="Reset 360 view"
            >
              <Ionicons name="refresh" size={17} color={colors.textPrimary} />
            </Pressable>
          </View>
        </View>

        {/* Floating Bottom Projection Mode & Export Bar */}
        <View
          style={[styles.bottomHud, { paddingBottom: Math.max(insets.bottom, 14) + 6 }]}
          pointerEvents="box-none"
        >
          <View style={styles.projectionRow}>
            <Pressable
              onPress={handleToggleTinyPlanet}
              style={[styles.planetToggleBtn, tinyPlanetMode && styles.planetToggleBtnActive]}
              accessibilityLabel={
                tinyPlanetMode ? 'Switch to Normal 360 sphere view' : 'Switch to Tiny Planet projection'
              }
              accessibilityState={{ selected: tinyPlanetMode }}
            >
              <Ionicons
                name={tinyPlanetMode ? 'globe-outline' : 'planet-outline'}
                size={17}
                color={tinyPlanetMode ? colors.accentInk : colors.textPrimary}
              />
              <Text
                style={[
                  styles.planetToggleText,
                  tinyPlanetMode && styles.planetToggleTextActive,
                ]}
              >
                {tinyPlanetMode ? 'Normal 360°' : 'Tiny Planet'}
              </Text>
            </Pressable>
          </View>

          <View style={styles.exportRow}>
            <Pressable
              onPress={handleSaveToGallery}
              disabled={savingToGallery || isSaved}
              style={[styles.saveBtn, isSaved && styles.saveBtnDone]}
            >
              {savingToGallery ? (
                <ActivityIndicator size="small" color={colors.accentInk} />
              ) : (
                <Ionicons
                  name={isSaved ? 'checkmark-circle' : 'download-outline'}
                  size={18}
                  color={colors.accentInk}
                />
              )}
              <Text style={styles.saveBtnText}>
                {savingToGallery ? 'Saving…' : isSaved ? 'Saved to Collection ✓' : 'Save to Gallery'}
              </Text>
            </Pressable>

            <Pressable
              onPress={handleShare}
              disabled={sharingFile}
              style={styles.shareBtn}
            >
              {sharingFile ? (
                <ActivityIndicator size="small" color={colors.textPrimary} />
              ) : (
                <Ionicons name="share-outline" size={18} color={colors.textPrimary} />
              )}
              <Text style={styles.shareBtnText}>{sharingFile ? 'Preparing…' : 'Share'}</Text>
            </Pressable>
          </View>
        </View>
      </View>
    </Modal>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  webview: {
    flex: 1,
    backgroundColor: colors.canvas,
  },
  centerOverlay: {
    ...StyleSheet.absoluteFill,
    backgroundColor: colors.overlay,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 28,
    gap: 12,
  },
  loadingText: {
    color: colors.textSecondary,
    fontSize: 14,
    fontWeight: '500',
  },
  errorTitle: {
    color: colors.textPrimary,
    fontSize: 17,
    fontWeight: '700',
  },
  errorCopy: {
    color: colors.textSecondary,
    fontSize: 13.5,
    textAlign: 'center',
    lineHeight: 20,
  },
  errorBtn: {
    marginTop: 6,
    paddingHorizontal: 18,
    paddingVertical: 11,
    borderRadius: radii.md,
    backgroundColor: colors.accent,
  },
  errorBtnText: {
    color: colors.accentInk,
    fontSize: 14,
    fontWeight: '700',
  },
  topHud: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 14,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  hudIconBtn: {
    width: 38,
    height: 38,
    borderRadius: 19,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    alignItems: 'center',
    justifyContent: 'center',
  },
  hudIconBtnActive: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  telemetryCluster: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    overflow: 'hidden',
  },
  badge: {
    height: 30,
    paddingHorizontal: 10,
    borderRadius: radii.pill,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  badgeDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
  },
  badgeText: {
    fontSize: 11.5,
    fontWeight: '600',
    color: colors.textPrimary,
  },
  badgeMono: {
    color: colors.textPrimary,
    fontFamily: monoFont,
    fontSize: 11,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
  hudRightControls: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  hudPillBtn: {
    height: 38,
    paddingHorizontal: 12,
    borderRadius: 19,
    backgroundColor: colors.hudGlass,
    borderWidth: 1,
    borderColor: colors.borderSubtle,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  hudPillActive: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  hudPillText: {
    color: colors.textPrimary,
    fontSize: 12.5,
    fontWeight: '600',
  },
  hudPillTextActive: {
    color: colors.accentInk,
  },
  bottomHud: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    paddingHorizontal: 16,
    gap: 10,
  },
  projectionRow: {
    flexDirection: 'row',
    justifyContent: 'center',
  },
  planetToggleBtn: {
    height: 40,
    paddingHorizontal: 16,
    borderRadius: 20,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 7,
  },
  planetToggleBtnActive: {
    backgroundColor: colors.accent,
    borderColor: colors.accent,
  },
  planetToggleText: {
    color: colors.textPrimary,
    fontSize: 13.5,
    fontWeight: '700',
  },
  planetToggleTextActive: {
    color: colors.accentInk,
  },
  exportRow: {
    flexDirection: 'row',
    gap: 10,
  },
  saveBtn: {
    flex: 1,
    height: 48,
    borderRadius: radii.sm,
    backgroundColor: colors.accent,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  saveBtnDone: {
    backgroundColor: colors.ok,
  },
  saveBtnText: {
    color: colors.accentInk,
    fontSize: 14,
    fontWeight: '700',
  },
  shareBtn: {
    height: 48,
    paddingHorizontal: 18,
    borderRadius: radii.sm,
    backgroundColor: colors.hudGlassStrong,
    borderWidth: 1,
    borderColor: colors.borderStrong,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
  },
  shareBtnText: {
    color: colors.textPrimary,
    fontSize: 14.5,
    fontWeight: '600',
  },
});
