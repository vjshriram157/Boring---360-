import { colors } from '../theme';
import { LAB_UI } from '../config/variant';

/**
 * Starting horizontal field of view for a full 360°. 95° on a portrait phone looks very wide
 * (about 133° top to bottom), so the Lab app opens closer in: 55° across is about 95° top to
 * bottom on a 9:19 screen, close to what the phone camera itself shows.
 */
const FULL_SPHERE_INITIAL_HFOV = LAB_UI ? 55 : 95;
/**
 * Self-contained WebGL 360Â° viewer page for the panorama viewer WebView. Kept free of React Native
 * imports so the generated HTML can be exercised in a plain browser.
 */

/**
 * Build a self-contained WebGL 360Â° viewer supporting smooth transitions between
 * Normal Equirectangular Sphere navigation (rectilinear, k=0) and Stereographic
 * Nadir-facing Wide-FOV "Tiny Planet" projection (k=1).
 */
export function buildViewerHtml(
  imageUrl: string,
  width: number | null,
  height: number | null,
  haov?: number,
  vaov?: number,
  loadTimeoutMs = 25000
): string {
  let effHaov = 360;
  let effVaov = 180;
  let minYaw = -180;
  let maxYaw = 180;
  let minPitch = -89.5;
  let maxPitch = 89.5;
  let initialHfov = FULL_SPHERE_INITIAL_HFOV;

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
    loadTimeoutMs,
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
      background: ${colors.canvas};
      touch-action: none;
      -webkit-user-select: none;
      user-select: none;
      display: block;
    }
    #fallback {
      position: fixed;
      inset: 0;
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 14px;
      padding: 28px;
      background: ${colors.canvas};
      color: #F6FAF1;
      font: 14px/1.45 -apple-system, Roboto, sans-serif;
      text-align: center;
    }
    #fallback button {
      padding: 10px 20px;
      border: 0;
      border-radius: 10px;
      background: ${colors.accent};
      color: ${colors.accentInk};
      font-weight: 700;
      font-size: 14px;
    }
  </style>
</head>
<body>
  <canvas id="glCanvas"></canvas>
  <div id="fallback" role="alert">
    <div class="msg">Unable to display this panorama.</div>
    <button id="retryBtn" type="button">Retry</button>
  </div>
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

      // ---- Texture loading: explicit errors + timeout instead of a silent black sphere ----
      var fallbackEl = document.getElementById('fallback');
      var fallbackMsgEl = fallbackEl.querySelector('.msg');
      var loadAttempt = 0;
      var loadSettled = false;
      var loadTimer = null;
      var loopStarted = false;

      function showFallback(message) {
        fallbackMsgEl.textContent = message;
        fallbackEl.style.display = 'flex';
      }

      function hideFallback() {
        fallbackEl.style.display = 'none';
      }

      function failLoad(code, message) {
        if (loadSettled) return;
        loadSettled = true;
        if (loadTimer) clearTimeout(loadTimer);
        state.textureReady = false;
        showFallback(message);
        post({ type: 'error', code: code, message: message });
      }

      function isPow2(n) {
        return n > 0 && (n & (n - 1)) === 0;
      }

      function floorPow2(n) {
        var p = 1;
        while (p * 2 <= n) p *= 2;
        return p;
      }

      function uploadTexture(image) {
        var srcW = image.naturalWidth;
        var srcH = image.naturalHeight;
        if (!srcW || !srcH) {
          throw new Error('The panorama image decoded with zero size.');
        }
        var maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 2048;
        var wrapAround = CFG.haov >= 355;
        var texW = srcW;
        var texH = srcH;
        if (texW > maxTex || texH > maxTex) {
          var ratio = Math.min(maxTex / texW, maxTex / texH);
          texW = Math.max(2, Math.floor(texW * ratio));
          texH = Math.max(2, Math.floor(texH * ratio));
        }
        // WebGL1 only allows REPEAT wrapping (needed across the 360Â° seam) on power-of-two
        // textures. An NPOT texture such as 2560x1280 with REPEAT is "incomplete": it samples
        // pure black and raises no GL error. Resample full spheres to a power-of-two size.
        if (wrapAround && (!isPow2(texW) || !isPow2(texH))) {
          texW = floorPow2(texW);
          texH = floorPow2(texH);
        }
        var sourceEl = image;
        if (texW !== srcW || texH !== srcH) {
          var off = document.createElement('canvas');
          off.width = texW;
          off.height = texH;
          var ctx = off.getContext('2d');
          if (!ctx) throw new Error('Unable to resample the panorama for the GPU.');
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(image, 0, 0, texW, texH);
          sourceEl = off;
        }
        while (gl.getError() !== gl.NO_ERROR) { /* clear stale errors */ }
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapAround ? gl.REPEAT : gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceEl);
        var glErr = gl.getError();
        if (glErr !== gl.NO_ERROR) {
          throw new Error('The GPU rejected the panorama texture (GL error ' + glErr + ').');
        }
        // Mipmaps (power-of-two only in WebGL1): a 4096 texture minified when zoomed out or in
        // tiny-planet mode shimmers with plain LINEAR filtering.
        if (isPow2(texW) && isPow2(texH)) {
          gl.generateMipmap(gl.TEXTURE_2D);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        } else {
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        }
        while (gl.getError() !== gl.NO_ERROR) { /* mipmaps are optional */ }
        return { width: texW, height: texH, sourceWidth: srcW, sourceHeight: srcH, maxTextureSize: maxTex };
      }

      function loadPanorama() {
        loadAttempt += 1;
        var attempt = loadAttempt;
        loadSettled = false;
        hideFallback();
        if (loadTimer) clearTimeout(loadTimer);
        loadTimer = setTimeout(function () {
          if (attempt !== loadAttempt) return;
          failLoad('timeout', 'The panorama took too long to load.');
        }, CFG.loadTimeoutMs);

        var img = new Image();
        if (!/^data:/i.test(CFG.imageUrl)) {
          img.crossOrigin = 'anonymous';
        }
        img.onload = function () {
          if (attempt !== loadAttempt || loadSettled) return;
          try {
            var info = uploadTexture(img);
            loadSettled = true;
            clearTimeout(loadTimer);
            state.textureReady = true;
            renderFrame();
            if (!loopStarted) {
              loopStarted = true;
              requestAnimationFrame(loop);
            }
            post({
              type: 'loaded',
              textureWidth: info.width,
              textureHeight: info.height,
              sourceWidth: info.sourceWidth,
              sourceHeight: info.sourceHeight,
              maxTextureSize: info.maxTextureSize,
            });
          } catch (err) {
            failLoad('texture', err && err.message ? err.message : 'Unable to upload the panorama texture to the GPU.');
          }
        };
        img.onerror = function () {
          if (attempt !== loadAttempt) return;
          failLoad('image', 'The panorama image could not be loaded or decoded.');
        };
        img.src = CFG.imageUrl;
      }

      // Swap in a sharper copy (the full 4K file once it is on the device) without reloading:
      // the view direction and zoom stay; on any failure the current texture is kept.
      window.__upgradeImage = function (dataUri) {
        var img = new Image();
        img.onload = function () {
          try {
            if (!state.textureReady) return;
            var info = uploadTexture(img);
            renderFrame();
            post({ type: 'upgraded', textureWidth: info.width, textureHeight: info.height,
                   sourceWidth: info.sourceWidth, maxTextureSize: info.maxTextureSize });
          } catch (err) {
            post({ type: 'upgradeFailed', message: err && err.message ? err.message : 'upload failed' });
          }
        };
        img.onerror = function () { post({ type: 'upgradeFailed', message: 'decode failed' }); };
        img.src = dataUri;
      };

      window.__retryLoad = function () {
        post({ type: 'retrying' });
        loadPanorama();
      };

      document.getElementById('retryBtn').addEventListener('click', function () {
        window.__retryLoad();
      });

      canvas.addEventListener('webglcontextlost', function (ev) {
        ev.preventDefault();
        state.textureReady = false;
        showFallback('The 3D view was interrupted by the system.');
        post({ type: 'error', code: 'context_lost', message: 'The 3D view was interrupted by the system (WebGL context lost).' });
      }, false);

      loadPanorama();
    })();
  </script>
</body>
</html>`;
}
