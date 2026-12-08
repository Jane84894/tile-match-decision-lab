import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);
const BRIDGE_SCRIPT = fileURLToPath(new URL('./macos_bridge.py', import.meta.url));
const BRIDGE_TIMEOUT_MS = 10_000;
const CAPTURE_TIMEOUT_MS = 10_000;
const MAX_KEPT_FRAMES = 2;

const WECHAT_OWNERS = new Set(['wechat', '微信', 'wechatappex']);

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function normalizeBounds(raw) {
  if (!raw || typeof raw !== 'object') {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const x = Number(raw.x ?? raw.X ?? 0);
  const y = Number(raw.y ?? raw.Y ?? 0);
  const width = Number(raw.width ?? raw.Width ?? 0);
  const height = Number(raw.height ?? raw.Height ?? 0);
  return {
    x: Number.isFinite(x) ? x : 0,
    y: Number.isFinite(y) ? y : 0,
    width: Number.isFinite(width) ? width : 0,
    height: Number.isFinite(height) ? height : 0,
  };
}

export function parseBridgePayload(raw) {
  let data;
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed) throw new Error('macOS 桥接脚本返回内容为空');
    try {
      data = JSON.parse(trimmed);
    } catch {
      throw new Error('无法解析 macOS 桥接脚本返回的 JSON 数据');
    }
  } else if (raw && typeof raw === 'object') {
    data = raw;
  } else {
    throw new Error('macOS 桥接脚本返回格式无效');
  }

  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error('macOS 桥接脚本返回对象无效');
  }
  if (typeof data.error === 'string' && data.error) {
    throw new Error(data.error);
  }

  const rawPerms = data.permissions && typeof data.permissions === 'object' ? data.permissions : {};
  const rawFront = data.frontmostApp && typeof data.frontmostApp === 'object' ? data.frontmostApp : null;
  const frontmostApp = rawFront ? {
    pid: isFiniteNumber(Number(rawFront.pid)) && rawFront.pid !== null && rawFront.pid !== undefined
      ? Number(rawFront.pid)
      : null,
    name: typeof rawFront.name === 'string' ? rawFront.name : null,
    bundleId: typeof rawFront.bundleId === 'string' ? rawFront.bundleId : null,
  } : null;

  const rawWindows = Array.isArray(data.windows) ? data.windows : [];
  const windows = rawWindows
    .filter(item => item && typeof item === 'object')
    .map((item, index) => {
      const windowId = Number(item.windowId ?? item.kCGWindowNumber ?? 0);
      const ownerPid = item.ownerPid ?? item.kCGWindowOwnerPID;
      const layer = Number(item.layer ?? item.kCGWindowLayer ?? 0);
      const alpha = item.alpha ?? item.kCGWindowAlpha;
      const zIndex = Number(item.zIndex ?? index);
      return {
        windowId: Number.isSafeInteger(windowId) ? windowId : 0,
        ownerName: String(item.ownerName ?? item.kCGWindowOwnerName ?? ''),
        ownerPid: ownerPid === null || ownerPid === undefined ? null : Number(ownerPid),
        title: String(item.title ?? item.kCGWindowName ?? ''),
        layer: Number.isFinite(layer) ? layer : 0,
        alpha: alpha === null || alpha === undefined ? 1 : Number(alpha),
        isOnscreen: item.isOnscreen === undefined ? true : Boolean(item.isOnscreen),
        zIndex: Number.isFinite(zIndex) ? zIndex : index,
        bounds: normalizeBounds(item.bounds ?? item.kCGWindowBounds),
      };
    });

  return {
    platform: typeof data.platform === 'string' ? data.platform : 'darwin',
    permissions: {
      screenRecording: Boolean(rawPerms.screenRecording),
      accessibility: Boolean(rawPerms.accessibility),
    },
    frontmostApp,
    windows,
  };
}

export function readImageDimensions(buffer) {
  if (!Buffer.isBuffer(buffer) || buffer.length < 12) {
    throw new Error('截图数据不完整，无法读取图片尺寸');
  }
  // PNG: 8-byte signature + IHDR chunk (width at offset 16, height at offset 20)
  if (buffer.length >= 24
      && buffer.subarray(0, 8).toString('hex') === '89504e470d0a1a0a'
      && buffer.subarray(12, 16).toString('ascii') === 'IHDR') {
    const width = buffer.readUInt32BE(16);
    const height = buffer.readUInt32BE(20);
    if (width > 0 && height > 0) return { width, height, format: 'png' };
  }
  // JPEG: scan SOF0..SOF15 (excluding DHT/DAC/JPG)
  if (buffer[0] === 0xff && buffer[1] === 0xd8) {
    let offset = 2;
    while (offset + 4 <= buffer.length) {
      if (buffer[offset] !== 0xff) {
        offset++;
        continue;
      }
      while (offset < buffer.length && buffer[offset] === 0xff) offset++;
      if (offset >= buffer.length) break;
      const marker = buffer[offset++];
      if (marker === 0xd9 || marker === 0xda) break;
      if (offset + 2 > buffer.length) break;
      const segmentLength = buffer.readUInt16BE(offset);
      if (segmentLength < 2 || offset + segmentLength > buffer.length) break;
      const isSof = (marker >= 0xc0 && marker <= 0xc3)
        || (marker >= 0xc5 && marker <= 0xc7)
        || (marker >= 0xc9 && marker <= 0xcb)
        || (marker >= 0xcd && marker <= 0xcf);
      if (isSof && segmentLength >= 7) {
        const height = buffer.readUInt16BE(offset + 3);
        const width = buffer.readUInt16BE(offset + 5);
        if (width > 0 && height > 0) return { width, height, format: 'jpeg' };
      }
      offset += segmentLength;
    }
  }
  throw new Error('截图文件不是有效的 PNG 或 JPEG 图片');
}

function allowedOwnersFor(appName) {
  const normalized = String(appName || 'WeChat').trim().toLowerCase();
  if (!normalized || WECHAT_OWNERS.has(normalized)) {
    return WECHAT_OWNERS;
  }
  return new Set([normalized]);
}

function isNormalVisibleWindow(win, minSize = 50) {
  return win.windowId > 0
    && win.layer === 0
    && win.isOnscreen !== false
    && win.alpha > 0
    && win.bounds.width >= minSize
    && win.bounds.height >= minSize;
}

export function selectTargetWindow(payload, { windowTitle = '羊了个羊：星球', appName = 'WeChat' } = {}) {
  const parsed = payload && Array.isArray(payload.windows) ? payload : parseBridgePayload(payload);
  const owners = allowedOwnersFor(appName);
  const titleQuery = String(windowTitle || '');

  const normalWindows = parsed.windows
    .filter(win => isNormalVisibleWindow(win, 50))
    .sort((a, b) => a.zIndex - b.zIndex);

  const matches = normalWindows.filter(win => {
    const owner = win.ownerName.trim().toLowerCase();
    if (!owners.has(owner)) return false;
    return !titleQuery || win.title.includes(titleQuery);
  });

  if (matches.length === 0) {
    return {
      window: null,
      frontmost: false,
      frontmostApp: parsed.frontmostApp ?? null,
    };
  }

  matches.sort((a, b) => {
    const aExact = titleQuery && a.title === titleQuery ? 0 : 1;
    const bExact = titleQuery && b.title === titleQuery ? 0 : 1;
    if (aExact !== bExact) return aExact - bExact;
    if (a.zIndex !== b.zIndex) return a.zIndex - b.zIndex;
    const aArea = a.bounds.width * a.bounds.height;
    const bArea = b.bounds.width * b.bounds.height;
    return bArea - aArea;
  });

  const target = matches[0];
  let frontmost = false;

  if (parsed.frontmostApp?.pid != null && target.ownerPid != null) {
    if (parsed.frontmostApp.pid === target.ownerPid) {
      const siblingInFront = normalWindows.some(win =>
        win.windowId !== target.windowId
        && win.ownerPid === target.ownerPid
        && win.bounds.width >= 100
        && win.bounds.height >= 100
        && win.zIndex < target.zIndex);
      frontmost = !siblingInFront;
    }
  } else {
    frontmost = normalWindows.length > 0 && normalWindows[0].windowId === target.windowId;
  }

  return {
    window: target,
    frontmost,
    frontmostApp: parsed.frontmostApp ?? null,
  };
}

export function mapImagePointToScreen({ x, y, bounds, scaleX = 1, scaleY = 1, imageWidth, imageHeight }) {
  if (!isFiniteNumber(x) || !isFiniteNumber(y)) {
    throw new Error('目标点击坐标无效，必须为有限数值');
  }
  if (!bounds || !isFiniteNumber(bounds.x) || !isFiniteNumber(bounds.y)
      || !isFiniteNumber(bounds.width) || !isFiniteNumber(bounds.height)
      || bounds.width <= 0 || bounds.height <= 0) {
    throw new Error('微信小游戏窗口区域无效，无法换算屏幕坐标');
  }
  if (!isFiniteNumber(scaleX) || scaleX <= 0 || !isFiniteNumber(scaleY) || scaleY <= 0) {
    throw new Error('截图缩放比例无效，无法换算屏幕坐标');
  }
  if (imageWidth !== undefined && imageHeight !== undefined) {
    if (!isFiniteNumber(imageWidth) || !isFiniteNumber(imageHeight)
        || imageWidth <= 0 || imageHeight <= 0) {
      throw new Error('截图尺寸无效，无法校验点击坐标');
    }
    if (x < 0 || x >= imageWidth || y < 0 || y >= imageHeight) {
      throw new Error(`目标点击坐标 (${x}, ${y}) 超出截图尺寸 (${imageWidth}×${imageHeight})`);
    }
  }

  const localX = x / scaleX;
  const localY = y / scaleY;
  if (localX < 0 || localX >= bounds.width || localY < 0 || localY >= bounds.height) {
    throw new Error('目标点击坐标超出微信小游戏窗口范围，已拒绝点击');
  }

  const screenX = bounds.x + localX;
  const screenY = bounds.y + localY;
  return { x: screenX, y: screenY, localX, localY };
}

function buildStatusError({ platform, permissions, windowFound, windowTitle, bridgeError }) {
  if (platform !== 'darwin') {
    return '原生桌面窗口控制仅支持 macOS，当前系统请使用导入截图复盘或 Codex 会话模式';
  }
  if (bridgeError) {
    return `检测 macOS 窗口状态失败：${bridgeError}`;
  }
  if (!permissions.screenRecording && !permissions.accessibility) {
    return '缺少「屏幕录制」与「辅助功能」权限。请在「系统设置 → 隐私与安全性」中同时开启这两项权限后重试';
  }
  if (!permissions.screenRecording) {
    return '缺少「屏幕录制」权限，无法读取微信小游戏画面与窗口标题。请在「系统设置 → 隐私与安全性 → 屏幕录制」中允许当前应用后重试';
  }
  if (!windowFound) {
    const suffix = permissions.accessibility
      ? ''
      : '（同时尚未开启「辅助功能」权限，自动点击前需开启）';
    return `未检测到微信小游戏窗口「${windowTitle}」，请先在微信中打开该小游戏${suffix}`;
  }
  if (!permissions.accessibility) {
    return '已找到微信小游戏窗口，但缺少「辅助功能」权限，仅可读取画面、无法自动点击。请在「系统设置 → 隐私与安全性 → 辅助功能」中允许当前应用';
  }
  return null;
}

function formatFrontmostLabel(frontmostApp) {
  if (frontmostApp?.name) return `当前前台：${frontmostApp.name}`;
  return '当前前台已切换为其他窗口';
}

function extractBridgeError(error) {
  const out = typeof error?.stdout === 'string' ? error.stdout.trim() : '';
  if (out) {
    let parsed = null;
    try {
      parsed = JSON.parse(out);
    } catch {}
    if (parsed && typeof parsed.error === 'string' && parsed.error) {
      return new Error(parsed.error);
    }
  }
  return new Error(error?.stderr?.trim() || error?.message || String(error));
}

function createDefaultBridge(python) {
  return {
    async inspect() {
      try {
        const { stdout } = await execFileAsync(python, [BRIDGE_SCRIPT, 'inspect'], {
          timeout: BRIDGE_TIMEOUT_MS,
          maxBuffer: 4 * 1024 * 1024,
        });
        return parseBridgePayload(stdout);
      } catch (error) {
        throw extractBridgeError(error);
      }
    },
    async click(x, y) {
      try {
        const { stdout } = await execFileAsync(python, [BRIDGE_SCRIPT, 'click', String(x), String(y)], {
          timeout: BRIDGE_TIMEOUT_MS,
          maxBuffer: 1024 * 1024,
        });
        const parsed = JSON.parse(stdout.trim());
        if (parsed?.error) throw new Error(parsed.error);
        return parsed;
      } catch (error) {
        throw extractBridgeError(error);
      }
    },
    async activate({ pid, title, windowId } = {}) {
      const args = [BRIDGE_SCRIPT, 'activate'];
      if (Number.isSafeInteger(pid) && pid > 0) args.push('--pid', String(pid));
      if (typeof title === 'string' && title) args.push('--title', title);
      if (Number.isSafeInteger(windowId) && windowId > 0) args.push('--window-id', String(windowId));
      try {
        const { stdout } = await execFileAsync(python, args, {
          timeout: BRIDGE_TIMEOUT_MS,
          maxBuffer: 1024 * 1024,
        });
        const parsed = JSON.parse(stdout.trim());
        return {
          ok: Boolean(parsed?.ok),
          activated: Boolean(parsed?.activated),
          raised: Boolean(parsed?.raised),
          error: typeof parsed?.error === 'string' ? parsed.error : null,
        };
      } catch (error) {
        const extracted = extractBridgeError(error);
        return {
          ok: false,
          activated: false,
          raised: false,
          error: extracted.message,
        };
      }
    },
  };
}

async function defaultCaptureWindow(windowId, outputPath) {
  if (!Number.isSafeInteger(windowId) || windowId <= 0) {
    throw new Error('微信窗口 ID 无效，无法截图');
  }
  try {
    await execFileAsync(
      'screencapture',
      ['-x', '-o', '-t', 'png', '-l', String(windowId), outputPath],
      { timeout: CAPTURE_TIMEOUT_MS },
    );
  } catch (error) {
    await rm(outputPath, { force: true }).catch(() => {});
    const detail = error.stderr?.trim() || error.message;
    throw new Error(`截取微信小游戏窗口失败：${detail}`);
  }
}

export function createMacOSController({
  windowTitle = '羊了个羊：星球',
  appName = 'WeChat',
  python = 'python3',
  requireFrontmost = true,
  platform = process.platform,
  bridge,
  captureWindow,
} = {}) {
  const activeBridge = bridge ?? createDefaultBridge(python);
  const captureFn = captureWindow ?? defaultCaptureWindow;

  let captureDir = null;
  let captureDirPromise = null;
  let frameSeq = 0;
  let trackedFiles = [];
  let lastCapture = null;

  async function ensureCaptureDir() {
    if (captureDir) return captureDir;
    if (!captureDirPromise) {
      captureDirPromise = mkdtemp(join(tmpdir(), 'wechat-macos-capture-')).then(dir => {
        captureDir = dir;
        return dir;
      }).catch(error => {
        captureDirPromise = null;
        throw error;
      });
    }
    return captureDirPromise;
  }

  async function pruneOldFrames() {
    while (trackedFiles.length > MAX_KEPT_FRAMES) {
      const obsolete = trackedFiles.shift();
      if (obsolete) await rm(obsolete, { force: true }).catch(() => {});
    }
  }

  async function inspectPayload() {
    const raw = await activeBridge.inspect();
    return parseBridgePayload(raw);
  }

  async function inspectLiveStatus() {
    if (platform !== 'darwin') {
      return {
        window: null,
        status: {
          platform,
          supported: false,
          permissions: { screenRecording: false, accessibility: false },
          windowFound: false,
          frontmost: false,
          windowId: null,
          windowTitle: null,
          bounds: null,
          error: buildStatusError({
            platform,
            permissions: { screenRecording: false, accessibility: false },
            windowFound: false,
            windowTitle,
            bridgeError: null,
          }),
        },
      };
    }

    try {
      const payload = await inspectPayload();
      const selected = selectTargetWindow(payload, { windowTitle, appName });
      const windowFound = Boolean(selected.window);
      const error = buildStatusError({
        platform,
        permissions: payload.permissions,
        windowFound,
        windowTitle,
        bridgeError: null,
      });
      return {
        window: selected.window,
        status: {
          platform,
          supported: true,
          permissions: {
            screenRecording: payload.permissions.screenRecording,
            accessibility: payload.permissions.accessibility,
          },
          windowFound,
          frontmost: selected.frontmost,
          windowId: selected.window ? selected.window.windowId : null,
          windowTitle: selected.window ? selected.window.title : null,
          bounds: selected.window ? { ...selected.window.bounds } : null,
          error,
        },
      };
    } catch (error) {
      return {
        window: null,
        status: {
          platform,
          supported: true,
          permissions: { screenRecording: false, accessibility: false },
          windowFound: false,
          frontmost: false,
          windowId: null,
          windowTitle: null,
          bounds: null,
          error: buildStatusError({
            platform,
            permissions: { screenRecording: false, accessibility: false },
            windowFound: false,
            windowTitle,
            bridgeError: error instanceof Error ? error.message : String(error),
          }),
        },
      };
    }
  }

  function assertStatusReadyForForeground(status) {
    if (!status.supported) {
      throw new Error(status.error || '原生桌面窗口控制仅支持 macOS 系统');
    }
    if (!status.permissions.screenRecording || !status.permissions.accessibility) {
      throw new Error(status.error || '缺少 macOS 屏幕录制或辅助功能权限');
    }
    if (!status.windowFound) {
      throw new Error(status.error || `未检测到微信小游戏窗口「${windowTitle}」，请先在微信中打开该小游戏`);
    }
  }

  async function abortableSleep(ms, signal) {
    signal?.throwIfAborted();
    if (ms <= 0) return;
    await sleep(ms, undefined, { signal });
  }

  const controller = {
    isNative: true,
    mode: 'macos-native',

    async checkStatus() {
      const { status } = await inspectLiveStatus();
      return status;
    },

    async activateWindow() {
      const { status, window } = await inspectLiveStatus();
      if (!status.supported || !status.permissions.screenRecording || !status.windowFound || !window) {
        return {
          ok: false,
          activated: false,
          raised: false,
          windowId: status.windowId,
          error: status.error || `未检测到微信小游戏窗口「${windowTitle}」`,
        };
      }
      if (typeof activeBridge.activate !== 'function') {
        return {
          ok: false,
          activated: false,
          raised: false,
          windowId: window.windowId,
          error: '当前桥接未提供窗口激活能力',
        };
      }
      try {
        const result = await activeBridge.activate({
          pid: window.ownerPid,
          title: window.title || windowTitle,
          windowId: window.windowId,
        });
        return {
          ok: Boolean(result?.ok),
          activated: Boolean(result?.activated),
          raised: Boolean(result?.raised),
          windowId: window.windowId,
          error: typeof result?.error === 'string' && result.error ? result.error : null,
        };
      } catch (error) {
        return {
          ok: false,
          activated: false,
          raised: false,
          windowId: window.windowId,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    },

    async waitForFrontmost({
      signal,
      autoActivateAfterMs = 1500,
      pollIntervalMs = 200,
      settleMs = 350,
      onStatus,
    } = {}) {
      signal?.throwIfAborted();
      const autoAfter = Math.max(0, Number(autoActivateAfterMs) || 0);
      const pollMs = Math.max(1, Number(pollIntervalMs) || 200);
      const settle = Math.max(0, Number(settleMs) || 0);

      let status = await controller.checkStatus();
      assertStatusReadyForForeground(status);
      if (status.frontmost) {
        return status;
      }

      const startedAt = Date.now();
      let activationAttempted = false;

      while (true) {
        signal?.throwIfAborted();
        const elapsedMs = Date.now() - startedAt;
        const remainingMs = Math.max(0, autoAfter - elapsedMs);

        if (status.frontmost) {
          await abortableSleep(settle, signal);
          const settled = await controller.checkStatus();
          assertStatusReadyForForeground(settled);
          if (settled.frontmost) {
            await onStatus?.({
              stage: 'ready',
              elapsedMs: Date.now() - startedAt,
              remainingMs: 0,
              autoActivateAfterMs: autoAfter,
              activationAttempted,
              status: settled,
            });
            return settled;
          }
          status = settled;
          continue;
        }

        if (!activationAttempted && elapsedMs >= autoAfter) {
          activationAttempted = true;
          await onStatus?.({
            stage: 'activating',
            elapsedMs,
            remainingMs: 0,
            autoActivateAfterMs: autoAfter,
            activationAttempted,
            status,
          });
          try {
            await controller.activateWindow();
          } catch {
            // Keep polling so manual window/Space switching still works seamlessly.
          }
        } else {
          await onStatus?.({
            stage: 'waiting',
            elapsedMs,
            remainingMs,
            autoActivateAfterMs: autoAfter,
            activationAttempted,
            status,
          });
        }

        const waitStepMs = !activationAttempted && remainingMs > 0
          ? Math.min(pollMs, remainingMs)
          : pollMs;
        await abortableSleep(waitStepMs, signal);

        status = await controller.checkStatus();
        assertStatusReadyForForeground(status);
      }
    },

    async get_app_state({ app, disableDiff, requireFrontmost: callRequireFrontmost } = {}) {
      void disableDiff;
      if (platform !== 'darwin') {
        throw new Error('原生 macOS 窗口抓取仅支持 macOS 系统');
      }

      const resolvedApp = app || appName;
      const mustBeFrontmost = callRequireFrontmost ?? requireFrontmost;
      const payload = await inspectPayload();
      if (!payload.permissions.screenRecording) {
        throw new Error('缺少 macOS「屏幕录制」权限，无法截取微信小游戏窗口。请在「系统设置 → 隐私与安全性 → 屏幕录制」中允许当前应用后重试');
      }

      const selected = selectTargetWindow(payload, { windowTitle, appName: resolvedApp });
      if (!selected.window) {
        throw new Error(`未检测到微信小游戏窗口「${windowTitle}」，请先在微信中打开该小游戏`);
      }
      if (mustBeFrontmost && !selected.frontmost) {
        throw new Error(`微信小游戏窗口已切离前台（${formatFrontmostLabel(selected.frontmostApp)}），已暂停操作，请将「${windowTitle}」切回前台`);
      }

      const dir = await ensureCaptureDir();
      const file = join(dir, `frame-${++frameSeq}.png`);
      try {
        await captureFn(selected.window.windowId, file);
        const bytes = await readFile(file);
        const { width, height } = readImageDimensions(bytes);
        const bounds = { ...selected.window.bounds };
        if (bounds.width <= 0 || bounds.height <= 0) {
          throw new Error('微信小游戏窗口尺寸无效，无法计算缩放比例');
        }

        const scaleX = width / bounds.width;
        const scaleY = height / bounds.height;
        if (!isFiniteNumber(scaleX) || scaleX <= 0 || !isFiniteNumber(scaleY) || scaleY <= 0) {
          throw new Error('截图与窗口尺寸比例异常，无法完成坐标校准');
        }

        trackedFiles.push(file);
        await pruneOldFrames();

        lastCapture = {
          windowId: selected.window.windowId,
          bounds,
          width,
          height,
          scaleX,
          scaleY,
        };

        return {
          text: `Window: "${windowTitle}", App: ${resolvedApp}.`,
          screenshot: {
            url: pathToFileURL(file).href,
            width,
            height,
          },
          windowBounds: bounds,
          scaleX,
          scaleY,
          windowId: selected.window.windowId,
          frontmost: selected.frontmost,
        };
      } catch (error) {
        await rm(file, { force: true }).catch(() => {});
        throw error;
      }
    },

    async click({ app, x, y } = {}) {
      if (platform !== 'darwin') {
        throw new Error('原生 macOS 点击控制仅支持 macOS 系统');
      }

      const resolvedApp = app || appName;
      const payload = await inspectPayload();
      if (!payload.permissions.accessibility) {
        throw new Error('缺少 macOS「辅助功能」权限，无法执行自动点击。请在「系统设置 → 隐私与安全性 → 辅助功能」中允许当前应用后重试');
      }

      const selected = selectTargetWindow(payload, { windowTitle, appName: resolvedApp });
      if (!selected.window) {
        throw new Error(`未找到微信小游戏窗口「${windowTitle}」，为防误点已暂停操作`);
      }
      if (!selected.frontmost) {
        throw new Error(`微信小游戏窗口已切离前台（${formatFrontmostLabel(selected.frontmostApp)}），为防误点已暂停操作`);
      }

      if (lastCapture) {
        if (selected.window.windowId !== lastCapture.windowId) {
          throw new Error('微信小游戏窗口已切换或重建，请重新读取盘面');
        }
        const widthDelta = Math.abs(selected.window.bounds.width - lastCapture.bounds.width);
        const heightDelta = Math.abs(selected.window.bounds.height - lastCapture.bounds.height);
        if (widthDelta > 2 || heightDelta > 2) {
          throw new Error('微信小游戏窗口尺寸已变化，请重新读取盘面');
        }
      }

      const scaleX = lastCapture ? lastCapture.scaleX : 1;
      const scaleY = lastCapture ? lastCapture.scaleY : 1;
      const mapped = mapImagePointToScreen({
        x,
        y,
        bounds: selected.window.bounds,
        scaleX,
        scaleY,
        imageWidth: lastCapture?.width,
        imageHeight: lastCapture?.height,
      });

      await activeBridge.click(mapped.x, mapped.y);
      return {
        ok: true,
        x: mapped.x,
        y: mapped.y,
        windowId: selected.window.windowId,
      };
    },

    async close() {
      const pendingDir = captureDir || (captureDirPromise ? await captureDirPromise.catch(() => null) : null);
      captureDir = null;
      captureDirPromise = null;
      trackedFiles = [];
      lastCapture = null;
      if (pendingDir) {
        await rm(pendingDir, { recursive: true, force: true });
      }
    },
  };

  return controller;
}
