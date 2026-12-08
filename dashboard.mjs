import { execFile, spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';
import { setTimeout as sleep } from 'node:timers/promises';
import { play } from './autoplay.mjs';
import { getSessionDetail, listSessions, readRecordedStep } from './flight_recorder.mjs';
import { createMacOSController } from './macos-control.mjs';

const exec = promisify(execFile);
const toolDir = fileURLToPath(new URL('./', import.meta.url));
const vision = fileURLToPath(new URL('./vision.py', import.meta.url));
const trainScript = fileURLToPath(new URL('./train_rl.py', import.meta.url));
const defaultWeightsPath = fileURLToPath(new URL('./model_weights.npz', import.meta.url));
const MODEL_INSPECT_PY = [
  'import json, sys, ml_model, atlas',
  'net = ml_model.PolicyValueNet.load(sys.argv[1])',
  'print(json.dumps({"loaded": net is not None, "atlas": atlas.atlas_summary(), **(net.metadata if net else {})}, ensure_ascii=False))',
].join('\n');
const isCliEntry = typeof process !== 'undefined' && process.argv[1]
  && import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
const files = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
  ['/app.js', ['app.js', 'text/javascript; charset=utf-8']],
]);
const LIMIT = 8 * 1024 * 1024;
const DRIVER_LABELS = {
  'macos-native': 'Mac 独立控制',
  'codex-sky': 'Codex 连接',
  offline: '离线复盘',
};

function emptyStats() {
  return {
    clicked: 0,
    verified: 0,
    recoveries: 0,
    scoutsUsed: 0,
    firstClearStep: null,
    triples: 0,
    startedAt: null,
    stoppedReason: null,
    boardCleared: false,
  };
}

function buildDriverStatus(driver, raw = null, checkError = null) {
  const checkedAt = new Date().toISOString();
  if (!driver) {
    return {
      mode: 'offline',
      label: DRIVER_LABELS.offline,
      isNative: false,
      supported: false,
      ready: false,
      canClick: false,
      permissions: { screenRecording: null, accessibility: null },
      windowFound: false,
      frontmost: false,
      windowId: null,
      windowTitle: null,
      bounds: null,
      error: null,
      hints: ['当前为离线复盘模式，可导入微信截图进行走法评分与复盘。'],
      checkedAt,
    };
  }
  if (!driver.isNative) {
    return {
      mode: 'codex-sky',
      label: DRIVER_LABELS['codex-sky'],
      isNative: false,
      supported: true,
      ready: true,
      canClick: true,
      permissions: { screenRecording: null, accessibility: null },
      windowFound: null,
      frontmost: null,
      windowId: null,
      windowTitle: null,
      bounds: null,
      error: null,
      hints: ['已通过 Codex 会话连接微信窗口，点击操作后将由 Codex 接手执行。'],
      checkedAt,
    };
  }
  const permissions = {
    screenRecording: Boolean(raw?.permissions?.screenRecording),
    accessibility: Boolean(raw?.permissions?.accessibility),
  };
  const supported = raw ? Boolean(raw.supported) : process.platform === 'darwin';
  const windowFound = Boolean(raw?.windowFound);
  const frontmost = Boolean(raw?.frontmost);
  const error = checkError || raw?.error || null;
  const hints = [];
  if (!supported) {
    hints.push('当前系统不是 macOS，无法启用原生窗口控制，可使用导入截图复盘。');
  } else {
    if (!permissions.screenRecording) {
      hints.push('请在「系统设置 → 隐私与安全性 → 屏幕录制」中勾选当前终端/Node，再点击「检测微信窗口」。');
    }
    if (!permissions.accessibility) {
      hints.push('请在「系统设置 → 隐私与安全性 → 辅助功能」中勾选当前终端/Node，以允许自动点击。');
    }
    if (!windowFound) {
      hints.push('请打开微信并进入「羊了个羊：星球」小游戏窗口，再点击「检测微信窗口」。');
    } else if (!frontmost) {
      hints.push('已检测到小游戏窗口，可直接点击「读取微信」；点击「开始自动出牌」会自动切回微信窗口并开始（运行中切走会自动暂停）。');
    }
    if (!hints.length) {
      hints.push(error || '屏幕录制与辅助功能已就绪，已检测到前台小游戏窗口，可直接读取或自动出牌。');
    }
  }
  const mode = driver.mode ?? 'macos-native';
  return {
    mode,
    label: DRIVER_LABELS[mode] ?? DRIVER_LABELS['macos-native'],
    isNative: true,
    supported,
    ready: supported && permissions.screenRecording && windowFound,
    canClick: supported && permissions.screenRecording && permissions.accessibility && windowFound && frontmost,
    permissions,
    windowFound,
    frontmost,
    windowId: raw?.windowId ?? null,
    windowTitle: raw?.windowTitle ?? null,
    bounds: raw?.bounds ?? null,
    error,
    hints,
    checkedAt,
  };
}

function imageType(bytes) {
  if (bytes[0] === 0xff && bytes[1] === 0xd8) return 'image/jpeg';
  if (bytes.subarray(0, 8).toString('hex') === '89504e470d0a1a0a') return 'image/png';
  throw new Error('请选择微信窗口的 JPG 或 PNG 截图');
}

async function readUpload(request, maxBytes = LIMIT) {
  const parts = [];
  let bytes = 0;
  for await (const part of request) {
    bytes += part.length;
    if (bytes > maxBytes) throw new Error(maxBytes === LIMIT ? '截图文件超过 8 MB' : '请求体过大');
    parts.push(part);
  }
  return Buffer.concat(parts);
}

async function readJsonBody(request) {
  const raw = (await readUpload(request, 64 * 1024)).toString('utf8').trim();
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('请求参数须为 JSON 对象');
    }
    return parsed;
  } catch (error) {
    throw new Error(error.message.startsWith('请求参数') ? error.message : '请求参数 JSON 格式无效');
  }
}

function clampInt(value, fallback, min, max) {
  if (value === undefined || value === null || value === '') return fallback;
  const num = Number(value);
  if (!Number.isFinite(num)) throw new Error(`参数数值无效: ${value}`);
  return Math.min(max, Math.max(min, Math.trunc(num)));
}

function normalizeArchetypes(raw) {
  if (raw === undefined || raw === null || raw === '') return 'all';
  const text = Array.isArray(raw) ? raw.join(',') : String(raw).trim();
  if (!text) return 'all';
  if (!/^[a-zA-Z0-9_,]+$/.test(text)) {
    throw new Error('关卡类型参数格式无效');
  }
  return text;
}

export async function startDashboard(sky, {
  python = process.env.TILE_PYTHON ?? 'python3',
  port = 0,
  replayPath,
  nativeControl = true,
  windowTitle,
  appName,
  requireFrontmost,
  maxMoves = 400,
  weightsPath = defaultWeightsPath,
  recordsDir = isCliEntry ? join(toolDir, 'records') : null,
  deepSearch = true,
  propAlert = false,
} = {}) {
  let driver = sky ?? null;
  let ownsDriver = false;
  if (!driver && process.platform === 'darwin' && nativeControl !== false) {
    const nativeOptions = { python };
    if (windowTitle !== undefined) nativeOptions.windowTitle = windowTitle;
    if (appName !== undefined) nativeOptions.appName = appName;
    if (requireFrontmost !== undefined) nativeOptions.requireFrontmost = requireFrontmost;
    driver = createMacOSController(nativeOptions);
    ownsDriver = true;
  }

  const state = {
    phase: 'idle',
    mode: null,
    status: '等待读取盘面',
    frameId: 0,
    count: 0,
    history: [],
    analysis: null,
    stats: emptyStats(),
    settings: {
      deepSearch: Boolean(deepSearch),
      propAlert: Boolean(propAlert),
    },
    atlas: null,
  };
  const resolvedRecordsDir = recordsDir ? resolve(recordsDir) : null;
  let driverStatus = buildDriverStatus(driver);
  let driverCheckPromise;
  let frame;
  let frameType;
  let controller;
  let task;
  let localPort;
  let queued;
  let workerOnline = false;
  let closed = false;

  const resolvedWeightsPath = resolve(weightsPath);
  const mlState = {
    modelLoaded: false,
    metadata: null,
    training: {
      running: false,
      phase: 'idle',
      iteration: 0,
      totalIterations: 0,
      episodes: 0,
      archetypes: [],
      workers: 0,
      bootstrap: null,
      history: [],
      lastResult: null,
      error: null,
      startedAt: null,
      finishedAt: null,
    },
    arena: {
      running: false,
      episodes: 0,
      lastResult: null,
      error: null,
      startedAt: null,
      finishedAt: null,
    },
  };
  let lastModelMtime = null;
  let mlInspectDone = false;
  let mlCheckPromise;
  let activeMlChild = null;
  let activeMlExit = null;
  let mlStopRequested = false;

  const mlSnapshot = () => ({
    modelLoaded: mlState.modelLoaded,
    metadata: mlState.metadata,
    training: {
      ...mlState.training,
      archetypes: [...mlState.training.archetypes],
      history: [...mlState.training.history],
    },
    arena: { ...mlState.arena },
  });

  async function refreshMlStatus({ force = false } = {}) {
    if (!mlCheckPromise || force) {
      const pendingCheck = (async () => {
        let mtime = null;
        try {
          const st = await stat(resolvedWeightsPath);
          mtime = st.mtimeMs;
        } catch {
          mtime = null;
        }
        if (mtime === null) {
          mlState.modelLoaded = false;
          mlState.metadata = null;
          lastModelMtime = null;
          mlInspectDone = true;
          return mlSnapshot();
        }
        if (!force && mlInspectDone && lastModelMtime === mtime) {
          return mlSnapshot();
        }
        try {
          const { stdout } = await exec(python, ['-c', MODEL_INSPECT_PY, resolvedWeightsPath], {
            cwd: toolDir,
            timeout: 8000,
          });
          const info = JSON.parse(stdout.trim() || '{}');
          const loaded = Boolean(info.loaded);
          if (info.atlas) state.atlas = info.atlas;
          const { loaded: _ignored, atlas: _atlasInfo, ...rest } = info;
          mlState.modelLoaded = loaded;
          mlState.metadata = loaded ? rest : null;
          lastModelMtime = mtime;
          mlInspectDone = true;
        } catch {
          mlState.modelLoaded = false;
          mlState.metadata = null;
          lastModelMtime = null;
          mlInspectDone = true;
        }
        return mlSnapshot();
      })().finally(() => {
        if (mlCheckPromise === pendingCheck) mlCheckPromise = undefined;
      });
      mlCheckPromise = pendingCheck;
    }
    return mlCheckPromise;
  }

  function stopMlProcess() {
    if (!activeMlChild || activeMlChild.exitCode !== null || activeMlChild.signalCode !== null) {
      return false;
    }
    mlStopRequested = true;
    const child = activeMlChild;
    try { child.kill('SIGTERM'); } catch {}
    const killTimer = setTimeout(() => {
      if (child.exitCode === null && child.signalCode === null) {
        try { child.kill('SIGKILL'); } catch {}
      }
    }, 1500);
    killTimer.unref?.();
    return true;
  }

  function startMlTraining({ iterations, episodes, archetypes } = {}) {
    if (mlState.training.running || mlState.arena.running || activeMlChild) {
      throw new Error('已有模型训练或评测任务正在运行，请先停止');
    }
    const safeIterations = clampInt(iterations, 4, 1, 10);
    const safeEpisodes = clampInt(episodes, 48, 4, 500);
    const safeArchetypes = normalizeArchetypes(archetypes);
    mlStopRequested = false;
    mlState.training = {
      running: true,
      phase: 'starting',
      iteration: 0,
      totalIterations: safeIterations,
      episodes: safeEpisodes,
      archetypes: safeArchetypes === 'all' ? [] : safeArchetypes.split(','),
      workers: 0,
      bootstrap: null,
      history: [],
      lastResult: mlState.training.lastResult,
      error: null,
      startedAt: new Date().toISOString(),
      finishedAt: null,
    };

    const child = spawn(python, [
      trainScript,
      '--iterations', String(safeIterations),
      '--episodes', String(safeEpisodes),
      '--archetypes', safeArchetypes,
      '--out', resolvedWeightsPath,
      '--weights', resolvedWeightsPath,
      '--json',
    ], { cwd: toolDir, stdio: ['ignore', 'pipe', 'pipe'] });
    activeMlChild = child;

    let stdoutBuf = '';
    let stderrText = '';
    const appendStderr = chunk => {
      if (stderrText.length >= 4096) return;
      stderrText = (stderrText + chunk.toString('utf8')).slice(-4096);
    };
    const handleLine = line => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let payload;
      try { payload = JSON.parse(trimmed); } catch { return; }
      if (payload.event === 'start') {
        mlState.training.phase = 'bootstrap';
        if (Array.isArray(payload.archetypes)) mlState.training.archetypes = payload.archetypes;
        if (typeof payload.workers === 'number') mlState.training.workers = payload.workers;
        if (typeof payload.iterations === 'number') mlState.training.totalIterations = payload.iterations;
      } else if (payload.event === 'bootstrap') {
        mlState.training.phase = 'training';
        mlState.training.bootstrap = {
          samples: payload.samples,
          loss: payload.loss,
          elapsed_s: payload.elapsed_s,
        };
        void refreshMlStatus({ force: true });
      } else if (payload.event === 'iteration') {
        mlState.training.phase = 'training';
        mlState.training.iteration = payload.iteration ?? mlState.training.iteration;
        mlState.training.history = [...mlState.training.history.slice(-19), payload];
        if (payload.promoted) void refreshMlStatus({ force: true });
      } else if (payload.event === 'done') {
        mlState.training.lastResult = payload;
        if (payload.arena) mlState.arena.lastResult = payload.arena;
        mlState.training.phase = 'completed';
      }
    };

    child.stdout?.on('data', chunk => {
      stdoutBuf += chunk.toString('utf8');
      let nl = stdoutBuf.indexOf('\n');
      while (nl !== -1) {
        handleLine(stdoutBuf.slice(0, nl));
        stdoutBuf = stdoutBuf.slice(nl + 1);
        nl = stdoutBuf.indexOf('\n');
      }
    });
    child.stderr?.on('data', appendStderr);

    activeMlExit = new Promise(resolveExit => {
      let spawnErr = null;
      child.once('error', error => {
        spawnErr = error;
        mlState.training.running = false;
        mlState.training.phase = 'error';
        mlState.training.error = error.message;
        mlState.training.finishedAt = new Date().toISOString();
        if (activeMlChild === child) {
          activeMlChild = null;
          activeMlExit = null;
        }
        resolveExit();
      });
      child.once('close', async code => {
        if (spawnErr) return;
        if (stdoutBuf.trim()) handleLine(stdoutBuf);
        await refreshMlStatus({ force: true });
        if (mlStopRequested) {
          mlState.training.phase = 'stopped';
          mlState.training.error = null;
        } else if (code === 0) {
          mlState.training.phase = 'completed';
          mlState.training.error = null;
        } else {
          mlState.training.phase = 'error';
          mlState.training.error = stderrText.trim() || `训练进程异常退出 (code ${code})`;
        }
        mlState.training.running = false;
        mlState.training.finishedAt = new Date().toISOString();
        if (activeMlChild === child) {
          activeMlChild = null;
          activeMlExit = null;
        }
        resolveExit();
      });
    });
    return mlSnapshot();
  }

  function startMlArena({ episodes, archetypes, seed } = {}) {
    if (mlState.training.running || mlState.arena.running || activeMlChild) {
      throw new Error('已有模型训练或评测任务正在运行，请先停止');
    }
    const safeEpisodes = clampInt(episodes, 16, 4, 256);
    const safeSeed = clampInt(seed, 2026, 0, 2_147_483_647);
    const safeArchetypes = normalizeArchetypes(archetypes);
    mlStopRequested = false;
    mlState.arena = {
      running: true,
      episodes: safeEpisodes,
      lastResult: mlState.arena.lastResult,
      error: null,
      startedAt: new Date().toISOString(),
      finishedAt: null,
    };

    const child = spawn(python, [
      trainScript,
      '--arena',
      '--episodes', String(safeEpisodes),
      '--archetypes', safeArchetypes,
      '--seed', String(safeSeed),
      '--weights', resolvedWeightsPath,
      '--json',
    ], { cwd: toolDir, stdio: ['ignore', 'pipe', 'pipe'] });
    activeMlChild = child;

    let stdoutText = '';
    let stderrText = '';
    child.stdout?.on('data', chunk => {
      if (stdoutText.length < 1024 * 1024) stdoutText += chunk.toString('utf8');
    });
    child.stderr?.on('data', chunk => {
      if (stderrText.length < 4096) stderrText = (stderrText + chunk.toString('utf8')).slice(-4096);
    });

    activeMlExit = new Promise(resolveExit => {
      let spawnErr = null;
      child.once('error', error => {
        spawnErr = error;
        mlState.arena.running = false;
        mlState.arena.error = error.message;
        mlState.arena.finishedAt = new Date().toISOString();
        if (activeMlChild === child) {
          activeMlChild = null;
          activeMlExit = null;
        }
        resolveExit();
      });
      child.once('close', async code => {
        if (spawnErr) return;
        const lines = stdoutText.trim().split('\n').filter(Boolean);
        const lastLine = lines[lines.length - 1];
        if (lastLine) {
          try {
            const parsed = JSON.parse(lastLine);
            if (parsed && parsed.event === 'arena') {
              mlState.arena.lastResult = parsed;
            }
          } catch {}
        }
        await refreshMlStatus();
        if (mlStopRequested) {
          mlState.arena.error = '已停止关卡评测';
        } else if (code === 0) {
          mlState.arena.error = null;
        } else {
          mlState.arena.error = stderrText.trim() || `关卡评测异常退出 (code ${code})`;
        }
        mlState.arena.running = false;
        mlState.arena.finishedAt = new Date().toISOString();
        if (activeMlChild === child) {
          activeMlChild = null;
          activeMlExit = null;
        }
        resolveExit();
      });
    });
    return mlSnapshot();
  }

  const update = values => Object.assign(state, values);
  function snapshot(data) {
    frameType = imageType(data);
    frame = data;
    state.frameId++;
  }

  async function refreshDriverStatus() {
    if (!driver || !driver.isNative || typeof driver.checkStatus !== 'function') {
      driverStatus = buildDriverStatus(driver);
      return driverStatus;
    }
    if (!driverCheckPromise) {
      driverCheckPromise = (async () => {
        try {
          const raw = await driver.checkStatus();
          driverStatus = buildDriverStatus(driver, raw);
        } catch (error) {
          driverStatus = buildDriverStatus(driver, null, error?.message || '检测 macOS 权限或窗口状态失败');
        }
        return driverStatus;
      })().finally(() => {
        driverCheckPromise = undefined;
      });
    }
    return driverCheckPromise;
  }

  function launch(mode, worker) {
    if (task) throw new Error('已有任务在运行，请先暂停');
    controller = new AbortController();
    update({
      mode,
      phase: 'working',
      status: '正在读取盘面',
      history: [],
      count: 0,
      analysis: null,
      stats: { ...emptyStats(), startedAt: new Date().toISOString() },
    });
    task = Promise.resolve().then(() => worker(controller.signal)).catch(error => {
      const stoppedReason = controller.signal.aborted ? '已暂停' : error.message;
      update({
        phase: 'stopped',
        status: stoppedReason,
        stats: { ...state.stats, stoppedReason },
      });
      if (!controller.signal.aborted && driver?.isNative && typeof driver.checkStatus === 'function') {
        void refreshDriverStatus();
      }
    }).finally(() => {
      controller = undefined;
      task = undefined;
    });
    return task;
  }

  function schedule(execute) {
    if (!driver) throw new Error('请先通过 Codex 连接微信窗口');
    if (task || queued) throw new Error('已有任务排队或在运行');
    queued = { execute };
    update({ mode: execute ? 'live' : 'preview', phase: 'queued',
             status: workerOnline ? '正在连接微信窗口' : '等待 Codex 接手微信操作' });
  }

  function triggerLive(execute) {
    if (!driver) {
      throw new Error(
        process.platform === 'darwin'
          ? '当前为离线复盘模式，请启用 Mac 独立控制或通过 Codex 连接微信窗口'
          : '请先通过 Codex 连接微信窗口',
      );
    }
    if (driver.isNative) {
      if (task || queued) throw new Error('已有任务在运行，请先暂停');
      live(execute);
      return;
    }
    schedule(execute);
  }

  function live(execute) {
    return launch(execute ? 'live' : 'preview', async signal => {
      if (execute && typeof driver?.waitForFrontmost === 'function') {
        let activationAttempted = false;
        await driver.waitForFrontmost({
          signal,
          autoActivateAfterMs: 1500,
          onStatus({ stage, remainingMs, status: rawStatus } = {}) {
            if (rawStatus) driverStatus = buildDriverStatus(driver, rawStatus);
            if (stage === 'waiting') {
              const remaining = Number(remainingMs ?? 0);
              const statusText = activationAttempted || remaining <= 0
                ? '等待「羊了个羊：星球」切到前台，切回后自动开始（点击暂停取消）'
                : `等待切回「羊了个羊：星球」窗口，约 ${Math.max(0.1, remaining / 1000).toFixed(1)} 秒后自动切回并开始（也可手动切回）`;
              update({ phase: 'waiting', status: statusText });
            } else if (stage === 'activating') {
              activationAttempted = true;
              update({ phase: 'waiting', status: '正在将「羊了个羊：星球」切到前台…' });
            } else if (stage === 'ready') {
              update({ phase: 'working', status: '已切到前台，正在读取盘面并开始自动出牌' });
            }
          },
        });
        signal.throwIfAborted();
      }
      const result = await play(driver, {
        python, execute, signal, maxMoves,
        adaptiveSearch: true,
        deepSearch: Boolean(state.settings.deepSearch),
        propAlert: Boolean(state.settings.propAlert),
        updateAtlas: Boolean(execute && resolvedRecordsDir),
        recordsDir: resolvedRecordsDir,
        async onAnalysis({ analysis, framePath, phase, verified, clicked = state.stats.clicked,
                           recoveries = state.stats.recoveries, scoutsUsed = state.stats.scoutsUsed }) {
          snapshot(await readFile(framePath));
          if (analysis?.atlas) state.atlas = analysis.atlas;
          update({
            analysis,
            count: verified,
            phase: phase === 'recovering' ? 'recovering' : 'working',
            status: phase === 'recovering' ? '重新截图并扩大深算范围' :
              phase === 'recovered' && analysis.move ? '已重算，准备恢复' : '候选走法已更新',
            stats: { ...state.stats, clicked, verified, recoveries, scoutsUsed },
          });
        },
        async onMove(move) {
          if (move.afterFramePath) {
            try { snapshot(await readFile(move.afterFramePath)); } catch {}
          }
          const { afterFramePath: _ignoredFrame, ...cleanMove } = move;
          state.count = cleanMove.step;
          state.history = [...state.history.slice(-11), cleanMove];
          if (state.analysis && typeof cleanMove.tray === 'number') {
            state.analysis = { ...state.analysis, tray: cleanMove.tray };
          }
          state.stats = {
            ...state.stats,
            verified: cleanMove.step,
            clicked: cleanMove.clicked ?? state.stats.clicked,
            recoveries: cleanMove.recoveries ?? state.stats.recoveries,
            scoutsUsed: cleanMove.scoutsUsed ?? state.stats.scoutsUsed,
            firstClearStep: cleanMove.firstClearStep,
            triples: cleanMove.triples,
          };
        },
      });
      const stoppedReason = signal.aborted
        ? '已暂停'
        : result.boardCleared
          ? null
          : (result.stoppedReason ?? result.stopped ?? null);
      update({
        phase: result.boardCleared ? 'cleared' : result.stopped || signal.aborted ? 'stopped' : 'ready',
        status: signal.aborted ? '已暂停' : result.boardCleared ? '牌区与卡槽已清空' :
          result.stopped ?? '已读取当前牌面',
        count: result.verified,
        analysis: result.analysis ?? state.analysis,
        stats: {
          clicked: result.clicked ?? state.stats.clicked,
          verified: result.verified ?? state.stats.verified,
          recoveries: result.recoveries ?? state.stats.recoveries,
          scoutsUsed: result.scoutsUsed ?? state.stats.scoutsUsed,
          firstClearStep: result.firstClearStep ?? state.stats.firstClearStep,
          triples: result.triples ?? state.stats.triples,
          startedAt: result.startedAt ?? state.stats.startedAt,
          stoppedReason,
          boardCleared: Boolean(result.boardCleared),
        },
      });
      if (result.stopped && driver?.isNative && typeof driver.checkStatus === 'function') {
        void refreshDriverStatus();
      }
    });
  }

  async function runLiveWorker({ waitMs = 30_000 } = {}) {
    if (!driver) throw new Error('尚未连接微信');
    if (driver.isNative) return { status: '当前为 Mac 独立控制模式，无需外部 worker', phase: state.phase, count: state.count };
    if (workerOnline) throw new Error('微信会话正在接手控制台');
    const deadline = Date.now() + waitMs;
    workerOnline = true;
    try {
      while (!queued && Date.now() < deadline) await sleep(200);
      if (!queued) return { status: '无待执行操作' };
      const { execute } = queued;
      queued = undefined;
      await live(execute);
      return { phase: state.phase, status: state.status, count: state.count, stats: state.stats };
    } finally {
      workerOnline = false;
    }
  }

  function replay(bytes) {
    if (queued) throw new Error('请先取消待执行的微信操作');
    imageType(bytes);
    return launch('replay', async signal => {
      const directory = await mkdtemp(join(tmpdir(), 'tile-dashboard-'));
      try {
        const path = join(directory, 'recorded-frame');
        await writeFile(path, bytes);
        const flags = state.settings.deepSearch ? ['--deep'] : ['--adaptive'];
        if (state.settings.propAlert) flags.push('--prop-alert');
        const { stdout } = await exec(
          python,
          [vision, ...flags, '--recover', path, path],
          { signal, timeout: state.settings.deepSearch ? 65_000 : 25_000 },
        );
        const analysis = JSON.parse(stdout);
        if (analysis?.atlas) state.atlas = analysis.atlas;
        snapshot(bytes);
        update({ analysis, phase: 'ready', status: '复盘深算评分已更新' });
      } catch (error) {
        let message = error.message;
        try { message = JSON.parse(error.stdout).error ?? message; } catch {}
        throw new Error(message);
      } finally {
        await rm(directory, { recursive: true, force: true });
      }
    });
  }

  function loadRecordedStep(sessionId, stepNumber, reanalyze = false) {
    if (!resolvedRecordsDir) throw new Error('当前未启用实战黑匣子录像目录');
    if (queued) throw new Error('请先取消待执行的微信操作');
    return launch('replay', async signal => {
      const { meta, frameBytes } = await readRecordedStep(resolvedRecordsDir, sessionId, stepNumber);
      if (reanalyze && frameBytes) {
        const directory = await mkdtemp(join(tmpdir(), 'tile-record-replay-'));
        try {
          const path = join(directory, 'step-frame');
          await writeFile(path, frameBytes);
          const flags = state.settings.deepSearch ? ['--deep'] : ['--adaptive'];
          if (state.settings.propAlert) flags.push('--prop-alert');
          const { stdout } = await exec(
            python,
            [vision, ...flags, '--recover', path, path],
            { signal, timeout: state.settings.deepSearch ? 65_000 : 25_000 },
          );
          const analysis = JSON.parse(stdout);
          if (analysis?.atlas) state.atlas = analysis.atlas;
          snapshot(frameBytes);
          update({ analysis, phase: 'ready', status: `已重算录像 ${sessionId} 第 ${stepNumber + 1} 步` });
        } finally {
          await rm(directory, { recursive: true, force: true });
        }
        return;
      }
      if (frameBytes) snapshot(frameBytes);
      update({
        analysis: meta?.analysis ?? null,
        phase: 'ready',
        status: `已加载录像 ${sessionId} 第 ${stepNumber + 1} 步`,
      });
    });
  }

  const server = createServer(async (request, response) => {
    const send = (status, body, type = 'application/json; charset=utf-8') => {
      const raw = Buffer.isBuffer(body) ? body : Buffer.from(type.startsWith('application/json') ? JSON.stringify(body) : body);
      response.writeHead(status, {
        'Content-Type': type, 'Content-Length': raw.byteLength, 'Cache-Control': 'no-store',
        'Cross-Origin-Resource-Policy': 'same-origin', 'X-Content-Type-Options': 'nosniff',
      });
      response.end(raw);
    };
    const host = request.headers.host;
    if (host !== `127.0.0.1:${localPort}` && host !== `localhost:${localPort}`) {
      return send(403, { error: '控制台只接受本机连接' });
    }
    const path = request.url.split('?')[0];
    try {
      if (request.method === 'GET' && files.has(path)) {
        const [file, type] = files.get(path);
        return send(200, await readFile(new URL(`./web/${file}`, import.meta.url)), type);
      }
      if (request.method === 'GET' && path === '/api/state') {
        return send(200, {
          ...state,
          connected: Boolean(driver),
          controlMode: driverStatus.mode,
          driver: driverStatus,
          ml: mlSnapshot(),
          workerOnline,
          queued: Boolean(queued),
          running: Boolean(task),
        });
      }
      if (request.method === 'GET' && path === '/api/driver-status') {
        return send(200, await refreshDriverStatus());
      }
      if (request.method === 'GET' && path === '/api/ml/status') {
        return send(200, await refreshMlStatus());
      }
      if (request.method === 'GET' && path === '/api/records') {
        const sessions = resolvedRecordsDir ? await listSessions(resolvedRecordsDir, 20) : [];
        return send(200, { enabled: Boolean(resolvedRecordsDir), sessions });
      }
      if (request.method === 'GET' && path.startsWith('/api/records/')) {
        if (!resolvedRecordsDir) return send(404, { error: '未启用实战黑匣子录像目录' });
        const sessionId = decodeURIComponent(path.slice('/api/records/'.length));
        return send(200, await getSessionDetail(resolvedRecordsDir, sessionId));
      }
      if (request.method === 'GET' && path === '/api/frame' && frame) return send(200, frame, frameType);
      if (request.method === 'POST' && path.startsWith('/api/')) {
        if (request.headers.origin !== `http://${host}` || request.headers['x-dashboard'] !== '1') {
          return send(403, { error: '请从本地控制台发起操作' });
        }
        if (path === '/api/start') triggerLive(true);
        else if (path === '/api/preview') triggerLive(false);
        else if (path === '/api/settings') {
          const body = await readJsonBody(request);
          if (typeof body.deepSearch === 'boolean') state.settings.deepSearch = body.deepSearch;
          if (typeof body.propAlert === 'boolean') state.settings.propAlert = body.propAlert;
          return send(200, { ok: true, settings: { ...state.settings } });
        } else if (path === '/api/records/replay') {
          const body = await readJsonBody(request);
          loadRecordedStep(String(body.sessionId ?? ''), Number(body.step ?? 0), Boolean(body.reanalyze));
          return send(202, { ok: true });
        } else if (path === '/api/driver-check') {
          const status = await refreshDriverStatus();
          return send(200, { ok: true, driver: status });
        } else if (path === '/api/ml/train') {
          const body = await readJsonBody(request);
          return send(202, { ok: true, ml: startMlTraining(body) });
        } else if (path === '/api/ml/arena') {
          const body = await readJsonBody(request);
          return send(202, { ok: true, ml: startMlArena(body) });
        } else if (path === '/api/ml/stop') {
          const stopped = stopMlProcess();
          return send(202, { ok: true, stopped, ml: mlSnapshot() });
        } else if (path === '/api/stop') {
          if (queued) {
            queued = undefined;
            update({
              phase: 'stopped',
              status: '已取消待执行操作',
              stats: { ...state.stats, stoppedReason: '已取消待执行操作' },
            });
          }
          if (controller) update({ status: '正在暂停' });
          controller?.abort();
        } else if (path === '/api/replay') replay(await readUpload(request));
        else return send(404, { error: '操作不可用' });
        return send(202, { ok: true });
      }
      return send(404, { error: '页面不存在' });
    } catch (error) {
      if (!response.destroyed) send(400, { error: error.message });
    }
  });

  await Promise.all([refreshDriverStatus(), refreshMlStatus()]);

  await new Promise((ready, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', ready);
  });
  localPort = server.address().port;

  async function close() {
    if (closed) return;
    closed = true;
    process.off('SIGINT', handleSigint);
    process.off('SIGTERM', handleSigterm);
    queued = undefined;
    controller?.abort();
    stopMlProcess();
    const pendingTask = task;
    const pendingMl = activeMlExit;
    server.closeAllConnections?.();
    await new Promise(done => {
      try { server.close(() => done()); } catch { done(); }
    });
    if (pendingTask) {
      await Promise.race([pendingTask.catch(() => {}), sleep(1000)]);
    }
    if (pendingMl) {
      await Promise.race([pendingMl.catch(() => {}), sleep(1000)]);
    }
    if (ownsDriver && typeof driver?.close === 'function') {
      try { await driver.close(); } catch {}
    }
  }

  const handleSignal = sig => {
    void close().finally(() => {
      if (process.listenerCount(sig) === 0) {
        if (isCliEntry) process.exit(0);
        else process.kill(process.pid, sig);
      }
    });
  };
  const handleSigint = () => handleSignal('SIGINT');
  const handleSigterm = () => handleSignal('SIGTERM');
  process.on('SIGINT', handleSigint);
  process.on('SIGTERM', handleSigterm);

  if (replayPath) {
    try {
      await replay(await readFile(replayPath));
    } catch (error) {
      await close();
      throw error;
    }
  }
  return { url: `http://127.0.0.1:${localPort}/`, runLiveWorker, refreshDriverStatus, refreshMlStatus, close };
}

if (isCliEntry) {
  const [python, port, replayPath] = process.argv.slice(2);
  startDashboard(undefined, { python, port: port === undefined ? 8830 : Number(port), replayPath })
    .then(({ url }) => console.log(url)).catch(error => { console.error(error.message); process.exitCode = 1; });
}
