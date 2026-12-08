import { execFile, spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { openFlightSession } from './flight_recorder.mjs';

const call = promisify(execFile);
const script = fileURLToPath(new URL('./vision.py', import.meta.url));
const APP = 'WeChat';
const TITLE_PREFIX = 'Window: "羊了个羊：星球", App: WeChat.';
const CJK_RE = /[\u4e00-\u9fff]/;

export function formatStopReason(error, signal) {
  if (signal?.aborted || error?.name === 'AbortError') return '已暂停';
  const raw = typeof error === 'string' ? error : (error?.message ?? '');
  const code = String(error?.code ?? '').toUpperCase();
  if (CJK_RE.test(raw)) return raw;
  const text = `${code} ${raw}`.toLowerCase();
  if (
    text.includes('not_frontmost')
    || text.includes('frontmost')
    || text.includes('window_switched')
    || text.includes('switched')
    || text.includes('focus')
    || text.includes('inactive')
  ) {
    return '微信小游戏窗口已切换或不在前台，已自动暂停';
  }
  if (text.includes('screen_recording') || text.includes('screen recording') || text.includes('screencapture')) {
    return '缺少屏幕录制权限，无法读取微信窗口，已自动暂停';
  }
  if (text.includes('accessibility') || text.includes('cgevent') || text.includes('ax_not_trusted')) {
    return '缺少辅助功能权限，无法执行自动点击，已自动暂停';
  }
  if (text.includes('window_not_found') || text.includes('no window') || text.includes('not found')) {
    return '未找到微信小游戏窗口，已自动暂停';
  }
  if (text.includes('etimedout') || text.includes('timed out')) {
    return '读取或分析超时，已自动暂停';
  }
  return raw ? `运行中断：${raw}` : '运行中断，已自动暂停';
}

function createVisionWorker(python, scriptPath) {
  let child = null;
  let buffer = '';
  let nextId = 1;
  let pending = null;

  function killChild() {
    if (!child) return;
    const proc = child;
    child = null;
    buffer = '';
    try { proc.stdin?.end(); } catch {}
    try { proc.kill('SIGTERM'); } catch {}
  }

  function ensureStarted() {
    if (child && child.exitCode === null && !child.killed) return child;
    buffer = '';
    const proc = spawn(python, [scriptPath, '--worker'], { stdio: ['pipe', 'pipe', 'pipe'] });
    child = proc;
    proc.stdout.setEncoding('utf8');
    proc.stdout.on('data', chunk => {
      buffer += chunk;
      let nl;
      while ((nl = buffer.indexOf('\n')) !== -1) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line || !pending) continue;
        let msg;
        try {
          msg = JSON.parse(line);
        } catch {
          continue;
        }
        if (msg.id !== pending.id) continue;
        const current = pending;
        pending = null;
        current.cleanup();
        if (msg.ok) current.resolve(msg.result);
        else current.reject(new Error(msg.error || '视觉分析失败'));
      }
    });
    proc.on('error', err => {
      if (child === proc) child = null;
      if (pending) {
        const current = pending;
        pending = null;
        current.cleanup();
        current.reject(err);
      }
    });
    proc.on('exit', code => {
      if (child === proc) child = null;
      if (pending) {
        const current = pending;
        pending = null;
        current.cleanup();
        current.reject(new Error(`视觉常驻进程退出 (${code ?? 'signal'})`));
      }
    });
    return proc;
  }

  return {
    request(args, { timeoutMs = 60_000, signal } = {}) {
      signal?.throwIfAborted();
      const proc = ensureStarted();
      const id = nextId++;
      return new Promise((resolve, reject) => {
        let timer = null;
        const onAbort = () => {
          if (pending?.id === id) {
            pending = null;
            cleanup();
            killChild();
            const err = new Error('The operation was aborted');
            err.name = 'AbortError';
            reject(err);
          }
        };
        const cleanup = () => {
          if (timer) clearTimeout(timer);
          signal?.removeEventListener('abort', onAbort);
        };
        timer = setTimeout(() => {
          if (pending?.id === id) {
            pending = null;
            cleanup();
            killChild();
            const err = new Error('ETIMEDOUT');
            err.code = 'ETIMEDOUT';
            reject(err);
          }
        }, timeoutMs);
        signal?.addEventListener('abort', onAbort, { once: true });
        pending = { id, resolve, reject, cleanup };
        try {
          proc.stdin.write(`${JSON.stringify({ id, args })}\n`);
        } catch (err) {
          pending = null;
          cleanup();
          killChild();
          reject(err);
        }
      });
    },
    close() {
      if (pending) {
        const current = pending;
        pending = null;
        current.cleanup();
      }
      killChild();
    },
  };
}

export async function play(sky, {
  python = 'python3', execute = false, maxMoves = 180, allowSimulation = true, onMove, onAnalysis, onUncertain, signal,
  memoryPath: customMemoryPath, adaptiveSearch = false, deepSearch = false, propAlert = false,
  updateAtlas = false, recordsDir = null, maxRecordedSessions = 20, resumeSession = true,
} = {}) {
  if (!Number.isSafeInteger(maxMoves) || maxMoves < 1) throw new Error('maxMoves 须为正整数');
  const directory = await mkdtemp(join(tmpdir(), 'tile-vision-'));
  let recorder = null;
  if (recordsDir && execute) {
    recorder = await openFlightSession(recordsDir, {
      resume: resumeSession,
      maxSessions: maxRecordedSessions,
      deepSearch,
      propAlert,
    });
  }
  let memoryPath = customMemoryPath ?? (recorder ? recorder.memoryPath : join(directory, 'memory.json'));
  let before = join(directory, 'before.jpeg');
  let after = join(directory, 'after.jpeg');
  const startedAt = new Date().toISOString();
  let clicked = 0;
  let verified = 0;
  let recoveries = 0;
  let scoutsUsed = 0;
  let firstClearStep = null;
  let triples = 0;
  let scouts = 1;
  let lastAnalysis;

  function buildResult({ analysis = lastAnalysis, outcome, stopped, boardCleared = false, propAlertTriggered = false } = {}) {
    const stoppedReason = stopped ?? null;
    const stats = {
      clicked,
      verified,
      recoveries,
      scoutsUsed,
      firstClearStep,
      triples,
      startedAt,
      stoppedReason,
      boardCleared: Boolean(boardCleared),
      propAlertTriggered: Boolean(propAlertTriggered),
      sessionId: recorder?.sessionId ?? null,
      resumedSession: Boolean(recorder?.resumed),
    };
    const result = {
      clicked,
      verified,
      recoveries,
      scoutsUsed,
      firstClearStep,
      triples,
      startedAt,
      stoppedReason,
      boardCleared: Boolean(boardCleared),
      propAlertTriggered: Boolean(propAlertTriggered),
      sessionId: recorder?.sessionId ?? null,
      stats,
    };
    if (analysis !== undefined) result.analysis = analysis;
    if (outcome !== undefined) result.outcome = outcome;
    if (stopped !== undefined) result.stopped = stopped;
    return result;
  }

  async function capture(path) {
    signal?.throwIfAborted();
    const state = await sky.get_app_state({ app: APP, disableDiff: true, requireFrontmost: execute });
    if (!state || typeof state.text !== 'string' || !state.text.startsWith(TITLE_PREFIX) || !state.screenshot?.url) {
      throw new Error('当前窗口已经离开小游戏，已自动暂停');
    }
    if (execute && state.frontmost === false) {
      throw new Error('微信小游戏窗口不在前台，已自动暂停');
    }
    await writeFile(path, await readFile(new URL(state.screenshot.url)));
  }

  const worker = createVisionWorker(python, script);

  async function vision(...paths) {
    const flags = ['--memory', memoryPath];
    if (allowSimulation && (adaptiveSearch || deepSearch)) {
      flags.push(deepSearch ? '--deep' : '--adaptive');
    }
    if (propAlert) flags.push('--prop-alert');
    if (updateAtlas) flags.push('--update-atlas');
    const timeoutMs = deepSearch ? 60_000 : 25_000;
    return worker.request([...flags, ...paths], { timeoutMs, signal });
  }

  let finalStopped = null;
  let finalCleared = false;

  try {
    await capture(before);
    for (let step = 0; step < maxMoves; step++) {
      let analysis = await vision(...(onAnalysis ? ['--rank', before] : [before]));
      if (step === 0 && recorder) {
        const rotated = await recorder.rotateIfNewGame(analysis);
        if (rotated) {
          memoryPath = customMemoryPath ?? recorder.memoryPath;
          analysis = await vision(...(onAnalysis ? ['--rank', before] : [before]));
        }
      }
      lastAnalysis = analysis;
      let phase = 'reading';
      if (allowSimulation && !analysis.move && analysis.candidates.length && !(propAlert && analysis.prop_alert?.triggered)) {
        recoveries++;
        await onAnalysis?.({ analysis, framePath: before, phase: 'recovering', verified, clicked, recoveries, scoutsUsed });
        for (let captureAttempt = 0; captureAttempt < 3; captureAttempt++) {
          await sleep(deepSearch ? 300 : 220, undefined, { signal });
          await capture(after);
          analysis = await vision('--recover', before, after, String(scouts));
          lastAnalysis = analysis;
          [before, after] = [after, before];
          if (analysis.stable) break;
        }
        if (!analysis.stable) {
          finalStopped = '连续画面发生变化，暂缓点击';
          return buildResult({ analysis, stopped: finalStopped });
        }
        phase = 'recovered';
      }
      await onAnalysis?.({ analysis, framePath: before, phase, verified, clicked, recoveries, scoutsUsed });
      if (!execute) return buildResult({ analysis });
      if (verified > 0 && analysis.visible === 0 && analysis.tray === 0) {
        finalCleared = true;
        if (recorder) {
          await recorder.recordStep({ framePath: before, analysis, phase: 'cleared', verified: false });
        }
        return buildResult({ analysis, boardCleared: true });
      }
      let move = analysis.move;
      if (!move && propAlert && analysis.prop_alert?.triggered) {
        const winPct = Math.round((analysis.prop_alert.best_win_prob ?? 0) * 100);
        const propName = analysis.prop_alert.recommended_prop ?? '洗牌或移出3张';
        finalStopped = `深算预警：常规走法存活率仅 ${winPct}%，建议先用「${propName}」道具再点继续，或关闭道具预警继续搏命`;
        if (recorder) {
          await recorder.recordStep({ framePath: before, analysis, phase: 'prop_alert', verified: false });
        }
        return buildResult({ analysis, stopped: finalStopped, propAlertTriggered: true });
      }
      if (!move && onUncertain && analysis.candidates.length) {
        const point = await onUncertain({ screenshot: before, ...analysis });
        const card = analysis.candidates.find(candidate => candidate.x === point?.x && candidate.y === point?.y);
        if (card) move = { card, strategy: 'vision_fallback' };
      }
      if (!move) {
        finalStopped = (adaptiveSearch || deepSearch) && analysis.tray === 6 && !analysis.candidates.length
          ? '卡槽占用 6 格，当前亮牌无法完成三消'
          : '画面中没有足够可靠的走法';
        if (recorder) {
          await recorder.recordStep({ framePath: before, analysis, phase: 'stopped', verified: false });
        }
        return buildResult({ analysis, stopped: finalStopped });
      }
      const { card, strategy } = move;
      if (!allowSimulation && strategy !== 'visible_triple') {
        finalStopped = '当前没有可确认的三消';
        return buildResult({ analysis, stopped: finalStopped });
      }
      signal?.throwIfAborted();
      await sky.click({ app: APP, x: card.x, y: card.y });
      clicked++;
      let outcome;
      const maxPolls = deepSearch ? 5 : 4;
      const pollDelay = deepSearch ? 180 : 160;
      for (let poll = 0; poll < maxPolls; poll++) {
        await sleep(pollDelay, undefined, { signal });
        await capture(after);
        try {
          outcome = await vision(before, after, String(card.x), String(card.y));
        } catch (error) {
          outcome = { verified: false, reason: error.message };
        }
        if (outcome.verified) break;
      }
      if (!outcome.verified) {
        finalStopped = '点击后的卡槽无法核对';
        if (recorder) {
          await recorder.recordStep({ framePath: before, analysis, phase: 'verify_failed', move, verified: false, outcome });
        }
        return buildResult({ analysis, outcome, stopped: finalStopped });
      }
      verified++;
      if (strategy === 'scout') scoutsUsed++;
      const cleared = outcome.observed_slots === analysis.tray - 2;
      if (cleared) {
        scouts = 1;
        triples++;
        firstClearStep ??= verified;
      } else if (strategy === 'scout') scouts--;
      if (recorder) {
        await recorder.recordStep({
          framePath: before,
          analysis,
          phase,
          move,
          verified: true,
          cleared,
          revealed: outcome.tracking?.new_bright ?? 0,
          outcome,
        });
      }
      await onMove?.({
        step: verified,
        ...move,
        tray: outcome.observed_slots,
        afterFramePath: after,
        revealed: outcome.tracking?.new_bright,
        posterior: outcome.tracking?.posterior,
        occlusion: outcome.tracking?.occlusion,
        cleared,
        firstClearStep,
        triples,
        clicked,
        recoveries,
        scoutsUsed,
      });
      [before, after] = [after, before];
    }
    finalStopped = '达到本次步数上限';
    return buildResult({ stopped: finalStopped });
  } catch (error) {
    finalStopped = formatStopReason(error, signal);
    return buildResult({ stopped: finalStopped });
  } finally {
    worker.close();
    if (recorder) {
      await recorder.finish({ stoppedReason: finalStopped, boardCleared: finalCleared, recoveries }).catch(() => {});
    }
    await rm(directory, { recursive: true, force: true });
  }
}
