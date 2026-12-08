import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { pathToFileURL, fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { formatStopReason, play } from './autoplay.mjs';
import { startDashboard } from './dashboard.mjs';

const fixture = fileURLToPath(new URL('../stop-board.jpeg', import.meta.url));
const python = process.env.TILE_PYTHON ?? 'python3';

function makeAfterFixture(temp) {
  const next = join(temp, 'after.jpeg');
  execFileSync(python, ['-c', `
import cv2,sys
image = cv2.imread(sys.argv[1])
image[819:900, 666:739] = image[819:900, 593:666].copy()
cv2.imwrite(sys.argv[2], image)
`, fixture, next]);
  return next;
}

async function waitForState(url, predicate, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  let last;
  while (Date.now() < deadline) {
    const res = await fetch(`${url}api/state`);
    last = await res.json();
    if (predicate(last)) return last;
    await sleep(60);
  }
  throw new Error(`Timed out waiting for dashboard state: ${JSON.stringify(last)}`);
}

async function postDashboard(url, path, body) {
  const origin = new URL(url).origin;
  return fetch(`${url}${path.replace(/^\//, '')}`, {
    method: 'POST',
    headers: { Origin: origin, 'x-dashboard': '1' },
    body,
  });
}

test('takes a fresh frame, resumes the known unlock, and verifies the click', { skip: !existsSync(fixture) }, async () => {
  const temp = await mkdtemp(join(tmpdir(), 'test-tile-autoplay-'));
  try {
    const next = makeAfterFixture(temp);
    const clicks = [];
    const phases = [];
    const moves = [];
    let captures = 0;
    const result = await play({
      async get_app_state() {
        const path = ++captures <= 2 ? fixture : next;
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(path).href },
        };
      },
      async click({ x, y }) { clicks.push([x, y]); },
    }, {
      execute: true, maxMoves: 1, python,
      onAnalysis: ({ phase }) => phases.push(phase),
      onMove: move => moves.push(move),
    });
    assert.deepEqual(phases, ['recovering', 'recovered']);
    assert.deepEqual(clicks, [[611, 560]]);
    assert.equal(result.verified, 1);
    assert.equal(result.clicked, 1);
    assert.equal(result.recoveries, 1);
    assert.equal(result.scoutsUsed, 0);
    assert.equal(result.boardCleared, false);
    assert.equal(result.stopped, '达到本次步数上限');
    assert.equal(result.stoppedReason, '达到本次步数上限');
    assert.ok(result.startedAt);
    assert.equal(result.stats.recoveries, 1);
    assert.equal(result.stats.verified, 1);
    assert.equal(moves[0].strategy, 'observed_unlock');
    assert.equal(moves[0].tray, 4);
  } finally {
    await rm(temp, { recursive: true, force: true });
  }
});

test('window-switch and permission errors stop autoplay cleanly with Chinese reason', { skip: !existsSync(fixture) }, async () => {
  // Case 1: get_app_state reports window not frontmost
  const notFrontmost = await play({
    async get_app_state() {
      return {
        text: 'Window: "羊了个羊：星球", App: WeChat.',
        screenshot: { url: pathToFileURL(fixture).href },
        frontmost: false,
      };
    },
    async click() { throw new Error('should not click'); },
  }, { execute: true, maxMoves: 1, python });
  assert.equal(notFrontmost.clicked, 0);
  assert.equal(notFrontmost.verified, 0);
  assert.match(notFrontmost.stopped, /前台/);
  assert.equal(notFrontmost.stoppedReason, notFrontmost.stopped);

  // Case 2: click throws window-switched error after recovery
  let captures = 0;
  const switchedBeforeClick = await play({
    async get_app_state() {
      captures++;
      return {
        text: 'Window: "羊了个羊：星球", App: WeChat.',
        screenshot: { url: pathToFileURL(fixture).href },
        frontmost: true,
      };
    },
    async click() {
      throw new Error('微信小游戏窗口已切换，取消点击');
    },
  }, { execute: true, maxMoves: 1, python });
  assert.equal(switchedBeforeClick.clicked, 0);
  assert.equal(switchedBeforeClick.verified, 0);
  assert.equal(switchedBeforeClick.recoveries, 1);
  assert.equal(switchedBeforeClick.stopped, '微信小游戏窗口已切换，取消点击');
  assert.equal(switchedBeforeClick.stats.stoppedReason, '微信小游戏窗口已切换，取消点击');
  assert.ok(captures >= 2);

  // Case 3: English permission error codes map to clear Chinese reasons
  const permDenied = await play({
    async get_app_state() {
      const err = new Error('screencapture failed');
      err.code = 'SCREEN_RECORDING_DENIED';
      throw err;
    },
    async click() {},
  }, { execute: true, maxMoves: 1, python });
  assert.match(permDenied.stopped, /屏幕录制权限/);
  assert.match(formatStopReason({ code: 'AX_NOT_TRUSTED', message: 'not trusted' }), /辅助功能权限/);
  assert.match(formatStopReason({ code: 'WINDOW_NOT_FRONTMOST', message: 'not frontmost' }), /前台/);
});

test('dashboard runs native controller directly in-process without runLiveWorker and reports driver/stats', { skip: !existsSync(fixture) }, async () => {
  const temp = await mkdtemp(join(tmpdir(), 'test-tile-dash-native-'));
  let dash;
  try {
    const next = makeAfterFixture(temp);
    let captures = 0;
    const clicks = [];
    let statusState = {
      platform: 'darwin',
      supported: true,
      permissions: { screenRecording: true, accessibility: false },
      windowFound: true,
      frontmost: false,
      windowId: 42,
      windowTitle: '羊了个羊：星球',
      bounds: { x: 100, y: 100, width: 491.5, height: 527 },
      error: null,
    };
    const nativeDriver = {
      isNative: true,
      mode: 'macos-native',
      async checkStatus() { return { ...statusState }; },
      async get_app_state() {
        const path = ++captures <= 2 ? fixture : next;
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(path).href },
          frontmost: true,
        };
      },
      async click({ x, y }) { clicks.push([x, y]); },
      async close() {},
    };

    dash = await startDashboard(nativeDriver, { python, port: 0, maxMoves: 1 });

    // Initial /api/state includes driver status and permissions
    const initial = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(initial.connected, true);
    assert.equal(initial.controlMode, 'macos-native');
    assert.equal(initial.driver.mode, 'macos-native');
    assert.equal(initial.driver.permissions.screenRecording, true);
    assert.equal(initial.driver.permissions.accessibility, false);
    assert.equal(initial.driver.windowFound, true);
    assert.equal(initial.driver.frontmost, false);
    assert.ok(initial.driver.hints.some(h => h.includes('辅助功能')));

    // CSRF guard on POST /api/driver-check
    const forbidden = await fetch(`${dash.url}api/driver-check`, { method: 'POST' });
    assert.equal(forbidden.status, 403);

    // Update permissions & window state, then refresh via POST /api/driver-check
    statusState = {
      ...statusState,
      permissions: { screenRecording: true, accessibility: true },
      frontmost: true,
    };
    const checkRes = await postDashboard(dash.url, '/api/driver-check');
    assert.equal(checkRes.status, 200);
    const checkJson = await checkRes.json();
    assert.equal(checkJson.ok, true);
    assert.equal(checkJson.driver.canClick, true);
    assert.equal(checkJson.driver.frontmost, true);

    // GET /api/driver-status returns fresh status too
    const driverStatusRes = await fetch(`${dash.url}api/driver-status`);
    assert.equal(driverStatusRes.status, 200);
    const driverStatus = await driverStatusRes.json();
    assert.equal(driverStatus.permissions.accessibility, true);

    // POST /api/start executes directly in-process — NO runLiveWorker() call!
    const startRes = await postDashboard(dash.url, '/api/start');
    assert.equal(startRes.status, 202);
    const finished = await waitForState(dash.url, s => !s.running && s.phase === 'stopped');
    assert.equal(finished.queued, false);
    assert.equal(finished.count, 1);
    assert.equal(finished.stats.clicked, 1);
    assert.equal(finished.stats.verified, 1);
    assert.equal(finished.stats.recoveries, 1);
    assert.equal(finished.stats.stoppedReason, '达到本次步数上限');
    assert.deepEqual(clicks, [[611, 560]]);
  } finally {
    await dash?.close();
    await rm(temp, { recursive: true, force: true });
  }
});

test('dashboard keeps Codex queued mode compatibility via runLiveWorker', { skip: !existsSync(fixture) }, async () => {
  let dash;
  try {
    const codexSky = {
      async get_app_state() {
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(fixture).href },
        };
      },
      async click() { throw new Error('preview should not click'); },
    };
    dash = await startDashboard(codexSky, { python, port: 0 });
    const initial = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(initial.connected, true);
    assert.equal(initial.controlMode, 'codex-sky');
    assert.equal(initial.driver.mode, 'codex-sky');

    const previewRes = await postDashboard(dash.url, '/api/preview');
    assert.equal(previewRes.status, 202);

    const queuedState = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(queuedState.queued, true);
    assert.equal(queuedState.phase, 'queued');

    const workerResult = await dash.runLiveWorker({ waitMs: 5_000 });
    assert.equal(workerResult.phase, 'ready');
    const finalState = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(finalState.queued, false);
    assert.equal(finalState.phase, 'ready');
    assert.equal(finalState.stats.recoveries, 1);
    assert.ok(finalState.analysis);
  } finally {
    await dash?.close();
  }
});

test('dashboard offline mode reports offline driver status and still supports screenshot replay', { skip: !existsSync(fixture) }, async () => {
  let dash;
  try {
    dash = await startDashboard(null, { python, port: 0, nativeControl: false });
    const state = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(state.connected, false);
    assert.equal(state.controlMode, 'offline');
    assert.equal(state.driver.mode, 'offline');

    const startRes = await postDashboard(dash.url, '/api/start');
    assert.equal(startRes.status, 400);

    const bytes = await readFile(fixture);
    const replayRes = await postDashboard(dash.url, '/api/replay', bytes);
    assert.equal(replayRes.status, 202);
    const done = await waitForState(dash.url, s => !s.running && s.phase === 'ready');
    assert.ok(done.analysis);
    assert.ok(done.frameId >= 1);
  } finally {
    await dash?.close();
  }
});

test('dashboard auto-attaches real macOS native controller when sky is null on darwin', { skip: process.platform !== 'darwin' }, async () => {
  let dash;
  try {
    dash = await startDashboard(null, { python, port: 0 });
    const state = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(state.connected, true);
    assert.equal(state.controlMode, 'macos-native');
    assert.equal(state.driver.mode, 'macos-native');
    assert.equal(state.driver.isNative, true);
    assert.equal(state.driver.supported, true);
    assert.equal(typeof state.driver.permissions.screenRecording, 'boolean');
    assert.equal(typeof state.driver.permissions.accessibility, 'boolean');
    assert.equal(typeof state.driver.windowFound, 'boolean');
    assert.equal(typeof state.driver.frontmost, 'boolean');
    assert.ok(Array.isArray(state.driver.hints) && state.driver.hints.length > 0);

    const checkRes = await postDashboard(dash.url, '/api/driver-check');
    assert.equal(checkRes.status, 200);
    const checked = await checkRes.json();
    assert.equal(checked.ok, true);
    assert.equal(checked.driver.mode, 'macos-native');

    const html = await (await fetch(dash.url)).text();
    assert.match(html, /id="driver-badge"/);
    assert.match(html, /id="check-driver"/);
    assert.match(html, /id="recoveries"/);
    assert.match(html, /id="stop-reason"/);
    assert.match(html, /id="phase-pill"/);
  } finally {
    await dash?.close();
  }
});

test('preview works when WeChat window is not frontmost while execute still enforces frontmost', { skip: !existsSync(fixture) }, async () => {
  let dash;
  try {
    const seenRequireFrontmost = [];
    const nativeDriver = {
      isNative: true,
      mode: 'macos-native',
      async checkStatus() {
        return {
          platform: 'darwin',
          supported: true,
          permissions: { screenRecording: true, accessibility: true },
          windowFound: true,
          frontmost: false,
          windowId: 77,
          windowTitle: '羊了个羊：星球',
          bounds: { x: 0, y: 0, width: 983, height: 1054 },
          error: null,
        };
      },
      async get_app_state({ requireFrontmost } = {}) {
        seenRequireFrontmost.push(requireFrontmost);
        if (requireFrontmost) {
          throw new Error('微信小游戏窗口已切离前台（当前前台：Safari），已暂停操作');
        }
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(fixture).href },
          frontmost: false,
        };
      },
      async click() { throw new Error('preview should not click'); },
      async close() {},
    };

    dash = await startDashboard(nativeDriver, { python, port: 0, maxMoves: 1 });
    const previewRes = await postDashboard(dash.url, '/api/preview');
    assert.equal(previewRes.status, 202);
    const previewDone = await waitForState(dash.url, s => !s.running && s.phase === 'ready');
    assert.ok(previewDone.analysis);
    assert.ok(previewDone.frameId >= 1);
    assert.ok(seenRequireFrontmost.length > 0 && seenRequireFrontmost.every(v => v === false));

    seenRequireFrontmost.length = 0;
    const startRes = await postDashboard(dash.url, '/api/start');
    assert.equal(startRes.status, 202);
    const startStopped = await waitForState(dash.url, s => !s.running && s.phase === 'stopped');
    assert.deepEqual(seenRequireFrontmost, [true]);
    assert.match(startStopped.stats.stoppedReason, /前台/);
  } finally {
    await dash?.close();
  }
});

test('startDashboard cleans up server and signal listeners if initial replayPath fails', async () => {
  const beforeSigint = process.listenerCount('SIGINT');
  const beforeSigterm = process.listenerCount('SIGTERM');
  await assert.rejects(
    () => startDashboard(null, { python, port: 0, nativeControl: false, replayPath: '/nonexistent/missing-replay.jpeg' }),
  );
  assert.equal(process.listenerCount('SIGINT'), beforeSigint);
  assert.equal(process.listenerCount('SIGTERM'), beforeSigterm);
});

test('POST /api/start waits for foreground via waitForFrontmost and auto-starts once frontmost', { skip: !existsSync(fixture) }, async () => {
  const temp = await mkdtemp(join(tmpdir(), 'test-tile-wait-frontmost-'));
  let dash;
  try {
    const next = makeAfterFixture(temp);
    let captures = 0;
    const clicks = [];
    let releaseWait;
    const waitGate = new Promise(resolve => { releaseWait = resolve; });
    let waitCalled = false;
    let isFrontmost = false;

    const nativeDriver = {
      isNative: true,
      mode: 'macos-native',
      async checkStatus() {
        return {
          platform: 'darwin',
          supported: true,
          permissions: { screenRecording: true, accessibility: true },
          windowFound: true,
          frontmost: isFrontmost,
          windowId: 88,
          windowTitle: '羊了个羊：星球',
          bounds: { x: 0, y: 0, width: 983, height: 1054 },
          error: null,
        };
      },
      async waitForFrontmost({ signal, autoActivateAfterMs, onStatus } = {}) {
        waitCalled = true;
        assert.equal(autoActivateAfterMs, 1500);
        const waitingStatus = await this.checkStatus();
        onStatus?.({ stage: 'waiting', elapsedMs: 100, remainingMs: 1400, autoActivateAfterMs, status: waitingStatus });
        await waitGate;
        signal?.throwIfAborted();
        onStatus?.({ stage: 'activating', status: waitingStatus });
        isFrontmost = true;
        const readyStatus = { ...waitingStatus, frontmost: true };
        onStatus?.({ stage: 'ready', status: readyStatus });
        return readyStatus;
      },
      async get_app_state() {
        const path = ++captures <= 2 ? fixture : next;
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(path).href },
          frontmost: true,
        };
      },
      async click({ x, y }) { clicks.push([x, y]); },
      async close() {},
    };

    dash = await startDashboard(nativeDriver, { python, port: 0, maxMoves: 1 });
    const startRes = await postDashboard(dash.url, '/api/start');
    assert.equal(startRes.status, 202);

    const waitingState = await waitForState(dash.url, s => s.phase === 'waiting');
    assert.equal(waitCalled, true);
    assert.equal(waitingState.running, true);
    assert.equal(waitingState.mode, 'live');
    assert.match(waitingState.status, /等待切回/);
    assert.equal(clicks.length, 0);

    releaseWait();
    const finished = await waitForState(dash.url, s => !s.running && s.phase === 'stopped');
    assert.equal(finished.count, 1);
    assert.equal(finished.stats.verified, 1);
    assert.equal(finished.driver.frontmost, true);
    assert.deepEqual(clicks, [[611, 560]]);
  } finally {
    await dash?.close();
    await rm(temp, { recursive: true, force: true });
  }
});

test('POST /api/stop cancels cleanly while waiting for foreground', async () => {
  let dash;
  try {
    let getAppStateCalled = false;
    const nativeDriver = {
      isNative: true,
      mode: 'macos-native',
      async checkStatus() {
        return {
          platform: 'darwin',
          supported: true,
          permissions: { screenRecording: true, accessibility: true },
          windowFound: true,
          frontmost: false,
          windowId: 89,
          windowTitle: '羊了个羊：星球',
          bounds: { x: 0, y: 0, width: 983, height: 1054 },
          error: null,
        };
      },
      async waitForFrontmost({ signal, onStatus } = {}) {
        onStatus?.({ stage: 'waiting', elapsedMs: 0, remainingMs: 1500, autoActivateAfterMs: 1500 });
        await sleep(10_000, undefined, { signal });
      },
      async get_app_state() {
        getAppStateCalled = true;
        throw new Error('should not capture after cancel');
      },
      async click() { throw new Error('should not click after cancel'); },
      async close() {},
    };

    dash = await startDashboard(nativeDriver, { python, port: 0, maxMoves: 1 });
    const startRes = await postDashboard(dash.url, '/api/start');
    assert.equal(startRes.status, 202);

    await waitForState(dash.url, s => s.phase === 'waiting' && s.running);

    const stopRes = await postDashboard(dash.url, '/api/stop');
    assert.equal(stopRes.status, 202);

    const stopped = await waitForState(dash.url, s => !s.running && s.phase === 'stopped');
    assert.equal(stopped.status, '已暂停');
    assert.equal(stopped.stats.stoppedReason, '已暂停');
    assert.equal(getAppStateCalled, false);
  } finally {
    await dash?.close();
  }
});

test('mid-run window switch after waitForFrontmost still pauses autoplay safely', { skip: !existsSync(fixture) }, async () => {
  let dash;
  try {
    let captures = 0;
    let clickCalled = false;
    const nativeDriver = {
      isNative: true,
      mode: 'macos-native',
      async checkStatus() {
        return {
          platform: 'darwin',
          supported: true,
          permissions: { screenRecording: true, accessibility: true },
          windowFound: true,
          frontmost: captures === 0,
          windowId: 90,
          windowTitle: '羊了个羊：星球',
          bounds: { x: 0, y: 0, width: 983, height: 1054 },
          error: null,
        };
      },
      async waitForFrontmost({ onStatus } = {}) {
        const ready = {
          platform: 'darwin',
          supported: true,
          permissions: { screenRecording: true, accessibility: true },
          windowFound: true,
          frontmost: true,
          windowId: 90,
          windowTitle: '羊了个羊：星球',
          bounds: { x: 0, y: 0, width: 983, height: 1054 },
          error: null,
        };
        onStatus?.({ stage: 'ready', status: ready });
        return ready;
      },
      async get_app_state() {
        captures++;
        if (captures === 1) {
          return {
            text: 'Window: "羊了个羊：星球", App: WeChat.',
            screenshot: { url: pathToFileURL(fixture).href },
            frontmost: true,
          };
        }
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(fixture).href },
          frontmost: false,
        };
      },
      async click() { clickCalled = true; },
      async close() {},
    };

    dash = await startDashboard(nativeDriver, { python, port: 0, maxMoves: 1 });
    const startRes = await postDashboard(dash.url, '/api/start');
    assert.equal(startRes.status, 202);

    const stopped = await waitForState(dash.url, s => !s.running && s.phase === 'stopped');
    assert.equal(clickCalled, false);
    assert.equal(stopped.stats.clicked, 0);
    assert.match(stopped.stats.stoppedReason, /前台/);
  } finally {
    await dash?.close();
  }
});

test('play passes --memory across steps and dashboard /api/state exposes hints, stack_depth, and chained unlock metadata', { skip: !existsSync(fixture) }, async () => {
  const temp = await mkdtemp(join(tmpdir(), 'test-tile-memory-'));
  let dash;
  try {
    const next = makeAfterFixture(temp);
    const memoryPath = join(temp, 'session-memory.json');
    let captures = 0;
    const result = await play({
      async get_app_state() {
        const path = ++captures <= 2 ? fixture : next;
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(path).href },
          frontmost: true,
        };
      },
      async click() {},
    }, { execute: true, maxMoves: 1, python, memoryPath });

    assert.equal(result.verified, 1);
    assert.equal(existsSync(memoryPath), true);
    const persisted = JSON.parse(await readFile(memoryPath, 'utf8'));
    assert.equal(typeof persisted, 'object');
    assert.ok(persisted && Object.keys(persisted).length > 0);
    assert.ok(Array.isArray(result.analysis?.hints) && result.analysis.hints.length > 0);
    assert.ok(result.analysis.hints.some(h => h.layer === 1 && typeof h.confidence === 'number'));

    // Also verify dashboard /api/state passes through every-turn hints, stack_depth & unlock chain fields
    dash = await startDashboard({
      isNative: true,
      mode: 'macos-native',
      async checkStatus() {
        return {
          platform: 'darwin',
          supported: true,
          permissions: { screenRecording: true, accessibility: true },
          windowFound: true,
          frontmost: false,
          windowId: 91,
          windowTitle: '羊了个羊：星球',
          bounds: { x: 0, y: 0, width: 983, height: 1054 },
          error: null,
        };
      },
      async get_app_state() {
        return {
          text: 'Window: "羊了个羊：星球", App: WeChat.',
          screenshot: { url: pathToFileURL(fixture).href },
          frontmost: false,
        };
      },
      async click() {},
      async close() {},
    }, { python, port: 0 });

    const previewRes = await postDashboard(dash.url, '/api/preview');
    assert.equal(previewRes.status, 202);
    const ready = await waitForState(dash.url, s => !s.running && s.phase === 'ready');
    assert.ok(Array.isArray(ready.analysis?.hints) && ready.analysis.hints.length > 0);
    assert.ok(ready.analysis.hints.some(h => h.layer === 1 || h.layer === 2));
    assert.ok(ready.analysis.rankings.some(r => typeof r.card?.stack_depth === 'number'));
    assert.ok(typeof ready.analysis.move?.card?.stack_depth === 'number');
    assert.ok(ready.analysis.rankings.some(r => r.unlock && Array.isArray(r.unlock.chain_path)));

    const [html, appJs] = await Promise.all([
      (await fetch(dash.url)).text(),
      (await fetch(`${dash.url}app.js`)).text(),
    ]);
    assert.match(html, /id="dark-hints"/);
    assert.match(appJs, /chained_unlock/);
    assert.match(appJs, /strategic_dig/);
  } finally {
    await dash?.close();
    await rm(temp, { recursive: true, force: true });
  }
});

test('dashboard exposes ML status, enforces CSRF, and runs real arena and self-play training cycles', async () => {
  const temp = await mkdtemp(join(tmpdir(), 'test-tile-ml-dash-'));
  let dash;
  try {
    const tempWeights = join(temp, 'test_weights.npz');
    // 1. Check real pre-trained model_weights.npz metadata + arena via default weightsPath
    dash = await startDashboard(null, { python, port: 0, nativeControl: false });
    const statusRes = await fetch(`${dash.url}api/ml/status`);
    assert.equal(statusRes.status, 200);
    const mlStatus = await statusRes.json();
    assert.equal(typeof mlStatus.modelLoaded, 'boolean');
    if (existsSync(fileURLToPath(new URL('./model_weights.npz', import.meta.url)))) {
      assert.equal(mlStatus.modelLoaded, true);
      assert.ok(mlStatus.metadata && typeof mlStatus.metadata.best_arena_win_rate === 'number');
    }

    const stateRes = await (await fetch(`${dash.url}api/state`)).json();
    assert.ok(stateRes.ml && typeof stateRes.ml.modelLoaded === 'boolean');

    // CSRF rejection on ML endpoints
    for (const endpoint of ['api/ml/train', 'api/ml/arena', 'api/ml/stop']) {
      const bad = await fetch(`${dash.url}${endpoint}`, { method: 'POST' });
      assert.equal(bad.status, 403);
    }

    // Fast real arena benchmark via POST /api/ml/arena
    const arenaStart = await postDashboard(dash.url, '/api/ml/arena', JSON.stringify({ episodes: 4, seed: 123 }));
    assert.equal(arenaStart.status, 202);
    const arenaDone = await waitForState(dash.url, s => !s.ml.arena.running, 30_000);
    assert.equal(arenaDone.ml.arena.error, null);
    assert.equal(arenaDone.ml.arena.lastResult?.event, 'arena');
    assert.equal(arenaDone.ml.arena.lastResult?.episodes, 4);
    assert.ok(arenaDone.ml.arena.lastResult?.by_archetype?.pyramid_blind);

    await dash.close();

    // 2. Fast real self-play training smoke cycle into isolated tempWeights (never touching model_weights.npz)
    dash = await startDashboard(null, { python, port: 0, nativeControl: false, weightsPath: tempWeights });
    const emptyMl = await (await fetch(`${dash.url}api/ml/status`)).json();
    assert.equal(emptyMl.modelLoaded, false);

    const trainStart = await postDashboard(dash.url, '/api/ml/train', JSON.stringify({ iterations: 1, episodes: 4 }));
    assert.equal(trainStart.status, 202);
    const trainDone = await waitForState(dash.url, s => !s.ml.training.running, 45_000);
    assert.equal(trainDone.ml.training.phase, 'completed');
    assert.equal(trainDone.ml.training.error, null);
    assert.equal(trainDone.ml.training.history.length, 1);
    assert.equal(trainDone.ml.modelLoaded, true);
    assert.equal(existsSync(tempWeights), true);
  } finally {
    await dash?.close();
    await rm(temp, { recursive: true, force: true });
  }
});

test('UI renders L3 dark hints, blind-pile badges, ml_policy/belief_mcts labels, and ML training panel', async () => {
  const secondRound = fileURLToPath(new URL('../second-round-stall.jpeg', import.meta.url));
  const liveBoard = fileURLToPath(new URL('../live-board.jpeg', import.meta.url));
  let dash;
  try {
    dash = await startDashboard(null, { python, port: 0, nativeControl: false });
    const [html, appJs] = await Promise.all([
      (await fetch(dash.url)).text(),
      (await fetch(`${dash.url}app.js`)).text(),
    ]);
    assert.match(html, /id="blind-piles"/);
    assert.match(html, /id="ml-train"/);
    assert.match(html, /id="ml-arena"/);
    assert.match(html, /id="ml-stop"/);
    assert.match(html, /5 类关卡通关率对比/);
    assert.match(appJs, /5 类通用 3D 关卡/);
    assert.match(appJs, /`暗\$\{rawLayer\}\$\{conf\}`/);
    assert.match(appJs, /L4\+:\$\{l4PlusCount\}/);
    assert.match(appJs, /盲堆×/);
    assert.match(appJs, /ml_policy:\s*'模型策略'/);
    assert.match(appJs, /belief_mcts:\s*'信念树搜索'/);
    assert.match(appJs, /endgame_exact:\s*'识别盘面可解'/);
    assert.match(appJs, /wechat_real_mirror:\s*'微信真实镜像'/);
    assert.match(appJs, /模型局面评分/);
    assert.match(appJs, /模型候选评分/);

    if (existsSync(secondRound)) {
      const replay1 = await postDashboard(dash.url, '/api/replay', await readFile(secondRound));
      assert.equal(replay1.status, 202);
      const done1 = await waitForState(dash.url, s => !s.running && s.phase === 'ready');
      assert.ok(done1.analysis.hints.some(h => h.layer === 3));
      assert.ok(done1.analysis.hints.some(h => h.layer >= 4));
      assert.equal(typeof done1.analysis.ml_win_prob, 'number');
    }
    if (existsSync(liveBoard)) {
      const replay2 = await postDashboard(dash.url, '/api/replay', await readFile(liveBoard));
      assert.equal(replay2.status, 202);
      const done2 = await waitForState(dash.url, s => !s.running && s.phase === 'ready');
      assert.ok(Array.isArray(done2.analysis.blind_piles) && done2.analysis.blind_piles.length >= 2);
      assert.ok(done2.analysis.rankings.some(r => (r.card?.blind_pile_len ?? 0) > 0));
    }
  } finally {
    await dash?.close();
  }
});
