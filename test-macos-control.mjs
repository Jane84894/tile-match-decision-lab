import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { readdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  createMacOSController,
  mapImagePointToScreen,
  parseBridgePayload,
  readImageDimensions,
  selectTargetWindow,
} from './macos-control.mjs';

function makeFakePng(width, height) {
  const buf = Buffer.alloc(33);
  Buffer.from('89504e470d0a1a0a', 'hex').copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write('IHDR', 12, 'ascii');
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  return buf;
}

function makeFakeJpeg(width, height) {
  const buf = Buffer.alloc(20);
  buf[0] = 0xff;
  buf[1] = 0xd8; // SOI
  buf[2] = 0xff;
  buf[3] = 0xc0; // SOF0
  buf.writeUInt16BE(11, 4); // segment length
  buf[6] = 8; // precision
  buf.writeUInt16BE(height, 7);
  buf.writeUInt16BE(width, 9);
  buf[17] = 0xff;
  buf[18] = 0xd9; // EOI
  return buf;
}

function makePayload({
  screenRecording = true,
  accessibility = true,
  frontmostApp = { pid: 1362, name: 'WeChat', bundleId: 'com.tencent.xinWeChat' },
  windows = [
    {
      windowId: 100,
      ownerName: 'Window Server',
      ownerPid: 636,
      title: 'Menubar',
      layer: 24,
      alpha: 1,
      isOnscreen: true,
      zIndex: 0,
      bounds: { x: 0, y: 0, width: 2560, height: 30 },
    },
    {
      windowId: 18322,
      ownerName: 'WeChat',
      ownerPid: 1362,
      title: '羊了个羊：星球',
      layer: 0,
      alpha: 1,
      isOnscreen: true,
      zIndex: 1,
      bounds: { x: 112, y: 210, width: 983, height: 1054 },
    },
    {
      windowId: 10804,
      ownerName: 'ChatGPT',
      ownerPid: 64394,
      title: '羊了个羊：星球 攻略',
      layer: 0,
      alpha: 1,
      isOnscreen: true,
      zIndex: 2,
      bounds: { x: 1200, y: 30, width: 1200, height: 1400 },
    },
  ],
} = {}) {
  return {
    platform: 'darwin',
    permissions: { screenRecording, accessibility },
    frontmostApp,
    windows,
  };
}

test('parseBridgePayload parses JSON string, Quartz keys, and rejects invalid payloads', () => {
  const fromJson = parseBridgePayload(JSON.stringify({
    platform: 'darwin',
    permissions: { screenRecording: true, accessibility: false },
    frontmostApp: { pid: 1362, name: 'WeChat', bundleId: 'com.tencent.xinWeChat' },
    windows: [
      {
        kCGWindowNumber: 42,
        kCGWindowOwnerName: '微信',
        kCGWindowOwnerPID: 1362,
        kCGWindowName: '羊了个羊：星球',
        kCGWindowLayer: 0,
        kCGWindowAlpha: 1,
        kCGWindowBounds: { X: 10, Y: 20, Width: 983, Height: 1054 },
      },
    ],
  }));

  assert.equal(fromJson.permissions.screenRecording, true);
  assert.equal(fromJson.permissions.accessibility, false);
  assert.equal(fromJson.windows.length, 1);
  assert.deepEqual(fromJson.windows[0].bounds, { x: 10, y: 20, width: 983, height: 1054 });
  assert.equal(fromJson.windows[0].windowId, 42);
  assert.equal(fromJson.windows[0].ownerName, '微信');

  assert.throws(() => parseBridgePayload(''), /为空/);
  assert.throws(() => parseBridgePayload('{bad json'), /JSON/);
  assert.throws(() => parseBridgePayload(JSON.stringify({ error: '桥接失败' })), /桥接失败/);
});

test('readImageDimensions parses PNG and JPEG headers and rejects corrupt data', () => {
  assert.deepEqual(readImageDimensions(makeFakePng(1966, 2108)), { width: 1966, height: 2108, format: 'png' });
  assert.deepEqual(readImageDimensions(makeFakeJpeg(983, 1054)), { width: 983, height: 1054, format: 'jpeg' });
  assert.throws(() => readImageDimensions(Buffer.from('not an image')), /不完整|有效/);
  assert.throws(() => readImageDimensions(Buffer.alloc(32, 0)), /有效/);
});

test('selectTargetWindow matches WeChat/微信 owners, ignores other apps, and detects frontmost accurately', () => {
  // Active WeChat mini-game window behind menubar (layer 24)
  const active = selectTargetWindow(makePayload());
  assert.equal(active.window?.windowId, 18322);
  assert.equal(active.frontmost, true);

  // Chinese owner name 微信
  const zhOwner = selectTargetWindow(makePayload({
    windows: [
      {
        windowId: 9001,
        ownerName: '微信',
        ownerPid: 1362,
        title: '羊了个羊：星球',
        layer: 0,
        alpha: 1,
        isOnscreen: true,
        zIndex: 0,
        bounds: { x: 50, y: 80, width: 983, height: 1054 },
      },
    ],
  }));
  assert.equal(zhOwner.window?.windowId, 9001);
  assert.equal(zhOwner.frontmost, true);

  // Another app (ChatGPT) with matching title must NOT be selected
  const wrongOwnerOnly = selectTargetWindow(makePayload({
    windows: [
      {
        windowId: 10804,
        ownerName: 'ChatGPT',
        ownerPid: 64394,
        title: '羊了个羊：星球',
        layer: 0,
        alpha: 1,
        isOnscreen: true,
        zIndex: 0,
        bounds: { x: 100, y: 100, width: 1200, height: 1000 },
      },
      {
        windowId: 238,
        ownerName: 'WeCom',
        ownerPid: 1368,
        title: '羊了个羊：星球',
        layer: 0,
        alpha: 1,
        isOnscreen: true,
        zIndex: 1,
        bounds: { x: 100, y: 100, width: 1200, height: 1000 },
      },
    ],
  }));
  assert.equal(wrongOwnerOnly.window, null);
  assert.equal(wrongOwnerOnly.frontmost, false);

  // Switched to another app -> window found, frontmost = false
  const switchedApp = selectTargetWindow(makePayload({
    frontmostApp: { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
  }));
  assert.equal(switchedApp.window?.windowId, 18322);
  assert.equal(switchedApp.frontmost, false);

  // WeChat main chat window stacked IN FRONT of the mini-game window -> frontmost = false
  const switchedWeChatWindow = selectTargetWindow(makePayload({
    frontmostApp: { pid: 1362, name: 'WeChat', bundleId: 'com.tencent.xinWeChat' },
    windows: [
      {
        windowId: 18300,
        ownerName: 'WeChat',
        ownerPid: 1362,
        title: '微信',
        layer: 0,
        alpha: 1,
        isOnscreen: true,
        zIndex: 1,
        bounds: { x: 50, y: 50, width: 900, height: 700 },
      },
      {
        windowId: 18322,
        ownerName: 'WeChat',
        ownerPid: 1362,
        title: '羊了个羊：星球',
        layer: 0,
        alpha: 1,
        isOnscreen: true,
        zIndex: 2,
        bounds: { x: 112, y: 210, width: 983, height: 1054 },
      },
    ],
  }));
  assert.equal(switchedWeChatWindow.window?.windowId, 18322);
  assert.equal(switchedWeChatWindow.frontmost, false);
});

test('mapImagePointToScreen handles 1x, Retina 2x, non-integer scale, negative monitors, and out-of-bounds guards', () => {
  const bounds = { x: 112, y: 210, width: 983, height: 1054 };

  // 1x scaling
  assert.deepEqual(
    mapImagePointToScreen({ x: 611, y: 560, bounds, scaleX: 1, scaleY: 1, imageWidth: 983, imageHeight: 1054 }),
    { x: 723, y: 770, localX: 611, localY: 560 },
  );

  // Retina 2x scaling
  assert.deepEqual(
    mapImagePointToScreen({ x: 1222, y: 1120, bounds, scaleX: 2, scaleY: 2, imageWidth: 1966, imageHeight: 2108 }),
    { x: 723, y: 770, localX: 611, localY: 560 },
  );

  // Non-integer scaling (e.g. 1.5x scaled display)
  const scaled = mapImagePointToScreen({
    x: 916.5,
    y: 840,
    bounds,
    scaleX: 1.5,
    scaleY: 1.5,
    imageWidth: 1475,
    imageHeight: 1581,
  });
  assert.ok(Math.abs(scaled.x - 723) < 1e-6);
  assert.ok(Math.abs(scaled.y - 770) < 1e-6);

  // Secondary display with negative origin
  const neg = mapImagePointToScreen({
    x: 400,
    y: 300,
    bounds: { x: -1280, y: -200, width: 983, height: 1054 },
    scaleX: 2,
    scaleY: 2,
  });
  assert.deepEqual(neg, { x: -1080, y: -50, localX: 200, localY: 150 });

  // Out-of-bounds guards
  assert.throws(
    () => mapImagePointToScreen({ x: -1, y: 100, bounds, scaleX: 2, scaleY: 2, imageWidth: 1966, imageHeight: 2108 }),
    /超出/,
  );
  assert.throws(
    () => mapImagePointToScreen({ x: 1966, y: 100, bounds, scaleX: 2, scaleY: 2, imageWidth: 1966, imageHeight: 2108 }),
    /超出/,
  );
  assert.throws(
    () => mapImagePointToScreen({ x: 2000, y: 100, bounds, scaleX: 2, scaleY: 2 }),
    /超出微信小游戏窗口范围/,
  );
  assert.throws(
    () => mapImagePointToScreen({ x: Number.NaN, y: 100, bounds, scaleX: 2, scaleY: 2 }),
    /无效/,
  );
  assert.throws(
    () => mapImagePointToScreen({ x: 100, y: 100, bounds, scaleX: 0, scaleY: 2 }),
    /缩放比例无效/,
  );
});

test('checkStatus never throws and reports structured Chinese guidance for permissions, missing window, and non-macOS', async () => {
  // Non-macOS
  const linuxCtrl = createMacOSController({ platform: 'linux' });
  assert.equal(linuxCtrl.isNative, true);
  assert.equal(linuxCtrl.mode, 'macos-native');
  const linuxStatus = await linuxCtrl.checkStatus();
  assert.equal(linuxStatus.supported, false);
  assert.equal(linuxStatus.platform, 'linux');
  assert.equal(linuxStatus.windowFound, false);
  assert.match(linuxStatus.error, /macOS/);

  // Missing both permissions
  const noPermsCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ screenRecording: false, accessibility: false, windows: [] }) },
  });
  const noPerms = await noPermsCtrl.checkStatus();
  assert.equal(noPerms.supported, true);
  assert.deepEqual(noPerms.permissions, { screenRecording: false, accessibility: false });
  assert.match(noPerms.error, /屏幕录制/);
  assert.match(noPerms.error, /辅助功能/);

  // Missing Screen Recording only
  const noScreenCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ screenRecording: false, accessibility: true, windows: [] }) },
  });
  const noScreen = await noScreenCtrl.checkStatus();
  assert.match(noScreen.error, /屏幕录制/);

  // Permissions granted, window not found
  const noWinCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ windows: [] }) },
  });
  const noWin = await noWinCtrl.checkStatus();
  assert.equal(noWin.windowFound, false);
  assert.equal(noWin.windowId, null);
  assert.equal(noWin.bounds, null);
  assert.match(noWin.error, /未检测到微信小游戏窗口/);

  // Window found, missing Accessibility only
  const noAxCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ screenRecording: true, accessibility: false }) },
  });
  const noAx = await noAxCtrl.checkStatus();
  assert.equal(noAx.windowFound, true);
  assert.equal(noAx.windowId, 18322);
  assert.match(noAx.error, /辅助功能/);

  // Ready state
  const okCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload() },
  });
  const ok = await okCtrl.checkStatus();
  assert.equal(ok.supported, true);
  assert.equal(ok.windowFound, true);
  assert.equal(ok.frontmost, true);
  assert.equal(ok.windowId, 18322);
  assert.equal(ok.windowTitle, '羊了个羊：星球');
  assert.deepEqual(ok.bounds, { x: 112, y: 210, width: 983, height: 1054 });
  assert.equal(ok.error, null);

  // Bridge exception still does not throw
  const errCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => { throw new Error('python missing'); } },
  });
  const errStatus = await errCtrl.checkStatus();
  assert.equal(errStatus.windowFound, false);
  assert.match(errStatus.error, /python missing/);
});

test('get_app_state and click compute Retina 2x scaling, prune old captures, and clean up on close', async () => {
  const clicks = [];
  let payload = makePayload();
  const controller = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => payload,
      click: async (x, y) => {
        clicks.push({ x, y });
        return { ok: true, x, y };
      },
    },
    captureWindow: async (_windowId, outputPath) => {
      await writeFile(outputPath, makeFakePng(1966, 2108));
    },
  });

  let captureDir;
  try {
    const state1 = await controller.get_app_state({ app: 'WeChat', disableDiff: true });
    assert.equal(state1.text, 'Window: "羊了个羊：星球", App: WeChat.');
    assert.equal(state1.screenshot.width, 1966);
    assert.equal(state1.screenshot.height, 2108);
    assert.equal(state1.scaleX, 2);
    assert.equal(state1.scaleY, 2);
    assert.equal(state1.windowId, 18322);
    assert.equal(state1.frontmost, true);
    assert.deepEqual(state1.windowBounds, { x: 112, y: 210, width: 983, height: 1054 });

    const file1 = fileURLToPath(state1.screenshot.url);
    captureDir = dirname(file1);
    assert.equal(existsSync(file1), true);

    // Click at screenshot pixel (1222, 1120) -> logical local (611, 560) -> screen (723, 770)
    await controller.click({ app: 'WeChat', x: 1222, y: 1120 });
    assert.deepEqual(clicks, [{ x: 723, y: 770 }]);

    // Capture 3 more times and confirm old temp files are pruned (at most 2 kept)
    await controller.get_app_state({ app: 'WeChat' });
    await controller.get_app_state({ app: 'WeChat' });
    await controller.get_app_state({ app: 'WeChat' });
    const remaining = await readdir(captureDir);
    assert.ok(remaining.length <= 2, `expected <= 2 temp frames, got ${remaining.length}`);

    // Out-of-bounds click is rejected without calling bridge.click
    await assert.rejects(
      () => controller.click({ app: 'WeChat', x: 1966, y: 100 }),
      /超出/,
    );
    assert.equal(clicks.length, 1);

    // Window resized between capture and click -> rejected
    payload = makePayload({
      windows: [
        {
          windowId: 18322,
          ownerName: 'WeChat',
          ownerPid: 1362,
          title: '羊了个羊：星球',
          layer: 0,
          alpha: 1,
          isOnscreen: true,
          zIndex: 0,
          bounds: { x: 112, y: 210, width: 1050, height: 1054 },
        },
      ],
    });
    await assert.rejects(
      () => controller.click({ app: 'WeChat', x: 500, y: 500 }),
      /尺寸已变化/,
    );
    assert.equal(clicks.length, 1);
  } finally {
    await controller.close();
    // Idempotent second close
    await controller.close();
  }

  assert.equal(existsSync(captureDir), false);
});

test('frontmost-switch blocking and missing permissions safely abort get_app_state and click', async () => {
  const clicks = [];
  let payload = makePayload({
    frontmostApp: { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
  });

  const strictCtrl = createMacOSController({
    platform: 'darwin',
    requireFrontmost: true,
    bridge: {
      inspect: async () => payload,
      click: async (x, y) => { clicks.push({ x, y }); return { ok: true }; },
    },
    captureWindow: async (_windowId, outputPath) => {
      await writeFile(outputPath, makeFakePng(983, 1054));
    },
  });

  // Frontmost switched away blocks get_app_state when requireFrontmost=true (factory default)
  await assert.rejects(
    () => strictCtrl.get_app_state({ app: 'WeChat' }),
    /切离前台.*Google Chrome/,
  );

  // Per-call requireFrontmost: false overrides factory default for read-only preview,
  // while click() still unconditionally blocks when not frontmost.
  const perCallPreview = await strictCtrl.get_app_state({
    app: 'WeChat',
    disableDiff: true,
    requireFrontmost: false,
  });
  assert.equal(perCallPreview.frontmost, false);
  assert.equal(perCallPreview.windowId, 18322);
  await assert.rejects(
    () => strictCtrl.click({ app: 'WeChat', x: 500, y: 500 }),
    /切离前台.*为防误点已暂停操作/,
  );
  assert.equal(clicks.length, 0);

  // Even if factory requireFrontmost=false allows preview capture, per-call requireFrontmost=true enforces frontmost
  // and click STILL blocks when not frontmost.
  const previewCtrl = createMacOSController({
    platform: 'darwin',
    requireFrontmost: false,
    bridge: {
      inspect: async () => payload,
      click: async (x, y) => { clicks.push({ x, y }); return { ok: true }; },
    },
    captureWindow: async (_windowId, outputPath) => {
      await writeFile(outputPath, makeFakePng(983, 1054));
    },
  });
  try {
    const previewState = await previewCtrl.get_app_state({ app: 'WeChat' });
    assert.equal(previewState.frontmost, false);
    await assert.rejects(
      () => previewCtrl.get_app_state({ app: 'WeChat', requireFrontmost: true }),
      /切离前台.*Google Chrome/,
    );
    await assert.rejects(
      () => previewCtrl.click({ app: 'WeChat', x: 500, y: 500 }),
      /切离前台.*为防误点已暂停操作/,
    );
    assert.equal(clicks.length, 0);
  } finally {
    await previewCtrl.close();
  }

  // Missing Screen Recording blocks get_app_state
  payload = makePayload({ screenRecording: false, accessibility: true });
  await assert.rejects(
    () => strictCtrl.get_app_state({ app: 'WeChat' }),
    /屏幕录制/,
  );

  // Missing Accessibility blocks click without posting events
  payload = makePayload({ screenRecording: true, accessibility: false });
  await assert.rejects(
    () => strictCtrl.click({ app: 'WeChat', x: 500, y: 500 }),
    /辅助功能/,
  );
  assert.equal(clicks.length, 0);

  await strictCtrl.close();
});

test('activateWindow invokes bridge activate for matched window and handles missing window/errors cleanly', async () => {
  const calls = [];
  let payload = makePayload({
    frontmostApp: { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
  });

  const controller = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => payload,
      activate: async params => {
        calls.push(params);
        return { ok: true, activated: true, raised: true, error: null };
      },
    },
  });

  const res = await controller.activateWindow();
  assert.deepEqual(res, {
    ok: true,
    activated: true,
    raised: true,
    windowId: 18322,
    error: null,
  });
  assert.deepEqual(calls, [{ pid: 1362, title: '羊了个羊：星球', windowId: 18322 }]);

  // Missing window returns structured failure without invoking bridge.activate
  payload = makePayload({ windows: [] });
  const missing = await controller.activateWindow();
  assert.equal(missing.ok, false);
  assert.equal(missing.windowId, null);
  assert.match(missing.error, /未检测到微信小游戏窗口/);
  assert.equal(calls.length, 1);

  await controller.close();
});

test('waitForFrontmost supports fast path, manual switch before timeout, auto-activation, abort, and immediate error on missing prereqs', async () => {
  // 1. Already-frontmost fast path
  let activateCalls = 0;
  const stagesFast = [];
  const fastCtrl = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => makePayload(),
      activate: async () => {
        activateCalls++;
        return { ok: true, activated: true, raised: true, error: null };
      },
    },
  });
  const fastStatus = await fastCtrl.waitForFrontmost({
    autoActivateAfterMs: 50,
    pollIntervalMs: 10,
    settleMs: 10,
    onStatus: info => stagesFast.push(info.stage),
  });
  assert.equal(fastStatus.frontmost, true);
  assert.equal(activateCalls, 0);
  assert.deepEqual(stagesFast, []);

  // 2. Manual switch to frontmost before autoActivateAfterMs (no activation called)
  let inspectCount = 0;
  let manualActivateCalls = 0;
  const manualStages = [];
  const manualCtrl = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => {
        inspectCount++;
        const isFront = inspectCount >= 3;
        return makePayload({
          frontmostApp: isFront
            ? { pid: 1362, name: 'WeChat', bundleId: 'com.tencent.xinWeChat' }
            : { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
        });
      },
      activate: async () => {
        manualActivateCalls++;
        return { ok: true, activated: true, raised: true, error: null };
      },
    },
  });
  const manualStatus = await manualCtrl.waitForFrontmost({
    autoActivateAfterMs: 2_000,
    pollIntervalMs: 10,
    settleMs: 10,
    onStatus: info => manualStages.push(info.stage),
  });
  assert.equal(manualStatus.frontmost, true);
  assert.equal(manualActivateCalls, 0);
  assert.ok(manualStages.includes('waiting'));
  assert.equal(manualStages.includes('activating'), false);
  assert.equal(manualStages.at(-1), 'ready');

  // 3. Auto-activation fires once after autoActivateAfterMs and succeeds
  let isFrontAfterActivate = false;
  let autoActivateCalls = 0;
  const autoStages = [];
  const autoCtrl = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => makePayload({
        frontmostApp: isFrontAfterActivate
          ? { pid: 1362, name: 'WeChat', bundleId: 'com.tencent.xinWeChat' }
          : { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
      }),
      activate: async () => {
        autoActivateCalls++;
        isFrontAfterActivate = true;
        return { ok: true, activated: true, raised: true, error: null };
      },
    },
  });
  const autoStatus = await autoCtrl.waitForFrontmost({
    autoActivateAfterMs: 35,
    pollIntervalMs: 10,
    settleMs: 10,
    onStatus: info => autoStages.push(info.stage),
  });
  assert.equal(autoStatus.frontmost, true);
  assert.equal(autoActivateCalls, 1);
  assert.ok(autoStages.includes('waiting'));
  assert.ok(autoStages.includes('activating'));
  assert.equal(autoStages.at(-1), 'ready');

  // 4. Non-fatal activation failure still keeps polling and succeeds once user switches manually
  let failActivateCount = 0;
  let postFailPolls = 0;
  const fallbackCtrl = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => {
        if (failActivateCount > 0) postFailPolls++;
        return makePayload({
          frontmostApp: postFailPolls >= 2
            ? { pid: 1362, name: 'WeChat', bundleId: 'com.tencent.xinWeChat' }
            : { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
        });
      },
      activate: async () => {
        failActivateCount++;
        throw new Error('AXRaise temporarily unavailable');
      },
    },
  });
  const fallbackStatus = await fallbackCtrl.waitForFrontmost({
    autoActivateAfterMs: 20,
    pollIntervalMs: 10,
    settleMs: 10,
  });
  assert.equal(fallbackStatus.frontmost, true);
  assert.equal(failActivateCount, 1);

  // 5. Abort via signal during wait
  const abortController = new AbortController();
  const abortCtrl = createMacOSController({
    platform: 'darwin',
    bridge: {
      inspect: async () => makePayload({
        frontmostApp: { pid: 1358, name: 'Google Chrome', bundleId: 'com.google.Chrome' },
      }),
      activate: async () => ({ ok: false, activated: false, raised: false, error: 'ignored' }),
    },
  });
  setTimeout(() => abortController.abort(), 30);
  await assert.rejects(
    () => abortCtrl.waitForFrontmost({
      signal: abortController.signal,
      autoActivateAfterMs: 5_000,
      pollIntervalMs: 15,
      settleMs: 10,
    }),
    err => err?.name === 'AbortError',
  );

  // 6. Immediate throw on missing permissions or missing window (never hangs)
  const noScreenCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ screenRecording: false, accessibility: true }) },
  });
  await assert.rejects(() => noScreenCtrl.waitForFrontmost({ autoActivateAfterMs: 5_000 }), /屏幕录制/);

  const noAxCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ screenRecording: true, accessibility: false }) },
  });
  await assert.rejects(() => noAxCtrl.waitForFrontmost({ autoActivateAfterMs: 5_000 }), /辅助功能/);

  const noWinCtrl = createMacOSController({
    platform: 'darwin',
    bridge: { inspect: async () => makePayload({ windows: [] }) },
  });
  await assert.rejects(() => noWinCtrl.waitForFrontmost({ autoActivateAfterMs: 5_000 }), /未检测到微信小游戏窗口/);

  const linuxCtrl = createMacOSController({ platform: 'linux' });
  await assert.rejects(() => linuxCtrl.waitForFrontmost({ autoActivateAfterMs: 5_000 }), /macOS/);
});
