import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { getSessionDetail, listSessions, openFlightSession } from './flight_recorder.mjs';
import { startDashboard } from './dashboard.mjs';

const fixture = fileURLToPath(new URL('../stop-board.jpeg', import.meta.url));
const python = process.env.TILE_PYTHON ?? 'python3';

async function postDashboard(url, path, body, contentType) {
  const origin = new URL(url).origin;
  const headers = { Origin: origin, 'x-dashboard': '1' };
  if (contentType) headers['Content-Type'] = contentType;
  return fetch(`${url}${path.replace(/^\//, '')}`, { method: 'POST', headers, body });
}

test('flight recorder persists pause/resume memory, rotates on new game, and prunes old sessions', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'test-flight-recorder-'));
  const sampleImg = join(dir, 'dummy.png');
  await writeFile(sampleImg, Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00]));
  try {
    const s1 = await openFlightSession(dir, { resume: true, maxSessions: 3 });
    const firstId = s1.sessionId;
    await s1.recordStep({
      framePath: sampleImg,
      analysis: { tray: 3, visible: 10, rankings: [] },
      phase: 'reading',
      verified: true,
    });
    await s1.finish({ stoppedReason: '已暂停', boardCleared: false });

    // Resuming after pause keeps the exact same session and memory file!
    const s1Resumed = await openFlightSession(dir, { resume: true, maxSessions: 3 });
    assert.equal(s1Resumed.sessionId, firstId);
    assert.equal(s1Resumed.resumed, true);

    // Starting a new game at 0/7 rotates to a fresh session directory.
    const rotated = await s1Resumed.rotateIfNewGame({ tray: 0, visible: 20 });
    assert.equal(rotated, true);
    assert.notEqual(s1Resumed.sessionId, firstId);
    await s1Resumed.finish({ stoppedReason: null, boardCleared: true });

    // Create 3 more closed sessions to verify rolling prune to maxSessions = 3.
    for (let i = 0; i < 3; i++) {
      const s = await openFlightSession(dir, { resume: false, maxSessions: 3 });
      await s.finish({ boardCleared: true });
    }
    const sessions = await listSessions(dir, 10);
    assert.equal(sessions.length, 3);

    const detail = await getSessionDetail(dir, sessions[0].id);
    assert.equal(detail.id, sessions[0].id);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('dashboard exposes deepSearch/propAlert settings and records replay endpoints', { skip: !existsSync(fixture) }, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'test-dash-records-'));
  let dash;
  try {
    const s = await openFlightSession(dir, { resume: false, maxSessions: 5 });
    await s.recordStep({
      framePath: fixture,
      analysis: { tray: 3, visible: 12, rankings: [], hints: [], blind_piles: [] },
      phase: 'reading',
      verified: true,
    });
    await s.finish({ stoppedReason: '已暂停', boardCleared: false });

    dash = await startDashboard(null, { python, port: 0, nativeControl: false, recordsDir: dir });
    const initial = await (await fetch(`${dash.url}api/state`)).json();
    assert.equal(initial.settings.deepSearch, true);
    assert.equal(initial.settings.propAlert, false);

    // Toggle propAlert on via POST /api/settings
    const setRes = await postDashboard(
      dash.url,
      '/api/settings',
      JSON.stringify({ propAlert: true, deepSearch: true }),
      'application/json',
    );
    assert.equal(setRes.status, 200);
    const setJson = await setRes.json();
    assert.equal(setJson.settings.propAlert, true);

    // List and inspect recorded sessions
    const recRes = await fetch(`${dash.url}api/records`);
    assert.equal(recRes.status, 200);
    const recJson = await recRes.json();
    assert.equal(recJson.enabled, true);
    assert.equal(recJson.sessions.length, 1);
    assert.equal(recJson.sessions[0].id, s.sessionId);

    const detailRes = await fetch(`${dash.url}api/records/${encodeURIComponent(s.sessionId)}`);
    assert.equal(detailRes.status, 200);
    const detail = await detailRes.json();
    assert.equal(detail.steps.length, 1);
    assert.equal(detail.steps[0].hasFrame, true);

    // Replay the recorded step directly without re-running deep search
    const replayRes = await postDashboard(
      dash.url,
      '/api/records/replay',
      JSON.stringify({ sessionId: s.sessionId, step: 0, reanalyze: false }),
      'application/json',
    );
    assert.equal(replayRes.status, 202);
  } finally {
    await dash?.close();
    await rm(dir, { recursive: true, force: true });
  }
});
