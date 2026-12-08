import { copyFile, mkdir, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';

export const DEFAULT_MAX_SESSIONS = 20;
const SESSION_PREFIX = 'session-';

function timestampTag(date = new Date()) {
  const pad = (n, w = 2) => String(n).padStart(w, '0');
  return [
    date.getFullYear(),
    pad(date.getMonth() + 1),
    pad(date.getDate()),
    '-',
    pad(date.getHours()),
    pad(date.getMinutes()),
    pad(date.getSeconds()),
  ].join('');
}

async function readJsonSafe(path) {
  try {
    return JSON.parse(await readFile(path, 'utf8'));
  } catch {
    return null;
  }
}

async function writeJsonAtomic(path, payload) {
  const tmp = `${path}.tmp-${process.pid}-${Date.now()}`;
  await writeFile(tmp, JSON.stringify(payload, null, 2), 'utf8');
  const { rename } = await import('node:fs/promises');
  await rename(tmp, path);
}

export async function pruneOldSessions(recordsDir, maxSessions = DEFAULT_MAX_SESSIONS) {
  let entries;
  try {
    entries = await readdir(recordsDir, { withFileTypes: true });
  } catch {
    return;
  }
  const sessions = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith(SESSION_PREFIX)) continue;
    const full = join(recordsDir, entry.name);
    try {
      const info = await stat(full);
      sessions.push({ name: entry.name, path: full, mtimeMs: info.mtimeMs });
    } catch {}
  }
  sessions.sort((a, b) => b.mtimeMs - a.mtimeMs || b.name.localeCompare(a.name));
  for (const stale of sessions.slice(maxSessions)) {
    await rm(stale.path, { recursive: true, force: true }).catch(() => {});
  }
}

export async function listSessions(recordsDir, limit = 20) {
  let entries;
  try {
    entries = await readdir(recordsDir, { withFileTypes: true });
  } catch {
    return [];
  }
  const active = await readJsonSafe(join(recordsDir, 'active_session.json'));
  const rows = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith(SESSION_PREFIX)) continue;
    const meta = await readJsonSafe(join(recordsDir, entry.name, 'meta.json'));
    if (!meta) continue;
    rows.push({
      ...meta,
      id: entry.name,
      isActive: active?.sessionId === entry.name,
    });
  }
  rows.sort((a, b) => String(b.updatedAt ?? b.startedAt ?? '').localeCompare(String(a.updatedAt ?? a.startedAt ?? '')));
  return rows.slice(0, limit);
}

export async function getSessionDetail(recordsDir, sessionId) {
  if (!sessionId || !sessionId.startsWith(SESSION_PREFIX) || sessionId.includes('..') || sessionId.includes('/')) {
    throw new Error('无效的录像会话编号');
  }
  const dir = resolve(recordsDir, sessionId);
  const meta = await readJsonSafe(join(dir, 'meta.json'));
  if (!meta) throw new Error('未找到对应的实战录像');
  const stepsDir = join(dir, 'steps');
  let files = [];
  try {
    files = await readdir(stepsDir);
  } catch {}
  const stepNums = [...new Set(
    files
      .map(name => /^step-(\d+)\.json$/.exec(name))
      .filter(Boolean)
      .map(m => Number(m[1])),
  )].sort((a, b) => a - b);
  const steps = [];
  for (const num of stepNums) {
    const pad = String(num).padStart(3, '0');
    const data = await readJsonSafe(join(stepsDir, `step-${pad}.json`));
    if (!data) continue;
    steps.push({
      step: num,
      timestamp: data.timestamp,
      phase: data.phase,
      tray: data.analysis?.tray ?? null,
      visible: data.analysis?.visible ?? null,
      strategy: data.move?.strategy ?? data.analysis?.move?.strategy ?? null,
      score: data.analysis?.move?.modeled_score ?? null,
      cvar25: data.analysis?.move?.cvar25 ?? data.analysis?.long_search?.best_cvar25 ?? null,
      tier: data.analysis?.long_search?.tier ?? null,
      elapsedMs: data.analysis?.long_search?.elapsed_ms ?? null,
      verified: Boolean(data.verified),
      cleared: Boolean(data.cleared),
      revealed: data.revealed ?? 0,
      hasFrame: files.includes(`step-${pad}.img`),
    });
  }
  return { id: sessionId, meta, steps };
}

export async function readRecordedStep(recordsDir, sessionId, stepNumber) {
  if (!sessionId || !sessionId.startsWith(SESSION_PREFIX) || sessionId.includes('..') || sessionId.includes('/')) {
    throw new Error('无效的录像会话编号');
  }
  const num = Number(stepNumber);
  if (!Number.isSafeInteger(num) || num < 0) throw new Error('无效的步骤编号');
  const pad = String(num).padStart(3, '0');
  const stepsDir = resolve(recordsDir, sessionId, 'steps');
  const meta = await readJsonSafe(join(stepsDir, `step-${pad}.json`));
  const frameBytes = await readFile(join(stepsDir, `step-${pad}.img`)).catch(() => null);
  if (!meta && !frameBytes) throw new Error('未找到该步骤录像');
  return { meta, frameBytes };
}

export async function openFlightSession(recordsDir, {
  resume = true,
  maxSessions = DEFAULT_MAX_SESSIONS,
  deepSearch = true,
  propAlert = false,
} = {}) {
  await mkdir(recordsDir, { recursive: true });
  const activePointerPath = join(recordsDir, 'active_session.json');
  const existingPointer = resume ? await readJsonSafe(activePointerPath) : null;

  let sessionId = null;
  let sessionDir = null;
  let meta = null;
  let resumed = false;

  if (existingPointer?.sessionId && !existingPointer.closed) {
    const candidateDir = join(recordsDir, existingPointer.sessionId);
    const candidateMeta = await readJsonSafe(join(candidateDir, 'meta.json'));
    if (candidateMeta && !candidateMeta.boardCleared) {
      sessionId = existingPointer.sessionId;
      sessionDir = candidateDir;
      meta = candidateMeta;
      resumed = true;
    }
  }

  async function createFresh() {
    const rand = Math.random().toString(36).slice(2, 6);
    sessionId = `${SESSION_PREFIX}${timestampTag()}-${rand}`;
    sessionDir = join(recordsDir, sessionId);
    await mkdir(join(sessionDir, 'steps'), { recursive: true });
    const now = new Date().toISOString();
    meta = {
      id: sessionId,
      startedAt: now,
      updatedAt: now,
      finishedAt: null,
      steps: 0,
      verified: 0,
      triples: 0,
      recoveries: 0,
      lastTray: null,
      lastVisible: null,
      stoppedReason: null,
      boardCleared: false,
      deepSearch: Boolean(deepSearch),
      propAlert: Boolean(propAlert),
      resumedCount: 0,
    };
    await writeJsonAtomic(join(sessionDir, 'meta.json'), meta);
    await writeJsonAtomic(activePointerPath, {
      sessionId,
      memoryPath: join(sessionDir, 'memory.json'),
      updatedAt: now,
      closed: false,
    });
    await pruneOldSessions(recordsDir, maxSessions);
  }

  if (!sessionDir) {
    await createFresh();
  } else {
    await mkdir(join(sessionDir, 'steps'), { recursive: true });
    meta.resumedCount = Number(meta.resumedCount ?? 0) + 1;
    meta.updatedAt = new Date().toISOString();
    meta.deepSearch = Boolean(deepSearch);
    meta.propAlert = Boolean(propAlert);
    await writeJsonAtomic(join(sessionDir, 'meta.json'), meta);
  }

  async function rotateIfNewGame(analysis) {
    if (!analysis || !resumed) return false;
    // Detect a brand-new WeChat game: resumed session had non-zero steps/tray, but current board starts clean at 0/7.
    const looksLikeNewGame = (
      Number(meta.verified ?? 0) > 0
      && Number(meta.lastTray ?? 0) > 0
      && analysis.tray === 0
      && Number(analysis.visible ?? 0) >= 4
    );
    if (!looksLikeNewGame) return false;
    resumed = false;
    await createFresh();
    return true;
  }

  async function recordStep({ framePath, analysis, phase, move = null, verified = false, cleared = false, revealed = 0, outcome = null }) {
    const stepIndex = Number(meta.steps ?? 0);
    const pad = String(stepIndex).padStart(3, '0');
    const stepsDir = join(sessionDir, 'steps');
    await mkdir(stepsDir, { recursive: true });
    if (framePath) {
      await copyFile(framePath, join(stepsDir, `step-${pad}.img`)).catch(() => {});
    }
    const payload = {
      step: stepIndex,
      timestamp: new Date().toISOString(),
      phase,
      analysis,
      move,
      verified,
      cleared,
      revealed,
      outcome,
    };
    await writeJsonAtomic(join(stepsDir, `step-${pad}.json`), payload);
    meta.steps = stepIndex + 1;
    if (verified) meta.verified = Number(meta.verified ?? 0) + 1;
    if (cleared) meta.triples = Number(meta.triples ?? 0) + 1;
    if (analysis) {
      meta.lastTray = analysis.tray;
      meta.lastVisible = analysis.visible;
    }
    meta.updatedAt = new Date().toISOString();
    await writeJsonAtomic(join(sessionDir, 'meta.json'), meta);
    await writeJsonAtomic(activePointerPath, {
      sessionId,
      memoryPath: join(sessionDir, 'memory.json'),
      updatedAt: meta.updatedAt,
      closed: false,
    });
    return stepIndex;
  }

  async function finish({ stoppedReason = null, boardCleared = false, recoveries = 0 } = {}) {
    const now = new Date().toISOString();
    meta.updatedAt = now;
    meta.finishedAt = now;
    meta.stoppedReason = stoppedReason;
    meta.boardCleared = Boolean(boardCleared);
    meta.recoveries = Math.max(Number(meta.recoveries ?? 0), Number(recoveries ?? 0));
    await writeJsonAtomic(join(sessionDir, 'meta.json'), meta);
    // Keep session open for seamless pause/resume unless board was cleared or fatal 7/7 reached.
    await writeJsonAtomic(activePointerPath, {
      sessionId,
      memoryPath: join(sessionDir, 'memory.json'),
      updatedAt: now,
      closed: Boolean(boardCleared),
    });
  }

  return {
    get sessionId() { return sessionId; },
    get sessionDir() { return sessionDir; },
    get memoryPath() { return join(sessionDir, 'memory.json'); },
    get resumed() { return resumed; },
    rotateIfNewGame,
    recordStep,
    finish,
  };
}
