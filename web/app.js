const $ = id => document.getElementById(id);
const labels = {
  visible_triple: '可见三消', observed_unlock: '半露牌解锁', chained_unlock: '多步链式解锁',
  simulated_survival: '模拟优先', strategic_dig: '深堆挖掘', recovery_simulation: '重算后恢复',
  opening_clear: '开局首消规划', next_clear_search: '下一组三消', observation_search: 'CVaR 信息集深算', ml_policy: '模型策略', belief_mcts: '信念树搜索', endgame_exact: '识别盘面可解',
  desperate_fight: '绝境搏命', forced: '唯一可点', scout: '试探翻牌', vision_fallback: '视觉复核',
};
const archetypeLabels = {
  pyramid_blind: '金字塔 + 盲堆',
  pillars_bridge: '高柱架桥',
  crisscross_dense: '交叉密叠',
  asymmetric_chaos: '非对称乱叠',
  wechat_real_mirror: '微信真实镜像',
};
const dirArrows = { left: '←', right: '→', up: '↑', down: '↓' };
const modes = { live: '实战', preview: '当前窗口', replay: '截图复盘' };
const driverLabels = {
  'macos-native': 'Mac 独立控制',
  'codex-sky': 'Codex 连接',
  offline: '离线复盘',
};
const tierLabels = {
  standard_deep: '常规深算 · 128盘面',
  watershed: '分水岭深算 · 176盘面',
  watershed_heavy: '重度深算 · 224盘面',
  recovery_fast: '铁证快速复核',
  standard_fast: '快速推演',
};
const REF_W = 983;
const REF_H = 1054;
const CROP = { x: 414, y: 184, w: 569, h: 755 };
let state;
let previousState = '';
let view = 'score';
let layerMode = 'all';
let selected = null;
let hoveredKey = null;
let frame = null;
let frameId = 0;
let frameRequest = 0;
let pending = false;
let checkingDriver = false;
let mlPending = false;
let recordsSessions = [];
let activeRecordId = null;
let activeRecordSteps = [];
let canvasHitTargets = [];

const pct = value => `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
const key = card => `${card.x}:${card.y}`;
const make = (tag, cls, text) => {
  const item = document.createElement(tag);
  if (cls) item.className = cls;
  if (text !== undefined) item.textContent = text;
  return item;
};

function rankRows() {
  const entries = state?.analysis?.rankings ?? [];
  const chosen = state?.analysis?.move?.card;
  const chosenKey = chosen && key(chosen);
  return entries.map((row, index) => ({ ...row, number: index + 1, chosen: key(row.card) === chosenKey }));
}

function roundRectPath(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function drawCornerBrackets(ctx, x, y, w, h, len) {
  ctx.beginPath();
  // Top-left
  ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
  // Top-right
  ctx.moveTo(x + w - len, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + len);
  // Bottom-left
  ctx.moveTo(x, y + h - len); ctx.lineTo(x, y + h); ctx.lineTo(x + len, y + h);
  // Bottom-right
  ctx.moveTo(x + w - len, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - len);
  ctx.stroke();
}

function drawCurvedArrow(ctx, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy) || 1;
  const curve = Math.min(28, dist * 0.16);
  const mx = (x1 + x2) / 2 - (dy / dist) * curve;
  const my = (y1 + y2) / 2 + (dx / dist) * curve;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.quadraticCurveTo(mx, my, x2, y2);
  ctx.stroke();
  // Arrowhead along tangent at end point
  const angle = Math.atan2(y2 - my, x2 - mx);
  const head = 8.5;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(angle - 0.45), y2 - head * Math.sin(angle - 0.45));
  ctx.lineTo(x2 - head * Math.cos(angle + 0.45), y2 - head * Math.sin(angle + 0.45));
  ctx.closePath();
  ctx.fill();
}

function computeCrop(fw, fh) {
  const layout = state?.analysis?.layout;
  let sx; let sy; let sw; let sh;
  if (layout && typeof layout.sx === 'number' && typeof layout.sy === 'number') {
    sx = Math.max(0, Math.round(layout.ox + CROP.x * layout.sx));
    sy = Math.max(0, Math.round(layout.oy + CROP.y * layout.sy));
    sw = Math.min(fw - sx, Math.max(1, Math.round(CROP.w * layout.sx)));
    sh = Math.min(fh - sy, Math.max(1, Math.round(CROP.h * layout.sy)));
  } else if (fw / fh < 0.72) {
    sx = 0;
    sy = Math.round(fh * (CROP.y / REF_H));
    sw = fw;
    sh = Math.min(fh - sy, Math.round(fh * (CROP.h / REF_H)));
  } else {
    sx = Math.round(fw * (CROP.x / REF_W));
    sy = Math.round(fh * (CROP.y / REF_H));
    sw = Math.round(fw * (CROP.w / REF_W));
    sh = Math.round(fh * (CROP.h / REF_H));
  }
  return { sx, sy, sw, sh };
}

function draw() {
  const board = $('board');
  board.hidden = !frame;
  $('empty-board').hidden = Boolean(frame);
  canvasHitTargets = [];
  if (!frame) return;

  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const targetW = Math.round(CROP.w * dpr);
  const targetH = Math.round(CROP.h * dpr);
  if (board.width !== targetW || board.height !== targetH) {
    board.width = targetW;
    board.height = targetH;
  }
  const context = board.getContext('2d');
  context.save();
  context.scale(dpr, dpr);

  const fw = frame.naturalWidth || REF_W;
  const fh = frame.naturalHeight || REF_H;
  const { sx, sy, sw, sh } = computeCrop(fw, fh);
  const toX = px => ((px - sx) / sw) * CROP.w;
  const toY = py => ((py - sy) / sh) * CROP.h;

  context.clearRect(0, 0, CROP.w, CROP.h);
  context.drawImage(frame, sx, sy, sw, sh, 0, 0, CROP.w, CROP.h);

  // Subtle dark vignette around frame edges so tactical overlays pop cleanly
  if (layerMode === 'focus' || layerMode === 'chain') {
    context.fillStyle = 'rgba(7, 15, 18, 0.34)';
    context.fillRect(0, 0, CROP.w, CROP.h);
  }

  const rows = rankRows();
  const focusKey = hoveredKey ?? selected;
  const active = rows.find(row => key(row.card) === focusKey) ?? rows.find(row => row.chosen) ?? rows[0];
  const hints = state?.analysis?.hints ?? [];
  const activeHintKeys = new Set((active?.dark_reveals ?? []).map(h => `${h.x}:${h.y}`));

  const hintThemes = {
    1: { fill: 'rgba(94, 230, 176, 0.13)', stroke: 'rgba(94, 230, 176, 0.88)', bg: 'rgba(11, 34, 28, 0.92)', text: '#8bf5ca' },
    2: { fill: 'rgba(156, 114, 255, 0.15)', stroke: 'rgba(186, 150, 255, 0.90)', bg: 'rgba(34, 20, 62, 0.92)', text: '#e0ceff' },
    3: { fill: 'rgba(66, 175, 255, 0.16)', stroke: 'rgba(108, 194, 255, 0.92)', bg: 'rgba(14, 38, 62, 0.92)', text: '#b5e3ff' },
    4: { fill: 'rgba(244, 114, 182, 0.16)', stroke: 'rgba(248, 138, 196, 0.92)', bg: 'rgba(58, 18, 42, 0.92)', text: '#ffd2eb' },
    5: { fill: 'rgba(34, 211, 238, 0.16)', stroke: 'rgba(103, 232, 249, 0.92)', bg: 'rgba(12, 46, 58, 0.92)', text: '#b2f5ff' },
  };

  const showHints = layerMode !== 'chain';
  if (showHints) {
    for (const hint of hints) {
      const hKey = `${hint.x}:${hint.y}`;
      if (layerMode === 'focus' && !activeHintKeys.has(hKey)) continue;
      const x = toX(hint.x);
      const y = toY(hint.y);
      const rawLayer = Math.max(1, Math.round(Number(hint.layer ?? 1)));
      const theme = hintThemes[Math.min(5, rawLayer)];
      const isProb = hint.certainty_tier === 'probabilistic';
      context.save();
      roundRectPath(context, x - 25, y - 26, 50, 52, 7);
      context.fillStyle = theme.fill;
      context.fill();
      context.strokeStyle = theme.stroke;
      context.lineWidth = isProb ? 1.3 : 1.8;
      if (isProb) {
        context.setLineDash([3, 3]);
        context.stroke();
        context.setLineDash([]);
      } else {
        drawCornerBrackets(context, x - 25, y - 26, 50, 52, 10);
      }
      const conf = typeof hint.confidence === 'number' ? ` ${Math.round(hint.confidence * 100)}%` : '';
      const baseTag = `暗${rawLayer}${conf}`;
      const tag = isProb ? `${baseTag}?` : baseTag;
      context.font = 'bold 9.5px ui-monospace, monospace';
      const tagW = Math.max(26, context.measureText(tag).width + 8);
      const tagX = x - 24;
      const tagY = y + 11;
      roundRectPath(context, tagX, tagY, tagW, 14, 4);
      context.fillStyle = theme.bg;
      context.fill();
      context.strokeStyle = theme.stroke;
      context.lineWidth = 0.8;
      context.stroke();
      context.fillStyle = theme.text;
      context.textAlign = 'left';
      context.textBaseline = 'middle';
      context.fillText(tag, tagX + 4, tagY + 7);
      context.restore();
    }
  }

  if (layerMode === 'all' || layerMode === 'xray') {
    const blindMap = new Map();
    for (const bp of state?.analysis?.blind_piles ?? []) {
      if (bp.count > 0) blindMap.set(`${bp.x}:${bp.y}`, { x: bp.x, y: bp.y, count: bp.count, direction: bp.direction });
    }
    for (const row of rows) {
      const len = row.card?.blind_pile_len ?? 0;
      if (len > 0) {
        const k = key(row.card);
        const prev = blindMap.get(k);
        if (!prev || len > prev.count) {
          blindMap.set(k, { x: row.card.x, y: row.card.y, count: len, direction: prev?.direction });
        }
      }
    }
    for (const bp of blindMap.values()) {
      const x = toX(bp.x);
      const y = toY(bp.y);
      const arrow = bp.direction && dirArrows[bp.direction] ? `${dirArrows[bp.direction]} ` : '';
      const label = `${arrow}盲堆×${bp.count}`;
      context.save();
      context.font = 'bold 10px ui-monospace, monospace';
      const badgeW = Math.max(44, context.measureText(label).width + 10);
      const badgeX = x - badgeW / 2;
      const badgeY = y + 14;
      roundRectPath(context, badgeX, badgeY, badgeW, 16, 5);
      context.fillStyle = 'rgba(54, 24, 9, 0.92)';
      context.fill();
      context.strokeStyle = 'rgba(245, 185, 91, 0.88)';
      context.lineWidth = 1.1;
      context.stroke();
      context.fillStyle = '#ffe0ab';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.fillText(label, x, badgeY + 8);
      context.restore();
    }
  }

  // Smooth curved Bezier unlock chain with directional arrows
  const unlockPath = active?.unlock?.chain_path?.length ? active.unlock.chain_path : active?.unlock?.path;
  if (unlockPath?.length) {
    context.save();
    context.strokeStyle = 'rgba(245, 185, 91, 0.95)';
    context.fillStyle = '#f5b95b';
    context.lineWidth = 2.6;
    context.shadowColor = 'rgba(245, 185, 91, 0.55)';
    context.shadowBlur = 8;
    for (let i = 0; i < unlockPath.length - 1; i++) {
      const p1 = unlockPath[i];
      const p2 = unlockPath[i + 1];
      drawCurvedArrow(context, toX(p1.x), toY(p1.y), toX(p2.x), toY(p2.y));
    }
    context.shadowBlur = 0;
    for (const [index, cell] of unlockPath.entries()) {
      const x = toX(cell.x) - 18;
      const y = toY(cell.y) - 18;
      const isDarkStep = (cell.layer ?? 0) >= 1;
      context.beginPath();
      context.arc(x, y, 10, 0, Math.PI * 2);
      context.fillStyle = isDarkStep ? '#22183a' : '#f5b95b';
      context.fill();
      context.strokeStyle = isDarkStep ? '#c7a4ff' : '#102226';
      context.lineWidth = 1.8;
      context.stroke();
      context.fillStyle = isDarkStep ? '#efe6ff' : '#102226';
      context.font = 'bold 10.5px ui-monospace, monospace';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.fillText(String(index + 1), x, y + 0.5);
    }
    context.restore();
  }

  // Draw bright clickable candidate overlays + spotlight on chosen/active card
  for (const row of rows) {
    const x = toX(row.card.x);
    const y = toY(row.card.y);
    canvasHitTargets.push({ x, y, key: key(row.card) });
    const isActive = focusKey === key(row.card);
    if (layerMode === 'focus' && !isActive && !row.chosen) continue;

    context.save();
    if (row.chosen || isActive) {
      // Soft spotlight aura
      const grad = context.createRadialGradient(x, y, 12, x, y, 42);
      grad.addColorStop(0, row.chosen ? 'rgba(245, 185, 91, 0.34)' : 'rgba(94, 230, 176, 0.28)');
      grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
      context.fillStyle = grad;
      context.beginPath();
      context.arc(x, y, 42, 0, Math.PI * 2);
      context.fill();

      roundRectPath(context, x - 27, y - 28, 54, 56, 9);
      context.strokeStyle = '#0e1d22';
      context.lineWidth = 4.5;
      context.stroke();
      context.strokeStyle = row.chosen ? '#f5b95b' : '#5ee6b0';
      context.lineWidth = 2.6;
      context.stroke();
    }

    // Rank pill badge at top-right corner
    const r = (row.chosen || isActive) ? 12 : 9.5;
    const bx = x + 18;
    const by = y - 18;
    context.beginPath();
    context.arc(bx, by, r, 0, Math.PI * 2);
    context.fillStyle = row.chosen ? '#f5b95b' : isActive ? '#5ee6b0' : 'rgba(17, 34, 42, 0.92)';
    context.fill();
    context.strokeStyle = (row.chosen || isActive) ? '#0e1d22' : 'rgba(244, 239, 230, 0.85)';
    context.lineWidth = 1.4;
    context.stroke();
    context.fillStyle = (row.chosen || isActive) ? '#0d1c20' : '#f4efe6';
    context.font = `bold ${(row.chosen || isActive) ? 11.5 : 10.5}px ui-monospace, monospace`;
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(row.number, bx, by + 0.5);

    // Floating tactical callout above the recommended move
    if (row.chosen) {
      const scoreVal = row.long_search?.score ?? row.score;
      const callout = `★ 推荐 #${row.number} · ${pct(scoreVal)}`;
      context.font = 'bold 11px "PingFang SC", ui-monospace, sans-serif';
      const cw = context.measureText(callout).width + 16;
      const cx = Math.max(cw / 2 + 6, Math.min(CROP.w - cw / 2 - 6, x));
      const cy = Math.max(18, y - 40);
      roundRectPath(context, cx - cw / 2, cy - 11, cw, 22, 11);
      context.fillStyle = 'rgba(20, 14, 6, 0.94)';
      context.fill();
      context.strokeStyle = '#f5b95b';
      context.lineWidth = 1.4;
      context.stroke();
      context.fillStyle = '#ffdf9e';
      context.textAlign = 'center';
      context.textBaseline = 'middle';
      context.fillText(callout, cx, cy + 0.5);
    }
    context.restore();
  }
  context.restore();
}

function buildReasonText(row, strategy) {
  if (!row) return '读取微信盘面或导入截图后，这里会直观展示推荐落子、CVaR 保底率与解锁路径理由。';
  const unlockSteps = row.unlock?.chain_path?.length || row.unlock?.path?.length || 0;
  const unlockPeak = row.unlock?.chain_peak ?? row.unlock?.peak;
  if (row.unlock) {
    return row.unlock.summary
      ? `${row.unlock.summary}（${unlockSteps} 步，峰值占用 ${unlockPeak} 格，画布弧线标出解锁顺序）`
      : `已匹配半露暗牌，${unlockSteps} 步路线最多占用 ${unlockPeak} 格（画布已标出解锁路径）。`;
  }
  if (row.chosen && strategy === 'endgame_exact') return '精确回溯已找到一条可清空当前识别盘面的确定路线。';
  if (row.chosen && strategy === 'visible_triple') return '盘面可见同花色可稳妥凑三消，优先落地确定收益。';
  if (row.chosen && strategy === 'desperate_fight') return '当前盘面处于高危逆风，深算已锁定生机最高的一步搏命继续。';
  if (row.chosen && strategy === 'observation_search') return '综合 128～224 个模 3 信念世界的期望分与 CVaR 最差 25% 保底率选出此步，兼顾削峰与控槽。';
  if (row.chosen && strategy === 'next_clear_search') return '整盘推演空间受限，程序先锁定下一组三消路线，翻牌后立即重算。';
  if (row.chosen && strategy === 'ml_policy') return '策略价值网络结合当前盘面结构与卡槽水位选出此步。';
  if (row.chosen && strategy === 'belief_mcts') return '信念树前瞻模拟多种未知暗牌分布，选择卡死风险最低的走法。';
  if (row.chosen && strategy === 'strategic_dig') return '优先挖掘深层叠牌与盲堆，扩大可点空间并释放下层暗牌。';
  if (row.chosen && strategy === 'scout') return '卡槽有余量，先试探翻牌，再按真实新画面重新推演。';
  return '保守值取两种翻牌假设中较低的存活比例，竖线刻度标记 CVaR 最差 25% 保底分。';
}

function renderVerdict(rows) {
  const analysis = state?.analysis;
  const move = analysis?.move;
  const search = analysis?.long_search;
  const chosenRow = rows.find(r => r.chosen) ?? rows[0];
  const badge = $('verdict-badge');

  if (!analysis || !chosenRow) {
    badge.textContent = '等待分析';
    badge.dataset.tone = '';
    $('verdict-title').textContent = '尚无待执行走法';
    $('verdict-tier').hidden = true;
    $('verdict-copy').textContent = '读取微信盘面或导入截图后，这里会直观展示推荐落子、CVaR 保底率与解锁路径理由。';
    $('kpi-score').textContent = '--';
    $('kpi-cvar').textContent = '--';
    $('kpi-depth').textContent = '--';
    $('kpi-meta').textContent = '等待推演';
    $('kpi-score-fill').style.width = '0%';
    $('kpi-cvar-fill').style.width = '0%';
    return;
  }

  const strategy = move?.strategy;
  badge.textContent = move ? (labels[strategy] ?? '推荐落子') : '待确认';
  badge.dataset.tone = strategy === 'desperate_fight' ? 'danger'
    : (strategy === 'endgame_exact' || strategy === 'visible_triple' || strategy === 'observed_unlock' || strategy === 'chained_unlock')
      ? 'safe' : '';
  $('verdict-title').textContent = move
    ? `推荐候选 #${chosenRow.number} · 点击后占槽 ${chosenRow.after_slots} / 7`
    : `最高候选 #${chosenRow.number} · 暂缓自动点击`;

  const tierEl = $('verdict-tier');
  if (search?.tier) {
    tierEl.hidden = false;
    tierEl.textContent = tierLabels[search.tier] ?? search.tier;
  } else {
    tierEl.hidden = true;
  }
  $('verdict-copy').textContent = buildReasonText(chosenRow, strategy);

  const mainScore = chosenRow.long_search?.score ?? move?.modeled_score ?? chosenRow.score ?? 0;
  const cvarVal = chosenRow.long_search?.cvar25 ?? move?.cvar25 ?? search?.best_cvar25;
  $('kpi-score').textContent = pct(mainScore);
  $('kpi-score-fill').style.width = pct(mainScore);
  $('kpi-score-fill').className = `kpi-fill ${mainScore >= 0.45 ? 'jade' : mainScore >= 0.15 ? 'gold' : 'coral'}`;

  if (typeof cvarVal === 'number') {
    $('kpi-cvar').textContent = pct(cvarVal);
    $('kpi-cvar-fill').style.width = pct(cvarVal);
    $('kpi-cvar-fill').className = `kpi-fill ${cvarVal >= 0.25 ? 'jade' : cvarVal >= 0.08 ? 'gold' : 'coral'}`;
  } else {
    $('kpi-cvar').textContent = strategy === 'endgame_exact' || strategy === 'visible_triple' ? '确定' : '--';
    $('kpi-cvar-fill').style.width = (strategy === 'endgame_exact' || strategy === 'visible_triple') ? '100%' : '0%';
    $('kpi-cvar-fill').className = 'kpi-fill jade';
  }

  const stages = search?.stages ?? [];
  if (stages.length) {
    const maxReached = Math.max(...stages.map(s => s.reached ?? 0));
    const sec = typeof search.elapsed_ms === 'number' ? `${(search.elapsed_ms / 1000).toFixed(1)}s` : '';
    $('kpi-depth').textContent = `${maxReached} 步`;
    $('kpi-meta').textContent = `${search.worlds ?? 0} 盘面${sec ? ` · ${sec}` : ''}`;
  } else {
    $('kpi-depth').textContent = `${chosenRow.horizon ?? 7} 步`;
    $('kpi-meta').textContent = `${chosenRow.trials ?? 0} 次模拟`;
  }
}

function renderRanking() {
  const rows = rankRows();
  const search = state?.analysis?.long_search;
  const stages = search?.stages ?? [];
  const tracked = state?.analysis?.tracking;
  const context = $('adaptive-summary');
  const longView = $('choices').querySelector('[data-view="long"]');
  longView.disabled = !rows.some(row => row.long_search);
  if (longView.disabled && view === 'long') view = 'score';
  for (const button of $('choices').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.view === view));
  }

  const notes = [];
  if (stages.length) {
    const heading = search.objective === 'first_clear' ? '首消规划'
      : search.objective === 'next_clear' ? '恢复到下一组三消' : '信息集深算';
    const relevant = search.objective === 'next_clear' ? stages.filter(stage => stage.method === 'next_clear_mcts') : stages;
    const elapsedSec = typeof search.elapsed_ms === 'number' ? ` · ${(search.elapsed_ms / 1000).toFixed(1)}s` : '';
    const cvarText = typeof search.best_cvar25 === 'number' ? ` · CVaR保底 ${pct(search.best_cvar25)}` : '';
    notes.push(`${heading} ${Math.max(...(relevant.length ? relevant : stages).map(stage => stage.reached))} 步 · ${search.worlds} 盘面${cvarText}${elapsedSec}`);
    if (search.incomplete_worlds > 0) notes.push(`${search.incomplete_worlds} 个假设有未定位牌`);
  }
  if ((state?.analysis?.occlusion_overrides ?? 0) > 0) {
    notes.push(`压牌自校准 ${state.analysis.occlusion_overrides} 处`);
  }
  const update = state?.analysis?.posterior_update;
  if (Number.isInteger(update?.retained)) {
    notes.push(`上次翻牌保留 ${update.retained} 假设`);
  }
  if (tracked?.tracked_bright !== undefined) {
    notes.push(`跟踪 ${tracked.tracked_bright} 亮 / ${tracked.tracked_dark} 暗`);
  }
  context.hidden = !notes.length;
  context.textContent = notes.join('  ·  ');

  if (!rows.some(row => key(row.card) === selected)) {
    const first = rows.find(row => row.chosen) ?? rows[0];
    selected = first ? key(first.card) : null;
  }

  renderVerdict(rows);

  $('ranking').replaceChildren();
  if (!rows.length) $('ranking').append(make('p', 'empty', state?.analysis ? '没有可评分的合法走法' : '等待候选评分'));
  for (const row of rows) {
    const score = view === 'long' ? row.long_search?.score : view === 'score' ? row.score : row.rates[Number(view)];
    const button = make('button', 'bar-row');
    button.type = 'button';
    button.dataset.card = key(row.card);
    button.dataset.chosen = row.chosen;
    button.setAttribute('aria-pressed', String(key(row.card) === selected));

    const rowLabel = make('span', 'row-label');
    rowLabel.append(make('span', 'rank-number', row.number), make('span', '', row.chosen ? '拟执行' : '候选'));

    const barCell = make('span', 'bar-cell');
    const track = make('span', 'track');
    const fill = make('span', 'bar');
    fill.style.width = pct(score ?? 0);
    track.append(fill);
    if (typeof row.long_search?.cvar25 === 'number') {
      const pin = make('span', 'cvar-pin');
      pin.style.left = pct(row.long_search.cvar25);
      pin.title = `CVaR 最差25%保底 ${pct(row.long_search.cvar25)}`;
      track.append(pin);
    }

    const tags = make('span', 'row-tags');
    tags.append(make('span', `rtag${row.after_slots >= 5 ? ' risk' : ''}`, `→${row.after_slots}/7`));
    if (row.unlock?.triples_cleared) tags.append(make('span', 'rtag chain', `⛓${row.unlock.triples_cleared}组`));
    if ((row.card?.blind_pile_len ?? 0) > 0) tags.append(make('span', 'rtag blind', `盲×${row.card.blind_pile_len}`));
    if ((row.card?.stack_depth ?? 0) >= 1.5) tags.append(make('span', 'rtag', `深${row.card.stack_depth.toFixed(1)}`));
    if (typeof row.long_search?.cvar25 === 'number') tags.append(make('span', 'rtag cvar', `保底${pct(row.long_search.cvar25)}`));
    barCell.append(track, tags);

    button.append(rowLabel, barCell, make('span', 'percent', score === undefined ? '未算' : pct(score)));
    button.addEventListener('click', () => {
      selected = key(row.card);
      for (const candidate of $('ranking').children) {
        candidate.setAttribute('aria-pressed', String(candidate.dataset.card === selected));
      }
      renderDetail();
      draw();
    });
    button.addEventListener('mouseenter', () => {
      hoveredKey = key(row.card);
      draw();
    });
    button.addEventListener('mouseleave', () => {
      hoveredKey = null;
      draw();
    });
    $('ranking').append(button);
  }
  const mlProb = state?.analysis?.ml_win_prob;
  const mlPrefix = typeof mlProb === 'number' ? `模型局面评分 ${pct(mlProb)} · ` : '';
  $('metric').textContent = rows.length
    ? `${mlPrefix}未来 ${rows[0].horizon} 步存活 · 模拟 ${rows[0].trials} 次`
    : '短期存活率 · 重新观察后更新';
  renderDetail();
}

function renderDetail() {
  const row = rankRows().find(candidate => key(candidate.card) === selected);
  $('detail').hidden = !row;
  if (!row) return;
  const strategy = state.analysis.move?.strategy;
  $('choice').textContent = row.chosen ? `候选 ${row.number} · ${labels[strategy] ?? '拟执行'}` : `候选 ${row.number}`;
  $('after-slots').textContent = `点击后占用 ${row.after_slots} / 7`;
  const formatTrials = rate => `${Math.round(rate * row.trials)}/${row.trials}（${pct(rate)}）`;
  const scoreItems = [
    make('span', '', `较少翻牌 ${formatTrials(row.rates[0])}`),
    make('span', '', `较多翻牌 ${formatTrials(row.rates[1])}`),
    make('span', '', `保守值 ${pct(row.score)}`),
  ];
  if (row.long_search) {
    const cvarPart = typeof row.long_search.cvar25 === 'number' ? ` · CVaR保底 ${pct(row.long_search.cvar25)}` : '';
    scoreItems.push(make('span', '', `长程期望 ${pct(row.long_search.score)}${cvarPart} · 死槽 ${pct(row.long_search.dead)} · ${row.long_search.visits} 次`));
    const objective = state.analysis?.long_search?.objective;
    if (objective === 'first_clear' || objective === 'next_clear') {
      const known = row.long_search.known_clear_steps;
      scoreItems.push(make('span', '', known
        ? `可见牌 ${known} 步三消`
        : `模拟完成${objective === 'first_clear' ? '首消' : '下一组三消'} ${pct(row.long_search.cleared)}`));
    }
    if (typeof row.long_search.next_legal === 'number') {
      scoreItems.push(make('span', '', `第六格后可继续 ${pct(row.long_search.next_legal)}（模拟）`));
    }
  }
  if (typeof row.ml_win_prob === 'number') {
    scoreItems.push(make('span', '', `模型候选评分 ${pct(row.ml_win_prob)}`));
  }
  if (typeof row.policy_prob === 'number') {
    scoreItems.push(make('span', '', `模型偏好 ${pct(row.policy_prob)}`));
  }
  if (typeof row.card?.stack_depth === 'number') {
    scoreItems.push(make('span', '', `叠层深度 ${row.card.stack_depth.toFixed(1)}`));
  }
  if ((row.card?.blind_pile_len ?? 0) > 0) {
    scoreItems.push(make('span', '', `盲堆 ${row.card.blind_pile_len} 张`));
  }
  if (row.unlock?.triples_cleared) {
    scoreItems.push(make('span', '', `连消 ${row.unlock.triples_cleared} 组 · L${row.unlock.layers_reached ?? 1}`));
  }
  $('subscores').replaceChildren(...scoreItems);
  $('reason').textContent = buildReasonText(row, strategy);
}

function setPill(el, visible, text, stateKind) {
  el.hidden = !visible;
  if (!visible) return;
  el.textContent = text;
  el.dataset.state = stateKind;
}

function renderDriver() {
  const driver = state.driver;
  const driverMode = driver?.mode ?? state.controlMode ?? (state.connected ? 'codex-sky' : 'offline');
  const badge = $('driver-badge');
  badge.dataset.mode = driverMode;
  badge.textContent = driver?.label ?? driverLabels[driverMode] ?? '离线复盘';

  const isNative = driverMode === 'macos-native';
  const perms = driver?.permissions ?? {};
  setPill($('perm-screen'), isNative, perms.screenRecording ? '屏幕录制 已授权' : '屏幕录制 未授权', perms.screenRecording ? 'ok' : 'error');
  setPill($('perm-ax'), isNative, perms.accessibility ? '辅助功能 已授权' : '辅助功能 未授权', perms.accessibility ? 'ok' : 'warn');
  setPill(
    $('wechat-window'),
    isNative,
    driver?.windowFound ? (driver.frontmost ? '微信窗口 前台就绪' : '微信窗口 未在前台') : '微信窗口 未检测到',
    driver?.windowFound ? (driver.frontmost ? 'ok' : 'warn') : 'error',
  );
  const atlasInfo = state.analysis?.atlas ?? state.atlas;
  if (atlasInfo && atlasInfo.total_kinds > 0) {
    setPill($('atlas-pill'), true, `永久图鉴 ${atlasInfo.green_kinds}绿/${atlasInfo.blue_kinds}蓝`, 'ok');
  } else {
    setPill($('atlas-pill'), false, '', 'ok');
  }
  if (state.settings) {
    $('toggle-deep').checked = Boolean(state.settings.deepSearch);
    $('toggle-prop-alert').checked = Boolean(state.settings.propAlert);
  }
  const hint = driver?.hints?.[0] || driver?.error || (isNative ? '等待检测微信窗口状态' : driverLabels[driverMode] ?? '');
  $('driver-hint').textContent = hint;
  $('check-driver').disabled = pending || checkingDriver;
  $('check-driver').textContent = checkingDriver ? '检测中…' : '检测微信窗口';
}

const phasePills = { waiting: '等待切回', recovering: '深算复核中', queued: '排队中' };

function render() {
  document.querySelector('.statusbar').dataset.phase = state.phase;
  const pillText = phasePills[state.phase] ?? '';
  const phasePill = $('phase-pill');
  phasePill.hidden = !pillText;
  phasePill.textContent = pillText;
  phasePill.dataset.phase = state.phase;
  const stopReason = state.phase === 'stopped' ? state.stats?.stoppedReason : null;
  if (stopReason && stopReason !== '已暂停') {
    $('status').textContent = state.status === stopReason ? '已停止' : state.status;
    $('stop-reason').textContent = stopReason;
    $('stop-reason').hidden = false;
  } else {
    $('status').textContent = state.status;
    $('stop-reason').textContent = '';
    $('stop-reason').hidden = true;
  }
  const driverMode = state.driver?.mode ?? state.controlMode ?? (state.connected ? 'codex-sky' : 'offline');
  $('mode').textContent = state.phase === 'waiting'
    ? '等待切回'
    : (modes[state.mode] ?? driverLabels[driverMode] ?? (state.connected ? '微信已连接' : '离线复盘'));
  const stats = state.stats ?? {};
  $('verified').textContent = state.count;
  $('recoveries').textContent = stats.recoveries ?? 0;
  $('recoveries-wrap').title = `点击 ${stats.clicked ?? 0} 次 · 试探 ${stats.scoutsUsed ?? 0} 次`;
  renderDriver();

  const busy = state.running || state.queued;
  $('preview').disabled = pending || busy || !state.connected;
  $('start').disabled = pending || busy || !state.connected;
  $('start').hidden = busy && state.mode === 'live';
  $('pause').hidden = !state.queued && (!state.running || state.mode !== 'live');
  $('pause').textContent = state.queued ? '取消排队' : '暂停';
  $('pause').disabled = pending;
  $('upload').disabled = pending || busy;

  const tray = state.analysis?.tray ?? 0;
  $('visible').textContent = `可点 ${state.analysis?.visible ?? 0} 张`;
  const hints = state.analysis?.hints ?? [];
  const l1Count = hints.filter(hint => (hint.layer ?? 1) === 1).length;
  const l2Count = hints.filter(hint => hint.layer === 2).length;
  const l3Count = hints.filter(hint => hint.layer === 3).length;
  const l4PlusCount = hints.filter(hint => (hint.layer ?? 1) >= 4).length;
  const maxLayer = hints.reduce((m, hint) => Math.max(m, hint.layer ?? 1), 0);
  const unkCount = hints.filter(hint => (hint.unknown_blockers ?? 0) > 0).length;
  const darkBadge = $('dark-hints');
  darkBadge.hidden = !state.analysis;
  const layerParts = [`L1:${l1Count}`, `L2:${l2Count}`];
  if (l3Count > 0 || l4PlusCount > 0) layerParts.push(`L3:${l3Count}`);
  if (l4PlusCount > 0) layerParts.push(`L4+:${l4PlusCount}`);
  darkBadge.textContent = (l2Count > 0 || l3Count > 0 || l4PlusCount > 0)
    ? `暗牌 ${hints.length} 张（${layerParts.join(' / ')}）`
    : `暗牌 ${hints.length} 张`;
  darkBadge.title = maxLayer > 0
    ? `各层半露暗牌：L1 ${l1Count} · L2 ${l2Count} · L3 ${l3Count} · L4+ ${l4PlusCount}（最深 L${maxLayer}${unkCount > 0 ? `，含隔未知牌 ${unkCount} 张` : ''}）`
    : '暂无半露暗牌';

  const blindPiles = state.analysis?.blind_piles ?? [];
  const blindTotal = blindPiles.reduce((sum, bp) => sum + (bp.count ?? 0), 0);
  $('blind-piles').hidden = !blindPiles.length;
  if (blindPiles.length) $('blind-piles').textContent = `盲堆 ${blindPiles.length} 处（${blindTotal} 张）`;

  $('slots-total').textContent = `${tray} / 7`;
  const headroom = Math.max(0, 7 - tray);
  const hrEl = $('tray-headroom');
  hrEl.textContent = tray >= 6 ? '临界 · 仅余 1 格' : tray >= 4 ? `偏紧 · 余 ${headroom} 格` : `安全 · 余 ${headroom} 格`;
  hrEl.dataset.risk = tray >= 6 ? 'danger' : tray >= 4 ? 'warn' : 'ok';
  $('tray').dataset.count = tray;
  $('tray').replaceChildren(...Array.from({ length: 7 }, (_, index) =>
    make('span', `slot${index < tray ? ' filled' : ''}`, String(index + 1))));

  $('clear-summary').textContent = stats.firstClearStep == null
    ? '尚未完成首消' : `第 ${stats.firstClearStep} 步首消 · 已消除 ${stats.triples ?? 0} 组`;
  $('history').replaceChildren();
  if (!state.history.length) $('history').append(make('li', 'empty', '暂无点击记录'));
  for (const move of [...state.history].reverse()) {
    const item = make('li');
    item.append(
      make('span', '', `第 ${move.step} 步`),
      make('span', '', `${labels[move.strategy] ?? '已核对'}${move.revealed > 0 ? ` · 新露 ${move.revealed} 张` : ''}${move.cleared ? ' · 三消!' : ''}`),
      make('span', '', `${move.tray} / 7`),
    );
    $('history').append(item);
  }

  renderRanking();
  renderMl();
  if (state.frameId !== frameId && state.frameId !== frameRequest) {
    const image = new Image();
    frameRequest = state.frameId;
    const requested = frameRequest;
    image.onload = () => {
      if (requested !== frameRequest) return;
      frame = image;
      frameId = requested;
      draw();
    };
    image.src = `/api/frame?frame=${requested}`;
  }
  draw();
}

async function refresh() {
  const response = await fetch('/api/state', { cache: 'no-store' });
  if (!response.ok) throw new Error('控制台连接已断开');
  const data = await response.json();
  const serialized = JSON.stringify(data);
  if (serialized !== previousState || !state) {
    state = data;
    previousState = serialized;
    render();
  }
}

async function command(action, body) {
  pending = true;
  if (state) render();
  try {
    const response = await fetch(`/api/${action}`, {
      method: 'POST', headers: { 'x-dashboard': '1' }, body,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    await refresh();
  } catch (error) {
    $('status').textContent = error.message;
  } finally {
    pending = false;
    if (state) {
      const busy = state.running || state.queued;
      $('preview').disabled = busy || !state.connected;
      $('start').disabled = busy || !state.connected;
      $('pause').disabled = false;
      $('upload').disabled = busy;
      $('check-driver').disabled = checkingDriver;
    }
  }
}

async function checkDriver() {
  if (checkingDriver) return;
  checkingDriver = true;
  if (state) renderDriver();
  try {
    const response = await fetch('/api/driver-check', {
      method: 'POST', headers: { 'x-dashboard': '1' },
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    await refresh();
  } catch (error) {
    $('driver-hint').textContent = error.message;
  } finally {
    checkingDriver = false;
    if (state) renderDriver();
  }
}

function renderMl() {
  const ml = state?.ml;
  if (!ml) return;
  const meta = ml.metadata ?? {};
  const train = ml.training ?? {};
  const arena = ml.arena ?? {};
  const busyMl = Boolean(train.running || arena.running);

  const badge = $('ml-model-badge');
  badge.dataset.state = ml.modelLoaded ? 'ok' : 'warn';
  badge.textContent = ml.modelLoaded
    ? `第 ${meta.iterations ?? 0} 代 · 评测 ${pct(meta.best_arena_win_rate ?? 0)}`
    : '未加载模型权重';

  $('ml-summary').textContent = ml.modelLoaded
    ? `纯 NumPy Policy-Value 网络已就绪（累计自博弈 ${meta.episodes_trained ?? 0} 局，最高关卡胜率 ${pct(meta.best_arena_win_rate ?? 0)}）。`
    : '当前未找到 model_weights.npz，可点击「开始自博弈训练」从零生成模型权重。';

  $('ml-train').disabled = mlPending || busyMl;
  $('ml-arena').disabled = mlPending || busyMl;
  $('ml-iterations').disabled = busyMl;
  $('ml-episodes').disabled = busyMl;
  $('ml-stop').hidden = !busyMl;
  $('ml-stop').disabled = mlPending;

  const phaseLabels = {
    idle: '空闲', starting: '启动中', bootstrap: '预热采样',
    training: `训练 ${train.iteration ?? 0}/${train.totalIterations ?? 0}`,
    completed: '已完成', stopped: '已停止', error: '异常',
  };
  $('ml-train-status').textContent = arena.running ? '关卡评测中' : (phaseLabels[train.phase] ?? '空闲');

  const progressRatio = train.running
    ? (train.totalIterations > 0
      ? Math.max(0.08, ((train.iteration ?? 0) + (train.phase === 'bootstrap' ? 0.35 : 0)) / train.totalIterations)
      : 0.15)
    : (train.phase === 'completed' ? 1 : 0);
  $('ml-progress-fill').style.width = `${Math.min(100, Math.round(progressRatio * 100))}%`;

  if (train.error) {
    $('ml-train-detail').textContent = `训练错误：${train.error}`;
  } else if (train.running && train.phase === 'bootstrap') {
    $('ml-train-detail').textContent = `正在生成初始信念前瞻对局样本（${train.workers || 1} 核并行）…`;
  } else if (train.running && train.history?.length) {
    const last = train.history[train.history.length - 1];
    $('ml-train-detail').textContent =
      `第 ${last.iteration}/${train.totalIterations} 轮完成 · loss ${last.loss.toFixed(3)} · 自博弈 ${pct(last.selfplay_win_rate)} · 评测 ${pct(last.arena?.rl_win_rate ?? 0)}${last.promoted ? '（已晋级）' : ''}`;
  } else if (train.running) {
    $('ml-train-detail').textContent = `第 ${(train.iteration ?? 0) + 1}/${train.totalIterations} 轮自博弈采样与梯度更新中…`;
  } else if (train.lastResult) {
    const res = train.lastResult;
    $('ml-train-detail').textContent =
      `最近训练 ${res.iterations} 轮（累计 ${res.episodes_trained} 局，耗时 ${res.elapsed_s}s），最优关卡胜率 ${pct(res.best_arena_win_rate)}。`;
  } else if (train.phase === 'stopped') {
    $('ml-train-detail').textContent = '训练已手动停止，已保留上次晋级权重。';
  } else {
    $('ml-train-detail').textContent = '可点击「开始自博弈训练」在 5 类通用 3D 关卡中自博弈并自动晋级最优权重。';
  }

  const historyEl = $('ml-history');
  historyEl.replaceChildren();
  const rows = train.history ?? [];
  if (!rows.length) {
    historyEl.append(make('p', 'empty', '尚无本次训练迭代记录'));
  } else {
    for (const item of rows) {
      const row = make('div', 'ml-iter-row');
      const rlRate = item.arena?.rl_win_rate ?? item.selfplay_win_rate ?? 0;
      const bar = make('span', 'ml-iter-track');
      const fill = make('span', 'ml-iter-fill');
      fill.style.width = pct(rlRate);
      bar.append(fill);
      row.append(
        make('span', 'ml-iter-idx', `第 ${item.iteration} 轮`),
        make('span', 'ml-iter-stat', `loss ${Number(item.loss).toFixed(3)} · 自博弈 ${pct(item.selfplay_win_rate)}`),
        bar,
        make('span', `ml-iter-rl${item.promoted ? ' promoted' : ''}`, `${pct(rlRate)}${item.promoted ? ' ↑' : ''}`),
      );
      historyEl.append(row);
    }
  }

  const arenaData = arena.lastResult;
  const byArch = arenaData?.by_archetype ?? meta.archetype_win_rates;
  const arenaList = $('ml-arena-list');
  arenaList.replaceChildren();
  if (arena.running) {
    $('ml-arena-summary').textContent = `评测 ${arena.episodes} 局中…`;
  } else if (arena.error) {
    $('ml-arena-summary').textContent = arena.error;
  } else if (arenaData) {
    $('ml-arena-summary').textContent =
      `${arenaData.episodes} 局 · RL ${pct(arenaData.rl_win_rate)} vs 启发 ${pct(arenaData.heuristic_win_rate)} / 贪心 ${pct(arenaData.naive_win_rate)}`;
  } else if (meta.best_arena_win_rate !== undefined) {
    $('ml-arena-summary').textContent = `训练基准胜率 ${pct(meta.best_arena_win_rate)}`;
  } else {
    $('ml-arena-summary').textContent = '等待评测';
  }

  if (!byArch || !Object.keys(byArch).length) {
    arenaList.append(make('p', 'empty', '点击「运行关卡评测」对比 5 类关卡胜率'));
  } else {
    for (const [archKey, stats] of Object.entries(byArch)) {
      const card = make('div', 'arch-row');
      const head = make('div', 'arch-head');
      head.append(
        make('span', 'arch-name', archetypeLabels[archKey] ?? archKey),
        make('span', 'arch-nums', `贪心 ${pct(stats.naive_win_rate)} · 启发 ${pct(stats.heuristic_win_rate)} · RL ${pct(stats.rl_win_rate)}`),
      );
      const bars = make('div', 'arch-bars');
      const mkBar = (cls, rate) => {
        const track = make('span', 'arch-track');
        const fill = make('span', `arch-fill ${cls}`);
        fill.style.width = pct(rate);
        track.append(fill);
        return track;
      };
      bars.append(mkBar('naive', stats.naive_win_rate), mkBar('heur', stats.heuristic_win_rate), mkBar('rl', stats.rl_win_rate));
      card.append(head, bars);
      arenaList.append(card);
    }
  }
}

async function mlCommand(action, payload) {
  mlPending = true;
  if (state) renderMl();
  try {
    const headers = { 'x-dashboard': '1' };
    if (payload !== undefined) headers['Content-Type'] = 'application/json';
    const response = await fetch(`/api/ml/${action}`, {
      method: 'POST', headers, body: payload !== undefined ? JSON.stringify(payload) : undefined,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    await refresh();
  } catch (error) {
    $('ml-train-detail').textContent = error.message;
  } finally {
    mlPending = false;
    if (state) renderMl();
  }
}

// Interactive canvas hover & click-to-select on board tiles
function hitTestCanvas(event) {
  const board = $('board');
  const rect = board.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const cx = ((event.clientX - rect.left) / rect.width) * CROP.w;
  const cy = ((event.clientY - rect.top) / rect.height) * CROP.h;
  let best = null;
  let bestDist = 30;
  for (const target of canvasHitTargets) {
    const d = Math.hypot(cx - target.x, cy - target.y);
    if (d < bestDist) {
      bestDist = d;
      best = target.key;
    }
  }
  return best;
}

$('board').addEventListener('mousemove', event => {
  const hit = hitTestCanvas(event);
  if (hit !== hoveredKey) {
    hoveredKey = hit;
    draw();
  }
});
$('board').addEventListener('mouseleave', () => {
  if (hoveredKey !== null) {
    hoveredKey = null;
    draw();
  }
});
$('board').addEventListener('click', event => {
  const hit = hitTestCanvas(event);
  if (!hit) return;
  selected = hit;
  for (const candidate of $('ranking').children) {
    candidate.setAttribute('aria-pressed', String(candidate.dataset.card === selected));
  }
  renderDetail();
  draw();
});

for (const button of $('layer-filters').querySelectorAll('button')) {
  button.addEventListener('click', () => {
    layerMode = button.dataset.layer;
    for (const item of $('layer-filters').querySelectorAll('button')) {
      item.setAttribute('aria-pressed', String(item === button));
    }
    draw();
  });
}

for (const button of $('choices').querySelectorAll('button')) {
  button.addEventListener('click', () => {
    view = button.dataset.view;
    for (const choice of $('choices').querySelectorAll('button')) {
      choice.setAttribute('aria-pressed', String(choice === button));
    }
    renderRanking();
  });
}

$('preview').addEventListener('click', () => command('preview'));
$('start').addEventListener('click', () => command('start'));
$('pause').addEventListener('click', () => command('stop'));
$('check-driver').addEventListener('click', () => checkDriver());
$('ml-train').addEventListener('click', () => mlCommand('train', {
  iterations: Number($('ml-iterations').value || 4),
  episodes: Number($('ml-episodes').value || 48),
}));
$('ml-arena').addEventListener('click', () => mlCommand('arena', { episodes: 16 }));
$('ml-stop').addEventListener('click', () => mlCommand('stop'));
$('upload').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => {
  const file = $('file').files[0];
  if (file) command('replay', file);
  $('file').value = '';
});

async function updateSetting(patch) {
  try {
    const response = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'x-dashboard': '1', 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (response.ok) await refresh();
  } catch {}
}
$('toggle-deep').addEventListener('change', event => updateSetting({ deepSearch: event.target.checked }));
$('toggle-prop-alert').addEventListener('change', event => updateSetting({ propAlert: event.target.checked }));

async function refreshRecords() {
  try {
    const res = await fetch('/api/records', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    recordsSessions = data.sessions ?? [];
    renderRecords();
  } catch {}
}

function renderRecords() {
  const list = $('records-list');
  list.replaceChildren();
  if (!recordsSessions.length) {
    list.append(make('p', 'empty', '暂无已保存的实战录像'));
    $('record-steps').hidden = true;
    return;
  }
  for (const session of recordsSessions.slice(0, 8)) {
    const btn = make('button', 'record-row');
    btn.type = 'button';
    btn.dataset.active = String(session.id === activeRecordId);
    const label = `${session.id.replace('session-', '')} · ${session.verified ?? 0}步/${session.triples ?? 0}消${session.boardCleared ? ' · 通关' : session.isActive ? ' · 活跃' : ''}`;
    btn.append(make('span', '', label), make('span', 'mini', session.lastTray != null ? `${session.lastTray}/7` : '查看'));
    btn.addEventListener('click', () => openRecordSession(session.id));
    list.append(btn);
  }
}

async function openRecordSession(sessionId) {
  activeRecordId = sessionId;
  renderRecords();
  try {
    const res = await fetch(`/api/records/${encodeURIComponent(sessionId)}`, { cache: 'no-store' });
    if (!res.ok) return;
    const detail = await res.json();
    activeRecordSteps = detail.steps ?? [];
    const box = $('record-steps');
    box.hidden = false;
    box.replaceChildren();
    if (!activeRecordSteps.length) {
      box.append(make('p', 'empty', '该局尚无记录步骤'));
      return;
    }
    for (const st of activeRecordSteps.slice(-16)) {
      const row = make('div', 'record-step-row');
      const loadBtn = make('button', 'mini-btn', `第${st.step + 1}步 (${st.tray ?? '?'}/7)`);
      loadBtn.type = 'button';
      loadBtn.addEventListener('click', () => replayRecordStep(sessionId, st.step, false));
      const reBtn = make('button', 'mini-btn', '深算重跑');
      reBtn.type = 'button';
      reBtn.addEventListener('click', () => replayRecordStep(sessionId, st.step, true));
      row.append(loadBtn, make('span', 'record-step-meta', labels[st.strategy] ?? st.phase ?? ''), reBtn);
      box.append(row);
    }
  } catch {}
}

async function replayRecordStep(sessionId, step, reanalyze) {
  await command('records/replay', JSON.stringify({ sessionId, step, reanalyze }));
}

$('refresh-records').addEventListener('click', () => refreshRecords());
refreshRecords();

async function poll() {
  try { await refresh(); }
  catch { $('status').textContent = '控制台连接已断开'; }
  setTimeout(poll, 500);
}
poll();
