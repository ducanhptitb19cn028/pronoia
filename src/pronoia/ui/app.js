/* Pronoia dashboard: polls the live service, or shows an offline audit report.
   No framework and no build step: the page is served from the Python package as is. */
'use strict';

const S = { info: null, live: null, timeline: [], target: 'latency', report: null, lastT: null, up: false };

const PRED = {
  climatology: ['Climatology', '#94a3b8'],
  persistence: ['Persistence', '#0ea5e9'],
  gbm: ['Gradient boosting', '#22c55e'],
  mlp: ['Neural network', '#a855f7'],
  resilience: ['Resilience-aware', '#f97316'],
};
const TIER_COLORS = ['#94a3b8', '#38bdf8', '#6366f1', '#f43f5e', '#14b8a6', '#eab308'];
const MODES = { normal: '#10b981', degraded: '#f59e0b', rejected: '#ef4444', timeout: '#8b5cf6' };
const TARGETS = { latency: ['Latency', 'CRPS, s'], mode: ['Mode', 'bits'], outcome: ['Outcome', 'bits'] };

const $ = (id) => document.getElementById(id);
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const fmt = (v, d = 3) => (isNum(v) ? v.toFixed(d) : '–');
const predName = (p) => (PRED[p] || [p])[0];
const predColor = (p) => (PRED[p] || [p, '#64748b'])[1];

function el(tag, attrs = {}, kids = []) {
  const ns = ['svg', 'g', 'rect', 'line', 'path', 'circle', 'text', 'polyline', 'polygon', 'title'].includes(tag)
    ? 'http://www.w3.org/2000/svg' : null;
  const e = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'text') e.textContent = v;
    else if (k === 'html') e.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(e.style, v);
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const k of [].concat(kids)) if (k !== null && k !== undefined) e.append(k);
  return e;
}

function clockText(t) {
  if (!isNum(t)) return '--:--:--';
  return new Date(t * 1000).toLocaleTimeString([], { hour12: false });
}

/* -------------------------------------------------------------------- data access */
function targets() {
  const all = (S.report ? S.report.targets : S.live && S.live.targets) || {};
  return Object.fromEntries(Object.entries(all).filter(([, t]) => t && typeof t === 'object'));   // null until a model exists
}
function tierOrder() {
  if (S.report && S.report.tiers) return S.report.tiers;
  if (S.info && S.info.tiers) return S.info.tiers;
  const seen = [];
  for (const t of Object.values(targets())) for (const r of t.rows || []) if (!seen.includes(r.tier)) seen.push(r.tier);
  return seen;
}
function bestPerTier(t) {
  const out = {};
  for (const r of (t && t.rows) || []) if (isNum(r.risk) && (!out[r.tier] || r.risk < out[r.tier].risk)) out[r.tier] = r;
  return out;
}
function bestEta(t) {
  let best = null;
  for (const r of (t && t.rows) || []) if (isNum(r.efficiency) && (best === null || r.efficiency > best.efficiency)) best = r;
  return best;
}
function requestsOf(t) { return t ? (t.evaluated_requests ?? t.requests) : null; }

/* -------------------------------------------------------------------- header + KPIs */
function renderHeader() {
  const badge = $('mode');
  let cls = 'live', text = 'live';
  if (S.report) { cls = 'offline'; text = 'offline report'; }
  else if (!S.up) { cls = 'down'; text = 'unreachable'; }
  else if (S.info && S.info.mode && S.info.mode.startsWith('replay')) { cls = 'replay'; text = S.info.mode; }
  badge.className = `badge ${cls}`;
  badge.querySelector('b').textContent = text;
  $('clock').textContent = S.report ? (S.report.runs || []).length + ' runs' : clockText(S.live && S.live.t_s);
  $('version').textContent = 'v' + ((S.info && S.info.version) || '?');
  $('back-live').hidden = !S.report;
}

function kpi(label, value, note, cls = '', color) {
  return el('div', { class: `kpi ${cls}`, style: color ? { '--k': color } : undefined }, [
    el('div', { class: 'label', html: label.replace('η', '<span class="greek">η</span>') }),
    el('div', { class: 'value', html: value }),
    el('div', { class: 'note', text: note || '' }),
  ]);
}

function renderKpis() {
  const box = $('kpis');
  box.replaceChildren();
  const T = targets();
  const alarms = Object.values(T).reduce((n, t) => n + (t.rows || []).filter((r) => r.floor_violation).length, 0);
  const etas = Object.entries(TARGETS).filter(([k]) => T[k]).map(([k, [name]]) => {
    const b = bestEta(T[k]);
    return `${name[0]} <b>${b ? b.efficiency.toFixed(2) : '–'}</b>`;
  }).join(' · ');
  if (S.report) {
    const r = S.report;
    box.append(
      kpi('Requests audited', (r.requests ?? '–').toLocaleString(), `${(r.runs || []).length} runs · ${r.folds || ''}`, '', '#06b6d4'),
      kpi('Targets', Object.keys(T).length, Object.keys(T).join(', '), '', '#6366f1'),
      kpi('Tiers', tierOrder().length, tierOrder().join(' → '), '', '#38bdf8'),
      kpi('Best efficiency η', `<span style="font-size:17px">${etas || '–'}</span>`, 'latency · mode · outcome', '', '#f97316'),
      kpi('Floor alarms', alarms, alarms ? 'a predictor beat the floor significantly' : 'no predictor beats the floor',
        alarms ? 'alarm' : 'good', alarms ? undefined : '#10b981'),
    );
    return;
  }
  const L = S.live || {}, st = L.stats || {};
  const versions = L.model_versions || [];
  const age = versions.length && isNum(L.t_s) ? L.t_s - versions[versions.length - 1] : null;
  const win = requestsOf(T[S.target]);
  box.append(
    kpi('Requests analysed', isNum(st.rows) ? st.rows.toLocaleString() : '–', `${st.scored ?? 0} scored prequentially`, '', '#06b6d4'),
    kpi('In audit window', isNum(win) ? win.toLocaleString() : '–',
      S.info && S.info.live ? `last ${Math.round(S.info.live.audit_window_s / 60)} min` : '', '', '#6366f1'),
    kpi('Model', versions.length ? `v${versions.length}<small>${isNum(age) ? Math.round(age) + ' s old' : ''}</small>` : 'warming up',
      `${st.refits ?? 0} refits · ${L.training_requests ?? 0} training requests`, '', '#38bdf8'),
    kpi('Best efficiency η', `<span style="font-size:17px">${etas || '–'}</span>`, 'latency · mode · outcome', '', '#f97316'),
    kpi('Floor alarms', alarms, alarms ? 'a predictor beats the floor: leakage or wrong noise declaration'
      : 'no predictor beats the floor', alarms ? 'alarm' : 'good', alarms ? undefined : '#10b981'),
  );
}

/* -------------------------------------------------------------------- target switch */
function renderTargetTabs() {
  const nav = $('targets');
  nav.replaceChildren();
  const T = targets();
  const avail = Object.keys(TARGETS).filter((k) => T[k]);
  if (!avail.includes(S.target) && avail.length) S.target = avail[0];
  for (const k of avail) {
    const b = bestEta(T[k]);
    nav.append(el('button', {
      class: k === S.target ? 'on' : '', onclick: () => { S.target = k; renderAll(); },
      html: `${TARGETS[k][0]}<small>${b ? 'η ' + b.efficiency.toFixed(2) : ''}</small>`,
    }));
  }
}

/* -------------------------------------------------------------------- decomposition */
function renderDecomposition() {
  const box = $('decomp');
  box.replaceChildren();
  const t = targets()[S.target];
  if (!t || !(t.rows || []).length) { box.append(el('div', { class: 'empty', text: 'Waiting for the first fitted model…' })); return; }
  const tiers = tierOrder().filter((k) => (t.rows || []).some((r) => r.tier === k));
  const best = bestPerTier(t);
  const floor = isNum(t.floor) ? t.floor : null;
  const rep = t.replicate_floor && isNum(t.replicate_floor.value) ? t.replicate_floor.value : null;
  const clim = t.climatology;
  // the axis ends a little past the per-class marginal: a predictor far worse than it is drawn as an arrow at the edge
  const bestRisks = Object.values(best).map((r) => r.risk);
  const xmax = Math.max(clim || 0, ...bestRisks, rep || 0, floor || 0) * 1.35 || 1;
  const W = 820, L = 56, R = 18, top = 26, rowH = 44, H = top + tiers.length * rowH + 30;
  const x = (v) => L + (Math.min(v, xmax) / xmax) * (W - L - R);
  const g = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'loss decomposition per tier' });

  // grid + axis
  const ticks = niceTicks(0, xmax, 6);
  for (const v of ticks) {
    g.append(el('line', { x1: x(v), x2: x(v), y1: top - 6, y2: H - 26, stroke: '#eef2f7' }));
    if (x(v) < W - R - 44)   // leave room for the unit label at the right end of the axis
      g.append(el('text', { x: x(v), y: H - 10, 'text-anchor': 'middle', 'font-size': 11, fill: '#64748b', text: fmtTick(v) }));
  }
  g.append(el('text', { x: W - R, y: H - 10, 'text-anchor': 'end', 'font-size': 11, fill: '#94a3b8',
    text: TARGETS[S.target][1] }));

  tiers.forEach((tier, i) => {
    const y = top + i * rowH, b = best[tier];
    g.append(el('text', { x: L - 12, y: y + 19, 'text-anchor': 'end', 'font-size': 13, 'font-weight': 700, fill: '#334155', text: tier }));
    g.append(el('rect', { x: L, y: y + 6, width: W - L - R, height: 20, rx: 6, fill: '#f8fafc' }));
    if (b) {
      if (floor !== null) {
        g.append(seg(x(0), x(floor), y + 6, 'var(--floor)', `floor ${fmt(floor)}`));
        g.append(seg(x(floor), x(Math.max(floor, b.risk)), y + 6, 'var(--telgap)', `telemetry gap ${fmt(b.risk - floor)}`));
      } else {
        g.append(seg(x(0), x(b.risk), y + 6, '#818cf8', `best risk ${fmt(b.risk)} (no floor declared)`));
      }
      // every predictor as a dot; a rose whisker spans the model gaps above the best
      const rows = t.rows.filter((r) => r.tier === tier && isNum(r.risk));
      const worst = Math.max(...rows.map((r) => r.risk));
      g.append(el('line', { x1: x(b.risk), x2: x(worst), y1: y + 16, y2: y + 16, stroke: 'var(--modgap)', 'stroke-width': 3, 'stroke-linecap': 'round', opacity: 0.55 }));
      for (const r of rows) {
        const off = r.risk > xmax, cx = x(r.risk);
        const c = off
          ? el('polygon', { points: `${cx - 9},${y + 9} ${cx},${y + 16} ${cx - 9},${y + 23}`, fill: predColor(r.predictor), stroke: '#fff', 'stroke-width': 1.5 })
          : el('circle', { cx, cy: y + 16, r: r === b ? 7 : 5.5, fill: predColor(r.predictor), stroke: '#fff', 'stroke-width': 2 });
        c.append(el('title', { text: `${predName(r.predictor)} @ ${tier}: risk ${fmt(r.risk)}, η ${fmt(r.efficiency, 2)}${off ? ' (off scale)' : ''}` }));
        g.append(c);
        if (r.floor_violation) g.append(el('circle', { cx: x(r.risk), cy: y + 16, r: 10, fill: 'none', stroke: 'var(--bad)', 'stroke-width': 2 }));
      }
      g.append(el('text', { x: x(b.risk), y: y + 40, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#475569',
        text: `${predName(b.predictor)} ${fmt(b.risk)}` }));
    }
  });
  if (isNum(clim)) {
    g.append(el('line', { x1: x(clim), x2: x(clim), y1: top - 10, y2: H - 26, stroke: 'var(--clim)', 'stroke-dasharray': '5 4', 'stroke-width': 1.5 }));
    g.append(el('text', { x: x(clim), y: top - 12, 'text-anchor': 'middle', 'font-size': 10.5, fill: '#64748b', text: `per-class marginal ${fmt(clim)}` }));
  }
  if (rep !== null) {
    g.append(el('line', { x1: x(rep), x2: x(rep), y1: top - 4, y2: H - 26, stroke: '#4f46e5', 'stroke-dasharray': '2 3', 'stroke-width': 1.5 }));
    g.append(el('text', { x: x(rep) + 4, y: H - 30, 'font-size': 10.5, fill: '#4f46e5', text: `replicate floor ${fmt(rep)}` }));
  }
  box.append(g);

  const lg = $('decomp-legend');
  lg.replaceChildren(
    leg('var(--floor)', 'floor (hindsight oracle)'), leg('var(--telgap)', 'telemetry gap'),
    leg('var(--modgap)', 'model gaps'), legDash('per-class marginal (η = 0)'),
    ...Object.keys(PRED).filter((p) => (t.rows || []).some((r) => r.predictor === p)).map((p) => leg(predColor(p), predName(p), true)),
  );
}
function seg(x1, x2, y, fill, tip) {
  const r = el('rect', { x: x1, y, width: Math.max(0, x2 - x1), height: 20, rx: 6, fill });
  r.append(el('title', { text: tip }));
  return r;
}
function leg(color, text, dot) { return el('span', {}, [el('i', { class: dot ? 'dot' : '', style: { background: color } }), text]); }
function legDash(text) { return el('span', {}, [el('i', { class: 'dash' }), text]); }

function niceTicks(lo, hi, n) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
  return out;
}
function fmtTick(v) { return Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2); }

/* -------------------------------------------------------------------- ladder table */
function renderLadder() {
  const tbl = $('ladder');
  tbl.replaceChildren();
  const t = targets()[S.target];
  if (!t || !(t.rows || []).length) return;
  const best = bestPerTier(t);
  tbl.append(el('thead', {}, el('tr', {}, ['Predictor', 'Tier', 'Risk', 'Efficiency η', 'Telemetry gap', 'Model gap', 'Floor check']
    .map((h, i) => el('th', { html: h.replace('η', '<span class="greek">η</span>'), style: i >= 2 && i !== 3 && i < 6 ? { textAlign: 'right' } : undefined })))));
  const order = tierOrder();
  const rows = [...t.rows].sort((a, b) => order.indexOf(a.tier) - order.indexOf(b.tier) || a.risk - b.risk);
  const body = el('tbody');
  for (const r of rows) {
    const eta = isNum(r.efficiency) ? Math.max(0, Math.min(1, r.efficiency)) : 0;
    body.append(el('tr', { class: best[r.tier] === r ? 'best' : '' }, [
      el('td', {}, el('span', { class: 'pname' }, [el('i', { style: { background: predColor(r.predictor) } }), predName(r.predictor)])),
      el('td', {}, el('span', { class: 'pill tier', text: r.tier })),
      el('td', { class: 'num', text: fmt(r.risk) }),
      el('td', {}, [el('span', { class: 'etabar' }, el('b', { style: { width: `${eta * 100}%` } })), fmt(r.efficiency, 2)]),
      el('td', { class: 'num', text: fmt(r.telemetry_gap) }),
      el('td', { class: 'num', text: fmt(r.model_gap) }),
      el('td', {}, el('span', { class: `pill ${r.floor_violation ? 'bad' : 'ok'}`, text: r.floor_violation ? 'beats floor' : 'ok' })),
    ]));
  }
  tbl.append(body);
}

/* -------------------------------------------------------------------- trend (live) / per class (report) */
function renderTrend() {
  const box = $('trend');
  box.replaceChildren();
  const card = $('trend-card');
  if (S.report) {
    card.querySelector('h2').textContent = 'Per request class';
    card.querySelector('.sub').textContent = 'Held-out risk of the per-class marginal, the floor and the best predictor, by class.';
    box.append(classTable(targets()[S.target]));
    return;
  }
  card.querySelector('h2').textContent = 'Efficiency over time';
  card.querySelector('.sub').textContent = 'η of the best predictor on each tier over the sliding audit window (0 = per-class marginal, 1 = floor).';
  const pts = S.timeline.filter((p) => p.targets && p.targets[S.target]);
  if (pts.length < 2) { box.append(el('div', { class: 'empty', text: 'The trend appears after a few audit steps.' })); return; }
  const tiers = tierOrder();
  const series = tiers.map((tier) => pts.map((p) => {
    const rows = (p.targets[S.target].rows || []).filter((r) => r.tier === tier && isNum(r.efficiency));
    return [p.t_s, rows.length ? Math.max(...rows.map((r) => r.efficiency)) : null];
  }));
  const vals = series.flat().map((d) => d[1]).filter(isNum);
  const ylo = Math.min(0, ...vals), yhi = Math.max(1, ...vals);
  const W = 820, H = 220, L = 40, R = 16, top = 12, bot = 26;
  const t0 = pts[0].t_s, t1 = pts[pts.length - 1].t_s;
  const x = (t) => L + ((t - t0) / Math.max(1, t1 - t0)) * (W - L - R);
  const y = (v) => top + (1 - (v - ylo) / (yhi - ylo)) * (H - top - bot);
  const g = el('svg', { viewBox: `0 0 ${W} ${H}` });
  for (const v of niceTicks(ylo, yhi, 5)) {
    g.append(el('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: v === 0 || v === 1 ? '#cbd5e1' : '#f1f5f9' }));
    g.append(el('text', { x: L - 6, y: y(v) + 4, 'text-anchor': 'end', 'font-size': 11, fill: '#64748b', text: v.toFixed(1) }));
  }
  g.append(el('text', { x: W - R, y: y(1) - 4, 'text-anchor': 'end', 'font-size': 10.5, fill: '#6366f1', text: 'floor' }));
  for (const tt of niceTicksTime(t0, t1, 6)) {
    g.append(el('text', { x: x(tt), y: H - 8, 'text-anchor': 'middle', 'font-size': 11, fill: '#64748b', text: clockText(tt) }));
  }
  const ends = [];
  series.forEach((s, i) => {
    const d = s.filter((p) => isNum(p[1])).map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join(' ');
    if (!d) return;
    const color = TIER_COLORS[i % TIER_COLORS.length];
    g.append(el('polyline', { points: d, fill: 'none', stroke: color, 'stroke-width': 2.4, 'stroke-linejoin': 'round',
      'stroke-dasharray': i % 2 ? '7 4' : undefined }));
    const last = s.filter((p) => isNum(p[1])).pop();
    g.append(el('circle', { cx: x(last[0]), cy: y(last[1]), r: 3.5, fill: color }));
    ends.push({ y: y(last[1]) - 7, x: x(last[0]) - 6, color, text: tiers[i] });
  });
  ends.sort((a, b) => a.y - b.y);                     // labels of lines that end together are stacked, not drawn over each other
  for (let k = 1; k < ends.length; k++) ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 13);
  for (const e of ends) g.append(el('text', { x: e.x, y: e.y, 'text-anchor': 'end', 'font-size': 11, 'font-weight': 700, fill: e.color, text: e.text }));
  box.append(g);
}
function niceTicksTime(t0, t1, n) {
  const span = Math.max(1, t1 - t0);
  const step = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600].find((s) => span / s <= n) || 3600;
  const out = [];
  for (let v = Math.ceil(t0 / step) * step; v <= t1; v += step) out.push(v);
  return out;
}

function classTable(t) {
  if (!t || !t.by_class) return el('div', { class: 'empty', text: 'No per-class breakdown in this report.' });
  const tbl = el('table', { class: 'classes' });
  tbl.append(el('thead', {}, el('tr', {}, ['Class', 'Requests', 'Marginal', 'Floor', 'Best', 'by', 'η'].map((h) => el('th', { text: h })))));
  const body = el('tbody');
  for (const [cls, e] of Object.entries(t.by_class)) {
    let bk = null, bv = Infinity;
    for (const [k, v] of Object.entries(e.risks || {})) if (isNum(v) && v < bv) { bv = v; bk = k; }
    const eta = isNum(e.floor) && isNum(e.climatology) && e.climatology > e.floor ? (e.climatology - bv) / (e.climatology - e.floor) : null;
    body.append(el('tr', {}, [
      el('td', {}, el('code', { text: cls })), el('td', { text: e.requests }), el('td', { text: fmt(e.climatology) }),
      el('td', { text: fmt(e.floor) }), el('td', { text: fmt(bv) }),
      el('td', { text: bk ? bk.replace('@', ' @ ').replace(/^(\w+)/, (m) => predName(m)) : '–' }), el('td', { text: fmt(eta, 2) }),
    ]));
  }
  tbl.append(body);
  return tbl;
}

/* -------------------------------------------------------------------- live predictions */
function pick(levels, qs, p) {
  let best = 0;
  levels.forEach((lv, i) => { if (Math.abs(lv - p) < Math.abs(levels[best] - p)) best = i; });
  return qs[best];
}

function renderPredictions() {
  const box = $('predictions');
  box.replaceChildren();
  const card = $('pred-card');
  if (S.report) {
    card.querySelector('h2').textContent = 'Report';
    card.querySelector('.sub').textContent = 'What this offline audit covered.';
    const r = S.report;
    const lines = [['Runs', (r.runs || []).join(', ')], ['Evaluation', r.folds], ['Predictors', (r.predictors || []).map(predName).join(', ')],
      ['Quantile levels', (r.quantile_levels || []).length], ['Telemetry per request', Object.entries(r.volume_kb || {}).map(([k, v]) => `${k} ${fmt(v, 2)} kB`).join(' · ')]];
    for (const [k, v] of lines) box.append(el('div', { class: 'pclass' }, [el('div', { class: 'by', text: k }), el('div', { text: String(v ?? '–') })]));
    return;
  }
  card.querySelector('h2').textContent = 'Live predictions';
  card.querySelector('.sub').textContent = 'The behaviour of a request admitted now, per class.';
  const P = (S.live && S.live.predictions) || {};
  const counts = (S.live && S.live.counts) || {};
  const classes = Object.keys(P).sort((a, b) => total(counts[b]) - total(counts[a]));
  if (!classes.length) { box.append(el('div', { class: 'empty', text: 'Predictions appear once the first model is fitted.' })); return; }
  const lat = classes.map((c) => P[c].latency).filter(Boolean);
  const xmax = Math.max(0.1, ...lat.map((l) => pick(l.levels, l.quantiles, 0.95))) * 1.1;
  for (const c of classes) {
    const p = P[c], kids = [el('div', { class: 'head' }, [el('span', { class: 'cls', text: c }),
      el('span', { class: 'by', text: `${total(counts[c]).toLocaleString()} requests` })])];
    if (p.latency) kids.push(el('div', { class: 'row' }, [el('span', { text: 'latency' }), latencyBand(p.latency, xmax)]));
    if (p.mode && p.mode.probabilities) kids.push(el('div', { class: 'row' }, [el('span', { text: 'mode' }), modeBar(p.mode.probabilities)]));
    if (p.outcome && p.outcome.probabilities) {
      const pc = p.outcome.probabilities.True ?? 0;
      kids.push(el('div', { class: 'row' }, [el('span', { text: 'P(correct)' }), el('div', { class: 'pcorrect' }, [
        el('div', { class: 'track' }, el('b', { style: { width: `${pc * 100}%` } })), el('b', { text: `${(pc * 100).toFixed(0)}%` })])]));
    }
    const by = ['latency', 'mode', 'outcome'].filter((k) => p[k]).map((k) => `${k}: ${predName(p[k].predictor)} @ ${p[k].tier}`).join(' · ');
    kids.push(el('div', { class: 'by', style: { marginTop: '6px' }, text: by }));
    box.append(el('div', { class: 'pclass' }, kids));
  }
}
function total(o) { return Object.values(o || {}).reduce((a, b) => a + b, 0); }

function latencyBand(l, xmax) {
  const W = 230, H = 22, L = 2, R = 4, x = (v) => L + (Math.min(v, xmax) / xmax) * (W - L - R);
  const q = (p) => pick(l.levels, l.quantiles, p);
  const g = el('svg', { viewBox: `0 0 ${W} ${H}` });
  g.append(el('rect', { x: L, y: 5, width: W - L - R, height: 12, rx: 6, fill: '#f1f5f9' }));
  g.append(el('rect', { x: x(q(0.05)), y: 5, width: Math.max(2, x(q(0.95)) - x(q(0.05))), height: 12, rx: 6, fill: '#c7d2fe' }));
  g.append(el('rect', { x: x(q(0.25)), y: 5, width: Math.max(2, x(q(0.75)) - x(q(0.25))), height: 12, rx: 4, fill: '#818cf8' }));
  g.append(el('line', { x1: x(q(0.5)), x2: x(q(0.5)), y1: 2, y2: 20, stroke: '#1e1b4b', 'stroke-width': 2.5 }));
  g.append(el('title', { text: `p5 ${q(0.05).toFixed(2)} · p25 ${q(0.25).toFixed(2)} · p50 ${q(0.5).toFixed(2)} · p75 ${q(0.75).toFixed(2)} · p95 ${q(0.95).toFixed(2)} s` }));
  return el('div', {}, [g, el('div', { class: 'by', html: `median <b>${secs(q(0.5))}</b> · 90% within ${secs(q(0.05))}–${secs(q(0.95))}` })]);
}
function secs(v) { return v >= 1 ? `${v.toFixed(2)} s` : `${(v * 1000).toFixed(0)} ms`; }
function modeBar(probs) {
  const bar = el('div', { class: 'modebar' });
  const entries = Object.entries(probs).sort((a, b) => Object.keys(MODES).indexOf(a[0]) - Object.keys(MODES).indexOf(b[0]));
  for (const [m, p] of entries) {
    const b = el('b', { style: { width: `${p * 100}%`, background: MODES[m] || '#64748b' } });
    b.title = `${m} ${(p * 100).toFixed(1)}%`;
    bar.append(b);
  }
  const top = entries.reduce((a, b) => (b[1] > a[1] ? b : a), ['', 0]);
  return el('div', {}, [bar, el('div', { class: 'by', text: `${top[0]} ${(top[1] * 100).toFixed(0)}%` })]);
}

/* -------------------------------------------------------------------- yield */
function renderYield() {
  const box = $('yield');
  box.replaceChildren();
  const t = targets()[S.target];
  const y = (t && t.information_yield) || {};
  const tiers = tierOrder().filter((k) => k in y);
  $('yield-sub').textContent = `${S.target === 'latency' ? 'CRPS (s)' : 'Bits'} removed per extra kB per request, tier over the tier before it.`;
  if (!tiers.length) { box.append(el('div', { class: 'empty', text: 'Needs at least two tiers with fitted predictors.' })); return; }
  const vals = tiers.map((k) => y[k]);
  const vmax = Math.max(1e-9, ...vals.map((v) => Math.abs(v)));
  const W = 360, rowH = 38, L = 44, R = 70, H = tiers.length * rowH + 10;
  const zero = L + (Math.min(...vals) < 0 ? (W - L - R) / 2 : 0);
  const scale = (Math.min(...vals) < 0 ? (W - L - R) / 2 : W - L - R) / vmax;
  const g = el('svg', { viewBox: `0 0 ${W} ${H}` });
  tiers.forEach((k, i) => {
    const v = y[k], yy = 8 + i * rowH, w = Math.abs(v) * scale;
    g.append(el('text', { x: L - 10, y: yy + 17, 'text-anchor': 'end', 'font-size': 13, 'font-weight': 700, fill: '#334155', text: k }));
    g.append(el('rect', { x: v >= 0 ? zero : zero - w, y: yy + 4, width: Math.max(2, w), height: 18, rx: 5,
      fill: v >= 0 ? '#14b8a6' : '#cbd5e1' }));
    g.append(el('text', { x: (v >= 0 ? zero + w : zero) + 6, y: yy + 17, 'font-size': 11.5, fill: '#0f172a', 'font-weight': 600, text: fmt(v, 3) }));
  });
  box.append(g);
}

/* -------------------------------------------------------------------- traffic */
function renderTraffic() {
  const box = $('traffic');
  box.replaceChildren();
  if (S.report) {
    $('traffic-title').textContent = 'Replicate floor estimate';
    $('traffic-sub').textContent = 'Identical probe requests scored against each other, next to the exact floor of the hindsight oracle.';
    const rows = Object.entries(targets()).map(([k, t]) => [TARGETS[k] ? TARGETS[k][0] : k, t.floor, t.replicate_floor]);
    const tbl = el('table', { class: 'classes' });
    tbl.append(el('thead', {}, el('tr', {}, ['Target', 'Exact floor', 'Replicate floor', 'Probe requests', 'Groups'].map((h) => el('th', { text: h })))));
    tbl.append(el('tbody', {}, rows.map(([k, f, r]) => el('tr', {}, [el('td', { text: k }), el('td', { text: fmt(f) }),
      el('td', { text: fmt(r && r.value) }), el('td', { text: (r && r.requests) ?? '–' }), el('td', { text: (r && r.groups) ?? '–' })]))));
    box.append(tbl);
    return;
  }
  $('traffic-title').textContent = 'Traffic by mode';
  $('traffic-sub').textContent = 'Requests whose behaviour was extracted, per class and mode.';
  const counts = (S.live && S.live.counts) || {};
  const classes = Object.keys(counts).sort((a, b) => total(counts[b]) - total(counts[a]));
  if (!classes.length) { box.append(el('div', { class: 'empty', text: 'No requests yet.' })); return; }
  const grid = el('div', { class: 'traffic' });
  for (const c of classes) {
    const n = total(counts[c]);
    const probs = Object.fromEntries(Object.entries(counts[c]).map(([m, k]) => [m, k / n]));
    const parts = Object.entries(counts[c]).map(([m, k]) => `${m} ${k}`).join(' · ');
    grid.append(el('div', { class: 't' }, [el('div', { class: 'h' }, [el('code', { text: c }), el('span', { text: n.toLocaleString() })]),
      modeBar(probs), el('div', { class: 'by', text: parts })]));
  }
  box.append(grid);
  box.append(el('div', { class: 'legend', style: { marginTop: '10px' } }, Object.entries(MODES).map(([m, c]) => leg(c, m))));
}

/* -------------------------------------------------------------------- footer */
function renderFooter() {
  const f = $('footer');
  f.replaceChildren();
  const i = S.info;
  if (!i) return;
  const item = (k, v) => el('span', {}, [el('b', { text: k + ' ' }), String(v)]);
  f.append(item('Tiers', (i.tiers || []).join(' → ')), item('Window', `${i.window_s} s`),
    item('Noise declared', i.noise_declared ? 'yes (exact floor)' : 'no (replicate floor only)'),
    item('Failure mode', i.failure_mode || '–'));
  if (i.breaker) f.append(item('Breaker', `count-based W=${i.breaker.window_size}, ${i.breaker.failure_rate_threshold}%, open ${i.breaker.open_duration_s} s`));
  if (i.live) f.append(item('Refit', `every ${i.live.refit_every_s} s on ${Math.round(i.live.history_s / 60)} min`),
    item('Predictors', (i.live.predictors || []).map(predName).join(', ')));
}

/* -------------------------------------------------------------------- loop */
function renderAll() {
  renderHeader(); renderKpis(); renderTargetTabs(); renderDecomposition(); renderLadder();
  renderTrend(); renderPredictions(); renderYield(); renderTraffic(); renderFooter();
}

// Relative to the page, so the dashboard also works behind a path prefix (a console's /pronoia/ proxy).
const API_BASE = new URL('../', location.href);
async function getJSON(path) {
  const r = await fetch(new URL(path.replace(/^\//, ''), API_BASE), { cache: 'no-store' });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

async function poll() {
  if (S.report) return;
  try {
    if (!S.info || Math.random() < 0.1) S.info = await getJSON('/v1/info');
    S.live = await getJSON('/v1/audit/live');
    const fresh = await getJSON('/v1/audit/timeline' + (S.lastT !== null ? `?since=${S.lastT}` : ''));
    if (fresh.length) { S.timeline.push(...fresh); S.lastT = fresh[fresh.length - 1].t_s; }
    if (S.timeline.length > 2000) S.timeline = S.timeline.slice(-2000);
    S.up = true;
  } catch (e) {
    S.up = false;
  }
  renderAll();
}

function loadReport(obj) {
  if (!obj || !obj.targets) { alert('Not a Pronoia audit report (no "targets").'); return; }
  S.report = obj;
  renderAll();
}

$('report-file').addEventListener('change', (ev) => {
  const file = ev.target.files && ev.target.files[0];
  if (!file) return;
  file.text().then((t) => loadReport(JSON.parse(t)));
});
$('back-live').addEventListener('click', () => { S.report = null; $('report-file').value = ''; poll(); });

const qp = new URLSearchParams(location.search);
if (qp.get('target')) S.target = qp.get('target');
if (qp.get('report')) {
  getJSON(qp.get('report')).then(loadReport).catch(() => poll());
  getJSON('/v1/info').then((i) => { S.info = i; renderAll(); }).catch(() => {});
} else {
  poll();
}
setInterval(poll, 2000);
