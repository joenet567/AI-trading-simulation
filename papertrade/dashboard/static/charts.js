// Charts drawn as plain SVG / HTML. No chart library and nothing loaded from the network.
// Marks: 2px lines, 8px end dots with a 2px surface ring, hairline solid grid, bars at most
// 16px thick with a 4px rounded end. Colours come from CSS classes (k1..k8 = series slots).

import { h, s } from './dom.js';
import { dayLabel, dayShort } from './format.js';

// ---------------------------------------------------------------- tooltip

const tipEl = () => document.getElementById('tooltip');

export function showTip(children, clientX, clientY) {
  const el = tipEl();
  el.replaceChildren(...children);
  el.hidden = false;
  const pad = 14;
  const { offsetWidth: w, offsetHeight: hgt } = el;
  let left = clientX + pad;
  let top = clientY + pad;
  if (left + w > window.innerWidth - 8) left = clientX - w - pad;
  if (top + hgt > window.innerHeight - 8) top = clientY - hgt - pad;
  el.style.left = `${Math.max(8, left)}px`;
  el.style.top = `${Math.max(8, top)}px`;
}

export function hideTip() {
  tipEl().hidden = true;
}

/** One tooltip row: the value leads, the series name follows, keyed by a short line. */
export function tipRow(value, label, keyClass, kind = 'line') {
  return h('div', { class: 'tip-row' }, h('strong', { text: value }), h('span', { class: `tip-key ${kind} ${keyClass}` }), h('span', { text: label }));
}

// ---------------------------------------------------------------- scales

function niceStep(span, count) {
  const raw = span / Math.max(count, 1);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / magnitude;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return step * magnitude;
}

export function niceTicks(lo, hi, count) {
  const step = niceStep(hi - lo, count);
  const ticks = [];
  let v = Math.floor(lo / step + 1e-9) * step;
  while (ticks.length < 24) {
    ticks.push(Math.round(v / step) * step);
    if (v >= hi - 1e-12) break;
    v += step;
  }
  return ticks;
}

function segments(points) {
  // points: [x, y] or null; returns arrays of consecutive non-null points
  const out = [];
  let current = [];
  for (const p of points) {
    if (p) current.push(p);
    else if (current.length) {
      out.push(current);
      current = [];
    }
  }
  if (current.length) out.push(current);
  return out;
}

const pathOf = (pts) => pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join('');

// ---------------------------------------------------------------- line chart

/**
 * cfg: {
 *   dates: ['2026-11-02', ...],
 *   series: [{ key, label, slot, values: [number|null] }],
 *   band: { min, q1, median, q3, max: [number|null], label } | null,
 *   hidden: Set of keys ('random' hides the band),
 *   yFormat: (v) => string, height, label (accessible name),
 *   refLines: [{ y, label }], areaToZero: bool, endLabels: bool, emptyText,
 *   zeroBaseline: bool (default true; false fits the y-axis to the data only),
 *   markers: [{ i, y, kind: 'buy'|'sell', slot: number|null, tip: Node[] }]  (slot null = band grey)
 * }
 */
export function lineChart(root, cfg) {
  const { dates, series, band = null, hidden = new Set(), yFormat, height = 300, refLines = [], areaToZero = false, zeroBaseline = true, markers = [] } = cfg;
  const tickFormat = cfg.tickFormat || yFormat;
  root.replaceChildren();
  if (!dates.length) {
    root.append(h('p', { class: 'empty', text: cfg.emptyText || 'Nothing to show in this range yet.' }));
    return;
  }
  const width = Math.max(root.clientWidth || 640, 280);
  const n = dates.length;
  const visible = series.filter((x) => !hidden.has(x.key));
  const showBand = Boolean(band) && !hidden.has('random') && band.min.some((v) => v !== null);
  const lastIndex = (vals) => {
    for (let i = vals.length - 1; i >= 0; i -= 1) if (vals[i] !== null && vals[i] !== undefined) return i;
    return -1;
  };

  // Direct end labels only when they are few and do not collide; otherwise the legend carries identity.
  let ends = [];
  const wantLabels = cfg.endLabels !== false && width >= 560 && visible.length > 0 && visible.length <= 4;
  const m = { top: 14, right: wantLabels ? 136 : 18, bottom: 30, left: 60 };
  const pw = width - m.left - m.right;
  const ph = height - m.top - m.bottom;

  const all = zeroBaseline ? [0] : [];
  for (const x of visible) for (const v of x.values) if (v !== null && v !== undefined) all.push(v);
  if (showBand) for (const k of ['min', 'max']) for (const v of band[k]) if (v !== null) all.push(v);
  for (const r of refLines) all.push(r.y);
  for (const k of markers) all.push(k.y);
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (hi - lo < 1e-6) {
    hi += 0.005;
    lo -= 0.005;
  }
  const ticks = niceTicks(lo, hi, Math.max(3, Math.min(6, Math.floor(ph / 55))));
  lo = Math.min(lo, ticks[0]);
  hi = Math.max(hi, ticks[ticks.length - 1]);
  const X = (i) => m.left + (n === 1 ? pw / 2 : (i * pw) / (n - 1));
  const Y = (v) => m.top + ph - ((v - lo) / (hi - lo)) * ph;

  const svg = s('svg', { width, height, viewBox: `0 0 ${width} ${height}`, class: 'chart-svg', role: 'img', tabindex: 0, 'aria-label': cfg.label || 'Chart' });

  const grid = s('g');
  for (const t of ticks) {
    const zero = Math.abs(t) < 1e-12;
    grid.append(s('line', { x1: m.left, x2: m.left + pw, y1: Y(t), y2: Y(t), class: zero ? 'zero' : 'gridline' }));
    grid.append(s('text', { x: m.left - 10, y: Y(t), class: 'tick', 'text-anchor': 'end', 'dominant-baseline': 'middle' }, tickFormat(t)));
  }
  // Label evenly from the newest session backwards, so the latest date is always labelled.
  const every = Math.max(1, Math.ceil(n / Math.max(2, Math.floor(pw / 78))));
  for (let i = n - 1; i >= 0; i -= every) {
    const anchor = n === 1 ? 'middle' : i === n - 1 ? 'end' : i < every / 2 ? 'start' : 'middle';
    grid.append(s('text', { x: X(i), y: m.top + ph + 20, class: 'tick', 'text-anchor': anchor }, dayShort(dates[i])));
  }
  svg.append(grid);

  for (const r of refLines) {
    svg.append(s('line', { x1: m.left, x2: m.left + pw, y1: Y(r.y), y2: Y(r.y), class: 'ref' }));
    svg.append(s('text', { x: m.left + 6, y: Y(r.y) - 6, class: 'ref-label' }, r.label));
  }

  if (showBand) {
    const area = (upper, lower, cls) => {
      const pts = upper.map((u, i) => (u !== null && lower[i] !== null ? i : null));
      for (const seg of segments(pts.map((i) => (i === null ? null : [i, 0])))) {
        const idx = seg.map(([i]) => i);
        const top = idx.map((i) => [X(i), Y(upper[i])]);
        const bottom = idx.reverse().map((i) => [X(i), Y(lower[i])]);
        svg.append(s('path', { d: `${pathOf(top)}${pathOf(bottom).replace('M', 'L')}Z`, class: cls }));
      }
    };
    area(band.max, band.min, 'band-range');
    area(band.q3, band.q1, 'band-middle');
    for (const seg of segments(band.median.map((v, i) => (v === null ? null : [X(i), Y(v)])))) {
      svg.append(s('path', { d: pathOf(seg), class: 'band-median' }));
    }
  }

  for (const x of visible) {
    const cls = `k${x.slot || 0}`;
    const pts = x.values.map((v, i) => (v === null || v === undefined ? null : [X(i), Y(v)]));
    if (areaToZero) {
      for (const seg of segments(pts)) {
        const d = `${pathOf(seg)}L${seg[seg.length - 1][0].toFixed(1)},${Y(0).toFixed(1)}L${seg[0][0].toFixed(1)},${Y(0).toFixed(1)}Z`;
        svg.append(s('path', { d, class: `area ${cls}` }));
      }
    }
    for (const seg of segments(pts)) svg.append(s('path', { d: pathOf(seg), class: `line ${cls}` }));
    const li = lastIndex(x.values);
    if (li >= 0) {
      svg.append(s('circle', { cx: X(li), cy: Y(x.values[li]), r: 4, class: `dot ${cls}` }));
      ends.push({ x, y: Y(x.values[li]), i: li, v: x.values[li] });
    }
  }

  if (wantLabels) {
    ends.sort((a, b) => a.y - b.y);
    const collide = ends.some((e, i) => i > 0 && e.y - ends[i - 1].y < 15);
    if (!collide) {
      for (const e of ends) {
        const name = e.x.label.length > 16 ? `${e.x.label.slice(0, 15)}…` : e.x.label;
        svg.append(s('text', { x: X(e.i) + 9, y: e.y, class: 'end-label', 'dominant-baseline': 'middle' }, `${name} ${yFormat(e.v)}`));
      }
    }
  }

  // Hover / keyboard layer: the crosshair snaps to the nearest session.
  const cross = s('line', { y1: m.top, y2: m.top + ph, class: 'crosshair', visibility: 'hidden' });
  const hoverDots = s('g');
  const overlay = s('rect', { x: m.left, y: m.top, width: pw, height: ph, class: 'overlay' });
  svg.append(cross, hoverDots, overlay);

  // Buy / sell markers sit above the hover layer so they can show their own tooltip.
  // Named markers that share a session and side would sit on one point, so they fan out sideways around the
  // session (never more than the gap to the next session; stacked when that leaves under 3px per step).
  // Random agents stay on the session, drawn first so they end up underneath.
  const groups = new Map();
  for (const k of markers) {
    if (k.slot === null) continue;
    const key = `${k.i}|${k.kind}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(k);
  }
  const gap = n > 1 ? pw / (n - 1) : pw;
  const offsets = new Map();
  for (const group of groups.values()) {
    let step = 7;
    if (group.length > 1) {
      step = Math.min(step, (1.0 * gap) / (group.length - 1));
      if (step < 3) step = 0;
    }
    group.forEach((k, j) => offsets.set(k, (j - (group.length - 1) / 2) * step));
  }
  for (const k of [...markers.filter((q) => q.slot === null), ...markers.filter((q) => q.slot !== null)]) {
    const x = X(k.i) + (offsets.get(k) || 0);
    const y = Y(k.y);
    const d = k.kind === 'buy' ? `M${x},${y - 5}L${x + 4.5},${y + 3.5}L${x - 4.5},${y + 3.5}Z` : `M${x},${y + 5}L${x + 4.5},${y - 3.5}L${x - 4.5},${y - 3.5}Z`;
    const mark = s('path', { d, class: `marker ${k.slot === null ? 'band' : `k${k.slot}`}` });
    mark.addEventListener('pointermove', (e) => showTip(k.tip, e.clientX, e.clientY));
    mark.addEventListener('pointerleave', hideTip);
    svg.append(mark);
  }
  let current = -1;

  const show = (i, clientX, clientY) => {
    current = i;
    cross.setAttribute('x1', X(i));
    cross.setAttribute('x2', X(i));
    cross.setAttribute('visibility', 'visible');
    hoverDots.replaceChildren();
    const rows = [];
    for (const x of visible) {
      const v = x.values[i];
      if (v === null || v === undefined) continue;
      hoverDots.append(s('circle', { cx: X(i), cy: Y(v), r: 4, class: `dot k${x.slot || 0}` }));
      rows.push(tipRow(yFormat(v), x.label, `k${x.slot || 0}`));
    }
    if (showBand && band.median[i] !== null) {
      rows.push(tipRow(yFormat(band.median[i]), `${band.label || 'Random agents'}, median`, 'band', 'swatch'));
      rows.push(h('div', { class: 'tip-note', text: `Random agents ranged from ${yFormat(band.min[i])} to ${yFormat(band.max[i])}` }));
    }
    const box = svg.getBoundingClientRect();
    showTip([h('div', { class: 'tip-title', text: dayLabel(dates[i]) }), ...rows], clientX ?? box.left + X(i), clientY ?? box.top + m.top + 24);
  };
  const hide = () => {
    current = -1;
    cross.setAttribute('visibility', 'hidden');
    hoverDots.replaceChildren();
    hideTip();
  };
  const indexAt = (clientX) => {
    const box = svg.getBoundingClientRect();
    const raw = n === 1 ? 0 : Math.round(((clientX - box.left - m.left) / pw) * (n - 1));
    return Math.max(0, Math.min(n - 1, raw));
  };
  overlay.addEventListener('pointermove', (e) => show(indexAt(e.clientX), e.clientX, e.clientY));
  overlay.addEventListener('pointerdown', (e) => show(indexAt(e.clientX), e.clientX, e.clientY));
  overlay.addEventListener('pointerleave', hide);
  svg.addEventListener('focus', () => show(n - 1));
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', (e) => {
    const moves = { ArrowLeft: -1, ArrowRight: 1 };
    if (e.key in moves) show(Math.max(0, Math.min(n - 1, (current < 0 ? n - 1 : current) + moves[e.key])));
    else if (e.key === 'Home') show(0);
    else if (e.key === 'End') show(n - 1);
    else if (e.key === 'Escape') hide();
    else return;
    e.preventDefault();
  });
  root.append(svg);
}

// ---------------------------------------------------------------- holdings bars

/** rows: [{ symbol, weight, value, qty, price }], sorted. cap: per-ticker limit (0-1) or null. */
export function holdingsChart(root, rows, { cap = null, slot = 0, format, money }) {
  root.replaceChildren();
  if (!rows.length) {
    root.append(h('p', { class: 'empty', text: 'No positions: everything is in cash.' }));
    return;
  }
  const max = Math.max(...rows.map((r) => r.weight || 0), cap && cap < 1 ? cap * 1.1 : 0, 0.05);
  const scale = (v) => `${Math.min(100, (v / max) * 100).toFixed(2)}%`;
  const list = h('div', { class: 'hbars', role: 'list' });
  for (const r of rows) {
    const bar = h('div', { class: `hbar k${slot || 0}` });
    bar.style.width = scale(r.weight || 0);
    const track = h('div', { class: 'hbar-track' }, bar);
    if (cap && cap < 1) {
      const line = h('div', { class: 'hbar-cap' });
      line.style.left = scale(cap);
      track.append(line);
    }
    const row = h(
      'div',
      { class: 'hbar-row', role: 'listitem', tabindex: 0, 'aria-label': `${r.symbol} ${format(r.weight)}` },
      h('span', { class: 'hbar-label', text: r.symbol }),
      track,
      h('span', { class: 'hbar-value', text: format(r.weight) }),
    );
    const tip = (x, y) =>
      showTip(
        [
          h('div', { class: 'tip-title', text: r.symbol }),
          tipRow(format(r.weight), 'of equity', `k${slot || 0}`, 'swatch'),
          h('div', { class: 'tip-note', text: `${money(r.value)}: ${(r.qty ?? 0).toFixed(4)} shares at ${money(r.price, true)}` }),
        ],
        x,
        y,
      );
    row.addEventListener('pointermove', (e) => tip(e.clientX, e.clientY));
    row.addEventListener('pointerleave', hideTip);
    row.addEventListener('focus', () => {
      const b = row.getBoundingClientRect();
      tip(b.right - 120, b.bottom);
    });
    row.addEventListener('blur', hideTip);
    list.append(row);
  }
  root.append(list);
}
