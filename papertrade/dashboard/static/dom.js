// DOM helpers. Data is only ever inserted as text (textContent / text nodes), never as
// HTML: headlines, LLM replies and error messages are untrusted.

const SVG_NS = 'http://www.w3.org/2000/svg';

function append(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

/** Create an HTML element. attrs: class, text, on<event>, dataset, or plain attributes. */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key === 'text') el.textContent = value;
    else if (key === 'dataset') Object.assign(el.dataset, value);
    else if (key.startsWith('on') && typeof value === 'function') el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? '' : String(value));
  }
  return append(el, children);
}

/** Create an SVG element. */
export function s(tag, attrs = {}, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    el.setAttribute(key, String(value));
  }
  return append(el, children);
}

/** Text with `backtick` spans rendered as <code>, built from text nodes only. */
export function withCode(text) {
  const parts = String(text ?? '').split('`');
  return parts.map((part, i) => (i % 2 === 1 ? h('code', { text: part }) : part)).filter((p) => p !== '');
}

const SHAPES = {
  ok: () => [s('circle', { cx: 8, cy: 8, r: 7.5, class: 'shape' }), s('path', { d: 'M4.6 8.3l2.2 2.2 4.6-4.8', class: 'glyph' })],
  warning: () => [
    s('path', { d: 'M8 1.2 15.2 14H.8z', class: 'shape' }),
    s('path', { d: 'M8 5.8v3.8', class: 'glyph' }),
    s('circle', { cx: 8, cy: 11.7, r: 0.9, class: 'glyph-dot' }),
  ],
  critical: () => [
    s('path', { d: 'M5 .8h6L15.2 5v6L11 15.2H5L.8 11V5z', class: 'shape' }),
    s('path', { d: 'M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8', class: 'glyph' }),
  ],
  info: () => [
    s('circle', { cx: 8, cy: 8, r: 7.5, class: 'shape' }),
    s('path', { d: 'M8 7.2v4.4', class: 'glyph' }),
    s('circle', { cx: 8, cy: 4.9, r: 0.9, class: 'glyph-dot' }),
  ],
  pending: () => [s('circle', { cx: 8, cy: 8, r: 6.8, class: 'shape' }), s('path', { d: 'M8 4.4V8l2.4 1.6', class: 'glyph' })],
};
const ALIASES = { done: 'ok', skipped: 'warning', missing: 'critical', upcoming: 'pending', due: 'pending' };

/** A status icon. It always sits next to a text label; the label is also its accessible name. */
export function icon(status, label) {
  const kind = ALIASES[status] || status;
  const build = SHAPES[kind] || SHAPES.info;
  return s(
    'svg',
    { viewBox: '0 0 16 16', width: 16, height: 16, class: `icon icon-${kind}`, role: 'img', 'aria-label': label || kind },
    ...build(),
  );
}

export function plural(n, word, many) {
  return `${n} ${n === 1 ? word : many || `${word}s`}`;
}
