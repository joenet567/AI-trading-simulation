// Paper trading monitor. Reads the dashboard's JSON endpoints and renders every section.
// All data is inserted as text. Nothing here can change the experiment.

import { h, icon, plural, withCode } from './dom.js';
import * as f from './format.js';
import { hideTip, holdingsChart, lineChart, tipRow } from './charts.js';

const $ = (id) => document.getElementById(id);

const store = {
  get(key, fallback) {
    try {
      const raw = localStorage.getItem(`papertrade.${key}`);
      return raw === null ? fallback : JSON.parse(raw);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`papertrade.${key}`, JSON.stringify(value));
    } catch {
      /* storage unavailable: the setting just isn't remembered */
    }
  },
};

const state = {
  range: store.get('range', '20'),
  strategy: store.get('strategy', null),
  hidden: new Set(store.get('hidden', [])),
  stock: store.get('stock', null),
  stockHidden: new Set(['random']),
  decisionFilter: store.get('decisionFilter', ''),
  problemsOnly: store.get('problemsOnly', false),
  errorKind: '',
  decisionLimit: 50,
  sort: store.get('sort', { key: null, dir: -1 }),
  randomOpen: false,
  overview: null,
  slots: new Map(),
  last: {},
  loading: false,
  lastRefresh: 0,
};

// ---------------------------------------------------------------- vocabulary

const TYPE_LABEL = {
  buy_hold: 'benchmark',
  equal_weight: 'baseline',
  momentum: 'baseline',
  random: 'random agent',
  llm_trader: 'LLM, returns weights',
  llm_analyst: 'LLM, returns scores',
};
const STOCK_ROWS = 200;
const isLLM = (type) => type === 'llm_trader' || type === 'llm_analyst';

const RULES = {
  kill_switch: ['kill switch', 'Kill switch: drawdown reached the limit, so the strategy moved to cash and was halted.'],
  halted: ['halted', 'Halted: the strategy stays in cash until reset-killswitch is run.'],
  stale_data: ['stale data', 'Stale data: market data was out of date, so every position was held.'],
  unknown_symbol: ['unknown ticker', 'A ticker outside the universe was set to zero.'],
  negative_weight: ['negative weight', 'A negative weight was set to zero (long-only).'],
  max_weight: ['per-ticker cap', 'A position was cut to the per-ticker cap.'],
  gross_exposure: ['gross exposure', 'All positions were scaled down to the gross-exposure cap.'],
  min_trade: ['small trade skipped', 'A trade smaller than the minimum trade size was skipped.'],
  turnover_cap: ['turnover cap', 'All trades were scaled down to the daily turnover cap.'],
  cash_limit: ['cash limit', 'Buys were scaled down to the cash available.'],
};
const ruleShort = (rule) => (RULES[rule] ? RULES[rule][0] : rule);
const ruleLong = (rule) => (RULES[rule] ? RULES[rule][1] : rule);

const CHECK_WORD = { ok: 'OK', info: 'Note', warning: 'Attention', critical: 'Problem' };
const JOB_NAME = { decide: 'Decide', settle: 'Settle', mark: 'Mark' };

// ---------------------------------------------------------------- API

class ApiError extends Error {
  constructor(message, hint, status) {
    super(message);
    this.hint = hint;
    this.status = status;
  }
}

async function api(name, params = {}) {
  const url = new URL(`/api/${name}`, window.location.origin);
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== '') url.searchParams.set(key, value);
  }
  let response;
  try {
    response = await fetch(url, { headers: { Accept: 'application/json' }, cache: 'no-store' });
  } catch {
    throw new ApiError('The dashboard server is not responding.', 'Check that `python -m papertrade dashboard` is still running.', 0);
  }
  let body = null;
  try {
    body = await response.json();
  } catch {
    /* not JSON */
  }
  if (!response.ok) throw new ApiError(body?.error || `The server answered ${response.status}.`, body?.hint, response.status);
  return body;
}

function errorBox(error) {
  return h(
    'div',
    { class: 'error-box', role: 'alert' },
    h('p', { class: 'status' }, icon('critical', 'Problem'), ' ', error.message || String(error)),
    error.hint ? h('p', { class: 'secondary' }, withCode(error.hint)) : null,
  );
}

const empty = (text) => h('p', { class: 'empty' }, withCode(text));

function rangeParams() {
  const dates = state.overview?.equity_dates || [];
  if (!dates.length) return {};
  if (state.range === 'all') return { start: dates[0] };
  return { start: dates[Math.max(0, dates.length - Number(state.range))] };
}

// ---------------------------------------------------------------- theme

function currentTheme() {
  return document.documentElement.dataset.theme || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
}

function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
  $('theme').textContent = currentTheme() === 'dark' ? 'Light theme' : 'Dark theme';
}

// ---------------------------------------------------------------- refresh

async function settle(promise) {
  try {
    return { ok: true, value: await promise };
  } catch (error) {
    return { ok: false, error };
  }
}

async function refresh() {
  if (state.loading) return;
  state.loading = true;
  document.body.classList.add('is-loading');
  try {
    let overview;
    try {
      overview = await api('overview');
    } catch (error) {
      renderUnavailable(error);
      return;
    }
    state.overview = overview;
    state.slots = new Map(overview.strategies.map((x) => [x.name, x.slot || 0]));
    renderHeader(overview);
    renderRun(overview);
    fillStrategySelects(overview);
    fillStockSelect(overview);
    updateRangeControls();

    const range = rangeParams();
    const strategy = selectedStrategy(overview);
    const [metrics, equity, data, decisions, llm, risk, errors, jobs, detail, stock] = await Promise.all([
      settle(api('metrics', range)),
      settle(api('equity', range)),
      settle(api('data')),
      settle(api('decisions', decisionParams(range))),
      settle(api('llm', range)),
      settle(api('risk', range)),
      settle(api('errors', { ...range, kind: state.errorKind })),
      settle(api('jobs', range)),
      strategy ? settle(api('strategy', { name: strategy, ...range })) : Promise.resolve(null),
      state.stock ? settle(api('stock', { ...range, symbol: state.stock })) : Promise.resolve(null),
    ]);
    guard($('verdict'), metrics.ok && equity.ok ? null : metrics.error || equity.error, () => renderPerformance(metrics.value, equity.value));
    guard($('market-body'), data.ok ? null : data.error, () => renderData(data.value));
    guard($('decisions-body'), decisions.ok ? null : decisions.error, () => renderDecisionList(decisions.value));
    guard($('llm-body'), llm.ok ? null : llm.error, () => renderLLM(llm.value));
    guard($('risk-body'), risk.ok ? null : risk.error, () => renderRisk(risk.value));
    guard($('errors-body'), errors.ok ? null : errors.error, () => renderErrors(errors.value));
    guard($('jobs-body'), jobs.ok ? null : jobs.error, () => renderJobs(jobs.value));
    if (detail) guard($('strategy-body'), detail.ok ? null : detail.error, () => renderStrategy(detail.value));
    else $('strategy-body').replaceChildren(empty('No strategy has an account yet. Accounts are created by the first decide.'));
    if (stock) {
      if (!stock.ok) for (const id of ['stock-legend', 'stock-trades']) $(id).replaceChildren();
      guard($('stock-chart'), stock.ok ? null : stock.error, () => renderStock(stock.value));
    }
  } finally {
    state.loading = false;
    state.lastRefresh = Date.now();
    document.body.classList.remove('is-loading');
    $('updated').textContent = `Updated ${f.clockSec(new Date().toISOString(), f.LOCAL_TZ)} your time`;
  }
}

function guard(root, error, render) {
  if (error) {
    root.replaceChildren(errorBox(error));
    return;
  }
  try {
    render();
  } catch (exc) {
    console.error(exc);
    root.replaceChildren(errorBox(new ApiError(`This section could not be drawn: ${exc.message}`)));
  }
}

function renderUnavailable(error) {
  $('subtitle').textContent = 'Waiting for the database.';
  $('run-date').replaceChildren(errorBox(error));
  for (const id of ['steps', 'checks']) $(id).replaceChildren();
  for (const id of ['next', 'checks-summary']) $(id).textContent = '';
  for (const id of ['verdict', 'verdict-note']) $(id).textContent = '';
  for (const id of ['equity-chart', 'legend', 'leaderboard', 'strategy-body', 'stock-legend', 'stock-chart', 'stock-trades', 'decisions-body', 'llm-body', 'risk-body', 'errors-body', 'jobs-body']) {
    $(id).replaceChildren();
  }
  $('verdict').textContent = 'Nothing to show until the database is available. This page checks again every minute.';
}

// ---------------------------------------------------------------- header and latest run

function renderHeader(ov) {
  $('title').textContent = ov.experiment;
  document.title = `${ov.experiment}: paper trading monitor`;
  const parts = [`Simulated money only. Read-only view of ${ov.db.path}.`];
  if (!f.sameAsNewYork(ov.now)) parts.push(`Market times are New York time; "your time" is ${f.LOCAL_TZ}.`);
  $('subtitle').textContent = parts.join(' ');
  const banner = $('banner');
  if (ov.mode === 'dry_run') {
    banner.replaceChildren(
      icon('warning', 'Attention'),
      h(
        'span',
        {},
        h('strong', { text: 'This is a dry-run database. ' }),
        'It replays recent history to test the plumbing. The numbers below are not an evaluation of any strategy: the period is short and an LLM may have seen it in training.',
      ),
    );
    banner.hidden = false;
  } else {
    banner.hidden = true;
  }
}

function stepStatus(cell) {
  switch (cell.status) {
    case 'done':
      return `Done at ${f.clockSec(cell.ran_at)} New York`;
    case 'skipped':
      return `Ran, but did nothing: ${cell.reason || cell.summary || 'no reason given'}`;
    case 'upcoming':
      return 'Not due yet';
    case 'due':
      return 'Due now';
    default:
      return 'Did not run';
  }
}

function stepCounts(cell) {
  const c = cell.counts || {};
  if (cell.status !== 'done') return '';
  if (cell.job === 'decide') {
    if (!c.decided && c.already_decided) return `${c.already_decided} strategies had already decided`;
    const parts = [`${c.decided ?? 0} decided`, plural(c.orders ?? 0, 'order'), `${c.altered_by_risk ?? 0} changed by the risk engine`];
    if (c.failed) parts.push(`${c.failed} failed`);
    return parts.join(', ');
  }
  if (cell.job === 'settle') return `${c.filled ?? 0} filled, ${c.still_queued ?? 0} waiting, ${c.expired ?? 0} expired`;
  const parts = [`${plural(c.marked ?? 0, 'account')} valued`];
  if (c.filled) parts.push(`${c.filled} late fills`);
  if (c.expired) parts.push(`${plural(c.expired, 'order')} expired`);
  return parts.join(', ');
}

function renderRun(ov) {
  const latest = ov.latest_session;
  $('run-date').replaceChildren(latest ? `Session of ${f.dayLong(latest.date)}` : 'No session has started yet.');
  $('steps').replaceChildren(
    ...(latest ? latest.jobs : []).map((cell) =>
      h(
        'li',
        { class: `step is-${cell.status}` },
        h('div', { class: 'step-head' }, icon(cell.status, stepStatus(cell)), h('span', { text: JOB_NAME[cell.job] })),
        h('div', { class: 'step-when', text: `Scheduled ${f.bothTimes(cell.due)}` }),
        h('div', { class: 'step-status', text: stepStatus(cell) }),
        h('div', { class: 'step-counts', text: stepCounts(cell) }),
      ),
    ),
  );
  if (ov.mode === 'dry_run') {
    $('next').textContent = 'Dry runs are not scheduled.';
  } else if (ov.next_job) {
    const n = ov.next_job;
    $('next').textContent = `Next: ${n.job} for ${f.dayLabel(n.trading_date)} at ${f.bothTimes(n.at)}, ${f.relative(ov.now, n.at)}.`;
  } else {
    $('next').textContent = 'The calendar has no upcoming session. The next ingest or decide refreshes it.';
  }
  renderChecks(ov.checks);
}

function renderChecks(checks) {
  const attention = checks.filter((c) => c.status === 'warning' || c.status === 'critical');
  const worst = attention.some((c) => c.status === 'critical') ? 'critical' : 'warning';
  $('checks-summary').replaceChildren(
    attention.length
      ? h('span', { class: 'status' }, icon(worst, CHECK_WORD[worst]), ` ${plural(attention.length, 'check needs', 'checks need')} attention.`)
      : h('span', { class: 'status' }, icon('ok', 'OK'), ' Everything looks right.'),
  );
  $('checks').replaceChildren(
    ...checks.map((c) => {
      const title = c.section
        ? h('a', { href: `#${c.section}`, text: c.title, onclick: () => openDisclosure(c.section) })
        : c.title;
      return h(
        'li',
        { class: `check-row is-${c.status}` },
        icon(c.status, CHECK_WORD[c.status]),
        h('div', {}, h('div', { class: 'check-title' }, title), c.detail ? h('div', { class: 'check-detail' }, withCode(c.detail)) : null),
        h('span', { class: 'check-word', text: CHECK_WORD[c.status] }),
      );
    }),
  );
}

function openDisclosure(id) {
  const el = $(id);
  if (el && el.tagName === 'DETAILS') el.open = true;
}

// ---------------------------------------------------------------- market data and database

function renderData(data) {
  const m = data.market;
  const rows = m.symbols.map((r) =>
    h(
      'tr',
      {},
      h(
        'td',
        {},
        h('span', { class: 'name-cell' }, r.stale ? icon('warning', 'Stale') : null, r.symbol, r.in_universe ? null : h('span', { class: 'type', text: 'market context' })),
      ),
      h('td', {}, r.stale ? `${f.dayLabel(r.newest_close)} (stale)` : f.dayLabel(r.newest_close)),
      h('td', { class: 'num', text: f.money(r.last_close, true) }),
      h('td', { class: 'num', text: f.int(r.minute_bars) }),
      h('td', { class: 'num', text: f.isNum(r.first_bar_delay_min) ? `${r.first_bar_delay_min} min` : f.DASH }),
      h('td', { class: 'num', text: f.int(r.headlines) }),
    ),
  );
  $('market-body').replaceChildren(
    h(
      'p',
      { class: 'secondary measure' },
      m.expected_close
        ? `Every symbol should have its close for ${f.dayLabel(m.expected_close)}. 1-minute bars are for ${f.dayLabel(m.minute_session)}; IEX data is partial, so the first bar can come a few minutes after the open.`
        : 'No closed session to check against yet.',
    ),
    h(
      'div',
      { class: 'table-wrap' },
      h(
        'table',
        {},
        h(
          'thead',
          {},
          h(
            'tr',
            {},
            h('th', { text: 'Symbol' }),
            h('th', { text: 'Latest close' }),
            h('th', { class: 'num', text: 'Close' }),
            h('th', { class: 'num', text: '1-minute bars' }),
            h('th', { class: 'num', text: 'First bar after the open' }),
            h('th', { class: 'num', text: `Headlines, last ${m.news_hours} h` }),
          ),
        ),
        h('tbody', {}, rows),
      ),
    ),
  );

  const db = data.database;
  const cal = data.calendar;
  const facts = [
    ['File', db.path],
    ['Size', f.bytes(db.size_bytes)],
    ['Kind', db.mode === 'dry_run' ? 'Dry run (not an evaluation)' : 'Experiment'],
    ['Schema', db.schema_version === db.code_schema_version ? `Version ${db.schema_version}, matches the code` : `Version ${db.schema_version}; the code expects ${db.code_schema_version}`],
    ['Rows', `${f.int(db.rows.decisions)} decisions, ${f.int(db.rows.fills)} fills, ${f.int(db.rows.llm_calls)} model calls, ${f.int(db.rows.errors)} errors, ${f.int(db.rows.bars)} bars, ${f.int(db.rows.news)} headlines`],
    ['Calendar', cal.first ? `${f.dayLabel(cal.first)} to ${f.dayLabel(cal.last)}` : 'Empty'],
    ['Next sessions', cal.upcoming.map((x) => (x.early_close ? `${f.dayLabel(x.date)} (closes ${f.clock(x.close_utc)} New York)` : f.dayLabel(x.date))).join(', ') || f.DASH],
    ['Market holidays ahead', cal.holidays.map(f.dayLabel).join(', ') || 'None in the next weeks'],
  ];
  if (data.mirror) {
    const c = data.mirror.counts;
    facts.push(['Paper-account mirror', `${data.mirror.enabled ? `On for ${data.mirror.strategy}` : 'Off'}: ${c.submitted || 0} orders submitted, ${c.failed || 0} failed`]);
  }
  const actions = data.corporate_actions;
  $('database-body').replaceChildren(
    h('dl', { class: 'facts' }, facts.flatMap(([k, v]) => [h('dt', { text: k }), h('dd', { text: v })])),
    h('h3', { class: 'subhead', text: 'Corporate actions around now' }),
    actions.length
      ? h(
          'div',
          { class: 'table-wrap' },
          h(
            'table',
            {},
            h('thead', {}, h('tr', {}, h('th', { text: 'Ex-date' }), h('th', { text: 'Symbol' }), h('th', { text: 'Kind' }), h('th', { text: 'Detail' }))),
            h(
              'tbody',
              {},
              actions.map((a) =>
                h(
                  'tr',
                  {},
                  h('td', { text: f.dayLabel(a.ex_date) }),
                  h('td', { text: a.symbol }),
                  h('td', { text: a.type === 'cash_dividend' ? 'Cash dividend' : a.type === 'split' ? 'Split' : 'Other (needs attention)' }),
                  h('td', { text: a.type === 'cash_dividend' ? `${f.money(a.cash_rate, true)} per share` : a.type === 'split' ? `${f.num(a.split_ratio, 4)} new shares per share` : f.DASH }),
                ),
              ),
            ),
          ),
        )
      : empty('None from ten days ago to a month ahead.'),
  );
}

// ---------------------------------------------------------------- performance

function namedSeries(equity) {
  return state.overview.strategies
    .filter((x) => x.type !== 'random' && equity.series[x.name])
    .map((x) => ({ key: x.name, label: x.name, slot: x.slot || 0, values: equity.series[x.name].ret }));
}

const axisPct = (v) => {
  const p = Math.round(v * 10000) / 100;
  if (Math.abs(p) < 1e-9) return '0%';
  return `${p > 0 ? '+' : '−'}${Math.abs(p)}%`;
};

function renderPerformance(metrics, equity) {
  state.last.metrics = metrics;
  state.last.equity = equity;
  renderVerdict(metrics);
  renderLegend(equity);
  drawEquity();
  renderEquityTable();
  renderLeaderboard();
}

function renderVerdict(metrics) {
  const order = new Map(state.overview.strategies.map((x, i) => [x.name, i]));
  const named = metrics.filter((m) => m.type !== 'random').sort((a, b) => (order.get(a.strategy) ?? 999) - (order.get(b.strategy) ?? 999));
  const llms = named.filter((m) => isLLM(m.type));
  const bench = metrics.find((m) => m.type === 'buy_hold');
  const randoms = metrics.filter((m) => m.type === 'random');
  const verdict = $('verdict');
  const note = $('verdict-note');
  const notes = [];

  const percentile = (m) => {
    if (!f.isNum(m.pct_vs_random_return) || !m.random_agents) return null;
    if (m.pct_vs_random_return <= 0) return `below all ${m.random_agents} random agents`;
    if (m.pct_vs_random_return >= 100) return `above all ${m.random_agents} random agents`;
    return `at the ${f.ordinal(m.pct_vs_random_return)} percentile of ${m.random_agents} random agents`;
  };
  const vsBench = (m) =>
    f.isNum(m.excess_vs_benchmark) && bench
      ? `${f.num(Math.abs(m.excess_vs_benchmark) * 100, 2)} points ${m.excess_vs_benchmark >= 0 ? 'ahead of' : 'behind'} ${bench.strategy}`
      : null;

  if (!metrics.length) {
    verdict.textContent = `No strategy has been valued yet. The first numbers appear after the first mark job, at ${state.overview.schedule.mark} New York.`;
  } else if (llms.length) {
    const m = llms[0];
    const parts = [percentile(m), vsBench(m)].filter(Boolean);
    verdict.textContent = `Over ${plural(m.days, 'session')}, ${m.strategy} returned ${f.pct(m.total_return, 2, true)} after costs${parts.length ? `, ${parts.join(' and ')}` : ''}.`;
    for (const other of llms.slice(1)) {
      const extra = [percentile(other), vsBench(other)].filter(Boolean).join(', ');
      notes.push(`${other.strategy}: ${f.pct(other.total_return, 2, true)}${extra ? `, ${extra}` : ''}.`);
    }
  } else {
    const medianRandom = randoms.length ? randoms.map((r) => r.total_return).sort((a, b) => a - b)[Math.floor(randoms.length / 2)] : null;
    const days = Math.max(...metrics.map((m) => m.days));
    const benchText = bench ? `${bench.strategy} returned ${f.pct(bench.total_return, 2, true)}` : '';
    const randomText = f.isNum(medianRandom) ? `the median random agent ${f.pct(medianRandom, 2, true)}` : '';
    verdict.textContent = `No LLM strategy traded in this range. Over ${plural(days, 'session')}, ${[benchText, randomText].filter(Boolean).join(' and ') || 'the baselines are shown below'}.`;
  }
  const days = metrics.length ? Math.max(...metrics.map((m) => m.days)) : 0;
  if (days && days < 60) notes.push(`With ${plural(days, 'session')}, differences this size are mostly noise; read them as a check that the pipeline works, not as a result.`);
  note.textContent = notes.join(' ');
}

function legendButton(key, label, keyEl, hidden = state.hidden, after = redrawEquity) {
  const pressed = !hidden.has(key);
  return h(
    'button',
    {
      type: 'button',
      'aria-pressed': String(pressed),
      title: pressed ? `Hide ${label}` : `Show ${label}`,
      onclick: (e) => {
        if (hidden.has(key)) hidden.delete(key);
        else hidden.add(key);
        const now = !hidden.has(key);
        e.currentTarget.setAttribute('aria-pressed', String(now));
        e.currentTarget.title = now ? `Hide ${label}` : `Show ${label}`;
        after();
      },
    },
    keyEl,
    h('span', { class: 'legend-label', text: label }),
  );
}

function redrawEquity() {
  store.set('hidden', [...state.hidden]);
  drawEquity();
  renderEquityTable();
}

function renderLegend(equity) {
  const items = namedSeries(equity).map((x) => legendButton(x.key, x.label, h('span', { class: `key line k${x.slot}` })));
  if (equity.random.agents) {
    items.push(legendButton('random', `Random agents (${equity.random.agents}): full range, middle half and median`, h('span', { class: 'key band' })));
  }
  $('legend').replaceChildren(...items);
}

function drawEquity() {
  const eq = state.last.equity;
  if (!eq) return;
  lineChart($('equity-chart'), {
    dates: eq.dates,
    series: namedSeries(eq),
    band: eq.random.agents ? { ...eq.random, label: 'Random agents' } : null,
    hidden: state.hidden,
    yFormat: (v) => f.pct(v, 2, true),
    tickFormat: axisPct,
    height: 330,
    label: 'Total return after costs for each strategy since the start of the range, with the spread of the random agents',
    emptyText: 'No strategy has been valued yet. The first point appears after the first mark job.',
  });
}

function renderEquityTable() {
  const eq = state.last.equity;
  const root = $('equity-table');
  if (!eq) return;
  const series = namedSeries(eq).filter((x) => !state.hidden.has(x.key));
  const withBand = eq.random.agents && !state.hidden.has('random');
  const head = h(
    'tr',
    {},
    h('th', { text: 'Session' }),
    series.map((x) => h('th', { class: 'num', text: x.label })),
    withBand ? [h('th', { class: 'num', text: 'Random, median' }), h('th', { class: 'num', text: 'Random, range' })] : null,
  );
  const body = [...eq.dates.keys()].reverse().map((i) =>
    h(
      'tr',
      {},
      h('td', { text: f.dayLabel(eq.dates[i]) }),
      series.map((x) => h('td', { class: 'num', text: f.pct(x.values[i], 2, true) })),
      withBand
        ? [
            h('td', { class: 'num', text: f.pct(eq.random.median[i], 2, true) }),
            h('td', { class: 'num', text: `${f.pct(eq.random.min[i], 2, true)} to ${f.pct(eq.random.max[i], 2, true)}` }),
          ]
        : null,
    ),
  );
  root.replaceChildren(h('table', {}, h('caption', { text: 'Total return after costs since the start of the range' }), h('thead', {}, head), h('tbody', {}, body)));
}

const LEADERBOARD = [
  { key: 'strategy', label: 'Strategy' },
  { key: 'end_equity', label: 'Equity', fmt: (v) => f.money(v) },
  { key: 'day_return', label: 'Last day', fmt: (v) => f.pct(v, 2, true) },
  { key: 'total_return', label: 'Return', fmt: (v) => f.pct(v, 2, true) },
  { key: 'excess_vs_benchmark', label: 'vs bench', fmt: (v) => f.points(v) },
  { key: 'max_drawdown', label: 'Max DD', fmt: (v) => f.pct(v, 1) },
  { key: 'sharpe', label: 'Sharpe', fmt: (v) => f.num(v, 2) },
  { key: 'turnover', label: 'Turnover', fmt: (v) => (f.isNum(v) ? `${f.num(v, 2)}×` : f.DASH) },
  { key: 'cost_drag', label: 'Costs', fmt: (v) => f.pct(v, 3) },
  { key: 'limit_hit_pct', label: 'Limit hit', fmt: (v) => (f.isNum(v) ? `${Math.round(v)}%` : f.DASH) },
  { key: 'invalid_outputs', label: 'Held', fmt: (v) => f.int(v) },
  { key: 'pct_vs_random_return', label: 'vs random', fmt: (v, m) => (f.isNum(v) ? `${f.ordinal(v)} of ${m.random_agents}` : f.DASH) },
];

function medianOf(values) {
  const nums = values.filter(f.isNum).sort((a, b) => a - b);
  if (!nums.length) return null;
  const mid = Math.floor(nums.length / 2);
  return nums.length % 2 ? nums[mid] : (nums[mid - 1] + nums[mid]) / 2;
}

function selectStrategy(name) {
  state.strategy = name;
  store.set('strategy', name);
  $('strategy-select').value = name;
  loadStrategy();
  document.getElementById('strategy').scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
}

function renderLeaderboard() {
  const metrics = state.last.metrics || [];
  const root = $('leaderboard');
  if (!metrics.length) {
    root.replaceChildren(empty('No strategy has been valued in this range yet.'));
    $('leaderboard-notes').replaceChildren();
    return;
  }
  const types = new Map(state.overview.strategies.map((x) => [x.name, x]));
  const order = new Map(state.overview.strategies.map((x, i) => [x.name, i]));
  let named = metrics.filter((m) => m.type !== 'random');
  const randoms = metrics.filter((m) => m.type === 'random');
  const { key, dir } = state.sort;
  if (key && key !== 'strategy') {
    named = [...named].sort((a, b) => {
      const av = a[key];
      const bv = b[key];
      if (!f.isNum(av) && !f.isNum(bv)) return 0;
      if (!f.isNum(av)) return 1;
      if (!f.isNum(bv)) return -1;
      return dir * (av - bv);
    });
  } else {
    named = [...named].sort((a, b) => (order.get(a.strategy) ?? 999) - (order.get(b.strategy) ?? 999));
  }

  const header = h(
    'tr',
    {},
    LEADERBOARD.map((col) => {
      const sorted = state.sort.key === col.key;
      const th = h(
        'th',
        { class: col.key === 'strategy' ? '' : 'num', 'aria-sort': sorted ? (state.sort.dir > 0 ? 'ascending' : 'descending') : null },
        h('button', {
          type: 'button',
          class: 'th-sort',
          text: col.label + (sorted ? (state.sort.dir > 0 ? ' ▲' : ' ▼') : ''),
          onclick: () => {
            if (col.key === 'strategy') state.sort = { key: null, dir: -1 };
            else state.sort = { key: col.key, dir: state.sort.key === col.key ? -state.sort.dir : -1 };
            store.set('sort', state.sort);
            renderLeaderboard();
          },
        }),
      );
      return th;
    }),
  );

  const row = (m, cls = '') => {
    const info = types.get(m.strategy) || {};
    const nameCell = h(
      'td',
      {},
      h(
        'span',
        { class: 'name-cell' },
        info.type === 'random' ? null : h('span', { class: `key line k${info.slot || 0}` }),
        h('button', { type: 'button', class: 'link', text: m.strategy, onclick: (e) => { e.stopPropagation(); selectStrategy(m.strategy); } }),
        h('span', { class: 'type', text: TYPE_LABEL[m.type] || m.type }),
        m.halted ? h('span', { class: 'badge' }, icon('critical', 'Halted'), 'halted') : null,
      ),
    );
    return h(
      'tr',
      { class: `clickable ${cls}`, onclick: () => selectStrategy(m.strategy) },
      nameCell,
      LEADERBOARD.slice(1).map((col) => h('td', { class: 'num', text: col.fmt(m[col.key], m) })),
    );
  };

  const bodyRows = named.map((m) => row(m));
  if (randoms.length) {
    const summary = {};
    for (const col of LEADERBOARD.slice(1)) summary[col.key] = medianOf(randoms.map((r) => r[col.key]));
    bodyRows.push(
      h(
        'tr',
        { class: 'group' },
        h(
          'td',
          {},
          h('button', {
            type: 'button',
            class: 'link',
            'aria-expanded': String(state.randomOpen),
            text: `Random agents (${randoms.length}), median`,
            onclick: () => {
              state.randomOpen = !state.randomOpen;
              renderLeaderboard();
            },
          }),
        ),
        LEADERBOARD.slice(1).map((col) => h('td', { class: 'num', text: col.key === 'pct_vs_random_return' ? f.DASH : col.fmt(summary[col.key], { random_agents: randoms.length }) })),
      ),
    );
    if (state.randomOpen) for (const r of randoms) bodyRows.push(row(r, 'sub'));
  }
  root.replaceChildren(h('table', {}, h('thead', {}, header), h('tbody', {}, bodyRows)));
  const pending = notStarted(state.overview);
  $('leaderboard-notes').replaceChildren(
    h('li', { text: 'Return is after half-spread, slippage and fees. vs bench is the return minus the buy-and-hold benchmark over the same sessions, in percentage points. Max DD is the largest fall from a peak.' }),
    h('li', { text: 'Turnover is traded value divided by average equity. Costs are trading costs as a share of starting equity.' }),
    h('li', { text: 'Limit hit is the share of decisions where a risk limit changed the proposal (skipping a trade below the minimum size does not count). Held counts LLM decisions held after an unusable reply or an error.' }),
    h('li', { text: "vs random is the percentile of the strategy's return among the random agents over the same sessions; the 50th is the median agent." }),
    pending.length
      ? h('li', { text: `Not started yet: ${pending.map((x) => x.name).join(', ')}. Their first decision is at the next decide; they join the charts and this table after that day's mark.` })
      : null,
  );
}

// ---------------------------------------------------------------- strategy

function selectedStrategy(ov) {
  const candidates = ov.strategies.filter((x) => x.in_database);
  const names = candidates.map((x) => x.name);
  if (state.strategy && names.includes(state.strategy)) return state.strategy;
  const pick = candidates.find((x) => isLLM(x.type)) || candidates.find((x) => x.type !== 'random') || candidates[0];
  return pick ? pick.name : null;
}

// Enabled non-random strategies that have not made their first decision yet.
function notStarted(ov) {
  return ov.strategies.filter((x) => x.enabled && !x.in_database && x.type !== 'random');
}

function fillStrategySelects(ov) {
  const existing = ov.strategies.filter((x) => x.in_database);
  const named = existing.filter((x) => x.type !== 'random');
  const randoms = existing.filter((x) => x.type === 'random');
  const current = selectedStrategy(ov);
  const pending = notStarted(ov).map((x) => h('option', { value: x.name, text: `${x.name} (starts at next decide)`, disabled: true }));
  const option = (x) => h('option', { value: x.name, text: `${x.name}${x.halted ? ' (halted)' : ''}` });
  const sel = $('strategy-select');
  sel.replaceChildren(
    named.length || pending.length ? h('optgroup', { label: 'Strategies' }, named.map(option), pending) : null,
    randoms.length ? h('optgroup', { label: 'Random agents' }, randoms.map(option)) : null,
  );
  if (current) sel.value = current;

  const dsel = $('decision-strategy');
  dsel.replaceChildren(
    h('option', { value: '', text: 'All except random agents' }),
    randoms.length ? h('option', { value: 'random', text: 'Random agents only' }) : null,
    h('option', { value: '*', text: 'Everything' }),
    named.length || pending.length ? h('optgroup', { label: 'One strategy' }, named.map((x) => h('option', { value: x.name, text: x.name })), pending.map((o) => o.cloneNode(true))) : null,
  );
  const allowed = new Set(['', 'random', '*', ...named.map((x) => x.name)]);
  if (!allowed.has(state.decisionFilter)) state.decisionFilter = '';
  dsel.value = state.decisionFilter;
  $('decision-problems').checked = state.problemsOnly;
}

async function loadStrategy() {
  const name = state.strategy || selectedStrategy(state.overview);
  if (!name) return;
  const root = $('strategy-body');
  root.classList.add('is-loading');
  try {
    renderStrategy(await api('strategy', { name, ...rangeParams() }));
  } catch (error) {
    root.replaceChildren(errorBox(error));
  } finally {
    root.classList.remove('is-loading');
  }
}

function renderStrategy(d) {
  state.last.strategy = d;
  const slot = state.slots.get(d.name) || 0;
  const account = d.account || {};
  const limit = d.config?.risk?.kill_switch_drawdown;
  const cap = d.config?.risk?.max_weight_per_ticker;
  const initial = account.initial_cash || state.overview.initial_cash;
  const total = f.isNum(d.equity) && initial ? d.equity / initial - 1 : null;

  const head = h(
    'div',
    { class: 'strategy-head' },
    h('span', { class: 'name-cell' }, d.type === 'random' ? null : h('span', { class: `key line k${slot}` }), h('strong', { text: d.name })),
    h('span', { class: 'type', text: TYPE_LABEL[d.type] || d.type }),
    account.halted
      ? h('span', { class: 'badge' }, icon('critical', 'Halted'), 'Halted by the kill switch')
      : h('span', { class: 'badge' }, icon('ok', 'Active'), 'Active'),
    d.as_of ? h('span', { class: 'muted', text: `Values at the close of ${f.dayLabel(d.as_of)}` }) : null,
  );
  const parts = [head];
  if (account.halted) {
    parts.push(
      h(
        'div',
        { class: 'error-box' },
        h('p', { text: account.halt_reason || 'The kill switch fired.' }),
        h('p', { class: 'secondary' }, withCode(`It stays in cash until you run \`python -m papertrade reset-killswitch ${d.name}\`. Its high-water mark then restarts at current equity.`)),
      ),
    );
  }
  const stat = (label, value, small) => h('div', { class: 'stat' }, h('dt', { text: label }), h('dd', {}, value, small ? h('small', { text: small }) : null));
  parts.push(
    h(
      'dl',
      { class: 'stats' },
      stat('Equity', f.money(d.equity), f.isNum(total) ? `${f.pct(total, 2, true)} since the start` : null),
      stat('Cash', f.money(d.cash), f.isNum(d.cash) && d.equity ? `${f.pct(d.cash / d.equity, 1)} of equity` : null),
      stat('Below peak', f.pct(d.drawdown ?? 0, 2), f.isNum(limit) && limit < 1 ? `kill switch at ${f.pct(limit, 0)}` : 'no kill switch'),
      stat('Fills in range', f.int(d.trading?.fills), `${f.money(d.trading?.costs, true)} in costs`),
    ),
  );

  const holdings = h('div', {});
  const drawdown = h('div', { class: 'chart' });
  parts.push(
    h(
      'div',
      { class: 'grid-2' },
      h(
        'div',
        { class: 'panel' },
        h('h3', { class: 'subhead', text: d.as_of ? `Holdings at the close of ${f.dayLabel(d.as_of)}` : 'Holdings' }),
        f.isNum(cap) && cap < 1 ? h('p', { class: 'chart-note', text: `The vertical line marks the ${f.pct(cap, 0)} per-ticker cap. Cash: ${f.pct(d.cash / d.equity, 1)}.` }) : null,
        holdings,
      ),
      h('div', { class: 'panel' }, h('h3', { class: 'subhead', text: 'Distance below peak' }), drawdown),
    ),
  );

  const config = d.config || {};
  const llm = config.llm;
  const paramText = (obj) => Object.entries(obj || {}).map(([k, v]) => `${k} ${typeof v === 'object' ? JSON.stringify(v) : v}`).join(', ') || f.DASH;
  const risk = config.risk || {};
  const facts = [
    ['Kind', TYPE_LABEL[d.type] || d.type],
    ['Parameters', paramText(config.params)],
    ['Inputs', config.flags ? `news ${config.flags.include_news ? 'on' : 'off'}, data delayed ${plural(config.flags.data_delay_days || 0, 'session')}` : f.DASH],
    [
      'Risk limits',
      risk.max_weight_per_ticker !== undefined
        ? `${f.pct(risk.max_weight_per_ticker, 0)} per ticker, ${f.pct(risk.max_daily_turnover, 0)} daily turnover, ${f.pct(risk.min_trade_weight, 0)} minimum trade, kill switch at ${risk.kill_switch_drawdown >= 1 ? 'off' : f.pct(risk.kill_switch_drawdown, 0)}`
        : f.DASH,
    ],
  ];
  if (llm) {
    facts.push(['Model', `${llm.model} via ${llm.provider} (${llm.provider_type}), temperature ${llm.temperature ?? 'not sent'}`]);
    facts.push(['Prompt', `${llm.prompt} (${llm.prompt_file}, sha256 ${String(llm.prompt_hash).slice(0, 12)}…)`]);
  }
  const rules = d.rules || [];
  parts.push(
    h(
      'div',
      { class: 'grid-2' },
      h('div', { class: 'panel' }, h('h3', { class: 'subhead', text: 'Configuration' }), h('dl', { class: 'config-list' }, facts.flatMap(([k, v]) => [h('dt', { text: k }), h('dd', { text: v })]))),
      h(
        'div',
        { class: 'panel' },
        h('h3', { class: 'subhead', text: 'What the risk engine changed in this range' }),
        rules.length
          ? h('ul', { class: 'notes' }, rules.map((r) => h('li', {}, h('strong', { text: `${plural(r.decisions, 'decision')}: ` }), ruleLong(r.rule))))
          : empty('Nothing: every proposal went through as it was.'),
      ),
    ),
  );
  parts.push(h('div', { class: 'panel' }, h('h3', { class: 'subhead', text: 'Recent decisions' }), decisionsTable(d.decisions, false)));
  if (d.events?.length) {
    parts.push(
      h(
        'div',
        { class: 'panel' },
        h('h3', { class: 'subhead', text: 'Account events' }),
        h('ul', { class: 'notes' }, d.events.map((e) => h('li', { text: `${f.dateTime(e.ts, f.LOCAL_TZ)} your time: ${e.event.replaceAll('_', ' ')}. ${e.detail || ''}` }))),
      ),
    );
  }
  $('strategy-body').replaceChildren(...parts);

  holdingsChart(
    holdings,
    (d.holdings || []).map((x) => ({ ...x, weight: x.weight ?? (d.equity ? x.value / d.equity : 0) })),
    { cap: f.isNum(cap) ? cap : null, slot, format: (v) => f.pct(v, 1), money: f.money },
  );
  drawStrategyChart(drawdown);
}

function drawStrategyChart(root = document.querySelector('#strategy-body .grid-2 .panel:nth-child(2) .chart')) {
  const d = state.last.strategy;
  if (!d || !root) return;
  const limit = d.config?.risk?.kill_switch_drawdown;
  const slot = state.slots.get(d.name) || 0;
  lineChart(root, {
    dates: d.series.dates,
    series: [{ key: d.name, label: d.name, slot, values: d.series.drawdown.map((v) => (v === null ? null : -v)) }],
    yFormat: (v) => f.pct(v, 2),
    tickFormat: axisPct,
    refLines: f.isNum(limit) && limit < 1 ? [{ y: -limit, label: `Kill switch at ${f.pct(limit, 0)} below peak` }] : [],
    areaToZero: true,
    endLabels: false,
    height: 240,
    label: `${d.name}: distance below its highest equity, by session`,
    emptyText: 'No valuation in this range yet.',
  });
}

// ---------------------------------------------------------------- stocks

function fillStockSelect(ov) {
  const symbols = ov.universe;
  if (!symbols.includes(state.stock)) state.stock = symbols.includes(ov.market_symbol) ? ov.market_symbol : (symbols[0] ?? null);
  $('stock-select').replaceChildren(...symbols.map((x) => h('option', { value: x, text: x })));
  if (state.stock) $('stock-select').value = state.stock;
}

async function loadStock() {
  try {
    renderStock(await api('stock', { ...rangeParams(), symbol: state.stock }));
  } catch (error) {
    for (const id of ['stock-legend', 'stock-trades']) $(id).replaceChildren();
    $('stock-chart').replaceChildren(errorBox(error));
  }
}

function renderStock(data) {
  state.last.stock = data;
  const kinds = new Map(state.overview.strategies.map((x) => [x.name, x]));
  const traded = new Set(data.trades.map((t) => t.strategy));
  const randoms = [...traded].filter((n) => kinds.get(n)?.type === 'random').length;
  const items = state.overview.strategies
    .filter((x) => x.type !== 'random' && traded.has(x.name))
    .map((x) => legendButton(x.name, x.name, h('span', { class: `key swatch k${x.slot || 0}` }), state.stockHidden, drawStock));
  if (randoms) items.push(legendButton('random', `Random agents (${randoms})`, h('span', { class: 'key band' }), state.stockHidden, drawStock));
  $('stock-legend').replaceChildren(...items);
  drawStock();
}

function drawStock() {
  const d = state.last.stock;
  if (!d) return;
  const kinds = new Map(state.overview.strategies.map((x) => [x.name, x]));
  const isRandom = (t) => kinds.get(t.strategy)?.type === 'random';
  const shown = d.trades.filter((t) => !state.stockHidden.has(isRandom(t) ? 'random' : t.strategy));
  const index = new Map(d.dates.map((day, i) => [day, i]));
  const markers = shown
    .filter((t) => index.has(t.trading_date))
    .map((t) => {
      const slot = isRandom(t) ? null : kinds.get(t.strategy)?.slot || 0;
      return {
        i: index.get(t.trading_date),
        y: t.fill_price,
        kind: t.side,
        slot,
        tip: [
          h('div', { class: 'tip-title', text: f.dayLabel(t.trading_date) }),
          tipRow(`${t.side === 'buy' ? 'Bought' : 'Sold'} ${f.num(t.qty, 4)} at ${f.money(t.fill_price, true)}`, t.strategy, slot === null ? 'band' : `k${slot}`, 'swatch'),
          h('div', { class: 'tip-note', text: `${f.money(t.notional, true)} traded, ${f.money(t.total_cost, true)} in costs` }),
        ],
      };
    });
  lineChart($('stock-chart'), {
    dates: d.dates,
    series: [{ key: d.symbol, label: `${d.symbol} close`, slot: 0, values: d.close }],
    yFormat: (v) => f.money(v, true),
    zeroBaseline: false,
    markers,
    height: 330,
    label: `${d.symbol} daily close with the buy and sell fills of each strategy`,
    emptyText: `No prices for ${d.symbol} yet.`,
  });

  const root = $('stock-trades');
  if (!d.trades.length) {
    root.replaceChildren(empty(`No trades in ${d.symbol} in this range.`));
    return;
  }
  if (!shown.length) {
    root.replaceChildren(empty('No trades from the strategies switched on above.'));
    return;
  }
  const head = h('tr', {}, h('th', { text: 'Session' }), h('th', { text: 'Strategy' }), h('th', { text: 'Side' }), h('th', { class: 'num', text: 'Shares' }), h('th', { class: 'num', text: 'Fill price' }), h('th', { class: 'num', text: 'Amount' }), h('th', { class: 'num', text: 'Costs' }));
  const rows = shown.slice(0, STOCK_ROWS).map((t) =>
    h(
      'tr',
      {},
      h('td', { text: f.dayLabel(t.trading_date) }),
      h('td', {}, h('span', { class: 'name-cell' }, isRandom(t) ? null : h('span', { class: `key line k${kinds.get(t.strategy)?.slot || 0}` }), t.strategy)),
      h('td', { text: t.side }),
      h('td', { class: 'num', text: f.num(t.qty, 4) }),
      h('td', { class: 'num', text: f.money(t.fill_price, true) }),
      h('td', { class: 'num', text: f.money(t.notional, true) }),
      h('td', { class: 'num', text: f.money(t.total_cost, true) }),
    ),
  );
  root.replaceChildren(
    h('table', {}, h('thead', {}, head), h('tbody', {}, rows)),
    ...(shown.length > STOCK_ROWS ? [h('p', { class: 'muted more', text: `Showing ${STOCK_ROWS} of ${shown.length} trades` })] : []),
  );
}

// ---------------------------------------------------------------- decisions

function outcome(d) {
  if (d.status === 'halted') return ['critical', 'Halted'];
  if (d.status === 'hold_invalid_output') return ['warning', 'Held: invalid output'];
  if (d.status === 'hold_error') return ['warning', 'Held: error'];
  if (d.expired) return ['warning', d.filled ? 'Traded; some orders expired' : 'Orders expired'];
  if (d.proposal?.is_hold) return ['ok', d.orders ? 'Held; trimmed by the risk engine' : 'Held'];
  return ['ok', d.orders ? 'Traded' : 'No trade needed'];
}

function proposalText(p) {
  if (!p) return f.DASH;
  if (p.is_hold) return 'Keep current positions';
  if (!p.positions) return 'All cash';
  const top = p.top.map((t) => `${t.symbol} ${f.pct(t.weight, 0)}`).join(', ');
  const more = p.positions > p.top.length ? ` and ${p.positions - p.top.length} more` : '';
  return `${top}${more}; cash ${f.pct(p.cash_weight, 0)}`;
}

function riskText(rules) {
  const real = rules.filter((r) => r !== 'min_trade').map(ruleShort);
  if (rules.includes('min_trade')) real.push('small trades skipped');
  return real.join(', ') || f.DASH;
}

function decisionsTable(rows, showStrategy) {
  if (!rows.length) return empty('No decisions in this range.');
  const head = h(
    'tr',
    {},
    h('th', { text: 'Session' }),
    showStrategy ? h('th', { text: 'Strategy' }) : null,
    h('th', { text: 'Outcome' }),
    h('th', { text: 'Proposal' }),
    h('th', { text: 'Risk engine' }),
    h('th', { text: 'Orders' }),
    h('th', { class: 'num', text: 'Turnover' }),
    h('th', { text: 'Model' }),
  );
  const body = rows.map((d) => {
    const [status, label] = outcome(d);
    const orders = d.orders ? `${d.filled} of ${d.orders} filled${d.expired ? `, ${d.expired} expired` : ''}` : 'none';
    const model = isLLM(d.strategy_type)
      ? [d.retries ? plural(d.retries, 'retry', 'retries') : 'first try', f.usd(d.cost_usd), f.seconds(d.latency_ms)].join(', ')
      : f.DASH;
    return h(
      'tr',
      { class: 'clickable', onclick: () => openDecision(d.id) },
      h('td', {}, h('button', { type: 'button', class: 'link', text: f.dayLabel(d.trading_date), 'aria-label': `Open decision ${d.id}: ${d.strategy} on ${f.dayLabel(d.trading_date)}`, onclick: (e) => { e.stopPropagation(); openDecision(d.id); } })),
      showStrategy ? h('td', {}, h('span', { class: 'name-cell' }, d.strategy_type === 'random' ? null : h('span', { class: `key line k${state.slots.get(d.strategy) || 0}` }), d.strategy)) : null,
      h('td', {}, h('span', { class: 'status' }, icon(status, label), label)),
      h('td', { class: 'wrap-text', text: proposalText(d.proposal) }),
      h('td', { text: riskText(d.rules) }),
      h('td', { text: orders }),
      h('td', { class: 'num', text: f.pct(d.turnover, 1) }),
      h('td', { text: model }),
    );
  });
  return h('div', { class: 'table-wrap' }, h('table', {}, h('thead', {}, head), h('tbody', {}, body)));
}

function decisionParams(range) {
  return { ...range, strategy: state.decisionFilter, problems: state.problemsOnly ? 1 : '', limit: state.decisionLimit };
}

async function loadDecisions() {
  const root = $('decisions-body');
  try {
    renderDecisionList(await api('decisions', decisionParams(rangeParams())));
  } catch (error) {
    root.replaceChildren(errorBox(error));
  }
}

function renderDecisionList(data) {
  const rows = data.decisions;
  const children = [decisionsTable(rows, true)];
  if (data.total) {
    children.push(
      h(
        'div',
        { class: 'more' },
        h('span', { class: 'muted', text: `Showing ${rows.length} of ${data.total}` }),
        rows.length < data.total
          ? h('button', {
              type: 'button',
              text: 'Show 50 more',
              onclick: () => {
                state.decisionLimit += 50;
                loadDecisions();
              },
            })
          : null,
      ),
    );
  }
  $('decisions-body').replaceChildren(...children);
}

// ---------------------------------------------------------------- decision dialog

async function openDecision(id) {
  const dialog = $('decision-dialog');
  $('dialog-title').textContent = `Decision ${id}`;
  $('dialog-body').replaceChildren(h('p', { class: 'muted', text: 'Loading…' }));
  if (!dialog.open) dialog.showModal();
  try {
    renderDecision(await api('decision', { id }));
  } catch (error) {
    $('dialog-body').replaceChildren(errorBox(error));
  }
}

const json = (value) => JSON.stringify(value, null, 2);

function renderDecision(d) {
  const [status, label] = outcome({ ...d, proposal: d.proposal, expired: d.orders.filter((o) => o.status === 'expired').length, filled: d.orders.filter((o) => o.status === 'filled').length, orders: d.orders.length });
  $('dialog-title').textContent = `${d.strategy}, ${f.dayLabel(d.trading_date)}`;
  const parts = [
    h('p', { class: 'status' }, icon(status, label), h('strong', { text: label })),
    h('p', { class: 'secondary', text: `Decided at ${f.bothTimes(d.decision_time)}. Decision ${d.id}; account equity ${f.money(d.equity)}; turnover ${f.pct(d.turnover, 1)}.` }),
  ];
  if (d.note) parts.push(h('h3', { text: d.strategy_type === 'llm_trader' ? 'Reasoning given by the model' : 'Strategy note' }), h('p', { class: 'quote', text: d.note }));
  const scores = d.parsed_output?.scores;
  if (scores && Object.keys(scores).length) {
    const ranked = Object.entries(scores).sort((a, b) => b[1].score - a[1].score || a[0].localeCompare(b[0]));
    parts.push(
      h('h3', { text: 'Scores from the model' }),
      h('p', { class: 'secondary', text: 'Only positive scores are held, weighted by score times confidence and capped per ticker; the rest stays in cash.' }),
      h(
        'div',
        { class: 'table-wrap' },
        h(
          'table',
          {},
          h('thead', {}, h('tr', {}, h('th', { text: 'Symbol' }), h('th', { class: 'num', text: 'Score' }), h('th', { class: 'num', text: 'Confidence' }), h('th', { text: 'Reason' }))),
          h(
            'tbody',
            {},
            ranked.map(([symbol, x]) =>
              h('tr', {}, h('td', { text: symbol }), h('td', { class: 'num', text: f.num(x.score, 2) }), h('td', { class: 'num', text: f.num(x.confidence, 2) }), h('td', { class: 'wrap-text', text: x.reason })),
            ),
          ),
        ),
      ),
    );
  }

  const row = (name, c, isCash = false) =>
    h(
      'tr',
      {},
      h('td', { text: name }),
      h('td', { class: 'num', text: f.pct(c.before, 1) }),
      h('td', { class: 'num', text: f.pct(c.proposed, 1) }),
      h('td', { class: 'num', text: f.pct(c.approved, 1) }),
      h('td', { class: 'num', text: isCash ? f.DASH : f.pct(c.trade, 1, true) }),
      h('td', { text: isCash ? '' : (c.rules || []).map(ruleShort).join(', ') }),
    );
  parts.push(
    h('h3', { text: 'Proposed and approved weights' }),
    d.proposal?.is_hold ? h('p', { class: 'secondary', text: 'The strategy asked to keep its current positions.' }) : null,
    h(
      'div',
      { class: 'table-wrap' },
      h(
        'table',
        {},
        h(
          'thead',
          {},
          h('tr', {}, h('th', { text: 'Symbol' }), h('th', { class: 'num', text: 'Held before' }), h('th', { class: 'num', text: 'Proposed' }), h('th', { class: 'num', text: 'Approved' }), h('th', { class: 'num', text: 'Trade' }), h('th', { text: 'Rule' })),
        ),
        h('tbody', {}, d.comparison.map((c) => row(c.symbol, c)), row('Cash', d.cash, true)),
      ),
    ),
  );

  if (d.interventions.length) {
    parts.push(
      h('h3', { text: 'What the risk engine did' }),
      h(
        'ul',
        { class: 'notes' },
        d.interventions.map((i) => {
          const change = f.isNum(i.before) && f.isNum(i.after) ? ` From ${f.pct(i.before, 1)} to ${f.pct(i.after, 1)}.` : '';
          return h('li', { text: `${ruleLong(i.rule)}${i.symbol ? ` ${i.symbol}.` : ''}${change}${i.detail ? ` ${i.detail}` : ''}` });
        }),
      ),
    );
  }

  parts.push(h('h3', { text: 'Orders and fills' }));
  if (!d.orders.length) {
    parts.push(empty('No orders.'));
  } else {
    parts.push(
      h(
        'div',
        { class: 'table-wrap' },
        h(
          'table',
          {},
          h(
            'thead',
            {},
            h(
              'tr',
              {},
              h('th', { text: 'Symbol' }),
              h('th', { text: 'Side' }),
              h('th', { class: 'num', text: 'Shares' }),
              h('th', { class: 'num', text: 'Sized at' }),
              h('th', { text: 'Status' }),
              h('th', { text: 'Filled with the bar of' }),
              h('th', { class: 'num', text: 'Fill price' }),
              h('th', { class: 'num', text: 'Cost' }),
            ),
          ),
          h(
            'tbody',
            {},
            d.orders.map((o) =>
              h(
                'tr',
                {},
                h('td', { text: o.symbol }),
                h('td', { text: o.side }),
                h('td', { class: 'num', text: f.num(o.filled_qty ?? o.qty, 4) }),
                h('td', { class: 'num', text: f.money(o.ref_price, true) }),
                h('td', {}, h('span', { class: 'status' }, icon(o.status === 'filled' ? 'ok' : o.status === 'queued' ? 'pending' : 'warning', o.status), o.status), o.note ? h('div', { class: 'muted', text: o.note }) : null),
                h('td', { text: o.bar_ts ? `${f.clock(o.bar_ts)} New York` : f.DASH }),
                h('td', { class: 'num', text: f.money(o.fill_price, true) }),
                h('td', { class: 'num', text: f.money(o.total_cost, true) }),
              ),
            ),
          ),
        ),
      ),
    );
  }

  if (d.llm_calls.length) {
    parts.push(
      h('h3', { text: 'Model calls' }),
      h('p', { class: 'secondary', text: `${d.model} via ${d.provider}, temperature ${d.temperature ?? 'not sent'}, prompt ${d.prompt_version} (sha256 ${String(d.prompt_hash).slice(0, 12)}…).` }),
    );
    for (const c of d.llm_calls) {
      const [st, word] = c.valid ? ['ok', 'usable reply'] : c.error ? ['critical', 'provider error'] : ['warning', 'invalid reply'];
      const meta = [f.seconds(c.latency_ms), `${f.int(c.tokens_in)} tokens in, ${f.int(c.tokens_out)} out`, f.usd(c.cost_usd)].join(', ');
      const box = h(
        'details',
        { open: !c.valid },
        h('summary', {}, h('span', { class: 'status' }, icon(st, word), `Attempt ${c.attempt}: ${word}`), h('span', { class: 'muted', text: ` (${meta})` })),
        c.validation_error ? [h('p', { class: 'secondary', text: 'Why it was rejected' }), h('pre', { text: c.validation_error })] : null,
        c.error ? [h('p', { class: 'secondary', text: 'Error' }), h('pre', { text: c.error })] : null,
        c.thinking ? h('details', { open: !c.response?.trim() }, h('summary', { text: `Thinking (${f.int(c.thinking.length)} characters)` }), h('pre', { text: c.thinking })) : null,
        h('p', { class: 'secondary', text: 'Reply' }),
        h('pre', { text: c.response == null ? '(no reply)' : c.response.trim() ? c.response : '(empty reply)' }),
        h('details', {}, h('summary', { text: 'Message sent to the model' }), h('pre', { text: c.request?.user ?? '' })),
      );
      parts.push(box);
    }
    if (d.raw_prompt?.system) parts.push(h('details', {}, h('summary', { text: 'System prompt' }), h('pre', { text: d.raw_prompt.system })));
    if (d.parsed_output) parts.push(h('details', {}, h('summary', { text: 'Parsed output' }), h('pre', { text: json(d.parsed_output) })));
  }

  parts.push(
    h('h3', { text: 'Inputs' }),
    h(
      'details',
      {},
      h('summary', { text: `Snapshot ${String(d.snapshot_hash).slice(0, 12)}…: ${d.snapshot_hash_ok ? 'stored content matches its hash' : 'stored content does not match its hash'}` }),
      h('pre', { text: d.snapshot ? json(d.snapshot) : 'Snapshot not found.' }),
    ),
    h('details', {}, h('summary', { text: 'Account state given to the risk engine' }), h('pre', { text: json(d.risk_state) })),
    h('details', {}, h('summary', { text: 'Strategy configuration at the time' }), h('pre', { text: json(d.strategy_config) })),
  );

  const result = h('div', { class: 'replay-result' });
  const button = h('button', { type: 'button', text: 'Check that this decision replays' });
  button.addEventListener('click', async () => {
    button.disabled = true;
    result.replaceChildren(h('p', { class: 'muted', text: 'Replaying…' }));
    try {
      const r = await api('replay', { id: d.id });
      if (!r.ok) {
        result.replaceChildren(errorBox(new ApiError(`Replay failed: ${r.error}`)));
      } else {
        result.replaceChildren(
          h('p', { class: 'status' }, icon(r.reproduced ? 'ok' : 'warning', r.reproduced ? 'Reproduced' : 'Not reproduced'), r.reproduced ? 'Reproduced exactly from the stored inputs.' : 'Did not reproduce exactly.'),
          h('pre', { text: r.text }),
        );
      }
    } catch (error) {
      result.replaceChildren(errorBox(error));
    } finally {
      button.disabled = false;
    }
  });
  parts.push(
    h('h3', { text: 'Replay' }),
    h('p', { class: 'secondary measure', text: 'Runs the strategy again on the stored snapshot and the risk engine on the stored account state. Stored model replies are played back, so no model is called, and nothing is written.' }),
    button,
    result,
  );
  $('dialog-body').replaceChildren(...parts.filter(Boolean));
}

// ---------------------------------------------------------------- LLM

function renderLLM(data) {
  const root = $('llm-body');
  if (!data.strategies.length) {
    root.replaceChildren(empty('No LLM strategy made a decision in this range. LLM strategies ship disabled in config.yaml; docs/USAGE.md explains how to turn one on.'));
    return;
  }
  const head = h(
    'tr',
    {},
    ['Strategy', 'Decisions', 'Usable first time', 'Needed a retry', 'Held after failure', 'Median reply time', '95th percentile', 'Tokens per decision', 'Cost', 'Model and prompt'].map((t, i) =>
      h('th', { class: i && i < 9 ? 'num' : '', text: t }),
    ),
  );
  const rows = data.strategies.map((x) =>
    h(
      'tr',
      { class: 'clickable', onclick: () => selectStrategy(x.strategy) },
      h('td', {}, h('span', { class: 'name-cell' }, h('span', { class: `key line k${state.slots.get(x.strategy) || 0}` }), x.strategy)),
      h('td', { class: 'num', text: f.int(x.decisions) }),
      h('td', { class: 'num', text: `${f.int(x.first_try)} (${f.pct(x.decisions ? x.first_try / x.decisions : null, 0)})` }),
      h('td', { class: 'num', text: f.int(x.needed_retry) }),
      h('td', { class: 'num', text: `${f.int(x.held_invalid + x.held_error)}${x.held_error ? ` (${plural(x.held_error, 'error')})` : ''}` }),
      h('td', { class: 'num', text: f.seconds(x.latency_median_ms) }),
      h('td', { class: 'num', text: f.seconds(x.latency_p95_ms) }),
      h('td', { class: 'num', text: x.decisions ? `${f.compact(x.tokens_in / x.decisions)} in, ${f.compact(x.tokens_out / x.decisions)} out` : f.DASH }),
      h('td', { class: 'num', text: f.isNum(x.cost_usd) ? `${f.usd(x.cost_usd)}${x.unpriced_calls ? ` (+${x.unpriced_calls} unpriced)` : ''}` : x.calls ? 'not priced' : f.DASH }),
      h('td', { class: 'wrap-text', text: `${x.models.join(', ') || f.DASH}; ${x.prompts.join(', ') || f.DASH}` }),
    ),
  );
  const children = [h('div', { class: 'table-wrap' }, h('table', {}, h('thead', {}, head), h('tbody', {}, rows)))];
  children.push(h('h3', { class: 'subhead', text: 'Replies that needed a retry or were held' }));
  if (!data.problems.length) {
    children.push(empty('None in this range.'));
  } else {
    children.push(
      h(
        'div',
        { class: 'table-wrap' },
        h(
          'table',
          {},
          h('thead', {}, h('tr', {}, h('th', { text: 'Session' }), h('th', { text: 'Strategy' }), h('th', { text: 'Outcome' }), h('th', { text: 'What was wrong' }))),
          h(
            'tbody',
            {},
            data.problems.map((p) => {
              const [st, word] = p.status === 'ok' ? ['ok', `Usable after ${plural(p.retries, 'retry', 'retries')}`] : p.status === 'hold_error' ? ['warning', 'Held: error'] : ['warning', 'Held: invalid output'];
              return h(
                'tr',
                { class: 'clickable', onclick: () => openDecision(p.id) },
                h('td', {}, h('button', { type: 'button', class: 'link', text: f.dayLabel(p.trading_date), onclick: (e) => { e.stopPropagation(); openDecision(p.id); } })),
                h('td', { text: p.strategy }),
                h('td', {}, h('span', { class: 'status' }, icon(st, word), word)),
                h('td', { class: 'wrap-text', text: p.problem || f.DASH }),
              );
            }),
          ),
        ),
      ),
    );
  }
  root.replaceChildren(...children);
}

// ---------------------------------------------------------------- risk engine

function renderRisk(data) {
  const root = $('risk-body');
  if (!data.rules.length) {
    root.replaceChildren(empty('The risk engine did not change any decision in this range.'));
    return;
  }
  const rules = [...data.rules].sort((a, b) => (a === 'min_trade') - (b === 'min_trade') || a.localeCompare(b));
  const byStrategy = new Map();
  for (const c of data.counts) {
    if (!byStrategy.has(c.strategy)) byStrategy.set(c.strategy, {});
    byStrategy.get(c.strategy)[c.rule] = c.decisions;
  }
  const lines = [];
  for (const x of state.overview.strategies.filter((s) => s.type !== 'random')) {
    if (data.decisions[x.name] === undefined) continue;
    lines.push({ name: x.name, slot: x.slot || 0, decisions: data.decisions[x.name], counts: byStrategy.get(x.name) || {} });
  }
  const randoms = Object.keys(data.decisions).filter((n) => data.types[n] === 'random');
  if (randoms.length) {
    const counts = {};
    for (const n of randoms) for (const [rule, v] of Object.entries(byStrategy.get(n) || {})) counts[rule] = (counts[rule] || 0) + v;
    lines.push({ name: `Random agents (${randoms.length})`, slot: null, decisions: randoms.reduce((t, n) => t + data.decisions[n], 0), counts });
  }
  const head = h('tr', {}, h('th', { text: 'Strategy' }), h('th', { class: 'num', text: 'Decisions' }), rules.map((r) => h('th', { class: 'num', text: ruleShort(r), title: ruleLong(r) })));
  const body = lines.map((l) =>
    h(
      'tr',
      {},
      h('td', {}, h('span', { class: 'name-cell' }, l.slot === null ? null : h('span', { class: `key line k${l.slot}` }), l.name)),
      h('td', { class: 'num', text: f.int(l.decisions) }),
      rules.map((r) => h('td', { class: 'num', text: l.counts[r] ? `${l.counts[r]} (${f.pct(l.counts[r] / l.decisions, 0)})` : f.DASH })),
    ),
  );
  root.replaceChildren(
    h('div', { class: 'table-wrap' }, h('table', {}, h('caption', { text: 'Decisions changed by each rule, and their share of all decisions' }), h('thead', {}, head), h('tbody', {}, body))),
    h('ul', { class: 'notes' }, rules.map((r) => h('li', {}, h('strong', { text: `${ruleShort(r)}: ` }), ruleLong(r)))),
  );
}

// ---------------------------------------------------------------- errors

async function loadErrors() {
  try {
    renderErrors(await api('errors', { ...rangeParams(), kind: state.errorKind }));
  } catch (error) {
    $('errors-body').replaceChildren(errorBox(error));
  }
}

function renderErrors(data) {
  const select = $('error-kind');
  const total = data.kinds.reduce((t, k) => t + k.n, 0);
  select.replaceChildren(h('option', { value: '', text: `All kinds (${total})` }), data.kinds.map((k) => h('option', { value: k.kind, text: `${k.kind} (${k.n})` })));
  select.value = data.kinds.some((k) => k.kind === state.errorKind) ? state.errorKind : '';
  const root = $('errors-body');
  if (!data.errors.length) {
    root.replaceChildren(empty('No errors in this range.'));
    return;
  }
  const head = h('tr', {}, ['When (your time)', 'Session', 'Job', 'Strategy', 'Kind', 'Message'].map((t) => h('th', { text: t })));
  const rows = data.errors.map((e) =>
    h(
      'tr',
      {},
      h('td', { text: f.dateTime(e.ts, f.LOCAL_TZ), title: `${f.dateTime(e.ts, f.NY)} New York` }),
      h('td', { text: e.trading_date ? f.dayLabel(e.trading_date) : f.DASH }),
      h('td', { text: e.job || f.DASH }),
      h('td', { text: e.strategy || f.DASH }),
      h('td', {}, h('code', { text: e.kind })),
      h('td', { class: 'wrap-text' }, withCode(e.message), e.traceback ? h('details', {}, h('summary', { text: 'Traceback' }), h('pre', { text: e.traceback })) : null),
    ),
  );
  root.replaceChildren(
    h('div', { class: 'table-wrap' }, h('table', {}, h('thead', {}, head), h('tbody', {}, rows))),
    h('p', { class: 'muted more', text: `Showing ${data.errors.length} of ${data.total}. Every error was also sent to Discord when a webhook is set.` }),
  );
}

// ---------------------------------------------------------------- job history

function renderJobs(data) {
  const root = $('jobs-body');
  if (!data.sessions.length) {
    root.replaceChildren(empty('No job has run yet. Start the scheduler, or run `python -m papertrade decide` before the open.'));
    return;
  }
  const word = { done: 'Done', skipped: 'Did nothing', upcoming: 'Not due yet', due: 'Due now', missing: 'Did not run' };
  const cell = (session, c) => {
    let hint = null;
    if (c.status === 'done') hint = `${f.clockSec(c.ran_at)} New York. ${stepCounts(c)}`;
    else if (c.status === 'skipped') hint = c.reason || c.summary;
    else if (c.status === 'missing') hint = c.job === 'decide' ? 'No decision was made for this session.' : `Run \`python -m papertrade ${c.job} --date ${session}\``;
    return h('td', {}, h('span', { class: 'status' }, icon(c.status, word[c.status]), word[c.status]), hint ? h('div', { class: 'muted' }, withCode(hint)) : null);
  };
  root.replaceChildren(
    h(
      'div',
      { class: 'table-wrap' },
      h(
        'table',
        {},
        h('thead', {}, h('tr', {}, h('th', { text: 'Session' }), h('th', { text: 'Decide' }), h('th', { text: 'Settle' }), h('th', { text: 'Mark' }))),
        h('tbody', {}, data.sessions.map((row) => h('tr', {}, h('td', { text: f.dayLabel(row.date) }), row.jobs.map((c) => cell(row.date, c))))),
      ),
    ),
    h('p', { class: 'muted more', text: `The first job ran for the session of ${f.dayLabel(data.experiment_start)}.` }),
  );
}

// ---------------------------------------------------------------- range controls

function updateRangeControls() {
  for (const button of document.querySelectorAll('.range button')) button.setAttribute('aria-pressed', String(button.dataset.range === state.range));
  const dates = state.overview?.equity_dates || [];
  const range = rangeParams();
  $('range-note').textContent = dates.length
    ? `Everything below covers ${range.start === dates[0] ? 'every session since the first valuation' : `the sessions from ${f.dayLabel(range.start)}`} up to now (${f.dayLabel(range.start)} to ${f.dayLabel(dates[dates.length - 1])} valued so far).`
    : 'Nothing has been valued yet.';
}

// ---------------------------------------------------------------- start

function debounce(fn, ms) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

function init() {
  applyTheme(store.get('theme', null));
  $('theme').addEventListener('click', () => {
    const next = currentTheme() === 'dark' ? 'light' : 'dark';
    store.set('theme', next);
    applyTheme(next);
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => applyTheme(store.get('theme', null)));
  $('refresh').addEventListener('click', () => refresh());
  $('auto').checked = store.get('auto', true);
  $('auto').addEventListener('change', (e) => store.set('auto', e.target.checked));
  for (const button of document.querySelectorAll('.range button')) {
    button.addEventListener('click', () => {
      state.range = button.dataset.range;
      state.decisionLimit = 50;
      store.set('range', state.range);
      refresh();
    });
  }
  $('strategy-select').addEventListener('change', (e) => {
    state.strategy = e.target.value;
    store.set('strategy', state.strategy);
    loadStrategy();
  });
  $('stock-select').addEventListener('change', (e) => {
    state.stock = e.target.value;
    store.set('stock', state.stock);
    loadStock();
  });
  $('decision-strategy').addEventListener('change', (e) => {
    state.decisionFilter = e.target.value;
    state.decisionLimit = 50;
    store.set('decisionFilter', state.decisionFilter);
    loadDecisions();
  });
  $('decision-problems').addEventListener('change', (e) => {
    state.problemsOnly = e.target.checked;
    state.decisionLimit = 50;
    store.set('problemsOnly', state.problemsOnly);
    loadDecisions();
  });
  $('error-kind').addEventListener('change', (e) => {
    state.errorKind = e.target.value;
    loadErrors();
  });
  $('equity-table-toggle').addEventListener('click', (e) => {
    const table = $('equity-table');
    table.hidden = !table.hidden;
    e.currentTarget.setAttribute('aria-expanded', String(!table.hidden));
    e.currentTarget.textContent = table.hidden ? 'Show as a table' : 'Hide the table';
  });
  const dialog = $('decision-dialog');
  $('dialog-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => {
    if (e.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', hideTip);

  const redraw = debounce(() => {
    drawEquity();
    drawStrategyChart();
    drawStock();
  }, 150);
  let lastWidth = window.innerWidth;
  window.addEventListener('resize', () => {
    if (window.innerWidth !== lastWidth) {
      lastWidth = window.innerWidth;
      redraw();
    }
  });
  window.setInterval(() => {
    if ($('auto').checked && document.visibilityState === 'visible' && !dialog.open) refresh();
  }, 60000);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && $('auto').checked && Date.now() - state.lastRefresh > 60000) refresh();
  });
  refresh();
}

init();
