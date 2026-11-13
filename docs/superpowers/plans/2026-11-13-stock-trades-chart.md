# Stock Trades Chart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A dashboard "Stocks" section: one stock's daily close with every strategy's buy/sell fills marked, plus a trade table.

**Architecture:** A new read-only `/api/stock` endpoint (`queries.stock`) returns the price series and fills for one symbol. The front end adds a section in `index.html`, extends `lineChart` with markers and a non-zero y-axis, and renders it from `app.js` alongside the other sections on each refresh.

**Tech Stack:** Python stdlib `sqlite3` + `http.server` (existing), vanilla ES modules with hand-drawn SVG (existing). No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-13-stock-trades-chart-design.md`

## Global Constraints

- Read-only: the endpoint uses the existing read-only connection; it must appear in `ENDPOINTS` in `tests/test_dashboard.py` so the no-write test covers it.
- Prices: `bars` with `timeframe = '1Day' AND adjustment = 'raw'`, `close`, keyed by `session_date`.
- Minimum price window: 60 sessions ending at the range end (or the latest bar).
- Defaults: non-random strategies on; random agents one toggle, off; random markers in the `--band` grey.
- Table cap: newest 200 rows, with "Showing 200 of N trades" when cut.
- Reuse: `_range_sql`, `_rows`, `strategy_types`, `q.NotFound`, `state.slots`/`k{slot}` classes, `legendButton`, `showTip`/`tipRow`, `h`/`s`, `format.js`.
- Files are CRLF; keep line endings.

## Review Focus

1. A stock with no trades in the range: price line still drawn, no markers, table says there are no trades in this range.
2. A short experiment (1–4 sessions) with range "5 sessions": the price line still spans 60 sessions (test in Task 1).
3. Random agents switched on: hundreds of markers on one day must not hide the price line (markers small, semi-transparent) and the table cap applies.
4. A symbol outside the universe or missing: 404 / 400, not 500 (test in Task 1).
5. Dark mode: markers use the existing `k{slot}` colour variables and `--band`, so both themes work.

---

### Task 1: `/api/stock` endpoint

**Files:**
- Modify: `papertrade/dashboard/queries.py` (new function near `equity()`)
- Modify: `papertrade/dashboard/server.py` (`self._api` dict)
- Test: `tests/test_dashboard.py`

**Interfaces:**
- Produces: `GET /api/stock?symbol=SPY[&start=YYYY-MM-DD][&end=YYYY-MM-DD]` →
  `{"symbol": str, "dates": [iso], "close": [float], "trades": [{"trading_date", "strategy", "strategy_type", "side", "qty", "fill_price", "notional", "total_cost"}]}`; trades newest first (trading_date DESC, strategy ASC). Missing `symbol` → 400; symbol not in `settings.universe` → 404.

- [ ] **Step 1: Write the failing test** `test_stock_prices_and_trades(exp)` and add `"/api/stock?symbol=SPY"` to `ENDPOINTS`:

```python
def test_stock_prices_and_trades(exp):
    status, d = exp.get("/api/stock?symbol=SPY")
    assert status == 200 and d["symbol"] == "SPY"
    assert len(d["dates"]) == len(d["close"]) >= 60 and d["dates"] == sorted(d["dates"])
    conn = sqlite3.connect(exp.db_path)
    n = conn.execute("SELECT COUNT(*) FROM fills WHERE symbol = 'SPY'").fetchone()[0]
    assert n > 0 and len(d["trades"]) == n
    assert [t["trading_date"] for t in d["trades"]] == sorted((t["trading_date"] for t in d["trades"]), reverse=True)
    assert {"strategy", "strategy_type", "side", "qty", "fill_price", "notional", "total_cost"} <= d["trades"][0].keys()
    # a one-session range still gets 60 sessions of price, and only that session's trades
    _, last = exp.get(f"/api/stock?symbol=SPY&start={PLAYED[-1].isoformat()}")
    assert len(last["dates"]) >= 60 and {t["trading_date"] for t in last["trades"]} <= {PLAYED[-1].isoformat()}
    assert exp.get("/api/stock?symbol=ZZZ")[0] == 404
    assert exp.get("/api/stock")[0] == 400
```

- [ ] **Step 2: Run it to verify it fails**
  Run: `.venv/Scripts/python -m pytest tests/test_dashboard.py -q -k "stock or every_endpoint"` — Expected: FAIL (unknown endpoint 404).

- [ ] **Step 3: Implement `stock(conn, settings, symbol: str, start: date | None, end: date | None, min_sessions: int = 60) -> dict[str, Any]`** in `queries.py`.
  Price window: take the last `min_sessions` raw daily session_dates `<= end` (or all up to the latest bar when `end` is None); the window starts at the earlier of that and `start`. Trades: `fills` for the symbol filtered by `_range_sql("trading_date", start, end)`, `strategy_type` from `strategy_types(conn)`. Raise `NotFound` for a symbol not in `settings.universe`. In `server.py` add `"stock": self._stock`, mirroring how `_strategy` requires its `name` param (400 when missing).

- [ ] **Step 4: Run tests to verify they pass**
  Run: `.venv/Scripts/python -m pytest tests/test_dashboard.py -q` — Expected: all pass.

- [ ] **Step 5: Commit** — `git add papertrade/dashboard/queries.py papertrade/dashboard/server.py tests/test_dashboard.py && git commit -m "Add /api/stock: one stock's daily closes and fills"`

### Task 2: Stocks section in the page

**Files:**
- Modify: `papertrade/dashboard/static/charts.js` (`lineChart`)
- Modify: `papertrade/dashboard/static/index.html` (nav link + section)
- Modify: `papertrade/dashboard/static/app.js` (state, load, render, events)
- Modify: `papertrade/dashboard/static/style.css` (marker styles only if needed)

**Interfaces:**
- Consumes: `/api/stock` from Task 1; `overview.universe`, `overview.market_symbol`, `overview.strategies[{name, type, slot}]`.
- Produces: `lineChart` cfg gains `zeroBaseline: boolean` (default `true`; `false` = y range from the data only) and `markers: [{ i: number, y: number, kind: 'buy'|'sell', slot: number|null, tip: Node[] }]` (`slot: null` → band grey). Existing callers unchanged.

- [ ] **Step 1: Extend `lineChart`** with `zeroBaseline` and `markers` as above: markers are small triangles (▲ buy pointing up, ▼ sell pointing down) at `(X(i), Y(y))`, included in the y-range, drawn above the lines, with `opacity ≈ 0.85`; hovering a marker calls `showTip(tip, …)` / `hideTip()`. Update the cfg doc comment.

- [ ] **Step 2: Add the section** to `index.html` after `#strategy`: nav `<li><a href="#stocks">Stocks</a></li>`; `<section id="stocks">` with a `section-head` containing `<label class="field">Stock <select id="stock-select"></select></label>`, a `.panel` holding `<div id="stock-legend" class="legend">`, `<div id="stock-chart" class="chart">`, and `<div id="stock-trades" class="table-wrap">`, plus one `secondary measure` line explaining markers and unadjusted prices.

- [ ] **Step 3: Wire it in `app.js`:** `state.stock` (stored like `range`, default `overview.market_symbol`), `state.stockHidden` (Set, default contains `'random'`); fill `#stock-select` from `overview.universe`; fetch `api('stock', { ...rangeParams(), symbol: state.stock })` with the other requests in the main refresh and on select change; render the line (`zeroBaseline: false`, `yFormat` money, price series in a neutral slot), legend buttons for each non-random strategy that has trades in this stock plus one "Random agents (N)" button, markers for visible strategies with tips built from `tipRow`, and the trade table (Date, Strategy with `k{slot}` swatch, Side, Qty, Fill price, Amount, Costs) capped at 200 rows with the note. Toggling a legend button re-renders without refetching.

- [ ] **Step 4: Verify in the browser:** run `.venv/Scripts/python -m papertrade dashboard --config <test or real config>`; open `http://127.0.0.1:8050/#stocks`; check SPY shows a 60-session price line with markers for `local_analyst` and the baselines, the random switch adds grey markers, hover shows the tip, the table matches, dark mode reads. Run `.venv/Scripts/python -m pytest -q` — Expected: only the known `test_config` failure caused by the local `config.yaml` edit.

- [ ] **Step 5: Commit** — `git add papertrade/dashboard/static docs/superpowers && git commit -m "Dashboard: Stocks section with buy/sell markers per strategy"`
