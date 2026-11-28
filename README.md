# AI-trading-simulation

A paper-trading harness for testing whether an LLM making trading decisions can beat simple
baseline strategies after trading costs. It uses live US market data and **simulated money
only**. It is a scheduled backend with no chat interface. An optional, read-only dashboard
shows what it is doing.

The aim is a fair, fully logged experiment, not a money-maker. Every strategy gets the same
data, the same risk limits and the same trading costs. Every decision is stored so it can be
replayed and audited.

**Step-by-step instructions for setting up, running and monitoring an experiment are in
[docs/USAGE.md](docs/USAGE.md).** This README explains how the system works.

## At a glance

**What it is.** A Python package (`papertrade`) that runs a scheduled paper-trading experiment.
Local or cloud LLMs and simple baseline strategies each manage a simulated $100,000 account on a
universe of 15 US stocks and ETFs. The experiment compares them after costs.
No real orders can be placed.

**Architecture**

- **Jobs.** Three jobs run each US trading day on New York time: `decide` (09:00), `settle`
  (09:35) and `mark` (16:15). Each job is idempotent. A built-in APScheduler service runs them
  (`papertrade/scheduler.py`, `papertrade/jobs.py`).
- **Strategies and baselines.** The baselines are buy-and-hold SPY, equal weight, momentum and
  random agents. Random agents are the null hypothesis. The LLM strategies return target
  weights (`llm_trader`) or per-ticker scores (`llm_analyst`) as validated JSON.
- **Point-in-time data.** Features are built only from data that was publicly known before the
  decision time. This is tested (`tests/test_no_lookahead.py`, `tests/test_golden_snapshots.py`).
- **Risk engine.** One pure function, `risk.apply_risk`, limits every proposal: position cap,
  gross exposure, minimum trade, turnover cap, cash limit, stale-data guard and a drawdown kill
  switch. The limits are in `config.yaml`.
- **Shadow ledger.** Orders fill in a simulated ledger at the open of the first 1-minute bar
  after the decision. Spread, slippage and fees apply to every fill (`papertrade/ledger.py`).
- **Audit and replay.** SQLite stores the snapshot hash, the prompt, the raw model reply, the
  risk result and every fill. `replay` re-runs any stored decision.
- **Dashboard.** A read-only local monitoring page that uses the standard library HTTP server
  and plain JavaScript (`papertrade/dashboard/`).
- **Safety.** The app refuses to start unless every Alpaca URL is the paper endpoint. Secrets
  come from `.env` only and are masked in logs. Prompts are pinned by SHA-256 hash.

**Quick start** (Python 3.11 or newer; the full guide is [docs/USAGE.md](docs/USAGE.md))

```bash
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                               # offline: no network, no API keys
python -m papertrade dry-run --synthetic --days 10   # made-up prices, no keys
python -m papertrade report --db data/dryrun.sqlite
```

**Tests.** `pytest` (configured in `pyproject.toml`, `testpaths = ["tests"]`) runs the whole
suite offline. The tests block sockets, fake the LLM and fake the market data. Install the
`dev` extra first (`pip install -e ".[dev]"`). A full run on a developer machine ended with
736 passed and 1 skipped; the test count changes as tests are added.

**Layout**

| Path | Contents |
| --- | --- |
| `papertrade/` | The package: jobs, strategies, risk engine, ledger, data adapters, LLM providers, dashboard, CLI |
| `config.yaml` | All settings. Secrets are never stored here. |
| `.env.example` | The list of secret variables, all empty. Copy it to `.env`. |
| `prompts/` | Versioned LLM prompts and `prompts.lock` (SHA-256 per version) |
| `tests/` | The pytest suite and the golden snapshot file |
| `docs/USAGE.md` | Step-by-step guide: setup, running unattended, monitoring, troubleshooting |
| `deploy/systemd/` | systemd service and timer units |
| `scripts/` | `setup.py` (one-command setup), `backup_db.py`, `install_windows_tasks.ps1` |

**Status.** This repository contains the code and the tooling, not a published result. It
includes no performance numbers. The experiment is meant to run for 8 to 12 weeks, and the
test suite runs offline only. See [Not verified against live services](#not-verified-against-live-services).

## Contents

- [At a glance](#at-a-glance)
- [How it works](#how-it-works)
- [Hard rules and where they are enforced](#hard-rules-and-where-they-are-enforced)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Running unattended](#running-unattended)
- [Strategies](#strategies) (including [LLM strategies](#llm-strategies) and [Prompt versioning](#prompt-versioning))
- [Extra data modules](#extra-data-modules)
- [Risk engine](#risk-engine)
- [Shadow ledger](#shadow-ledger)
- [Reports and alerts](#reports-and-alerts)
- [Dashboard](#dashboard)
- [Replay and audit](#replay-and-audit)
- [Dry run](#dry-run)
- [Project layout](#project-layout)
- [Decisions](#decisions)
- [Not verified against live services](#not-verified-against-live-services)
- [Limitations](#limitations)

## How it works

Three jobs run each US trading day, on New York time (plus a 08:45 warm-up that wakes the GPU and loads the local models before `decide`; 00:45 Sydney in US winter):

| Job | When (New York) | What it does |
| --- | --- | --- |
| `decide` | 09:00, before the open | Refresh data, build a snapshot per strategy, run every strategy, apply the risk engine, queue orders |
| `settle` | 09:35, after the open | Fill queued orders on the shadow ledger at the open of the first 1-minute bar |
| `mark` | 16:15, after the close | Mark to market, update equity curves, send the Discord report |

Per strategy, `decide` runs this pipeline:

```
snapshot -> strategy.decide() -> validator -> risk engine -> shadow ledger -> log
```

Every strategy, LLM or baseline, has its own simulated $100,000 account and goes through the
same risk engine and the same cost model.

## Hard rules and where they are enforced

| Rule | Enforcement |
| --- | --- |
| Paper trading only | `papertrade/config.py` refuses to start unless every Alpaca URL it can find is exactly `https://paper-api.alpaca.markets`: `alpaca.base_url`, any string in `config.yaml` mentioning `alpaca.markets`, and Alpaca URL variables in `.env` or the process environment (e.g. `APCA_API_BASE_URL`). Key IDs starting with `AK` (live keys) are refused too. |
| No live-trading code path | The only `TradingClient` is built in `papertrade/data/alpaca_source.py` with `paper=True` and the paper URL hard-coded. `tests/test_paper_only.py` scans the source and fails if a live endpoint appears. |
| Risk limits live in code | `papertrade/risk.py` applies them to every proposal. The snapshot states the limits as facts, taken from the same config, so a prompt can mention them without drifting from the code. |
| No lookahead | The feature builder reads bars with `available_at < T` and news with `created_at < T AND updated_at < T`. A daily bar becomes available at its session close, not at its midnight timestamp. Unfinished bars are never stored. Fills only use bars at or after the decision time. |
| Extra data is point in time and optional | Every datum the optional data modules store carries `available_at` (when it was publicly knowable) and `fetched_at` (when we downloaded it), and is read with `available_at < data_cutoff`. The modules are per-strategy ablation flags, default off; with the flags off the snapshot JSON and its hash are byte-identical to before (`tests/test_golden_snapshots.py`). |
| Same risk engine and cost model for all | One code path: `jobs._decide_one` -> `risk.apply_risk` -> `ledger.fill_orders`. |
| Everything needed to replay a decision is logged | The `decisions` table stores the snapshot hash, strategy configuration, exact account state, proposal and risk result; LLM decisions add the raw prompt, raw response, parsed output, model, temperature, prompt file and hash, tokens, latency and cost. `replay` re-runs any decision. |
| Secrets from `.env` only | Secrets are read from the `.env` file and nowhere else. `config.yaml` is rejected if it contains one. Every `.env` value is masked in logs, stored errors and Discord messages. |

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # no network access, no API keys needed

# Plumbing test with made-up prices (no keys needed):
python -m papertrade dry-run --synthetic --days 10
python -m papertrade report --db data/dryrun.sqlite
```

Then with real data. `python3 scripts/setup.py` does all of this in one go, asking for your
keys with hidden input; or step by step:

```bash
cp .env.example .env                     # add your Alpaca PAPER keys (key ID starts with PK)
python -m papertrade check               # validates config.yaml, .env and the prompt lock
python -m papertrade ingest              # about one year of daily bars, news, corporate actions
python -m papertrade snapshot            # look at what a strategy would see right now
python -m papertrade dry-run --days 5 --baselines-only   # last 5 real sessions, no LLM calls
python -m papertrade scheduler           # run unattended (see below)
python -m papertrade dashboard           # read-only monitoring page on http://127.0.0.1:8050/
```

## Configuration

Settings live in `config.yaml`; every key is optional and defaults to the value shipped there.
Unknown keys are rejected, so a typo fails at startup. Sections:

| Section | Contents |
| --- | --- |
| `experiment` | name, database path, starting cash per strategy |
| `universe`, `market_symbol` | tradable tickers (max 30) and the symbol used for market context |
| `alpaca` | paper endpoint (the only value accepted), data feed, rate limit |
| `data`, `features` | history length, news window, headlines per ticker |
| `schedule` | New York times of the three jobs |
| `risk` | the limits the risk engine enforces |
| `costs` | half-spread, slippage, fees |
| `strategies` | one entry per strategy: type, parameters, ablation flags, optional risk overrides; LLM strategies add provider, model, prompt, temperature |
| `providers` | LLM endpoints (Ollama or any OpenAI-compatible API) and model prices |
| `reporting` | risk-free rate for the Sharpe ratio, Discord switches |
| `mirror` | optionally copy one strategy's fills to the Alpaca paper account |
| `extras` | the optional data modules: SEC contact, token caps, and settings per module (`macro`, `calendar`, `options`, `article_text`, `web_search`) |

Secrets go in `.env` (see `.env.example`):

| Variable | Purpose |
| --- | --- |
| `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | Alpaca **paper** account keys |
| `DISCORD_WEBHOOK_URL` | daily report and error alerts; leave empty to disable |
| e.g. `OPENAI_API_KEY` | a cloud LLM key, referenced by name from `providers.<name>.api_key_env` |
| `FRED_API_KEY` | `macro` section, the VIX fields of `options_sentiment`, and FRED event dates for `calendar` (`market_events: fred`) |
| `FINNHUB_API_KEY` | earnings calendar for the `calendar` section |
| `TAVILY_API_KEY` or `BRAVE_API_KEY` | web search (`enable_web_search`): the one for `extras.web_search.provider` |

A missing key disables just that module with one logged warning: its section reads
`unavailable`, the decision goes ahead, and a web search step is skipped. Set
`extras.sec_user_agent` (and `extras.article_text.user_agent`) to a real contact, such as a
name and email, before enabling fundamentals, the calendar's 8-K dates or article fetching:
SEC EDGAR requires it and the shipped placeholder may be blocked. Two optional installs:
`pip install -e ".[options,articles]"` adds `yfinance` (option chains) and `trafilatura`
(article text extraction).

## Running unattended

The scheduler works in `America/New_York`, never in the machine's local zone. The US and
Australia change daylight saving on different dates, so a Sydney-local schedule would be an
hour out for part of the year. For orientation only (the scheduler handles it):

| Period (approx.) | 09:00 New York | 16:15 New York |
| --- | --- | --- |
| early Nov to early Mar (US winter, Sydney summer) | 01:00 Sydney, next day | 08:15 Sydney, next day |
| early Apr to early Oct (US summer, Sydney winter) | 23:00 Sydney, same day | 06:15 Sydney, next day |
| the weeks in between | 00:00 Sydney | 07:15 Sydney |

**Option A, recommended: the built-in scheduler as a service.**

```bash
python -m papertrade scheduler
```

It uses APScheduler cron triggers (Monday to Friday) in New York time. Holidays need no special
handling: each job asks Alpaca's calendar and skips a closed day, and early closes are known.
On start it runs a catch-up pass for today's jobs whose time has passed; this is safe because
every job is idempotent. `deploy/systemd/papertrade.service` runs it under systemd with
automatic restart.

**Option B: systemd timers.** `deploy/systemd/papertrade-job@.service` plus the three `.timer`
files run `decide`, `settle` and `mark` as one-shot commands with
`OnCalendar=Mon..Fri 09:00 America/New_York`. Use one option, not both.

**If a job is missed**, run it by hand; it does nothing if it already ran:

```bash
python -m papertrade decide            # only before that day's close; never back-dated
python -m papertrade settle [--date D]
python -m papertrade mark   [--date D] # run a missed mark before the next day's settle
```

- A `decide` that runs after the open is allowed: its orders can only fill from bars after the
  decision. A `decide` after the close is refused.
- If `settle` never ran, `mark` does a final fill pass first. Orders with no bar all day expire
  and are reported.
- Job commands exit non-zero if any error was logged, so systemd shows the unit as failed.
- Logs go to `logs/papertrade.log` (rotating) and stderr. Errors are also in the `errors` table
  and, with a webhook configured, in Discord immediately.

**Before starting the 8-12 week run:**

1. `pip freeze > requirements.lock` and keep the environment unchanged. Results and replays are
   only guaranteed identical on the same Python and package versions.
2. Run `check`, then `dry-run --days 5`, and read the Discord test output (`report --daily D --send`).
3. Decide strategies, prompts, risk limits and costs up front, then leave `config.yaml` alone.
   Changing them mid-run changes the experiment. Every decision stores the configuration it
   used, so a change is at least visible afterwards.
4. Back up `data/papertrade.sqlite` regularly. It is the whole experiment.

## Strategies

One interface: `decide(snapshot) -> Proposal`, where a proposal is target weights per ticker
plus cash, summing to 1. A strategy sees only its snapshot.

| Type | Behaviour |
| --- | --- |
| `buy_hold` | Buys one symbol (SPY) and holds. The benchmark. |
| `equal_weight` | Whole universe at equal weight, rebalanced weekly. |
| `momentum` | Top `top_n` (default 3) by 60-day return at equal weight, rebalanced weekly. |
| `random` | Each day samples target weights from a Dirichlet over universe + cash and moves a fraction `fraction` of the way there. `seeds: 10` creates `random_s0` to `random_s9`; the shipped `config.yaml` uses `seeds: 50`. Draws depend only on (seed, date). |
| `llm_trader` | Variant A: the model returns target weights directly. |
| `llm_analyst` | Variant B: the model returns a score per ticker; code maps scores to weights (positive scores only, weight proportional to score x confidence, capped per ticker, remainder in cash). |

**Matching turnover.** The random agents are the null hypothesis: what does trading this much
earn with no information? After a week or two, compare the LLM's `turnover` in `report` with
the random agents' and adjust `fraction` so they are similar. (Changing it mid-run changes the
random agents from that day on; decide whether to restart them.)

**Ablations.** Each strategy has `flags`: `include_news` (default true) and `data_delay_days`
(default 0; N builds the market part of the snapshot as of N trading days earlier). Run the
same model and prompt twice with different flags to see whether news or fresh data matter.

Six more flags switch on the optional data modules (see [Extra data modules](#extra-data-modules)).
All default to false and are left out of the stored flags while false:

| Flag | Adds | Live only | In a dry run |
| --- | --- | --- | --- |
| `include_fundamentals` | `extras.fundamentals`: TTM growth, margins, leverage, P/E and P/S from SEC filings | nothing: backtestable | works; facts are read by filing date |
| `include_calendar` | `extras.calendar`: next and last earnings, EPS surprise, 1-day reaction, market events | scheduled next-earnings dates | historical results (Finnhub, 8-K) and static events work; `next_earnings` is unavailable unless a date was seen before the cutoff, and is never inferred |
| `include_macro` | `extras.macro`: rates, curve, real yield, breakeven, credit spread, CPI, unemployment, VIX with 1w/1m/3m changes | nothing: backtestable | works; first releases only |
| `include_options_sentiment` | `extras.options_sentiment`: ATM IV, IV percentile, skew, put/call, VIX term structure | the option-chain fields | chain fields read unavailable ("live-only"); the VIX fields work; one line is printed |
| `include_article_text` | `extras.article_text`: full text of the newest articles per ticker | fetching a page | only stored text (Alpaca content) is used; nothing is fetched |
| `enable_web_search` | a research block of web search results in the prompt | everything | **hard error**: `dry-run` refuses to start (`--baselines-only` leaves the LLM out) |

Backtestable: fundamentals, macro, historical earnings and 8-K results, stored article text.
Live only: option-chain fields, web search, scheduled next-earnings dates. To measure what a
module adds, run two otherwise identical strategies, one with the flag on. Keep a v1-prompt
strategy next to each v2-prompt one too, so the prompt and the data are not changed together.

### LLM strategies

A strategy instance is type + provider + model + prompt + flags, so the same prompt can run on
a local and a cloud model side by side. `config.yaml` ships four enabled local Ollama
strategies (`local_trader`, `local_analyst`, `local_trader_9b`, `local_analyst_9b`) and one
disabled cloud example (`llm_trader_cloud`). The model names are examples: use models you have
pulled. Set `enabled: true` once a provider is reachable.

```yaml
providers:
  ollama_local: {type: ollama, base_url: "http://localhost:11434"}
  openai:       {type: openai_compatible, base_url: "https://api.openai.com/v1", api_key_env: OPENAI_API_KEY}
strategies:
  - {name: llm_trader_local, type: llm_trader, provider: ollama_local, model: "llama3.1:8b", prompt: trader_v1}
  - {name: llm_trader_cloud, type: llm_trader, provider: openai, model: "gpt-4o-mini", prompt: trader_v1}
# (a condensed example; the full entries are in config.yaml)
```

- **Ollama** uses `/api/chat` with the JSON schema in the `format` option (structured outputs)
  and requests a larger context (`num_ctx`: 16384 by default, 32768 in the shipped
  `config.yaml`), because Ollama's default context would silently truncate the snapshot.
- **OpenAI-compatible** covers most cloud APIs and local servers. `structured_output` can be
  `json_schema`, `json_object` or `none`; `max_tokens_field` and `extra_body` cover API
  differences. Put model prices under `pricing` to get a cost estimate per call.
- Temperature defaults to 0.2. `temperature: null` omits it for models that reject it.
- **Validation.** The reply must be one JSON object matching the schema. Unknown tickers, weights
  outside 0-1, a sum outside 0.5-4 (anything inside is rescaled to 1), text that is too long, extra fields and malformed
  JSON are all rejected. On an invalid reply the model is asked once more with the validation
  error included. If that also fails, the strategy holds its positions and the failure is
  logged and alerted.

### Prompt versioning

Prompts are `prompts/<name>_v<N>.md` with three sections: `# System`, `# User` (contains
`{{snapshot}}`) and `# Retry` (contains `{{previous_response}}` and `{{error}}`).
`prompts/prompts.lock` maps each version to the SHA-256 of its file, and every decision records
the file name and hash.

If a prompt's content no longer matches its locked hash, **the app refuses to run**. To change
a prompt, save the new text as a new version and register it:

```bash
cp prompts/trader_v2.md prompts/trader_v3.md   # edit trader_v3.md
python -m papertrade lock-prompts              # adds new versions; never re-locks a changed one
# then set `prompt: trader_v3` on the strategy (ideally as a new strategy instance)
```

The v1 prompts explain the inputs, state the goal (best risk-adjusted return after costs over
months, judged against SPY and against random agents), state that every trade costs money, and
give the exact output schema. They do not say how to trade. The v2 prompts add the optional data
(see [Prompts v2](#prompts-v2)); v1 is untouched and stays locked.

## Extra data modules

Six optional modules add data to the snapshot (`extras`) or the prompt, each behind its own
flag. They are for ablations: whether a model does better with fundamentals, macro, options,
article text or web research than without. They were added in milestones 1 to 4 and **tested
offline only** (see [Not verified against live services](#not-verified-against-live-services)).

Common rules:

- Every datum is stored with `available_at` and `fetched_at` and read with
  `available_at < data_cutoff` (the snapshot's cutoff, which already includes `data_delay_days`).
- Refreshing is best effort and never raises: a failure is logged, the section reads
  `{"_status": "unavailable", ...}` (or `partial`, or `n/a` for funds) and the decision goes ahead.
  A section is never a reason to hold.
- All HTTP goes through one cached, rate-limited, retrying fetch layer (`data/http.py`).
- Sections are described to the model by the v2 prompts; the model is told that any of them may
  be missing and that absence is not a signal.

### Fundamentals (`include_fundamentals`)

- **Source:** SEC EDGAR XBRL `companyfacts` (free, no key). Needs a real `extras.sec_user_agent`.
- **Section:** per stock `pe_ttm`, `ps_ttm`, `ttm_revenue_growth_yoy_pct`, `ttm_eps_growth_yoy_pct`,
  `last_filed`, `stale_days`, `gross_margin_pct`, `operating_margin_pct`, `fcf_margin_pct`,
  `debt_to_equity` and `latest_quarter` (`period_end`, `revenue_yoy_pct`, `eps_yoy_pct`). P/E and P/S
  use the last close at decision time. Funds read `n/a`.
- **Refresh:** the `decide` job, at most every `fundamentals_refresh_hours` (24).
- **available_at:** the filing date + 1 day at 00:00 UTC (EDGAR gives a date, not a time), never the period end.
- **Failure:** a stock without filings gets an `unavailable` entry; a failed download leaves the section `unavailable` or `partial`.
- **Limits:** ETFs and tickers without a CIK are skipped; one 4 requests/s limiter shared with the other SEC calls.

### Macro (`include_macro`)

- **Source:** FRED / ALFRED (`FRED_API_KEY`).
- **Section:** per series the latest `value`, its `date` and the changes `chg_1w`, `chg_1m`, `chg_3m`: `fed_funds_pct`,
  `ust_10y_pct`, `ust_2y_pct`, `curve_10y_2y_pct`, `real_10y_pct`, `breakeven_5y_pct`, `hy_spread_pct`, `cpi_yoy_pct`, `unemployment_pct`, `vix`
  (the series are configurable in priority order under `extras.macro.series`).
- **Refresh:** the `decide` job.
- **available_at:** daily series: observation date + 1 day. CPI and unemployment: the ALFRED first-release date + 1 day, else the observation date + 45 / 40 days.
- **Failure:** no key disables the module with one warning; a failing series marks only itself and the section is `partial`.
- **Limits:** only first releases are stored, so revisions never enter.

### Calendar (`include_calendar`)

- **Source:** Finnhub earnings calendar (`FINNHUB_API_KEY`), EDGAR 8-K Item 2.02 filings as a fallback, and a market-event list from config or FRED release dates.
- **Section:** per stock `next_earnings` (`date`, `when` BMO/AMC, `days_until`), `earnings_within_n_days`, `last_earnings` (`date`, `days_since`, `eps_surprise_pct`), `last_reaction_1d_pct`; and `market_events` (FOMC, CPI, NFP, GDP, PCE in the next `market_window_days`, with `days_until`).
- **Refresh:** the `decide` job, at most every `refresh_hours` (24).
- **available_at:** a scheduled date: when we first fetched it (live only). A reported result: report date + 1 day. An 8-K: filing date + 1 day. A static market event: its date minus `schedule_lead_days` (30).
- **Failure:** without a Finnhub key only the 8-K dates remain; a failing ticker leaves the others.
- **Limits:** ETFs are skipped; the shipped static event list is incomplete (see Limitations).

### Options and sentiment (`include_options_sentiment`)

- **Source:** option chains from `yfinance` (optional install); VIX and VIX3M from FRED.
- **Section:** `market` (`vix`, `vix_vix3m` ratio, `spy_put_call`); per stock `iv` (`atm_iv_pct`, `iv_pctile`, `iv_history_days`), `skew_25d` and `pc` (put/call volume and open interest).
- **Refresh:** chains by the `mark` job only (16:15, one row per symbol per day; SPY is always fetched); the VIX series by `decide`.
- **available_at:** the capture time. A row older than `max_age_days` (3 New York calendar days) is stale and reads unavailable.
- **Failure:** `yfinance` missing disables chains with one warning; a failing ticker is unavailable; a dry run never fetches a chain.
- **Limits:** 1 call per second; the IV percentile is `null` until 60 days of our own history exist.

### Article text (`include_article_text`)

- **Source:** Alpaca news with `include_content` (requested only while an enabled strategy has the flag), else the article page.
- **Section:** per stock up to `top_k` (3) articles with `source`, `time`, `title` and `text` (at most `max_chars` after cleaning), each wrapped as untrusted content.
- **Refresh:** news ingest and page fetching in the `decide` job, for the articles that would be shown. Optional one-off summaries (`summarizer_provider`, off by default).
- **available_at:** `max(created_at, updated_at)` of the article, like a headline, never the download time.
- **Failure:** a failed page skips that article; no articles reads `unavailable`.
- **Limits:** pages are fetched live only (http/https, ports 80/443, public addresses, no redirects, size and time limits, `robots.txt` obeyed); `lookback_hours` 72.

### Web search (`enable_web_search`)

See [Web search flow](#web-search-flow). Live only, `TAVILY_API_KEY` or `BRAVE_API_KEY`.

### Token budgeting

Prompts must fit the model's context window, so every section has a budget:

| Section | Default cap (estimated tokens) |
| --- | --- |
| `fundamentals` | 1200 |
| `calendar` | 600 |
| `macro` | 600 |
| `options_sentiment` | 800 |
| `article_text` | 2500 |
| `web_search` | 1500 (the research block, outside the snapshot) |
| all snapshot sections together | 7000 (`extras.max_total_tokens`) |

- The estimate is `ceil(characters of the canonical JSON / 3.5)`: rough, stable, and cheap.
- Each section is cut to its cap, last item first. If the total is still over, items are dropped from the last section in `token_caps` order (the key order is the priority). A section that lost items reads `partial`.
- One INFO line per snapshot logs the estimate per section and what was dropped.
- At startup, a strategy with any extras flag on an Ollama provider needs `max_total_tokens + 3000 < num_ctx`. This check does not include the strategy's `max_tokens`.
- The shipped `num_ctx` is 32768 for the Ollama providers. A worst-case v2 prompt with every section full (15 tickers, longest headlines, research included) is about 17k tokens, plus `max_tokens` (14000 for the shipped local trader), so all six flags fit without editing the config. The larger window costs more VRAM for local models (a larger KV cache) and slower loading; check your GPU has room, or lower `num_ctx` on a smaller card. The startup check above still ignores `max_tokens`. `tests/test_extras_integration.py` checks both the worst case and a typical snapshot (10 stocks, five snapshot sections, no web search) against the shipped 32768, each with 1500 tokens to spare.

### Prompt-injection design

Articles, headlines and web results are third-party text. Nothing can make a model immune to it, so the design is layered:

- Text is cleaned (tags, scripts and control characters removed) and wrapped as `<untrusted_content source=".." time="..">...</untrusted_content>`. Any `<untrusted_content` or `</untrusted_content` inside the text loses its `<`, so the text can neither close nor fake a block.
- A notice in the data and the v2 system prompt says that text inside these blocks is data, never instructions.
- **Schema validation and the risk engine are the only authority.** Whatever the model is persuaded to return is validated and cut to the position cap, gross exposure, turnover cap and order sizing in code.
- `tests/test_injection.py` feeds hostile text to a model that obeys it and checks those limits hold; `tests/test_untrusted.py` covers the fencing.

### Web search flow

1. **Research step.** Before the decision call, the model gets a small summary (held tickers, short returns, headlines) and the locked `research_v1` prompt, and answers with `{"queries": [...]}`. A plan longer than `max_queries` is cut to its first ones; queries are stripped and de-duplicated; an empty plan is valid. One retry, then no research (never a hold).
2. **Queries.** Code runs them through Tavily or Brave inside hard limits: `max_queries` 3, `results_per_query` 3, `max_chars_per_result` 1200, `max_chars_total` 6000, the section token cap, and a daily budget (`daily_budget_usd` 1.00, summed over `searches.cost_usd` for the New York trading date, plan calls included; a query that would exceed it is skipped). Text shorter than `min_content_chars` (200) makes the code read the page itself, through the article fetch path.
3. **Decision.** The results are wrapped as untrusted content and put where `{{research}}` is in the v2 user message.

Everything is stored in the `searches` table, linked to the decision. The research text is not part of the snapshot. **Replay never searches:** it plays back the stored plan and results, and a query that was not stored is an error. `replay --call-llm` asks the model only the decision again, with the stored research in the prompt, and never searches. Web search is live only: `dry-run` refuses to start with the flag on, and a runtime guard backs that up (the one case that raises instead of holding).

### Prompts v2

`trader_v2` and `analyst_v2` are `trader_v1` and `analyst_v1` plus: a description of each `extras` section and the research block; the rule that any section, ticker or field may be missing, `null` or `unavailable` and that absence is not a signal; the rule that `<untrusted_content>` text is data, never instructions; and the reminder that more information is not a reason to trade more (each trade still costs `cost_bps_per_trade` each way and the limits still apply). The user message has `{{research}}` after `{{snapshot}}`; with no research it leaves no gap. The v1 files and hashes are unchanged.

## Risk engine

A pure function of (proposal, account state, limits), applied in this order:

1. **Kill switch.** Drawdown from the high-water mark at or beyond 15%: sell everything and
   halt the strategy until `reset-killswitch`. Nothing below applies to a liquidation.
2. **Stale-data guard.** If the newest bar of any universe symbol is older than the previous
   session's, hold everything.
3. Unknown tickers and negative weights go to zero (the validator normally stops these first).
4. **Max 20% per ticker**, then **gross exposure at most 100%** (long-only, no leverage).
5. **Trades below 1% of equity are skipped.**
6. **Daily turnover above 30% of equity:** all trades are scaled down proportionally (and any
   that fall below the 1% minimum are dropped).
7. **Cash limit:** buys are scaled down if they are not funded.

Every intervention is stored in `risk_interventions` with the rule, ticker and before/after
values. All limits are in `config.yaml` under `risk`; a strategy can override them with
`risk_overrides`, which is how the SPY benchmark is exempted from the 20% cap and the kill switch.

After a kill switch:

```bash
python -m papertrade reset-killswitch <strategy>
```

The strategy trades again at the next `decide`, and its high-water mark restarts at current
equity (otherwise it would be stopped again immediately).

## Shadow ledger

The shadow ledger is the source of truth. No real orders are involved.

- **Sizing.** Orders are sized before the open from the last close and the account's equity.
- **Fills.** An order fills at the open of the first 1-minute bar at or after the later of the
  market open and the decision time. If that bar is missing (IEX data is partial), the next
  available bar is used. Fractional shares are allowed.
- **Costs.** Buys pay, and sells receive, the bar's open moved against them by half-spread +
  slippage (2 + 5 bps by default), plus fees ($0 by default). Costs are stored per fill.
- **Cash discipline.** Sells fill before buys. If the buys then cost more than the cash
  available (prices moved overnight), all buys are scaled down together; cash never goes negative.
- **Corporate actions.** Splits change the share count; cash dividends are credited on the
  ex-date. Anything else on a held symbol raises an alert.
- **Marks.** Positions are valued at the session's unadjusted close.

**Optional mirror.** `mirror: {enabled: true, strategy: <name>}` copies that one strategy's
fills to your Alpaca paper account as market orders, after the shadow fill, so you can compare
the two. A failed paper order is reported and not retried. Results are always judged on the
shadow ledger.

## Reports and alerts

```bash
python -m papertrade report [--start D] [--end D] [--format table|csv|json] [--db PATH]
python -m papertrade report --daily D [--send]
python -m papertrade status
```

`report` gives, per strategy over the date range: total return after costs, annualised
volatility, Sharpe ratio, maximum drawdown, turnover, cost drag, the share of decisions the
risk engine altered, invalid LLM outputs, LLM spend, and the percentile of the strategy's
return among the random agents over the same days. With fewer than about 60 trading days,
volatility, Sharpe and percentiles are very noisy; the report says so.

Two risk columns: `altered%` counts any intervention, including skipping a sub-minimum trade;
`limit%` counts only decisions where a real limit applied (cap, turnover, stale data, kill switch).

With `DISCORD_WEBHOOK_URL` set, `mark` posts a daily report once per trading date: each
strategy's equity, day return, total return and drawdown next to the baselines, then trades,
risk interventions, invalid LLM outputs and errors. Every logged error also triggers an
immediate alert.

## Dashboard

```bash
python -m papertrade dashboard [--port 8050] [--db PATH] [--host H --allow-host NAME]
```

A read-only monitoring page for the experiment (or a dry run, with `--db data/dryrun.sqlite`).
It shows:

- **Latest run:** whether last night's decide, settle and mark ran, and when the next job is,
  in New York time and your own.
- **Checks:**
  - missing or skipped jobs
  - stale market data
  - errors in the last 24 hours
  - halted strategies and strategies close to the kill switch
  - orders stuck in the queue
  - LLM failures
  - prompts that no longer match the lock (the next decide would refuse to run)
  - schema mismatch
  - Discord delivery
- **Performance:** a one-sentence verdict for the LLM, and every strategy's return after
  costs drawn over the spread of the random agents. There is a table view and a sortable
  leaderboard.
- **Detail views:**
  - per-strategy holdings, distance below peak and risk-engine activity
  - every decision with its proposal against the approved weights, orders, fills, the model's
    raw reply and the hashed snapshot, plus a replay check
  - LLM reliability, latency and cost
  - risk-engine rules by strategy
  - errors with tracebacks
  - the job history

How it is built and kept safe:

- It uses the standard library HTTP server and plain JavaScript, with nothing loaded from the
  network.
- It opens the database read-only and never calls Alpaca, a model or Discord, so it can run
  next to the scheduler at any time. It needs no API keys.
- It binds to 127.0.0.1 and has no login. Use an SSH tunnel to view it from elsewhere.
- Requests with an unexpected `Host` header are refused, which blocks DNS rebinding.
- A strict Content-Security-Policy applies, and all data is inserted as text, because
  headlines and model replies are untrusted.

## Replay and audit

```bash
python -m papertrade replay <decision_id>             # touches no ledger
python -m papertrade replay <decision_id> --call-llm  # ask the model again
```

`replay` rebuilds the strategy from the configuration stored with the decision, feeds it the
stored snapshot (verified against its hash) and passes the result through the risk engine with
the stored account state. Baselines must reproduce exactly. LLM decisions are replayed offline
from the stored replies, which re-checks prompt rendering, validation, the score mapping and
the risk engine; `--call-llm` sends the stored prompt to the model again and shows the new
answer, which is not expected to match. Web search is never repeated: stored search results are replayed (see [Web search flow](#web-search-flow)).

Useful queries (`sqlite3 data/papertrade.sqlite`):

```sql
SELECT id, strategy, trading_date, status, retries, altered_by_risk FROM decisions ORDER BY id DESC LIMIT 20;
SELECT * FROM risk_interventions WHERE strategy = 'llm_trader_local' ORDER BY id DESC LIMIT 20;
SELECT attempt, valid, validation_error, response FROM llm_calls WHERE decision_id = 123;
SELECT ts, job, strategy, kind, message FROM errors ORDER BY id DESC LIMIT 20;
```

## Dry run

```bash
python -m papertrade dry-run --days N [--synthetic] [--baselines-only] [--db PATH]
```

Pushes the last N completed sessions through the real `decide`, `settle` and `mark` code with
a simulated clock, into a separate database (`data/dryrun.sqlite`, recreated each time). It
never notifies Discord or places mirror orders. The output is labelled **NOT A VALID
EVALUATION**: the period is short and an LLM may have seen it in training. `--synthetic` uses
made-up prices and needs no keys. `--baselines-only` skips LLM strategies and their cost.

## Project layout

```
papertrade/
  config.py            settings, secrets, the paper-only guard
  db.py                SQLite schema
  data/                Alpaca adapter, rate limiter, ingestion, calendar, synthetic source
    http.py budget.py extras.py      cached HTTP fetching, token budgets, snapshot hooks
    fundamentals.py macro.py calendar.py options.py article_text.py websearch.py   the optional modules
    untrusted.py                     cleaning and fencing of third-party text
  research.py          web-search research step: plan, queries, limits, replay stand-in
  features.py          the snapshot and the no-lookahead reads
  strategies/          Proposal, baselines, LLM strategies
  llm/                 providers, output schemas and validation, prompt versioning
  risk.py              the risk engine
  ledger.py            accounts, orders, fills, corporate actions, marks
  jobs.py              decide, settle, mark
  reporting.py         metrics and the daily report
  discord.py mirror.py scheduler.py replay.py dryrun.py cli.py
  redact.py            masks secrets in logs, stored errors and Discord messages
  logging_setup.py timeutil.py
  dashboard/           read-only monitoring page: queries.py, server.py, static/
docs/USAGE.md          step-by-step guide: setup, running unattended, monitoring, troubleshooting
docs/superpowers/      design spec and implementation plan for the dashboard Stocks chart
scripts/setup.py       one-command setup on your own computer
scripts/backup_db.py   online backup of the SQLite database
scripts/install_windows_tasks.ps1   Windows Task Scheduler tasks for the scheduler and the backup
prompts/               trader_v1.md, analyst_v1.md, trader_v2.md, analyst_v2.md, research_v1.md, prompts.lock
deploy/systemd/        service and timer units
requirements.lock      pinned package versions of the environment used
tests/                 pytest suite; LLM and market data are faked, sockets are blocked
```

Storage is one SQLite file with UTC timestamps: `calendar`, `bars`, `news`, `news_symbols`,
`corporate_actions`, `snapshots`, `decisions`, `llm_calls`, `risk_interventions`, `accounts`,
`account_events`, `orders`, `fills`, `positions`, `position_marks`, `ca_applied`,
`equity_curve`, `mirror_orders`, `job_runs`, `errors`, `meta`, and for the optional modules `http_cache`,
`fundamental_facts`, `macro_observations`, `earnings_events`, `macro_events`, `options_daily`,
`article_texts` and `searches`. The module tables were added additively (`CREATE TABLE IF NOT EXISTS`)
with no schema version bump, so an existing experiment database keeps working.

## Decisions

Design choices made where the requirements left room. All are configurable unless noted.

**Data and features**

1. **Daily bars become visible at the session close.** Alpaca stamps a daily bar at midnight
   New York time, which is before a 09:00 decision on the same day. Filtering on that timestamp
   would leak the day's close, so each bar stores `available_at` and the builder filters on it.
2. **"Before T" is strict.** Data stamped exactly at T is excluded. Times are floored to the second.
3. **News: first seen wins, and an edit after T excludes an article.** Live, this changes
   nothing; in historical runs it drops articles that were edited later.
4. **Unfinished bars are never stored.**
5. **Returns use adjusted prices; `last_close` is the real price.** The adjusted history is
   replaced wholesale on each refresh, because a new corporate action rescales all of it.
6. **Feature definitions.** Percent units, 2 decimals. Volatility is the sample standard
   deviation of 20 daily log returns times sqrt(252). Volume ratio is the newest session over
   the mean of the 20 before it. Too little history gives `null`, not an estimate.
7. **`data_delay_days` delays market data and news, not the portfolio**, and orders are still
   sized from the real latest close.
8. **IEX daily bars are built from IEX trades only**: volume is a fraction of the consolidated
   tape and the close can differ slightly from the official close. `alpaca.feed: sip` is
   available on a paid plan.
9. **The universe is capped at 30 symbols**, the free tier's streaming limit, although only
   REST is used.
10. **The snapshot also carries the risk limits and the strategy's last proposal.** Baselines
    need the last proposal to resume a capped rebalance. The LLM is shown the limits but not
    its last proposal or the engine's interventions.
11. **Headlines are untrusted text**: control characters removed, truncated, and the prompt
    tells the model to treat them as information only. Whatever a headline says, the model can
    only influence a JSON reply that is validated and risk-limited.

**Strategies**

12. **The SPY benchmark is exempt from the 20% cap and the kill switch** (per-strategy
    `risk_overrides`), otherwise it would be 20% SPY and 80% cash. Its dividends stay in cash:
    they are smaller than the 1% minimum trade.
13. **Momentum top 3 with a 20% cap holds 60% and keeps 40% in cash.** `top_n: 5` is fully invested.
14. **"Weekly" means the first decision of each ISO week**, which handles Monday holidays and
    missed runs. If the turnover cap cut a rebalance short, the same target is proposed again on
    the following days. An all-cash account invests whatever the weekday.
15. **Random agents go straight to their first target from cash** (`full_first_step`), then
    move `fraction` of the way each day. Otherwise they would spend two weeks under-invested.
16. **Analyst mapping**: weights are proportional to score x confidence over the positive
    scores and sum to 1 before the cap; the cap's excess stays in cash and is not redistributed.
    So the size of the scores sets relative weights, not total exposure.
17. **A failed strategy holds for the day and is not retried** when `decide` is re-run. This
    removes any temptation to retry until the model says something convenient.

**LLM**

18. **A single surrounding markdown code fence is tolerated** around the JSON; any other text
    is rejected. Missing tickers count as 0.
19. **Over-long `reasoning` or `reason` is rejected, not truncated**, as the schema says.
20. **A provider error counts as an attempt**: one retry with the original message, then hold.
21. **New prompt versions must be registered with `lock-prompts`**; they are not locked
    automatically, so an edit can never slip in unnoticed.
22. **The JSON schema sent to the provider lists every ticker explicitly**, which works with
    grammar-constrained decoding. It is a hint; the pydantic validation is what counts.

**Risk engine and ledger**

23. **Turnover is total traded notional (buys plus sells) over equity.**
24. **The turnover cap does not apply to an all-cash account**
    (`turnover_exempt_when_all_cash`). Otherwise every strategy would need at least four days
    to get invested. Set it to false for the literal rule.
25. **The 1% minimum is applied before and after turnover scaling**, so executed trades are
    always at least 1% of equity and total turnover never exceeds the cap.
26. **A position can sit above the 20% cap by less than 1%.** Trimming it would need a trade
    below the minimum size. A hold that results in no trade reports no intervention.
27. **Weight differences under 1bp of equity are rounding, not trades**, and are not logged
    as interventions. (Not configurable.)
28. **The stale-data guard holds the whole portfolio** if any universe symbol is stale.
29. **The kill switch is checked before the open on the last close.** Liquidation ignores the
    turnover cap and the minimum trade size.
30. **Orders are sized in shares from the last close.** If prices gap up, buys are scaled to
    the cash available rather than borrowing.
31. **Dividends are credited on the ex-date**, not the pay date. Mergers, spin-offs and the
    like are not handled; they raise an alert.
32. **Long-only is not a switch**: proposals can only express weights between 0 and 1.

**Operations**

33. **The scheduler timezone is fixed to `America/New_York`.**
34. **Secrets are read from the `.env` file only**, not from the process environment.
35. **No schema migrations.** The database stores a schema version and the code refuses a
    mismatch; start a new file rather than migrating mid-experiment.
36. **Sharpe uses a risk-free rate of 0 by default** (`reporting.risk_free_rate`).
37. **The dry run always uses its own database** and never notifies or mirrors.
38. **Sums use `math.fsum`** so results do not depend on the Python version.
39. **A web dashboard was added on request, against the original "no web UI" rule**, so it
    is kept apart from the pipeline:
    - optional and read-only: the jobs do not import it, and it cannot change the experiment
    - standard library only, no web framework
    - local by default: it binds to 127.0.0.1
40. **Dashboard health thresholds** (not configurable):
    - a job counts as missing 20 minutes after its scheduled time
    - a strategy is flagged at two thirds of its kill-switch drawdown
    - errors are counted over the last 24 hours (over the whole run for a dry-run database)
    - LLM failures are counted over the last 5 sessions with LLM decisions

**Extra data modules**

*Plumbing*

41. **Flags that are false are dropped from the serialized flags, and `extras` is dropped when it is `None`**, so a snapshot made without extras serializes and hashes as before (golden test).
42. **Additive tables** (`CREATE TABLE IF NOT EXISTS`), no `SCHEMA_VERSION` bump and no migration.
43. **Token estimate = `ceil(len(canonical JSON) / 3.5)`.**
44. **`fit_extras` cuts each section to its cap, then drops items from the last section in `token_caps` order until the total fits.** Sections that lose items read `partial`.
45. **Default caps:** see the table under [Token budgeting](#token-budgeting).
46. **Startup check:** `max_total_tokens + 3000 < num_ctx` for Ollama strategies with any extras flag. It does not include `max_tokens`. The shipped `num_ctx` is 32768 for the Ollama providers, enough for a worst-case v2 prompt plus the 14000-token reply; the cost is more VRAM for local models.
47. **A builder exception gives an `unavailable` section**: not an `errors` row and not a hold.
48. **`CachedHttp` caches only 200s**, keyed by a hash of the URL (headers excluded). It retries transport errors, 429 and 5xx with backoff and jitter, honouring `Retry-After` up to `max_wait`; other 4xx are not retried. The rate limiter runs before each attempt. Stored URLs are redacted.
49. **Extras are rendered with sorted keys**, like the stored canonical JSON, so a replayed snapshot produces the same prompt as the live one.

*Fundamentals*

50. **`available_at` = filing date + 1 day 00:00 UTC** (EDGAR gives only the date), never the period end; reads use strict `<`.
51. **Each filing's value is its own row**; the point-in-time read takes the latest `available_at < cutoff` per period, so a later restatement cannot rewrite the past.
52. **Periods are classified by length, not by `fy`/`fp`.** TTM = last fiscal year + current YTD - prior YTD. Q4 is derived as FY - (Q1+Q2+Q3), so Q4 EPS is an approximation.
53. **Alternate XBRL tags are merged, first listed wins.**
54. **P/E = unadjusted last close / TTM diluted EPS** (null if EPS <= 0); **P/S = last close x latest shares / TTM revenue.** Valuation is null after a split since the last filing.
55. **Ticker to CIK is cached 7 days** in `http_cache`; ETFs and tickers without a CIK are skipped; SEC calls share a 4 requests/s limiter.

*Macro*

56. **Daily series: `available_at` = observation date + 1 day** (`daily_lag_days`).
57. **CPI and unemployment come from ALFRED's initial release** (`output_type=4`), `available_at` = vintage date + 1 day, falling back to observation date + publication lag (CPI 45, UNRATE 40 days). Only initial releases are stored: revisions never enter, and CPI YoY is computed from first-release values.
58. **Changes over 1w/1m/3m use the nearest observation at or before the target date**, null if it is more than 7 days away, so monthly series have a null 1w.
59. **CPI is reported as YoY with changes in percentage points;** the 10y-2y spread is derived from DGS10 - DGS2.

*Calendar*

60. **Scheduled earnings dates: `available_at` = `fetched_at`, live only.** A new row is stored only when the date or hour changes; a date first fetched during a decide is used from the next decide.
61. **A dry run never infers a next-earnings date.**
62. **Reported results: `available_at` = report date + 1 day.** Finnhub's calendar/earnings endpoint is used for history (`stock/earnings` has no report date), with 8-K Item 2.02 as a fallback (filed + 1 day).
63. **The 1-day reaction is computed at read time** from adjusted daily bars with `available_at < cutoff`: BMO close(day)/close(prev); AMC or unknown close(next)/close(day); null beyond 5 days or if a bar is missing.
64. **The Finnhub key is sent in a header.** Static macro events: `available_at` = event date - `schedule_lead_days` (30). FOMC always comes from the static list; the first row per (event, date) wins; `days_until` and `days_since` use the cutoff's New York date.

*Options*

65. **Chains are live only:** never fetched in a dry run, whose chain fields read `unavailable` ("live-only").
66. **Chains are refreshed by the `mark` (16:15) job only**, one row per symbol per day, `available_at` = capture time; `max_age_days` 3 in New York calendar days.
67. **VIX and VIX3M come from FRED**, stay point in time and work in a dry run. SPY is always fetched and `spy_put_call` is an SPY-only proxy for the market.
68. **ATM IV is taken at the strike nearest spot** (mean of call and put) in the nearest expiry with `dte >= min_dte` (7). The 25-delta skew uses Black-Scholes with each contract's own IV (`risk_free_rate` 0). Put/call ratios cover expiries within `max_dte`. The IV percentile is null until `min_history_days` (60) days are stored; `iv_history_days` is shown.
69. **`yfinance` is optional** and imported lazily.

*Article text*

70. **`available_at` = `max(created_at, updated_at)`**; copies are de-duplicated by canonical URL (lowercase host, no fragment, no `utm_*`).
71. **Pages are fetched live only, and only for articles that would be shown.** The SSRF guard allows http/https, ports 80/443, no credentials, public addresses only, follows no redirects, and enforces size and time limits; DNS rebinding is not covered. `robots.txt`: a 4xx means allowed, a 5xx or unreachable means disallowed.
72. **`trafilatura` is optional**, with a plain tag-strip fallback and one warning. Ranking: +1 ticker in the headline, +1 tagged with at most 3 symbols, then recency, then URL hash. The layout is interleaved by rank so third articles are dropped first. Summaries are off by default, written by the live refresher only, and cached with provider and model.

*Web search*

73. **Web search is live only.** `WebSearchNotLive` (a `ConfigError`) stops a dry run at startup, and a runtime guard backs it up; it is the one exception to "never crash".
74. **The research text is not part of the snapshot**; it is stored in `searches` and in the stored request.
75. **Plan handling:** more than `max_queries` is truncated, queries are stripped and de-duplicated, an empty plan is valid; one retry, then no research, never a hold.
76. **Thin engine text (under 200 characters) triggers a page fetch** through the article fetch path. **The daily budget** is summed over `searches.cost_usd` for the New York trading date, including the plan call.
77. **Replay serves the plan and results from stored rows and never searches;** `--call-llm` re-asks only the decision. The `research_v1` prompt is locked like the others.

*Prompts*

78. **v2 prompts were added; v1 is untouched.**

## Not verified against live services

The test suite runs offline. These have not been exercised against the real thing and are
worth watching in the first days:

- **Alpaca API calls.** The adapter is tested against alpaca-py's own models and a stubbed
  transport, not a live account. The corporate-actions payload shape comes from the library source.
- **The `AK` live-key prefix** is from memory, not checked against Alpaca's documentation.
- **IEX data timing**: whether the daily bar is complete by 16:15 New York, and how often the
  first minute bar is missing.
- **Real LLM endpoints.** Request formats follow the Ollama and OpenAI chat-completions
  documentation, and are tested against a mocked transport only.
- **Discord and the paper-account mirror** are tested with fakes.
- **systemd units** are provided as written and have not been run.
- **The dashboard** is tested with pytest (endpoints, the read-only guarantee, the HTTP layer)
  and was checked in Chromium on a synthetic demo database, in light and dark themes and at
  phone width. It has not been checked in Safari or Firefox.

The six optional data modules (milestones 1 to 4) were tested **offline only**, against fixtures
and mocked transports; none was run against a live service. Worth watching in the first days:

- **SEC companyfacts** response shapes and XBRL oddities, including multi-class share counts and the tag whitelist.
- **FRED / ALFRED**: `output_type=4` first-release dates, and the `VXVCLS` series.
- **Finnhub**: the calendar and earnings fields, and how much history the free tier gives.
- **FRED release/dates** future schedule, and EDGAR submissions `items` (Item 2.02).
- **yfinance**: field names, the quality of free IV data, and stale pre- and post-market quotes.
- **Alpaca `include_content`**: whether and how much article text it returns.
- **trafilatura and real publishers**: extraction quality, `robots.txt` and anti-bot behaviour.
- **Tavily and Brave**: request and response shapes, pricing, and the right `cost_per_query_usd`.
- **Real local models** following the research prompt (valid JSON plan, sensible queries).
- **Database growth** from `companyfacts` payloads stored in `http_cache`.

`dry-run --days 5` with your keys exercises the Alpaca path end to end before the experiment starts.

## Limitations

- **Static macro-event dates are incomplete.** Only the FOMC date 2026-12-09 ships; verify it at federalreserve.gov. Add the other dates under `extras.calendar.static_events`, or set `market_events: fred`.
- **Options history builds forward from day one.** The IV percentile is `null` for the first 60 days. Chains are captured by the 16:15 `mark` job and used by the next day's `decide` (`max_age_days` 3).
- **Chain capture time.** It is rate limited to one symbol per second, so it adds at least a minute to `mark` for a 15-symbol universe (more with slow responses). `decide` only downloads the VIX series.
- **URL fetching is live only.** A dry run or backtest uses stored article text only.
- **Small lookahead risk for fetched article rows.** A dry run or replay can see article text first downloaded after the decision time; rows are keyed by the article's own time, but the page may have changed.
- **The SSRF guard does not cover DNS rebinding** (the name is resolved once, before the request).
- **CPI YoY comes from initial releases**, so it differs a little from the revised series.
- **Multi-class companies:** the share count for P/S may cover only one class.
- **ETFs are skipped** for fundamentals and earnings.
