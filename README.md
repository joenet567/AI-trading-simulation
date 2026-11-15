# AI-trading-simulation

A paper-trading harness for testing whether an LLM making trading decisions can beat simple
baseline strategies after trading costs. It uses live US market data and **simulated money
only**. It is a scheduled backend with no chat interface. An optional, read-only dashboard
shows what it is doing.

Public tests so far suggest most LLMs lose money and overtrade, so the aim here is a fair,
fully logged experiment, not a money-maker.

**Step-by-step instructions for setting up, running and monitoring an experiment are in
[docs/USAGE.md](docs/USAGE.md).** This README explains how the system works.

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

Secrets go in `.env` (see `.env.example`):

| Variable | Purpose |
| --- | --- |
| `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | Alpaca **paper** account keys |
| `DISCORD_WEBHOOK_URL` | daily report and error alerts; leave empty to disable |
| e.g. `OPENAI_API_KEY` | a cloud LLM key, referenced by name from `providers.<name>.api_key_env` |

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
| `random` | Each day samples target weights from a Dirichlet over universe + cash and moves a fraction `fraction` of the way there. `seeds: 10` creates `random_s0` to `random_s9`. Draws depend only on (seed, date). |
| `llm_trader` | Variant A: the model returns target weights directly. |
| `llm_analyst` | Variant B: the model returns a score per ticker; code maps scores to weights (positive scores only, weight proportional to score x confidence, capped per ticker, remainder in cash). |

**Matching turnover.** The random agents are the null hypothesis: what does trading this much
earn with no information? After a week or two, compare the LLM's `turnover` in `report` with
the random agents' and adjust `fraction` so they are similar. (Changing it mid-run changes the
random agents from that day on; decide whether to restart them.)

**Ablations.** Each strategy has `flags`: `include_news` (default true) and `data_delay_days`
(default 0; N builds the market part of the snapshot as of N trading days earlier). Run the
same model and prompt twice with different flags to see whether news or fresh data matter.

### LLM strategies

A strategy instance is type + provider + model + prompt + flags, so the same prompt can run on
a local and a cloud model side by side. `config.yaml` ships three disabled examples; set
`enabled: true` once the provider is reachable.

```yaml
providers:
  ollama_local: {type: ollama, base_url: "http://localhost:11434"}
  openai:       {type: openai_compatible, base_url: "https://api.openai.com/v1", api_key_env: OPENAI_API_KEY}
strategies:
  - {name: llm_trader_local, type: llm_trader, provider: ollama_local, model: "llama3.1:8b", prompt: trader_v1}
  - {name: llm_trader_cloud, type: llm_trader, provider: openai, model: "gpt-4o-mini", prompt: trader_v1}
```

- **Ollama** uses `/api/chat` with the JSON schema in the `format` option (structured outputs)
  and requests a 16k context (`num_ctx`), because Ollama's default context would silently
  truncate the snapshot.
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
cp prompts/trader_v1.md prompts/trader_v2.md   # edit trader_v2.md
python -m papertrade lock-prompts              # adds new versions; never re-locks a changed one
# then set `prompt: trader_v2` on the strategy (ideally as a new strategy instance)
```

The v1 prompts explain the inputs, state the goal (best risk-adjusted return after costs over
months, judged against SPY and against random agents), state that every trade costs money, and
give the exact output schema. They do not say how to trade.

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
answer, which is not expected to match.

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
  features.py          the snapshot and the no-lookahead reads
  strategies/          Proposal, baselines, LLM strategies
  llm/                 providers, output schemas and validation, prompt versioning
  risk.py              the risk engine
  ledger.py            accounts, orders, fills, corporate actions, marks
  jobs.py              decide, settle, mark
  reporting.py         metrics and the daily report
  discord.py mirror.py scheduler.py replay.py dryrun.py cli.py
  dashboard/           read-only monitoring page: queries.py, server.py, static/
docs/USAGE.md          step-by-step guide: setup, running unattended, monitoring, troubleshooting
scripts/setup.py       one-command setup on your own computer
prompts/               trader_v1.md, analyst_v1.md, prompts.lock
deploy/systemd/        service and timer units
tests/                 pytest suite; LLM and market data are faked, sockets are blocked
```

Storage is one SQLite file with UTC timestamps: `calendar`, `bars`, `news`, `news_symbols`,
`corporate_actions`, `snapshots`, `decisions`, `llm_calls`, `risk_interventions`, `accounts`,
`account_events`, `orders`, `fills`, `positions`, `position_marks`, `ca_applied`,
`equity_curve`, `mirror_orders`, `job_runs`, `errors`, `meta`.

## Decisions

Choices made where the spec left room. All are configurable unless noted.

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

`dry-run --days 5` with your keys exercises the Alpaca path end to end before the experiment starts.
