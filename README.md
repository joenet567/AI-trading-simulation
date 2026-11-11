# AI-trading-simulation

A paper-trading harness for testing whether an LLM making trading decisions can beat simple
baseline strategies after costs. Live US market data, **simulated money only**. It runs as a
scheduled backend with no chat interface and no web UI.

> **Build status: milestone 3 of 4.** Data, features, baselines, LLM strategies, the risk engine,
> the shadow ledger and the daily jobs are done and tested. The scheduler, Discord reports and
> the report command are not built yet (see [Roadmap](#roadmap)).

## Hard rules and where they are enforced

| Rule | Enforcement |
| --- | --- |
| Paper trading only | `papertrade/config.py` refuses to start unless every Alpaca URL it can find is exactly `https://paper-api.alpaca.markets`. Checked: `alpaca.base_url`, any string in `config.yaml` mentioning `alpaca.markets`, Alpaca URL variables in `.env` and in the process environment (e.g. `APCA_API_BASE_URL`). Live API keys (key ID starting `AK`) are refused too. |
| No live-trading code path | The one `TradingClient` is built in `papertrade/data/alpaca_source.py` with `paper=True` and the paper URL hard-coded. `tests/test_paper_only.py` scans the source for live endpoints and fails if one appears. |
| No lookahead | The feature builder reads bars with `available_at < T` and news with `created_at < T AND updated_at < T`. A daily bar is available at its session close, not at its midnight timestamp. Unfinished bars are never stored. |
| Secrets from `.env` only | Secrets are read from the `.env` file and nowhere else. `config.yaml` is rejected if it contains a secret. Every `.env` value is masked in logs. |
| Risk limits live in code | Limits are in `config.yaml` (`risk:`) and will be applied by the risk engine (milestone 2). The snapshot carries them as facts so a prompt can mention them without drifting from the code. |

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then add your Alpaca PAPER keys
python -m papertrade check  # validates config.yaml and .env; prints no secret values
pytest                      # no network access needed
```

## Configuration

Settings are in `config.yaml`; every key is optional and defaults to the value shown there.
Unknown keys are rejected, so a typo fails at startup. Secrets go in `.env`:

| Variable | Purpose |
| --- | --- |
| `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | Alpaca **paper** account keys |
| `DISCORD_WEBHOOK_URL` | daily report and alerts (milestone 4) |
| provider keys, e.g. `OPENAI_API_KEY` | referenced by name from `config.yaml` (milestone 3) |

## Commands (so far)

```bash
python -m papertrade check                      # validate configuration and exit
python -m papertrade init-db                    # create the SQLite database
python -m papertrade ingest [--days N]          # calendar, daily bars, news, corporate actions
python -m papertrade snapshot [--date YYYY-MM-DD] [--no-news] [--delay N]
                                                # print the feature snapshot for an all-cash account
python -m papertrade decide  [--date D]         # pre-open: run strategies, risk checks, queue orders
python -m papertrade settle  [--date D]         # after the open: fill queued orders
python -m papertrade mark    [--date D]         # after the close: mark to market, equity curves
python -m papertrade status                     # one line per strategy account
python -m papertrade replay <decision_id> [--call-llm]   # re-run a stored decision; touches no ledger
python -m papertrade lock-prompts               # register new prompt versions in prompts/prompts.lock
python -m papertrade reset-killswitch <strategy>
python -m papertrade dry-run --days N [--synthetic] [--baselines-only]   # plumbing test, NOT a valid evaluation
```

`--config PATH` and `--env-file PATH` go before the command. `decide`, `settle` and `mark` are
idempotent per trading date. `dry-run --synthetic` needs no API keys: it uses made-up prices.
The `report` command and the scheduler arrive in milestone 4.

## How the data layer works

**Storage.** One SQLite file, all timestamps UTC as `YYYY-MM-DDTHH:MM:SSZ`. Tables: `calendar`,
`bars`, `news`, `news_symbols`, `corporate_actions`, `snapshots`, `decisions`, `llm_calls`,
`risk_interventions`, `accounts`, `orders`, `fills`, `positions`, `position_marks`,
`ca_applied`, `equity_curve`, `job_runs`, `errors`, `meta`.

**Ingestion** (`papertrade/data/ingest.py`) is written against a small `MarketDataSource`
interface. `AlpacaSource` implements it with alpaca-py; tests use an in-memory fake.

- Daily bars are fetched twice: `raw` (real prices, used for `last_close`, fills and marks) and
  `all` (split- and dividend-adjusted, used for returns and moving averages).
- One refresh is about five API requests for the default universe. Every HTTP request,
  including alpaca-py's internal pagination, passes a rate limiter (default 180/min).
- The market calendar comes from Alpaca, so holidays are skipped and early closes are known.

**Feature snapshot** (`papertrade/features.py`). A pydantic model serialised to canonical JSON
(sorted keys, compact), hashed with SHA-256 and stored under that hash. Per ticker: last close;
1/5/20/60-day returns; 20-day realised volatility (annualised); distance from the 20/50/200-day
SMAs; volume vs its 20-day average; up to N recent headlines. Market context is the same set
for SPY. It also carries the portfolio summary, the risk limits and the ablation flags
`include_news` and `data_delay_days`. No raw price series are included.

## Decisions

Choices made where the spec left room. All are configurable unless noted.

1. **Daily bars become visible at the session close.** Alpaca stamps a daily bar at midnight
   New York time, which is *before* a 09:00 decision on the same day. Filtering on that
   timestamp would leak the day's close, so each bar stores `available_at` (the close from the
   calendar, early closes included) and the feature builder filters on that.
2. **"Before T" is strict.** Data stamped exactly at T is excluded. Decision times are floored
   to the second.
3. **News: first seen wins, and edits after T exclude an article.** A stored article is never
   overwritten by a later edit. An article needs `created_at` and `updated_at` both before T;
   in live running that changes nothing, in historical runs it drops articles edited later.
4. **Unfinished bars are never stored.** A daily bar is stored only after its session has
   closed, a 1-minute bar only after the minute has ended.
5. **Returns use adjusted prices; `last_close` is the real price.** Otherwise a split or
   dividend shows up as a fake price move. The adjusted history is replaced wholesale on each
   refresh, because a new corporate action rescales all of it.
6. **Corporate actions are ingested** (splits, cash dividends) so the ledger can adjust share
   counts and credit dividends. Without this, holding TLT (monthly dividend) would be
   understated and a split would look like a crash. Applied in milestone 2.
7. **Feature units.** Returns, volatility and SMA distances are in percent, rounded to 2
   decimals. Volatility is the sample standard deviation of 20 daily log returns times
   sqrt(252). Volume ratio is the newest session's volume over the mean of the 20 sessions
   before it. Features without enough history are `null`, not estimated.
8. **`data_delay_days` delays market data and news, not the portfolio.** The cutoff becomes
   the same New York wall-clock time N trading days earlier.
9. **The scheduler timezone is fixed to `America/New_York`** and cannot be changed in config.
10. **The universe is capped at 30 symbols** (`alpaca.max_symbols`), the free tier's streaming
    limit, although the harness only uses REST.
11. **IEX daily bars are built from IEX trades only**, so volume is a fraction of the
    consolidated tape and the close can differ slightly from the official close. Accepted as
    the cost of the free tier; `alpaca.feed` can be set to `sip` on a paid plan.
12. **Long-only is not a switch.** Proposals can only express weights between 0 and 1.
13. **The turnover cap does not apply to an all-cash account**
    (`risk.turnover_exempt_when_all_cash`, default true). With a 30% daily cap,
    going from cash to fully invested would otherwise take at least four trading days for every
    strategy, which is a start-up artefact rather than churn control. Set it to false for the
    literal rule. To be revisited with real numbers once the risk engine exists (milestone 2).
14. **Risk limits can be overridden per strategy** (planned use: the SPY benchmark needs a
    100% single-ticker cap to be a benchmark). Overrides go through the same risk engine and
    are logged with each decision.
15. **Headlines are treated as untrusted text.** Control characters are removed and titles are
    truncated to `features.headline_max_chars`.
16. **Secrets are read from the `.env` file only**, not from the process environment. The
    process environment is inspected solely by the paper-only guard.
17. **No schema migrations.** The database stores a schema version and the code refuses a
    mismatch; start a new file rather than migrating mid-experiment.

## Roadmap

1. ~~Repo skeleton, config, storage, data ingestion, feature builder, tests~~ (done)
2. ~~Strategy interface, baselines, risk engine, shadow ledger, decide/settle/mark jobs, dry-run
   with baselines~~ (done)
3. ~~LLM providers, both LLM variants, v1 prompts, validation and retry, prompt hash checks~~ (done)
4. Scheduler, Discord reports, report command, running unattended
