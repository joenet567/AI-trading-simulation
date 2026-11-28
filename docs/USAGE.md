# Using the paper-trading harness

This guide takes you from a fresh checkout to an unattended 8 to 12 week experiment, and
covers what to check each day, what to do when something goes wrong, and how to read the
results at the end. The [README](../README.md) explains how the system works and lists every
design decision.

Everything here uses simulated money. The harness refuses to start if anything points at a
live Alpaca endpoint, and it has no code that can place a live order.

**Contents**

1. [What you need](#1-what-you-need)
2. [Install](#2-install)
3. [Get Alpaca paper keys](#3-get-alpaca-paper-keys)
4. [Set up Discord alerts](#4-set-up-discord-alerts)
5. [Choose the models and strategies](#5-choose-the-models-and-strategies)
6. [Check the setup](#6-check-the-setup)
7. [Rehearse with dry runs](#7-rehearse-with-dry-runs)
8. [Freeze the setup](#8-freeze-the-setup)
9. [Start running unattended](#9-start-running-unattended)
10. [Watch it with the dashboard](#10-watch-it-with-the-dashboard)
11. [Daily routine](#11-daily-routine)
12. [Weekly routine](#12-weekly-routine)
13. [When something goes wrong](#13-when-something-goes-wrong)
14. [Changing things during the experiment](#14-changing-things-during-the-experiment)
15. [Ending the experiment and reading the results](#15-ending-the-experiment-and-reading-the-results)
16. [Command reference](#16-command-reference)
17. [Questions](#17-questions)

---

## 1. What you need

- **A machine that is on during US market hours.** From Sydney that is overnight, so a laptop
  that sleeps will miss jobs. A small always-on Linux box, a home server or a cheap VPS works.
  Its own timezone does not matter: the schedule runs on New York time. Its clock must be
  correct (NTP on, which is the default on most systems).
- **Python 3.11 or newer.**
- **An Alpaca account** with paper trading (free). Only the paper keys are used.
- **For local models: [Ollama](https://ollama.com)** on the same machine or one it can reach.
  Structured output needs Ollama 0.5 or newer. Model size is up to you. A prompt is roughly
  2,000 tokens without news and up to about 6,000 with a full set of headlines, so the model
  needs at least an 8k context (the shipped config asks Ollama for 32k).
- **For cloud models: an API key** for any service with an OpenAI-compatible chat API.
- **Optional: a Discord server** where you can create a webhook, for the daily report and alerts.

Disk use is small: a few MB per week of experiment, mostly model prompts and replies.

## 2. Install

**The quick way.** One command does sections 2, 3 and 6, and the first two dry runs of
section 7. It creates the virtual environment, installs everything, asks for your Alpaca paper
keys (and an optional Discord webhook) with hidden input, writes them to `.env` readable only
by you, then runs the tests, `check`, `ingest` and two dry runs. It is safe to run again.

```bash
git clone https://github.com/joenet567/AI-trading-simulation.git
cd AI-trading-simulation
python3 scripts/setup.py          # on Windows: py scripts\setup.py
```

It never takes keys as arguments, so they do not end up in your shell history. If it stops,
it says why; fix that and run it again.

**The manual way:**

```bash
git clone https://github.com/joenet567/AI-trading-simulation.git
cd AI-trading-simulation
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest                      # about 740 tests, no network or keys needed; should all pass
```

Everything below assumes the virtual environment is active (`source .venv/bin/activate`) and
that you are in the repository folder.

## 3. Get Alpaca paper keys

1. Log in to Alpaca and switch to your **paper** account.
2. Generate API keys for the paper account. Paper key IDs normally start with `PK`; the
   harness refuses key IDs that start with `AK` (live keys).
3. Create `.env` from the example and paste the keys in:

   ```bash
   cp .env.example .env
   chmod 600 .env
   ```

   ```ini
   ALPACA_API_KEY=PK...
   ALPACA_SECRET_KEY=...
   ```

Secrets are read from `.env` only. Never put them in `config.yaml`: the harness refuses to
start if it finds one there. `.env` is in `.gitignore`.

## 4. Set up Discord alerts

Recommended, because the experiment runs while you sleep.

1. In Discord, open the server settings (or the channel's settings), go to **Integrations**,
   then **Webhooks**, and create a new webhook for the channel you want.
2. Copy the webhook URL into `.env`:

   ```ini
   DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...
   ```

You then get:

- **a daily report** after the close: each strategy's equity, day return, total return and
  drawdown next to the baselines, plus trades, risk interventions, LLM failures and errors;
- **an immediate alert for every error.**

Both can be switched off in `config.yaml` under `reporting`. The webhook URL is a secret and is
masked in logs and messages.

## 5. Choose the models and strategies

Open `config.yaml`. The defaults are the baselines from the spec:

| Strategy | What it does |
| --- | --- |
| `buy_hold_spy` | Buys SPY and holds. The benchmark. Exempt from the 20% cap and the kill switch. |
| `equal_weight` | Whole universe at equal weight, rebalanced weekly. |
| `momentum` | Top 3 by 60-day return at equal weight, rebalanced weekly. With the 20% cap it holds 60% and keeps 40% in cash; set `top_n: 5` to be fully invested. |
| `random` | 50 random agents (`random_s0` to `random_s49`; `params: {seeds: 50}`). They are the null hypothesis: what trading this much earns with no information. |

The shipped `config.yaml` enables four local Ollama strategies (`local_trader`, `local_analyst`,
`local_trader_9b`, `local_analyst_9b`) and ships one cloud example, `llm_trader_cloud`, disabled.
The model names are examples: change `model:` to a model you have pulled, or set `enabled: false`.
To add or turn on another LLM strategy:

**Local model with Ollama**

```bash
ollama pull <model>                   # e.g. a Llama, Qwen or Mistral model that fits your machine
curl http://localhost:11434/api/tags  # check Ollama answers and the model is listed
```

```yaml
strategies:
  - name: llm_trader_local
    type: llm_trader                  # Variant A: the model returns weights
    enabled: true
    provider: ollama_local
    model: <model>                    # exactly as `ollama list` shows it
    prompt: trader_v1
    temperature: 0.2
```

If Ollama runs on another machine, change `providers.ollama_local.base_url`.

**Cloud model (any OpenAI-compatible API)**

```ini
# .env
OPENAI_API_KEY=sk-...
```

```yaml
providers:
  openai:
    type: openai_compatible
    base_url: https://api.openai.com/v1   # or your provider's OpenAI-compatible URL
    api_key_env: OPENAI_API_KEY           # the variable NAME in .env
    structured_output: json_schema        # use json_object or none if the server rejects json_schema
    pricing:
      <model>: {input_per_mtok: 0.15, output_per_mtok: 0.60}   # your provider's current prices, USD per million tokens

strategies:
  - name: llm_trader_cloud
    type: llm_trader
    enabled: true
    provider: openai
    model: <model>
    prompt: trader_v1
```

Without `pricing`, cost shows as "not priced" rather than a wrong number.

**Variant B (scores instead of weights)**: use `type: llm_analyst` with `prompt: analyst_v1`.

**Ablations** (optional): copy a strategy under a new name and change its `flags`, for
example `flags: {include_news: false}` or `flags: {data_delay_days: 5}`. Same model and prompt,
different inputs.

**Number of random agents**: with 10 agents a percentile can only move in steps of
10, and an LLM lands in the top 10% by luck one time in ten. The shipped `params: {seeds: 50}`
gives a much finer comparison at no cost beyond a few seconds per day. Decide this before you start.

Each LLM decision costs one call (two if the reply is invalid). Per strategy that is roughly
2,000 to 6,000 input tokens and a few hundred output tokens per trading day, or about 60 calls
over a 12-week run.

### Optional data modules

Six optional modules add fundamentals, earnings and event dates, macro data, options sentiment, full
article text and web search results to what a model sees. They are off by default, were tested
offline only, and are described in the README under "Extra data modules".

**Keys.** Put what you need in `.env` (a missing key disables just that module with one logged warning):

```ini
FRED_API_KEY=...      # macro, VIX fields of options_sentiment, FRED event dates (free: fred.stlouisfed.org)
FINNHUB_API_KEY=...   # earnings calendar (free: finnhub.io)
TAVILY_API_KEY=...    # web search; or BRAVE_API_KEY with extras.web_search.provider: brave
```

In `config.yaml` set `extras.sec_user_agent` (and `extras.article_text.user_agent`) to a real contact,
for example `"yourname you@example.com"`; SEC requires it. For option chains and article text extraction run
`pip install -e ".[options,articles]"`.

**Flags.** Switch the modules on per strategy, on the v2 prompts (they describe the extra data):

```yaml
strategies:
  - name: llm_trader_extras
    type: llm_trader
    provider: ollama_local
    model: <model>
    prompt: trader_v2
    flags:
      include_fundamentals: true
      include_calendar: true
      include_macro: true
      include_options_sentiment: true
      include_article_text: true
      enable_web_search: true        # live only: dry-run refuses to start while this is on
```

**First days.**

1. Run `python -m papertrade check`. It lists the keys it found and warns if a web search key is missing.
2. Run one live `python -m papertrade decide` and read the log: look for the `extras tokens (est.)` line (tokens per
   section, and what was dropped to fit) and for any `... is disabled` or `unavailable` warnings.
3. Open that decision in the dashboard and read the `extras` of its snapshot: a section that says `unavailable` tells you why.
4. Options history builds forward from the first `mark`: the IV percentile stays `null` for 60 days.

**Fair ablation.** Keep a strategy on `trader_v1` with no extras flags next to the v2 ones, and
change one thing at a time (a flag, or the prompt), so you can tell what helped.

**Dry runs.** Live-only fields are reported as unavailable, not guessed: option-chain fields, scheduled
next-earnings dates and fetched article pages. A dry run with `enable_web_search` on does not start.

## 6. Check the setup

```bash
python -m papertrade check
```

It validates `config.yaml`, `.env` and the prompt lock, lists every strategy with its model and
prompt hash, and says if the Alpaca keys or the webhook are missing. It prints no secret values.

Then load market data and look at what a strategy will see:

```bash
python -m papertrade ingest           # calendar, about a year of daily bars, news, corporate actions
python -m papertrade snapshot | less  # the snapshot for an all-cash account, as of now
```

## 7. Rehearse with dry runs

A dry run pushes recent sessions through the real `decide`, `settle` and `mark` code with a
simulated clock, into a separate database (`data/dryrun.sqlite`, recreated each time). It never
sends to Discord and never places paper orders. Its output is labelled **not a valid
evaluation**: the period is short and an LLM may have seen it in training.

Do them in this order:

```bash
# 1. Made-up prices, no keys, no model calls: tests the plumbing end to end.
python -m papertrade dry-run --synthetic --days 10 --baselines-only

# 2. Real Alpaca data, baselines only: tests your keys and the data feed.
python -m papertrade dry-run --days 5 --baselines-only

# 3. Real data with the LLM strategies: tests the models. This makes real model calls
#    (sessions x LLM strategies, plus retries), so it costs money with a cloud model.
python -m papertrade dry-run --days 3

# Look at the results in the dashboard or as a table:
python -m papertrade dashboard --db data/dryrun.sqlite
python -m papertrade report --db data/dryrun.sqlite
```

What to look for in step 3: in the dashboard's **LLM** section, how many replies were usable
the first time. If a model often fails validation, try `structured_output: json_object` (cloud)
or a different model before the real run.

Also test the Discord channel once:

```bash
python -m papertrade report --db data/dryrun.sqlite --daily <a date from the dry run> --send
```

## 8. Freeze the setup

Before the real run:

- [ ] `python -m papertrade check` passes and lists exactly the strategies you want.
- [ ] Strategies, prompts, risk limits, costs and the number of random agents are final.
      Changing them mid-run changes the experiment (section 14).
- [ ] `pip freeze > requirements.lock`. Results and replays are only guaranteed identical on the
      same Python and package versions, so do not upgrade packages mid-run.
- [ ] The experiment database does not exist yet, or holds only what you want in it. Dry runs
      never touch it.
- [ ] A backup is scheduled (section 11).
- [ ] Ollama (if used) starts on boot: `systemctl enable ollama` on Linux.

## 9. Start running unattended

The scheduler fires the jobs on New York time, Monday to Friday. A warm-up at 08:45 (00:45 next day in Sydney in US winter, 22:45 in US summer) wakes the GPU and loads the local Ollama models before `decide`; it is not a recorded job.

| Job | New York | Sydney, US winter (Nov to Mar) | Sydney, US summer (Apr to Oct) |
| --- | --- | --- | --- |
| `decide` | 09:00 | 01:00 next day | 23:00 same day |
| `settle` | 09:35 | 01:35 next day | 23:35 same day |
| `mark` | 16:15 | 08:15 next day | 06:15 next day |

In the few weeks each year when only one country is on daylight saving, the Sydney times
shift by an hour; the scheduler handles it. Holidays need nothing: each job asks Alpaca's
calendar and skips a closed day, and early closes are known.

**Quick start (for testing):**

```bash
python -m papertrade scheduler
```

It runs in the foreground until Ctrl-C. When it starts, it first runs any of today's jobs
whose time has passed (safe, because every job is idempotent).

**Recommended: a systemd service**, so it survives reboots and restarts on failure.

```bash
sudo useradd --system --create-home --home-dir /opt/papertrade papertrade   # or use your own user
sudo cp -r . /opt/papertrade && sudo chown -R papertrade: /opt/papertrade
# edit deploy/systemd/papertrade.service if your paths or user differ
sudo cp deploy/systemd/papertrade.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now papertrade
systemctl status papertrade
journalctl -u papertrade -f            # follow the log
```

The service file expects the code in `/opt/papertrade` with its virtual environment in
`/opt/papertrade/.venv`; recreate the venv there, as virtual environments do not survive being
copied.

**On a Mac or Windows PC.** These run the scheduler fine, but they must not sleep during US
market hours:

- **Mac:** keep it plugged in and run the scheduler under `caffeinate`, which stops the Mac from
  sleeping while the command runs (closing the lid still sleeps unless an external display is
  attached):

  ```bash
  caffeinate -is python -m papertrade scheduler
  ```

- **Windows:** in Settings, under power, set sleep to *Never* while plugged in (and on a laptop
  do not close the lid unless the lid action is *Do nothing*). Then, once:

  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\install_windows_tasks.ps1
  Start-ScheduledTask papertrade-scheduler
  ```

  This registers two Task Scheduler tasks for your user. `papertrade-scheduler` starts at sign-in
  and is relaunched within 10 minutes if it dies (never two copies at once); `papertrade-backup`
  copies the database to `data\backups\` daily at 10:30. They run only while you are signed in,
  as does Ollama, so after a Windows Update restart you must sign in again. Output goes to
  `logs\papertrade.log`. To stop: `Stop-ScheduledTask papertrade-scheduler` (it comes back at
  the next 10-minute check unless you also run `Disable-ScheduledTask papertrade-scheduler`), or
  remove both with
  `powershell -ExecutionPolicy Bypass -File scripts\install_windows_tasks.ps1 -Uninstall`.
  After updating the code, run `powershell -ExecutionPolicy Bypass -File scripts\install_windows_tasks.ps1 -Restart`
  (the scheduler reloads `config.yaml` before each job, but not the code). Stopping the task alone
  leaves the Python process running, so use `-Restart` or `-Uninstall`. A second scheduler exits
  by itself (one lock file, `data\papertrade.sqlite.scheduler.lock`).

When the scheduler starts it runs any of today's jobs that were missed, but a `decide` missed
while the computer slept cannot be recovered for that day. An always-on machine is more
reliable for a 12-week run.

**Alternative: systemd timers.** `deploy/systemd/` also has a one-shot job unit and three
timers (`OnCalendar=Mon..Fri 09:00 America/New_York` and so on). Use either the service or the
timers, not both. Keep the timer times in step with `schedule` in `config.yaml`.

## 10. Watch it with the dashboard

```bash
python -m papertrade dashboard            # then open http://127.0.0.1:8050/
```

The dashboard is read-only: it opens the database read-only, never calls Alpaca, a model or
Discord, and can run alongside the scheduler at any time. It needs no API keys.

It binds to this machine only and has no login. To view it from your laptop when it runs on a
server, use an SSH tunnel:

```bash
ssh -L 8050:localhost:8050 you@server    # keep this open
# then open http://localhost:8050/ on your laptop
```

To run it as a service too, copy `papertrade.service` to `papertrade-dashboard.service` and
change `ExecStart` to `... -m papertrade dashboard`.

Opening it to your network instead (`--host 0.0.0.0 --allow-host <the server's name or IP>`)
works but exposes every decision, prompt and reply to anyone who can reach the port.

**What is on it**

| Section | What it answers |
| --- | --- |
| Latest run | Did decide, settle and mark run for the last session, when is the next one (in New York time and yours), and the checks below |
| Checks | Missing jobs, stale market data, errors in the last 24 hours, halted strategies, strategies close to the kill switch, orders stuck in the queue, LLM failures, prompts that no longer match the lock, schema version, Discord |
| Performance | One sentence on how the LLM is doing; total return after costs for every strategy, drawn over the spread of the random agents; the leaderboard |
| Strategy | One strategy in depth: holdings against the cap, distance below its peak against the kill switch, configuration, what the risk engine changed, recent decisions |
| Decisions | Every decision. Open one for the proposal against what the risk engine approved, orders and fills, the model's raw reply and reasoning, the exact snapshot, and a button that replays it to confirm it reproduces |
| LLM | How often each model's reply was usable first time, retries, reply time, tokens and cost |
| Risk engine | How often each rule changed each strategy's decisions |
| Errors | Everything that went wrong, with tracebacks |
| Job history | Every session's three jobs |

The **Show** buttons (5, 20, 60 sessions or all) scope everything below them. The page
refreshes every minute. The chart has a table view, and every value on it is also in a table.

To look at a dry run: `python -m papertrade dashboard --db data/dryrun.sqlite`. It is
clearly labelled as a dry run.

## 11. Daily routine

Two minutes in the morning (Sydney), after the 08:15 or 06:15 mark:

1. Read the Discord report, or open the dashboard.
2. In **Latest run**, all three jobs should show *Done* and the checks should say
   *Everything looks right*. Anything else: section 13.

Nothing else is needed day to day. Do not change the configuration because one day looked
bad; that is noise.

**Back up the database daily.** It is the whole experiment. SQLite's online backup is safe
while the scheduler runs:

```bash
python -c "import sqlite3; sqlite3.connect('data/papertrade.sqlite').backup(sqlite3.connect('data/backup.sqlite'))"
```

A daily cron entry (adjust paths; this keeps one file per day):

```cron
30 10 * * * cd /opt/papertrade && .venv/bin/python -c "import sqlite3,datetime; sqlite3.connect('data/papertrade.sqlite').backup(sqlite3.connect(f'data/backup-{datetime.date.today()}.sqlite'))"
```

On Windows, the `papertrade-backup` task from section 9 does this daily (`scripts\backup_db.py`,
files in `data\backups\`).

Copy backups off the machine now and then.

## 12. Weekly routine

```bash
python -m papertrade report               # metrics since the start
python -m papertrade report --start 2026-11-16 --end 2026-11-20   # one week
```

Look at:

- **Turnover.** Compare each LLM's turnover with the random agents' median (printed under the
  table). They should be similar, otherwise the random agents are not a fair null. If they are
  far apart after the first week or two, adjust `fraction` under the `random` strategy once
  (see section 14), and note the date.
- **Held after failure.** A model that keeps failing validation is measuring its formatting,
  not its trading.
- **Limit hit.** If the risk engine rewrites most of an LLM's proposals, the result reflects
  the risk engine as much as the model. That is worth knowing, not necessarily fixing.

## 13. When something goes wrong

Every problem shows up as a check on the dashboard, an error in the errors table, and (with a
webhook) a Discord alert.

| You see | What it means | What to do |
| --- | --- | --- |
| **Jobs did not run** | The scheduler was not running at that time: machine off or asleep, service stopped, or a crash. | `systemctl status papertrade` and `journalctl -u papertrade`. Then run the missed `settle` and `mark` by hand, oldest first and before the next decide: `python -m papertrade settle --date D`, then `python -m papertrade mark --date D`. A missed `decide` cannot be run for a past session; the strategies simply did not trade that day. |
| **Market data missing the close** | The data refresh failed or IEX had no bar for a symbol. | `python -m papertrade ingest`. If it is still missing at the next decide, every strategy holds for that day; that is the stale-data guard working as designed. |
| `data_refresh_failed` | Alpaca could not be reached. | Usually transient. The jobs carry on and the stale-data guard holds positions if needed. Check the Alpaca status page if it persists. |
| **Strategy halted by the kill switch** | Its drawdown reached 15% (or its own limit). It sold everything and stays in cash. | Decide whether to resume. For a clean experiment, leaving it halted is a valid result. To resume: `python -m papertrade reset-killswitch <strategy>`; its high-water mark restarts at current equity. Note the date either way. |
| **Close to its kill switch** | A strategy is two thirds of the way to its limit. | Nothing to do; it is a heads-up. |
| **LLM decisions held after a failure** (`llm_invalid_output`) | The model's reply failed validation twice, so the strategy kept its positions. | Open the decision on the dashboard to see the reply and the reason. Occasional failures are part of the result. Constant failures mean the model or settings do not suit the task. |
| `llm_error` | The model could not be reached (Ollama down, network, rate limit, wrong key). | Ollama: `systemctl status ollama`, `curl http://localhost:11434/api/tags`. Cloud: check the key in `.env` and your account's limits. |
| **A prompt no longer matches prompts.lock** | A prompt file was edited. The next decide will refuse to run. | Restore it (`git checkout prompts/trader_v1.md`), or keep the edit under a new name (section 14). |
| `order_expired` | An order got no 1-minute bar all day (IEX is partial). | Nothing, if it is occasional. The order is dropped and the strategy decides again the next day. |
| `suspicious_price_move` or `unhandled_corporate_action` | A held symbol moved more than 40% in a day, or had a corporate action other than a split or cash dividend (merger, spin-off). | Check the news for that symbol. Splits and dividends are handled automatically when Alpaca reports them on time. For anything else, the position's value may be wrong from that day; note it in your results. |
| **Daily report was not delivered** | Discord rejected or did not answer. | Check the webhook URL, then `python -m papertrade report --daily D --send`. |
| **Database made by a different version of the code** | The code was updated and its storage format changed. | Go back to the version that made the database to finish the experiment, or start a new database. |
| `REFUSING TO START` | Something points at a non-paper Alpaca URL, or the key is a live key. | Fix `config.yaml` or `.env`. This check cannot be switched off. |
| Dashboard says **No database yet** | Wrong path, or nothing has run yet. | Check `experiment.db_path`, or pass `--db`. |

Every job is idempotent: running one twice for the same date does nothing the second time.
When in doubt, run it again.

## 14. Changing things during the experiment

Every decision stores the exact configuration it used, so changes are always visible
afterwards. Still, each change splits the experiment into before and after.

- **Never edit a prompt in place.** Save the new text under a new version, register it, and
  run it as a new strategy alongside the old one:

  ```bash
  cp prompts/trader_v1.md prompts/trader_v2.md   # edit trader_v2.md
  python -m papertrade lock-prompts
  ```

  ```yaml
  - name: llm_trader_local_v2
    type: llm_trader
    provider: ollama_local
    model: <model>
    prompt: trader_v2
  ```

- **Adding a strategy** is safe. It starts with a fresh $100,000 at its first decide, and its
  percentile against the random agents is computed over its own sessions only.
- **Disabling a strategy** (`enabled: false`) stops new decisions. Its history stays in the
  database and on the dashboard.
- **Changing a model** under the same strategy name mixes two models in one equity curve. Add a
  new strategy instead.
- **Changing risk limits, costs or the universe** affects every strategy from that day on.
  Avoid it.
- **Changing the random agents' `fraction`** affects them from that day on. Do it at most once,
  early, and note the date.

After editing `config.yaml`, run `python -m papertrade check`. The scheduler reloads the
configuration before every job, so no restart is needed (restart it anyway after updating the
code).

## 15. Ending the experiment and reading the results

Stop the scheduler (`sudo systemctl disable --now papertrade`), take a final backup, then:

```bash
python -m papertrade report
python -m papertrade report --format csv  > results.csv
python -m papertrade report --format json > results.json
```

How to read it honestly:

- **Percentile vs random** is the main measure. It answers whether the LLM did better than
  agents that traded just as much with no information. Keep in mind:
  - With 10 random agents, the 90th percentile happens by luck one time in ten.
  - With 50 agents, the steps are finer, but chance still puts a strategy in the top tenth one
    time in ten.
  - One percentile from one run is one observation, not proof.
- **vs bench** is the excess return over buying and holding SPY over the same sessions.
- **8 to 12 weeks is about 40 to 60 trading days.** Sharpe ratios and volatilities from that
  little data have wide error bars; the report says so for shorter ranges.
- **Look at costs and turnover next to returns.** A strategy that trades a lot pays for it,
  which is part of what is being tested.
- **Check the failures.** Held decisions, risk-engine rewrites and halts are part of the
  result, not noise to remove.
- **Ablations** (news on or off, delayed data) are only meaningful if the strategies differ in
  nothing else.

Every number can be traced: open a decision on the dashboard, check its snapshot hash, or run
`python -m papertrade replay <id>` to confirm it reproduces from the stored inputs.

Keep the final database, `config.yaml`, the `prompts/` folder and `requirements.lock` together.
They are everything needed to audit or replay the experiment later.

## 16. Command reference

All commands take `--config PATH` and `--env-file PATH` before the command name.

| Command | What it does |
| --- | --- |
| `check` | Validate config, `.env` and the prompt lock; list strategies |
| `init-db` | Create the database |
| `ingest [--days N]` | Fetch calendar, daily bars, news and corporate actions |
| `snapshot [--date D] [--no-news] [--delay N]` | Print the snapshot for an all-cash account |
| `decide [--date D]` | Pre-open: run strategies, apply the risk engine, queue orders |
| `settle [--date D]` | After the open: fill queued orders |
| `mark [--date D]` | After the close: value positions, update equity, send the report |
| `scheduler` | Run decide, settle and mark unattended on New York time |
| `dashboard [--port N] [--db PATH] [--host H --allow-host NAME]` | Read-only monitoring dashboard |
| `status` | One line per strategy |
| `report [--start D] [--end D] [--format table\|csv\|json] [--db PATH]` | Metrics for a date range |
| `report --daily D [--send]` | The daily report for one date, optionally posted to Discord |
| `replay <id> [--call-llm]` | Re-run a stored decision; with `--call-llm`, ask the model again |
| `reset-killswitch <strategy>` | Let a halted strategy trade again |
| `lock-prompts` | Register new prompt versions in `prompts/prompts.lock` |
| `dry-run --days N [--synthetic] [--baselines-only] [--db PATH]` | Replay recent sessions into a separate database |

Job commands exit with status 1 if they logged an error, so systemd and cron show them as
failed.

**Where things are**

| Path | What |
| --- | --- |
| `config.yaml` | All settings |
| `.env` | Secrets (never committed) |
| `prompts/` | Prompt versions and `prompts.lock` |
| `data/papertrade.sqlite` | The experiment |
| `data/dryrun.sqlite` | The latest dry run |
| `logs/papertrade.log` | Rotating log, UTC timestamps, secrets masked |
| `deploy/systemd/` | Service and timer units |

## 17. Questions

**Does the dashboard slow down or interfere with the jobs?** No. It reads with a separate
read-only connection; SQLite lets readers and the writer work at the same time.

**Why does momentum keep 40% in cash?** Top 3 at a third each is cut to the 20% per-ticker cap.
Set `top_n: 5` to be fully invested.

**Why does equal weight hardly trade?** It rebalances weekly, and drifts smaller than 1% of
equity are below the minimum trade size.

**Why do the random agents trade so much?** They move a fraction of the way to a new random
target every day. Tune `fraction` so their turnover matches the LLM's.

**What is "limit hit" versus "altered"?** *Altered* counts any change by the risk engine,
including skipping a tiny trade. *Limit hit* counts only decisions where a real limit (cap,
turnover, stale data, kill switch) changed the proposal.

**Can I see exactly what the model saw and said?** Yes: open the decision on the dashboard. It
shows the message sent, the raw reply, why a reply was rejected, the parsed output, and the
snapshot with its hash.

**Why are times stored in UTC?** So nothing depends on daylight saving. The dashboard shows
market times in New York time and the rest in your own timezone.

**Can the harness place real trades?** No. There is no live-trading code path, the only trading
client is pinned to the paper endpoint, and the app refuses to start with a live URL or key.
The optional mirror places orders only in your Alpaca **paper** account.
