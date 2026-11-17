"""Fundamentals from SEC EDGAR XBRL ``companyfacts`` (free, no key, descriptive User-Agent).

No lookahead: a fact becomes visible on the day AFTER its filing date at 00:00 UTC (EDGAR gives
the date but the snapshot cannot know the time of day), never at the period end. Every filing's
value is its own row, so a restatement filed after the cutoff cannot replace the earlier value:
for each (concept, period) the builder uses the latest row with ``available_at < cutoff``.

Section items are ordered by priority (lowest priority dropped first by ``fit_extras``):
1. per ticker, in universe order: pe_ttm, ps_ttm, ttm_revenue_growth_yoy_pct, ttm_eps_growth_yoy_pct,
   last_filed, stale_days (a stock with no filings gets a tiny ``unavailable`` entry here);
2. per ticker: gross_margin_pct, operating_margin_pct, fcf_margin_pct, debt_to_equity;
3. per ticker: latest_quarter {period_end, revenue_yoy_pct, eps_yoy_pct};
4. funds: ``{"_status": "n/a", "reason": "etf"}``.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from typing import Any

from ..config import Secrets, Settings, SnapshotFlags
from ..db import transaction
from ..redact import redact
from ..timeutil import day_start_utc, iso, parse_iso
from .budget import Section
from .http import CachedHttp, unavailable

log = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
TICKER_TTL = 7 * 86400  # the ticker -> CIK file changes rarely: refreshed weekly (cached in http_cache)

# metric -> (taxonomy, unit, concepts). Alternates are merged; the first concept wins for a period.
METRICS = {
    "revenue": ("us-gaap", "USD", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                                   "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"]),
    "eps": ("us-gaap", "USD/shares", ["EarningsPerShareDiluted"]),
    "gross": ("us-gaap", "USD", ["GrossProfit"]),
    "opinc": ("us-gaap", "USD", ["OperatingIncomeLoss"]),
    "cfo": ("us-gaap", "USD", ["NetCashProvidedByUsedInOperatingActivities"]),
    "capex": ("us-gaap", "USD", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
    "equity": ("us-gaap", "USD", ["StockholdersEquity",
                                  "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "debt_total": ("us-gaap", "USD", ["LongTermDebt"]),
    "debt_lt": ("us-gaap", "USD", ["LongTermDebtNoncurrent"]),
    "debt_cur": ("us-gaap", "USD", ["LongTermDebtCurrent", "DebtCurrent"]),
    "shares": ("dei", "shares", ["EntityCommonStockSharesOutstanding"]),
    "shares_gaap": ("us-gaap", "shares", ["CommonStockSharesOutstanding"]),
}
WANTED = {(tax, concept): unit for tax, unit, concepts in METRICS.values() for concept in concepts}

Facts = dict[tuple[date | None, date], float]  # (period_start or None for an instant, period_end) -> value


# ------------------------------------------------------------------ refresh


def _cik_map(http: CachedHttp, user_agent: str) -> dict[str, int]:
    data = http.get_json(TICKERS_URL, headers={"User-Agent": user_agent}, ttl=TICKER_TTL)
    return {row["ticker"].upper(): int(row["cik_str"]) for row in data.values()}


def _rows(symbol: str, cik: int, payload: Mapping[str, Any], fetched_at: str) -> list[tuple[Any, ...]]:
    rows = []
    for taxonomy, concepts in payload.get("facts", {}).items():
        for concept, body in concepts.items():
            unit = WANTED.get((taxonomy, concept))
            for fact in body.get("units", {}).get(unit, []) if unit else []:
                if not (fact.get("filed") and fact.get("end") and fact.get("accn") and fact.get("val") is not None):
                    continue
                rows.append((
                    f"{cik:010d}", symbol, concept, unit, fact.get("start", ""), fact["end"], fact.get("fy"),
                    fact.get("fp"), fact.get("form"), fact["accn"], fact["filed"], float(fact["val"]),
                    day_start_utc(fact["filed"], 1), fetched_at,
                ))  # fmt: skip
    return rows


def refresh(conn: sqlite3.Connection, settings: Settings, secrets: Secrets | None, http: CachedHttp | None, now: datetime) -> None:
    """Download companyfacts for the universe's stocks, at most every ``fundamentals_refresh_hours``."""
    if http is None:
        return
    cfg = settings.extras
    headers = {"User-Agent": cfg.sec_user_agent}
    stocks = [s for s in settings.data_symbols if s not in cfg.etf_symbols]
    stale = []
    for symbol in stocks:
        last = conn.execute("SELECT MAX(fetched_at) AS t FROM fundamental_facts WHERE symbol = ?", (symbol,)).fetchone()["t"]
        if last is None or parse_iso(last) <= now - timedelta(hours=cfg.fundamentals_refresh_hours):
            stale.append(symbol)
    if not stale:
        return
    try:
        ciks = _cik_map(http, cfg.sec_user_agent)
    except Exception as exc:
        log.warning("fundamentals: ticker list unavailable: %s", redact(str(exc)))
        return
    for symbol in stale:
        cik = ciks.get(symbol.replace(".", "-"))
        if cik is None:
            log.info("fundamentals: no SEC CIK for %s", symbol)
            continue
        try:
            payload = http.get_json(FACTS_URL.format(cik=cik), headers=headers, ttl=cfg.fundamentals_refresh_hours * 3600)
            rows = _rows(symbol, cik, payload, iso(now))
        except Exception as exc:  # one bad ticker must not stop the others
            log.warning("fundamentals: %s: %s", symbol, redact(str(exc)))
            continue
        with transaction(conn):
            conn.executemany("INSERT OR IGNORE INTO fundamental_facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)


# ------------------------------------------------------------------ point-in-time read


def _load(conn: sqlite3.Connection, symbol: str, cutoff: datetime) -> tuple[dict[str, Facts], str | None]:
    """Metric -> facts as known before ``cutoff``, and the newest ``filed`` date seen."""
    # SQLite returns the bare columns of the row that has the MAX(): the latest filing per period.
    rows = conn.execute(
        "SELECT concept, period_start, period_end, value, MAX(available_at) FROM fundamental_facts "
        "WHERE symbol = ? AND available_at < ? GROUP BY concept, unit, period_start, period_end",
        (symbol, iso(cutoff)),
    ).fetchall()
    newest = conn.execute(
        "SELECT MAX(filed) AS f FROM fundamental_facts WHERE symbol = ? AND available_at < ?", (symbol, iso(cutoff))
    ).fetchone()["f"]
    by_concept: dict[str, Facts] = {}
    for r in rows:
        start = date.fromisoformat(r["period_start"]) if r["period_start"] else None
        by_concept.setdefault(r["concept"], {})[(start, date.fromisoformat(r["period_end"]))] = r["value"]
    out: dict[str, Facts] = {}
    for metric, (_, _, concepts) in METRICS.items():
        merged: Facts = {}
        for concept in reversed(concepts):  # the first listed concept overrides the later ones
            merged.update(by_concept.get(concept, {}))
        out[metric] = merged
    return out, newest


# ------------------------------------------------------------------ math


def _days(start: date | None, end: date) -> int:
    return (end - start).days if start else 0


def _quarter(f: Facts, end: date) -> float | None:
    """Single-quarter value of a flow ending ``end``: the 3-month fact, else a cumulative fact
    minus the previous cumulative one (cash flow items are reported year-to-date), else Q4 as
    the fiscal year minus the three quarters."""
    for (s, e), v in f.items():
        if e == end and 80 <= _days(s, e) <= 100:
            return v
    for (s, e), v in f.items():
        if e != end or _days(s, e) <= 100:
            continue
        prev = [(e2, v2) for (s2, e2), v2 in f.items() if s2 == s and e2 < end]
        if prev and 80 <= (end - max(prev)[0]).days <= 100:
            return v - max(prev)[1]
        quarters = [v2 for (s2, e2), v2 in f.items() if s2 is not None and s2 >= s and e2 < end and 80 <= _days(s2, e2) <= 100]
        if len(quarters) == 3:
            return v - sum(quarters)
    return None


def _near(f: Facts, end: date, tol: int, start: date | None = None, min_days: int = 0, max_days: int = 400) -> tuple[date, date, float] | None:
    best = [
        (abs((e - end).days), s, e, v) for (s, e), v in f.items()
        if s is not None and abs((e - end).days) <= tol and min_days <= _days(s, e) <= max_days
        and (start is None or abs((s - start).days) <= 5)
    ]  # fmt: skip
    return min(best, key=lambda b: b[:3])[1:] if best else None


def _ttm(f: Facts, end: date) -> float | None:
    """Trailing twelve months ending ``end``: the fiscal year, or last fiscal year plus this
    year's cumulative period minus the same cumulative period a year earlier."""
    if (fy := _near(f, end, 0, min_days=350)) is not None:
        return fy[2]
    cur = _near(f, end, 0, min_days=80, max_days=300)
    if cur is None:
        return None
    last_fy = _near(f, cur[0] - timedelta(days=1), 5, min_days=350)
    if last_fy is None:
        return None
    prior = _near(f, end - timedelta(days=365), 12, start=last_fy[0], min_days=80, max_days=300)
    return None if prior is None else last_fy[2] + cur[2] - prior[2]


def _growth(now: float | None, before: float | None) -> float | None:
    return round((now / before - 1) * 100, 2) if now is not None and before is not None and before > 0 else None


def _ratio(a: float | None, b: float | None) -> float | None:
    return round(a / b * 100, 2) if a is not None and b else None


def _latest(f: Facts) -> tuple[date, float] | None:
    inst = [(e, v) for (s, e), v in f.items() if s is None]
    return max(inst) if inst else None


def compute(facts: dict[str, Facts], price: float | None) -> dict[str, Any]:
    """All the output fields for one stock (None where a metric cannot be computed)."""
    rev, eps = facts["revenue"], facts["eps"]
    anchors = sorted({e for (s, e) in (rev or eps) if s is not None and _days(s, e) >= 80}, reverse=True)
    end = next((e for e in anchors if _ttm(rev or eps, e) is not None), None)
    near = _near(rev or eps, end - timedelta(days=365), 12, min_days=80) if end else None
    prev_end = near[1] if near else None

    def ttm(metric: str, at: date | None = end) -> float | None:
        return _ttm(facts[metric], at) if at else None

    rev_ttm, eps_ttm = ttm("revenue"), ttm("eps")
    cfo, capex = ttm("cfo"), ttm("capex")
    fcf = cfo - capex if cfo is not None and capex is not None else None

    eq = _latest(facts["equity"])
    debt = None
    if eq:
        total = facts["debt_total"].get((None, eq[0]))
        lt, cur = facts["debt_lt"].get((None, eq[0])), facts["debt_cur"].get((None, eq[0]), 0.0)
        debt = total if total is not None else (lt + cur if lt is not None else None)

    shares = [x for x in (_latest(facts["shares"]), _latest(facts["shares_gaap"])) if x]
    shares_out = max(shares)[1] if shares else None  # the most recently dated count

    q_end = next((e for e in sorted({e for (s, e) in rev if s is not None}, reverse=True) if _quarter(rev, e) is not None), None)
    quarter = None
    if q_end:
        py = _near(rev, q_end - timedelta(days=365), 12, min_days=80)
        py_end = py[1] if py else None
        quarter = {
            "period_end": q_end.isoformat(),
            "revenue_yoy_pct": _growth(_quarter(rev, q_end), _quarter(rev, py_end) if py_end else None),
            "eps_yoy_pct": _growth(_quarter(eps, q_end), _quarter(eps, py_end) if py_end else None),
        }  # fmt: skip

    return {
        "pe_ttm": round(price / eps_ttm, 2) if price and eps_ttm and eps_ttm > 0 else None,
        "ps_ttm": round(price * shares_out / rev_ttm, 2) if price and shares_out and rev_ttm and rev_ttm > 0 else None,
        "ttm_revenue_growth_yoy_pct": _growth(rev_ttm, ttm("revenue", prev_end)),
        "ttm_eps_growth_yoy_pct": _growth(eps_ttm, ttm("eps", prev_end)),
        "gross_margin_pct": _ratio(ttm("gross"), rev_ttm),
        "operating_margin_pct": _ratio(ttm("opinc"), rev_ttm),
        "fcf_margin_pct": _ratio(fcf, rev_ttm),
        "debt_to_equity": round(debt / eq[1], 2) if debt is not None and eq and eq[1] > 0 else None,
        "latest_quarter": quarter,
    }  # fmt: skip


# ------------------------------------------------------------------ builder

PRIORITY = (
    ("pe_ttm", "ps_ttm", "ttm_revenue_growth_yoy_pct", "ttm_eps_growth_yoy_pct", "last_filed", "stale_days"),
    ("gross_margin_pct", "operating_margin_pct", "fcf_margin_pct", "debt_to_equity"),
    ("latest_quarter",),
)


def build(
    conn: sqlite3.Connection, settings: Settings, flags: SnapshotFlags, cutoff: datetime,
    symbols: list[str], market_block: Mapping[str, Any], secrets: Secrets | None, http: CachedHttp | None,
) -> Section | dict[str, Any]:  # fmt: skip
    """Reads the database only; ``http`` is used by :func:`refresh`."""
    etfs = set(settings.extras.etf_symbols)
    data: dict[str, dict[str, Any]] = {}
    for symbol in symbols:
        if symbol in etfs:
            continue
        facts, last_filed = _load(conn, symbol, cutoff)
        if last_filed is None:
            data[symbol] = unavailable("no filings")
            continue
        price = getattr(market_block.get(symbol), "last_close", None)
        # last_close is the real (unsplit-adjusted) price: a split after the last filing makes EPS and
        # share count stale against it, so the valuation ratios are left null until the next filing.
        split = conn.execute(
            "SELECT 1 FROM corporate_actions WHERE symbol = ? AND type = 'split' AND ex_date > ? AND ex_date < ?",
            (symbol, last_filed, cutoff.date().isoformat()),
        ).fetchone()  # fmt: skip
        fields = compute(facts, None if split else price)
        fields["last_filed"] = last_filed
        fields["stale_days"] = (cutoff.date() - date.fromisoformat(last_filed)).days
        data[symbol] = fields

    items: list[tuple[tuple[str, ...], Any]] = []
    for group in PRIORITY:
        for symbol, fields in data.items():
            if "_status" in fields:
                if group is PRIORITY[0]:
                    items.append((("tickers", symbol), fields))
            else:
                items += [(("tickers", symbol, k), fields[k]) for k in group]
    items += [(("tickers", s), {"_status": "n/a", "reason": "etf"}) for s in symbols if s in etfs]
    if data and all("_status" in v for v in data.values()):
        return unavailable("no filings for any ticker")
    status = "partial" if any("_status" in v for v in data.values()) else "ok"
    return Section("fundamentals", items, status=status)
