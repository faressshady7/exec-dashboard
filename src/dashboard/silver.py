"""Step 3 - Silver layer: turn raw bronze files into clean, typed, de-duplicated tables.

Reads the NEWEST bronze file per source, writes to the `silver` schema in Supabase.
Loads are incremental (upsert): re-running never duplicates rows.

Cleaning rules (each one is a thesis decision you can defend):
  FRED   - missing values ('.') are dropped, never filled; one value per series per day;
           only the last 45 days are re-sent on later runs (FRED revises recent values).
  SEC    - only 10-K / 10-Q (and amendments) numbers are used.
         - a period is classed by length: 3 / 6 / 9 / 12 months, or an instant (balance sheet).
         - the same period appears in many filings (later reports repeat or restate it):
           the most recently FILED value wins.
         - companies switch XBRL tags over time: tags are tried in config order.
         - quarterly values: a reported 3-month figure is used when it exists; otherwise
           it is DERIVED from year-to-date totals (Q2 = 6M - Q1, Q3 = 9M - 6M, Q4 = FY - 9M).
           Cash-flow statements are only filed year-to-date, so they need this.
           Derived rows are flagged derived = TRUE.
  Filings- 10-K, 10-Q, 8-K (+ amendments) with their 8-K item codes
           (2.02 = results of operations, i.e. an earnings release).
  News   - one row per (company, article URL); the same article fetched on two days is kept once.
           Two providers: GDELT (headline only, widest coverage) and Finnhub (headline + summary).
           Finnhub names the outlet ("Yahoo"), mapped to its domain so the same tier rules apply.
           An empty or boilerplate summary ("email help@...") is stored as empty, never shown.
  Filing text - the latest 10-K and 10-Q per company, cut into its risk-factor, MD&A and market-risk
           sections, then into passages of about 1,500 characters for the chatbot's text search.
  Prices - one closing price per company per trading day (FMP; raw close, not dividend-adjusted).
  Shares - shares outstanding from each 10-K/10-Q cover page (dei:EntityCommonStockSharesOutstanding),
           dated at the cover date, newest filing wins. Used only for market cap.
           A cover date later than the filing date (a typo in the filing) is replaced by the filing date.

Drop rule (nothing is dropped silently, and dropped values are NOT stored):
  every value that is not used is dropped for one named reason; only the COUNT per reason is kept.
  Before a drop counts, a checker asks "is this value needed?" (would its quarter be left empty?).
  A value dropped as superseded/duplicate that turns out to be needed stops the run (DropCheckError);
  a needed value that breaks a rule (8-K only, odd period, incomplete sum) is counted as needed_<reason>
  and its quarter is listed in silver.missing_quarter.
  silver.drop_summary    counts per source x company/series x metric x reason (SEC and FRED).
  silver.missing_quarter every expected quarter with no value, per company x metric, and why (no values).

Run:  python -m dashboard.silver
"""
from __future__ import annotations

import csv
import io
import json
import re
from html.parser import HTMLParser
from urllib.parse import urlparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import MetaData, Table, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from dashboard.config import FinancialMetric, Settings, load_settings

FILING_FORMS = {"10-K", "10-Q", "8-K", "10-K/A", "10-Q/A", "8-K/A"}
NUMBER_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}
FRED_RESEND_DAYS = 45

DDL = """
CREATE SCHEMA IF NOT EXISTS silver;

CREATE TABLE IF NOT EXISTS silver.fred_observation (
    series_id  TEXT    NOT NULL,
    obs_date   DATE    NOT NULL,
    value      DOUBLE PRECISION NOT NULL,
    loaded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (series_id, obs_date)
);

CREATE TABLE IF NOT EXISTS silver.sec_fact (
    ticker        TEXT    NOT NULL,
    metric        TEXT    NOT NULL,
    period_type   TEXT    NOT NULL,          -- Q (quarter) | FY (year) | I (instant)
    period_end    DATE    NOT NULL,
    period_start  DATE,                      -- NULL for instants
    value         DOUBLE PRECISION NOT NULL,
    unit          TEXT    NOT NULL,
    xbrl_tag      TEXT    NOT NULL,
    fiscal_year   INTEGER,
    fiscal_period TEXT,
    form          TEXT,
    filed         DATE,
    accn          TEXT,
    derived       BOOLEAN NOT NULL DEFAULT FALSE,
    loaded_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, metric, period_type, period_end)
);

CREATE TABLE IF NOT EXISTS silver.filing (
    accn         TEXT PRIMARY KEY,
    ticker       TEXT NOT NULL,
    form         TEXT NOT NULL,
    filing_date  DATE NOT NULL,
    report_date  DATE,
    items        TEXT,                       -- 8-K item codes, e.g. "2.02,9.01"
    is_earnings  BOOLEAN NOT NULL DEFAULT FALSE,
    url          TEXT,
    loaded_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS silver.news_article (
    company_key     TEXT NOT NULL,           -- ticker or INDUSTRY
    url             TEXT NOT NULL,
    title           TEXT,
    domain          TEXT,
    language        TEXT,
    source_country  TEXT,
    seen_at         TIMESTAMPTZ,
    loaded_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (company_key, url)
);

ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS norm_title TEXT;
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS tier SMALLINT;          -- 1 major outlet, 2 trade press, 3 other
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS relevant BOOLEAN;       -- company/industry term in the headline
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS blocked BOOLEAN;        -- spam / content farm / state media
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS duplicate BOOLEAN;      -- same headline already kept
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS kept BOOLEAN;           -- relevant AND NOT blocked AND NOT duplicate
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS topic TEXT;            -- fuel / labour / results / ... / other
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS usable BOOLEAN;        -- passed the news test: the AI may use it
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS provider TEXT NOT NULL DEFAULT 'gdelt';   -- gdelt | finnhub
ALTER TABLE silver.news_article ADD COLUMN IF NOT EXISTS summary TEXT;          -- Finnhub only (NULL if empty or boilerplate)

CREATE TABLE IF NOT EXISTS silver.filing_passage (
    accn        TEXT    NOT NULL,              -- SEC accession number of the 10-K / 10-Q
    ticker      TEXT    NOT NULL,
    form        TEXT    NOT NULL,
    period_end  DATE,
    filed       DATE,
    section     TEXT    NOT NULL,              -- Risk factors | Management's discussion (MD&A) | Market risk
    seq         INTEGER NOT NULL,              -- passage number within the section
    text        TEXT    NOT NULL,
    url         TEXT,
    loaded_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (accn, section, seq)
);

CREATE TABLE IF NOT EXISTS silver.stock_price (
    ticker      TEXT NOT NULL,
    trade_date  DATE NOT NULL,
    close       DOUBLE PRECISION NOT NULL,
    volume      DOUBLE PRECISION,
    loaded_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, trade_date)
);

CREATE TABLE IF NOT EXISTS silver.share_count (
    ticker     TEXT NOT NULL,
    as_of      DATE NOT NULL,                -- cover-page date, usually a few weeks after quarter end
    shares     DOUBLE PRECISION NOT NULL,
    form       TEXT,
    filed      DATE,
    accn       TEXT,
    loaded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, as_of)
);

DROP TABLE IF EXISTS silver.sec_rejected;

CREATE TABLE IF NOT EXISTS silver.missing_quarter (
    ticker        TEXT NOT NULL,
    metric        TEXT NOT NULL,
    quarter_end   DATE NOT NULL,
    reason        TEXT NOT NULL,
    logged_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (ticker, metric, quarter_end)
);

CREATE TABLE IF NOT EXISTS silver.drop_summary (
    source        TEXT NOT NULL,             -- sec | fred
    entity        TEXT NOT NULL,             -- ticker or FRED series
    metric        TEXT NOT NULL,             -- metric, or '-' for FRED
    reason        TEXT NOT NULL,
    n             INTEGER NOT NULL,
    logged_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS silver.load_log (
    run_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    table_name   TEXT NOT NULL,
    rows_sent    INTEGER NOT NULL,
    source_files TEXT
);
"""


# =========================================================================== bronze files
def latest_file(folder: Path, pattern: str) -> Optional[Path]:
    """Bronze files are named YYYY-MM-DD.*, so the newest sorts last."""
    files = sorted(folder.glob(pattern)) if folder.exists() else []
    return files[-1] if files else None


# =========================================================================== FRED
def parse_fred(raw: bytes, series: str, start: date) -> pd.DataFrame:
    rows = []
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    next(reader, None)
    for r in reader:
        if len(r) < 2 or r[1].strip() in ("", "."):
            continue
        d = date.fromisoformat(r[0].strip())
        if d >= start:
            rows.append((series, d, float(r[1])))
    df = pd.DataFrame(rows, columns=["series_id", "obs_date", "value"])
    return df.drop_duplicates(["series_id", "obs_date"], keep="last")


# =========================================================================== SEC numbers
def _months(start, end) -> Optional[int]:
    if pd.isna(start):
        return 0                                  # instant
    days = (end - start).days
    for m, (lo, hi) in {3: (80, 100), 6: (170, 195), 9: (260, 285), 12: (350, 380)}.items():
        if lo <= days <= hi:
            return m
    return None                                   # odd lengths (e.g. 2 months after a merger)


def _sum_tags(gaap: dict, parts: list[str]) -> list[dict]:
    """Add several tags period by period (newest filing of each). A period is kept only
    when EVERY part reports it, so a missing part never silently shrinks the total."""
    latest: list[dict] = []
    for part in parts:
        best: dict = {}
        for e in gaap.get(part, {}).get("units", {}).get("USD", []):
            if e.get("form") not in NUMBER_FORMS:
                continue
            k = (e.get("start"), e["end"])
            if k not in best or e["filed"] > best[k]["filed"]:
                best[k] = e
        latest.append(best)
    out = []
    for k in set.intersection(*(set(b) for b in latest)) if latest else []:
        rows = [b[k] for b in latest]
        newest = max(rows, key=lambda e: e["filed"])
        out.append({**newest, "val": sum(r["val"] for r in rows)})
    return out


def extract_candidates(facts: dict, metric: str, spec: FinancialMetric) -> pd.DataFrame:
    """All rows for one metric, best tag + newest filing per period."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for rank, raw_tag in enumerate(spec.tags):
        sign = -1 if raw_tag.startswith("-") else 1          # "-Tag" = flip the sign (net-income-style tags)
        tag = raw_tag.lstrip("-")
        if "+" in tag:                                        # "A+B" = sum of two tags for the same period
            entries, unit = _sum_tags(gaap, tag.split("+")), "USD"
        else:
            units = gaap.get(tag, {}).get("units", {})
            unit = "USD" if "USD" in units else next(iter(units), None)
            entries = units.get(unit, []) if unit else []
        for e in entries:
            if e.get("form") not in NUMBER_FORMS:
                continue
            rows.append({"metric": metric, "xbrl_tag": raw_tag, "rank": rank, "unit": unit,
                         "period_start": e.get("start"), "period_end": e["end"], "value": sign * e["val"],
                         "fiscal_year": e.get("fy"), "fiscal_period": e.get("fp"),
                         "form": e.get("form"), "filed": e.get("filed"), "accn": e.get("accn")})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in ("period_start", "period_end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["months"] = [_months(s, e) for s, e in zip(df["period_start"], df["period_end"])]
    df = df[df["months"].notna()]
    df = df[(df["months"] == 0) == (spec.kind == "instant")]
    # best tag, then newest filing -> one row per exact period
    df = df.sort_values(["rank", "filed"], ascending=[True, False])
    df = df.drop_duplicates(["months", "period_start", "period_end"], keep="first")
    df = df.drop_duplicates(["months", "period_end"], keep="first")   # two tags, slightly different starts
    return df.drop(columns="rank")


def to_periods(df: pd.DataFrame) -> pd.DataFrame:
    """Return Q / FY rows for a duration metric: reported quarters + quarters derived from YTD."""
    out = []
    direct_q = df[df["months"] == 3]
    have_q_end = set(direct_q["period_end"])
    for _, r in direct_q.iterrows():
        out.append({**r, "period_type": "Q", "derived": False})
    for _, r in df[df["months"] == 12].iterrows():
        out.append({**r, "period_type": "FY", "derived": False})

    # year-to-date chains share the fiscal-year start date: 3M, 6M, 9M, 12M
    for _, chain in df[df["months"].isin([3, 6, 9, 12])].groupby("period_start"):
        chain = chain.sort_values("months")
        prev = None
        for _, cur in chain.iterrows():
            if prev is not None and cur["months"] - prev["months"] == 3 and cur["period_end"] not in have_q_end:
                out.append({**cur, "period_type": "Q", "derived": True,
                            "period_start": prev["period_end"] + pd.Timedelta(days=1),
                            "value": cur["value"] - prev["value"],
                            "fiscal_period": {6: "Q2", 9: "Q3", 12: "Q4"}[cur["months"]]})
                have_q_end.add(cur["period_end"])
            prev = cur

    # fallback for Q4: FY minus three reported quarters inside it (no 9M filed)
    rows = pd.DataFrame(out) if out else pd.DataFrame()
    if not rows.empty:
        q = rows[rows["period_type"] == "Q"]
        for _, fy in rows[rows["period_type"] == "FY"].iterrows():
            if fy["period_end"] in have_q_end:
                continue
            inside = q[(q["period_start"] >= fy["period_start"]) & (q["period_end"] < fy["period_end"])]
            if len(inside) == 3:
                out.append({**fy, "period_type": "Q", "derived": True, "fiscal_period": "Q4",
                            "period_start": inside["period_end"].max() + pd.Timedelta(days=1),
                            "value": fy["value"] - inside["value"].sum()})
                have_q_end.add(fy["period_end"])
    return pd.DataFrame(out)


def build_sec_facts(facts: dict, ticker: str, s: Settings) -> pd.DataFrame:
    frames = []
    for metric, spec in s.financial_metrics.items():
        df = extract_candidates(facts, metric, spec)
        if df.empty:
            continue
        if spec.kind == "duration":
            df = to_periods(df)
        else:
            df = df.assign(period_type="I", derived=False)
        if not df.empty:                       # e.g. only half-year totals with nothing to derive from
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out[out["period_end"] >= pd.Timestamp(s.project.start_date)]
    out["ticker"] = ticker
    for c in ("period_start", "period_end", "filed"):
        out[c] = pd.to_datetime(out[c]).dt.date
    out["period_start"] = out["period_start"].where(out["period_type"] != "I", None)
    cols = ["ticker", "metric", "period_type", "period_end", "period_start", "value", "unit",
            "xbrl_tag", "fiscal_year", "fiscal_period", "form", "filed", "accn", "derived"]
    out = out[cols].drop_duplicates(["ticker", "metric", "period_type", "period_end"], keep="first")
    out["fiscal_year"] = out["fiscal_year"].astype("Int64")
    return out



# =========================================================================== audit trail
REASONS = {
    "form_not_used": "number comes from a report type other than 10-K/10-Q (e.g. 8-K, S-1)",
    "before_project_start": "period ends before the project start date",
    "odd_period_length": "period is not 3, 6, 9 or 12 months (e.g. a short period after a merger)",
    "wrong_period_type": "a balance-sheet value for a flow metric, or the reverse",
    "lower_priority_tag": "a preferred XBRL tag reports the same period",
    "restated_in_newer_filing": "a newer filing reports a DIFFERENT value for the same period (restatement)",
    "repeated_in_newer_filing": "a newer filing repeats the same value (comparative column)",
    "duplicate_entry": "the same filing lists the same period twice",
    "ytd_total_used_to_derive_quarter": "year-to-date total, used to calculate a single quarter",
    "ytd_total_not_needed": "year-to-date total, the quarter was reported directly",
    "ytd_total_unused": "year-to-date total, no quarter could be calculated from it",
    "incomplete_sum": "part of a summed tag; another part is missing for this period, so no total",
    "summed_into_total": "part of a summed tag, added into the total",
    "not_selected": "another entry for a period ending the same day was selected",
}


def _raw_entries(facts: dict, spec: FinancialMetric):
    """Every raw SEC entry for a metric's tags, as (raw_tag, entry). Summed tags yield their parts."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for raw_tag in spec.tags:
        tag = raw_tag.lstrip("-")
        for part in tag.split("+"):
            units = gaap.get(part, {}).get("units", {})
            unit = "USD" if "USD" in units else next(iter(units), None)
            for e in (units.get(unit, []) if unit else []):
                yield raw_tag, part, e


def audit_sec(facts: dict, ticker: str, s: Settings, kept: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Name the reason every SEC entry that is not in `kept` was dropped.
    Returns (in-memory reasons per dropped entry - used only to explain missing quarters, never stored,
    count per reason - stored in silver.drop_summary)."""
    start = pd.Timestamp(s.project.start_date)
    rows, counts = [], {}
    k = kept[kept["ticker"] == ticker] if len(kept) and "ticker" in kept else pd.DataFrame()

    def win(metric, ptype, end):
        if not len(k):
            return None
        m = k[(k["metric"] == metric) & (k["period_type"] == ptype) & (k["period_end"] == end)]
        return m.iloc[0] if len(m) else None

    gaap = facts.get("facts", {}).get("us-gaap", {})

    def complete_periods(raw_tag):
        """Periods (start, end) that EVERY part of a summed tag reports - the only ones that get a total."""
        sets = []
        for part in raw_tag.lstrip("-").split("+"):
            sets.append({(e.get("start"), e["end"]) for e in gaap.get(part, {}).get("units", {}).get("USD", [])
                         if e.get("form") in NUMBER_FORMS})
        return set.intersection(*sets) if sets else set()

    for metric, spec in s.financial_metrics.items():
        seen = set()
        sums = {t: complete_periods(t) for t in spec.tags if "+" in t}
        for raw_tag, part, e in _raw_entries(facts, spec):
            st = pd.to_datetime(e.get("start"), errors="coerce")
            en = pd.to_datetime(e.get("end"), errors="coerce")
            filed = pd.to_datetime(e.get("filed"), errors="coerce")
            months = _months(st, en) if pd.notna(en) else None
            base = {"ticker": ticker, "metric": metric, "xbrl_tag": part if "+" in raw_tag else raw_tag,
                    "form": e.get("form"), "period_start": st.date() if pd.notna(st) else None,
                    "period_end": en.date() if pd.notna(en) else None, "months": months,
                    "value": e.get("val"), "filed": filed.date() if pd.notna(filed) else None,
                    "accn": e.get("accn"), "kept_value": None, "kept_accn": None}
            key = (raw_tag, part, e.get("start"), e.get("end"), e.get("accn"), e.get("val"))
            if key in seen:
                reason = "duplicate_entry"
            elif pd.isna(en) or en < start:
                counts[(metric, "before_project_start")] = counts.get((metric, "before_project_start"), 0) + 1
                seen.add(key)
                continue
            elif e.get("form") not in NUMBER_FORMS:
                reason = "form_not_used"
            elif months is None:
                reason = "odd_period_length"
            elif (months == 0) != (spec.kind == "instant"):
                reason = "wrong_period_type"
            else:
                ptype = "I" if months == 0 else "Q" if months == 3 else "FY" if months == 12 else None
                w = win(metric, ptype, en.date()) if ptype else None
                if "+" in raw_tag and (e.get("start"), e.get("end")) not in sums[raw_tag]:
                    reason = "incomplete_sum"
                elif ptype is None:                                        # 6 or 9 months year-to-date
                    q = win(metric, "Q", en.date())
                    reason = ("ytd_total_used_to_derive_quarter" if q is not None and bool(q["derived"])
                              else "ytd_total_not_needed" if q is not None else "ytd_total_unused")
                elif "+" in raw_tag:
                    reason = ("summed_into_total" if w is not None and w["xbrl_tag"] == raw_tag
                              else "incomplete_sum" if w is None else "lower_priority_tag")
                elif w is None:
                    reason = "not_selected"
                elif w["accn"] == e.get("accn") and w["xbrl_tag"] == raw_tag and float(w["value"]) == float(
                        (-1 if raw_tag.startswith("-") else 1) * e.get("val")) and not bool(w["derived"]):
                    seen.add(key)
                    continue                                            # this IS the kept value
                elif bool(w["derived"]) and ptype == "Q":
                    reason = "lower_priority_tag"
                elif w["xbrl_tag"] != raw_tag:
                    reason = "lower_priority_tag"
                elif w["accn"] == e.get("accn"):
                    reason = "duplicate_entry"
                else:
                    kept_v = float(w["value"]) * (-1 if raw_tag.startswith("-") else 1)
                    reason = "repeated_in_newer_filing" if abs(kept_v - e.get("val")) < 0.5 else "restated_in_newer_filing"
                if w is not None and reason not in ("summed_into_total",):
                    base["kept_value"], base["kept_accn"] = float(w["value"]), w["accn"]
            seen.add(key)
            rows.append({**base, "reason": reason})
            counts[(metric, reason)] = counts.get((metric, reason), 0) + 1
    rej = pd.DataFrame(rows)
    rej, counts = check_drops(rej, k, counts)
    summary = [{"source": "sec", "entity": ticker, "metric": m, "reason": r, "n": n} for (m, r), n in sorted(counts.items())]
    return rej, summary


# Reasons that only make sense if ANOTHER value covers the same period. If one of them ever leaves a
# quarter empty, the drop logic itself is wrong: stop the run instead of losing data.
COVERED_REASONS = {"lower_priority_tag", "restated_in_newer_filing", "repeated_in_newer_filing",
                   "duplicate_entry", "ytd_total_not_needed", "ytd_total_used_to_derive_quarter",
                   "summed_into_total", "not_selected"}


class DropCheckError(RuntimeError):
    pass


def check_drops(rej: pd.DataFrame, kept: pd.DataFrame, counts: dict) -> tuple[pd.DataFrame, dict]:
    """The checker that runs BEFORE anything is dropped for good: is this value needed?
    A value is needed when, without it, its quarter would have no value for that metric.
    - 'covered' reasons (newer filing, preferred tag, duplicate, ...) must never be needed -> DropCheckError.
    - other reasons (8-K only, odd period, incomplete sum, unusable year-to-date total) can be needed:
      they are still dropped (they break a rule), but counted as 'needed_' + reason and listed in
      missing_quarter, so a real gap is never hidden."""
    if rej.empty:
        return rej, counts
    rej = rej.copy()
    have = set()
    if len(kept):
        kq = kept[kept["period_type"].isin(["Q", "I"])]
        have = {(m, pd.Period(pd.Timestamp(e), "Q")) for m, e in zip(kq["metric"], kq["period_end"])}
    q = [pd.Period(pd.Timestamp(e), "Q") if e is not None else None for e in rej["period_end"]]
    rej["needed"] = [p is not None and (m, p) not in have for m, p in zip(rej["metric"], q)]
    bad = rej[rej["needed"] & rej["reason"].isin(COVERED_REASONS)]
    if len(bad):
        raise DropCheckError("Drop check failed - a value would be dropped although nothing else covers its quarter:\n"
                             + bad[["ticker", "metric", "period_end", "reason"]].head(10).to_string(index=False))
    for (m, r), n in rej[rej["needed"]].groupby(["metric", "reason"]).size().items():
        counts[(m, r)] -= n
        if counts[(m, r)] == 0:
            del counts[(m, r)]
        counts[(m, "needed_" + r)] = counts.get((m, "needed_" + r), 0) + n
    rej.loc[rej["needed"], "reason"] = "needed_" + rej.loc[rej["needed"], "reason"]
    return rej, counts


def fred_missing(raw: bytes, series: str, start: date) -> dict:
    """Days FRED lists with '.' (no value published) inside the project window - counted, never filled."""
    n = 0
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    next(reader, None)
    for r in reader:
        if len(r) >= 2 and r[1].strip() in ("", ".") and date.fromisoformat(r[0].strip()) >= start:
            n += 1
    return {"source": "fred", "entity": series, "metric": "-", "reason": "no_value_published", "n": n}


def missing_quarters(kept: pd.DataFrame, rejected: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Every calendar quarter between the project start and each company's latest reported quarter
    that has no value for a metric, with the most likely reason."""
    cols = ["ticker", "metric", "quarter_end", "reason"]
    if kept.empty:
        return pd.DataFrame(columns=cols)
    kq = kept[kept["period_type"].isin(["Q", "I"])].copy()
    kq["qe"] = pd.to_datetime(kq["period_end"]).dt.to_period("Q")
    rej = rejected.copy() if len(rejected) else pd.DataFrame(columns=["ticker", "metric", "period_end", "reason"])
    if len(rej):
        rej["qe"] = pd.to_datetime(rej["period_end"]).dt.to_period("Q")
    first = pd.Period(pd.Timestamp(s.project.start_date), "Q")
    out = []
    for t in sorted(kq["ticker"].unique()):
        last = kq[kq["ticker"] == t]["qe"].max()
        for metric in s.financial_metrics:
            have = set(kq[(kq["ticker"] == t) & (kq["metric"] == metric)]["qe"])
            if not have:
                out.append({"ticker": t, "metric": metric, "quarter_end": last.end_time.date(),
                            "reason": "metric never reported under any configured tag"})
                continue
            for q in pd.period_range(max(first, min(have)), last, freq="Q"):
                if q in have:
                    continue
                r = rej[(rej["ticker"] == t) & (rej["metric"] == metric) & (rej["qe"] == q)] if len(rej) else rej
                mine = kq[(kq["ticker"] == t) & (kq["metric"] == metric)]
                before = mine[mine["qe"] < q].sort_values("qe")
                year_ends = set(mine[mine["qe"].map(lambda x: x.quarter == 4)]["qe"].map(lambda x: x.year))
                interim_that_year = mine[(mine["qe"].map(lambda x: x.year) == q.year) & (mine["qe"].map(lambda x: x.quarter) < 4)]
                if len(r):
                    reason = "only values that break a rule: " + ", ".join(sorted({x.replace("needed_", "") for x in r["reason"]}))
                elif len(before) and float(before.iloc[-1]["value"]) == 0 and not len(mine[mine["qe"] > q]):
                    reason = (f"last reported value was 0 ({before.iloc[-1]['qe'].end_time.date()}); "
                              "the line is no longer reported, so it is counted as 0")
                elif q.quarter < 4 and (q.year in year_ends or q.year - 1 in year_ends) and not len(interim_that_year):
                    reason = "reported only at year-end that year (the 10-Q did not tag it); left blank, not estimated"
                else:
                    reason = "not reported in the SEC data for this quarter"
                out.append({"ticker": t, "metric": metric, "quarter_end": q.end_time.date(), "reason": reason})
    return pd.DataFrame(out, columns=cols)

# =========================================================================== filings / news
def parse_filings(raw: bytes, ticker: str, cik: int, start: date) -> pd.DataFrame:
    recent = json.loads(raw).get("filings", {}).get("recent", {})
    rows = []
    for i, form in enumerate(recent.get("form", [])):
        if form not in FILING_FORMS:
            continue
        filed = date.fromisoformat(recent["filingDate"][i])
        if filed < start:
            continue
        accn = recent["accessionNumber"][i]
        items = (recent.get("items") or [""] * len(recent["form"]))[i] or None
        doc = (recent.get("primaryDocument") or [""] * len(recent["form"]))[i]
        rows.append({
            "accn": accn, "ticker": ticker, "form": form, "filing_date": filed,
            "report_date": date.fromisoformat(recent["reportDate"][i]) if recent["reportDate"][i] else None,
            "items": items, "is_earnings": bool(items and "2.02" in items.split(",")),
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn.replace('-', '')}/{doc}" if doc else None,
        })
    return pd.DataFrame(rows)


def parse_news(raw: bytes, key: str) -> pd.DataFrame:
    text_ = raw.decode("utf-8", errors="replace").strip()
    articles = json.loads(text_).get("articles", []) if text_ else []
    rows = []
    for a in articles:
        if not a.get("url"):
            continue
        seen = a.get("seendate")
        rows.append({"company_key": key, "url": a["url"], "title": a.get("title"),
                     "domain": a.get("domain"), "language": a.get("language"),
                     "source_country": a.get("sourcecountry"),
                     "seen_at": datetime.strptime(seen, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                     if seen else None, "provider": "gdelt", "summary": None})
    return pd.DataFrame(rows).drop_duplicates(["company_key", "url"]) if rows else pd.DataFrame()


def combine_news(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """All news feeds in one table, one row per (company_key, url).

    Market news is stored as INDUSTRY, so one article can arrive from the industry feed and a market feed
    (or two market feeds), and GDELT and Finnhub can both return it. Postgres refuses an upsert that touches
    the same key twice in one command (the 3 Dec 2026 run failed on this), so duplicates go here. A row with
    a summary (Finnhub) is kept over one without; otherwise the first feed wins."""
    frames = [x for x in frames if not x.empty]
    if not frames:
        return pd.DataFrame()
    news = pd.concat(frames, ignore_index=True)
    has_summary = news["summary"].notna() if "summary" in news else pd.Series(False, index=news.index)
    order = has_summary.map({True: 0, False: 1}).sort_values(kind="stable").index
    return news.loc[order].drop_duplicates(["company_key", "url"], keep="first").sort_index().reset_index(drop=True)


def clean_summary(summary: str, n) -> Optional[str]:
    """A real summary, or None: too short, or a boilerplate line such as 'For questions about this
    article... email help@...' (seen in Finnhub's Yahoo/Trefis items, Oct 2026)."""
    t = re.sub(r"\s+", " ", summary or "").strip()
    if len(t) < n.summary_min_chars or any(b.lower() in t.lower() for b in n.summary_boilerplate):
        return None
    return t


def parse_finnhub_news(raw: bytes, key: str, n) -> pd.DataFrame:
    """Finnhub company news -> the same columns as GDELT + provider + summary."""
    data = json.loads(raw) if raw.strip() else []
    rows = []
    for a in data if isinstance(data, list) else []:
        if not a.get("url") or not a.get("headline"):
            continue
        src = (a.get("source") or "").strip()
        domain = n.finnhub_sources.get(src) or (urlparse(a["url"]).hostname or "").removeprefix("www.")
        rows.append({"company_key": key, "url": a["url"], "title": a["headline"], "domain": domain,
                     "language": "english", "source_country": None,
                     "seen_at": datetime.fromtimestamp(a["datetime"], tz=timezone.utc) if a.get("datetime") else None,
                     "provider": "finnhub", "summary": clean_summary(a.get("summary"), n)})
    return pd.DataFrame(rows).drop_duplicates(["company_key", "url"]) if rows else pd.DataFrame()


# =========================================================================== filing text
FILING_SECTIONS = {   # (section name, its heading) - matched at the start of a line
    "10-K": [("Risk factors", r"item\s*1a\b\W*risk\s+factors"),
             ("Management's discussion (MD&A)", r"item\s*7\b\W*management"),
             ("Market risk", r"item\s*7a\b\W*quantitative")],
    "10-Q": [("Management's discussion (MD&A)", r"item\s*2\b\W*management"),
             ("Market risk", r"item\s*3\b\W*quantitative"),
             ("Risk factors", r"item\s*1a\b\W*risk\s+factors")],
}
NEXT_ITEM = r"(?im)^\s*item\s*\d{1,2}[a-c]?\b"      # a section ends at the next item heading, whatever its number
PASSAGE_CHARS = 1500
MAX_PASSAGES = 300                         # per section: keeps one 10-K well under 1 MB of text


class _Text(HTMLParser):
    """HTML -> plain text, one line per block element. Skips scripts, styles and the hidden
    inline-XBRL header (ix:header) that SEC documents carry."""
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section"}
    CELL = {"td", "th"}                               # table cells: a space, so "Risk Factors" + "12" stay apart
    SKIP = {"script", "style", "ix:header", "head", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        elif tag in self.CELL:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(raw: bytes) -> str:
    p = _Text()
    p.feed(raw.decode("utf-8", errors="replace"))
    lines = [re.sub(r"\s+", " ", x).strip() for x in "".join(p.parts).replace("\xa0", " ").split("\n")]
    return "\n".join(x for x in lines if x)


def find_sections(text_: str, form: str) -> dict[str, str]:
    """Each section = from its heading to the next item heading. The table of contents also lists
    the headings, so the LONGEST match wins (a contents entry is one line, the real section pages)."""
    out = {}
    for name, start in FILING_SECTIONS.get(form.split("/")[0], []):
        best = ""
        for m in re.finditer(rf"(?im)^\s*{start}", text_):
            e = re.search(NEXT_ITEM, text_[m.end():])
            body = text_[m.start(): m.end() + (e.start() if e else len(text_) - m.end())]
            best = body if len(body) > len(best) else best
        if len(best) > 300:                      # a heading with no text = not found
            out[name] = best
    return out


def passages(section: str, size: int = PASSAGE_CHARS) -> list[str]:
    """Whole paragraphs, packed up to `size` characters (a long paragraph is cut at sentence ends)."""
    out, cur = [], ""
    for para in section.split("\n"):
        if re.fullmatch(r"(?i)table of contents|\d{1,3}", para.strip()):     # page footers in SEC documents
            continue
        for piece in (re.split(r"(?<=[.;])\s+", para) if len(para) > size else [para]):
            if cur and len(cur) + len(piece) + 1 > size:
                out.append(cur)
                cur = ""
            cur = f"{cur}\n{piece}" if cur else piece
    if cur:
        out.append(cur)
    return [p for p in out if len(p) >= 80][:MAX_PASSAGES]


def filing_passages(raw: bytes, meta: dict, ticker: str, url: str) -> pd.DataFrame:
    rows = []
    for name, body in find_sections(html_to_text(raw), meta["form"]).items():
        for i, p in enumerate(passages(body)):
            rows.append({"accn": meta["accn"], "ticker": ticker, "form": meta["form"],
                         "period_end": meta["period"] or None, "filed": meta["filed"], "section": name,
                         "seq": i + 1, "text": p, "url": url})
    return pd.DataFrame(rows)


# =========================================================================== news filter
def parse_prices(raw: bytes, ticker: str, start: date) -> pd.DataFrame:
    """FMP daily prices -> (ticker, trade_date, close, volume), one row per day."""
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("historical", [])
    rows = [{"ticker": ticker, "trade_date": r["date"], "close": float(r["close"]),
             "volume": float(r["volume"]) if r.get("volume") is not None else None}
            for r in data if r.get("date") and r.get("close") is not None]
    df = pd.DataFrame(rows, columns=["ticker", "trade_date", "close", "volume"])
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df = df[(df["trade_date"] >= start) & (df["close"] > 0)]
    return df.drop_duplicates(["ticker", "trade_date"], keep="last").reset_index(drop=True)


def parse_shares(facts: dict, ticker: str) -> pd.DataFrame:
    """Cover-page shares outstanding from 10-K/10-Q filings; newest filing wins per date."""
    units = facts.get("facts", {}).get("dei", {}).get("EntityCommonStockSharesOutstanding", {}).get("units", {})
    rows = [{"ticker": ticker, "as_of": e["end"], "shares": float(e["val"]), "form": e.get("form"),
             "filed": e.get("filed"), "accn": e.get("accn")}
            for e in units.get("shares", []) if e.get("form") in NUMBER_FORMS and e.get("val")]
    df = pd.DataFrame(rows, columns=["ticker", "as_of", "shares", "form", "filed", "accn"])
    if df.empty:
        return df
    df["as_of"] = pd.to_datetime(df["as_of"]).dt.date
    df["filed"] = pd.to_datetime(df["filed"]).dt.date
    # a cover date AFTER the filing date is a typo in the filing (found: AAL's Q2 2026 10-Q says
    # 17 Jul 2027 instead of 2026) -> use the filing date, which is never earlier than the true count date
    late = df["filed"].notna() & (df["as_of"] > df["filed"])
    df.loc[late, "as_of"] = df.loc[late, "filed"]
    df = df.sort_values("filed").drop_duplicates(["ticker", "as_of"], keep="last")
    return df.sort_values("as_of").reset_index(drop=True)


def _domain_in(domain: str, lst: list[str]) -> bool:
    d = (domain or "").lower().strip()
    return any(d == x or d.endswith("." + x) for x in lst)


def news_tier(domain: str, f) -> int:
    return 1 if _domain_in(domain, f.tier1) else 2 if _domain_in(domain, f.tier2) else 3


def headline_relevant(title: str, terms: list[str]) -> bool:
    t = (title or "").lower()
    for term in terms:
        if term[:1].isupper() and len(term) <= 5:                  # ticker / short name (UAL, GDP, Fed): whole word,
            if re.search(rf"\b{re.escape(term)}\b", title or ""):  # case-sensitive
                return True
        elif len(term) <= 4:                                       # short word ('war'): whole word, not 'award'
            if re.search(rf"\b{re.escape(term.lower())}\b", t):
                return True
        elif term.lower() in t:
            return True
    return False


def normalize_title(title: str) -> str:
    """'Delta unveils X - Reuters' and 'Delta unveils X | CNBC' -> 'delta unveils x' (for duplicates)."""
    t = re.sub(r"\s[-|–]\s[^-|–]{2,40}$", "", (title or "").strip())
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).replace("  ", " ").strip()


def classify_news(df: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Tag every article: tier, relevant, blocked, duplicate, kept. Duplicates keep the best
    tier first, then the earliest seen. Nothing is deleted - the funnel stays measurable."""
    f = s.news_filter
    df = df.copy()
    df["norm_title"] = df["title"].map(normalize_title)
    df["tier"] = df["domain"].map(lambda d: news_tier(d, f))
    df["blocked"] = df["domain"].map(lambda d: _domain_in(d, f.blocklist))
    summ = df["summary"] if "summary" in df else pd.Series([None] * len(df), index=df.index)
    # relevant = a company/industry term in the headline, or (Finnhub) in its summary. Industry news may also
    # be market news: a headline about a market driver (oil, interest rates, the economy) need not name an airline.
    market = [t for terms in s.market_news_terms.values() for t in terms]
    terms_for = lambda k: f.headline_terms.get(k, []) + (market if k == "INDUSTRY" else [])
    df["relevant"] = [headline_relevant(t, terms_for(k)) or
                      (isinstance(sm, str) and headline_relevant(sm, terms_for(k)))
                      for t, k, sm in zip(df["title"], df["company_key"], summ)]
    df["duplicate"] = False
    cand = df[df["relevant"] & ~df["blocked"]].sort_values(["tier", "seen_at"])
    dup_idx = cand[cand.duplicated(["company_key", "norm_title"], keep="first")].index
    df.loc[dup_idx, "duplicate"] = True
    df.loc[near_duplicates(df.drop(index=dup_idx), f.near_duplicate), "duplicate"] = True   # same story, other wording
    df["kept"] = df["relevant"] & ~df["blocked"] & ~df["duplicate"]
    df["topic"] = df["title"].map(lambda x: news_topic(x, s.news_topics))
    # the news test: kept (relevant, not blocked, not a repeat) + credible source + a topic the dashboard has
    df["usable"] = df["kept"] & (df["tier"] <= f.ai_max_tier) & (df["topic"] != "other")
    return df


STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "as", "at", "by", "with", "after", "its", "is", "s"}


def _words(norm_title: str) -> set:
    return {w for w in (norm_title or "").split() if w not in STOP and len(w) > 1}


def near_duplicates(df: pd.DataFrame, threshold: float) -> list:
    """The same story told by several outlets: headlines sharing `threshold`+ of their words
    (Jaccard) within 3 days count once; the best tier, then the earliest, is kept."""
    cand = df[df["relevant"] & ~df["blocked"]].sort_values(["tier", "seen_at"])
    out = []
    for _, g in cand.groupby("company_key"):
        kept: list[tuple] = []
        for i, r in g.iterrows():
            w, ts = _words(r["norm_title"]), pd.to_datetime(r["seen_at"], utc=True, errors="coerce")
            dup = any(len(w | kw) and len(w & kw) / len(w | kw) >= threshold
                      and (pd.isna(ts) or pd.isna(kts) or abs((ts - kts).days) <= 3) for kw, kts in kept)
            (out.append(i) if dup else kept.append((w, ts)))
    return out


def news_topic(title: str, topics: dict) -> str:
    """First topic (in settings order) with a word in the headline; 'other' if none."""
    t = f" {(title or '').lower()} "
    for topic, words in topics.items():
        if any((f" {w.strip()} " in t) if len(w.strip()) <= 4 else (w.lower() in t) for w in words):
            return topic
    return "other"


def refilter_news(eng: Engine, s: Settings) -> dict:
    """Re-tag ALL stored articles (so changing the lists in settings.yaml applies to history)."""
    with eng.connect() as con:
        df = pd.DataFrame(con.execute(text(
            "SELECT company_key, url, title, domain, seen_at, summary FROM silver.news_article")).mappings().all())
    if df.empty:
        return {"total": 0}
    df = classify_news(df, s)
    rows = df[["company_key", "url", "norm_title", "tier", "relevant", "blocked", "duplicate", "kept", "topic", "usable"]]
    with eng.begin() as con:
        con.execute(text("""UPDATE silver.news_article SET norm_title=:norm_title, tier=:tier, relevant=:relevant,
                            blocked=:blocked, duplicate=:duplicate, kept=:kept, topic=:topic, usable=:usable
                            WHERE company_key=:company_key AND url=:url"""),
                    rows.astype(object).to_dict("records"))
    rel = df[df["relevant"]]
    return {"total": len(df), "relevant": int(df["relevant"].sum()),
            "not_blocked": int((df["relevant"] & ~df["blocked"]).sum()), "kept": int(df["kept"].sum()),
            "tier1": int((df["kept"] & (df["tier"] == 1)).sum()), "tier2": int((df["kept"] & (df["tier"] == 2)).sum()),
            "tier3": int((df["kept"] & (df["tier"] == 3)).sum()), "blocked_relevant": int((rel["blocked"]).sum()),
            "usable": int(df["usable"].sum()),
            "usable_sample": [f"[{r.topic}] {r.company_key}: {str(r.title)[:90]}" for r in
                              df[df["usable"]].sort_values("seen_at", ascending=False).head(8).itertuples()],
            "usable_by_topic": df[df["usable"]]["topic"].value_counts().to_dict()}


# =========================================================================== database
def ensure_tables(eng: Engine) -> None:
    with eng.begin() as con:
        for stmt in [x for x in DDL.split(";") if x.strip()]:
            con.execute(text(stmt))


def upsert(eng: Engine, table: str, df: pd.DataFrame, keys: list[str], chunk: int = 2000) -> int:
    """INSERT ... ON CONFLICT (keys) DO UPDATE: re-running a load never creates duplicates."""
    if df.empty:
        return 0
    schema, name = table.split(".")
    tbl = Table(name, MetaData(), schema=schema, autoload_with=eng)
    records = df.astype(object).where(df.notna(), None).to_dict("records")
    with eng.begin() as con:
        for i in range(0, len(records), chunk):
            stmt = pg_insert(tbl).values(records[i:i + chunk])
            update = {c: stmt.excluded[c] for c in df.columns if c not in keys}
            update["loaded_at"] = text("now()")
            con.execute(stmt.on_conflict_do_update(index_elements=keys, set_=update))
    return len(records)


def _log(eng: Engine, table: str, n: int, files: list[str]) -> None:
    with eng.begin() as con:
        con.execute(text("INSERT INTO silver.load_log (table_name, rows_sent, source_files) VALUES (:t, :n, :f)"),
                    {"t": table, "n": n, "f": ", ".join(files)})


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [x for x in frames if not x.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# =========================================================================== run
def write_audit(eng: Engine, missing: pd.DataFrame, summary: list[dict], tickers: list[str]) -> dict:
    """Replace this run's drop counts and missing-quarter list (they describe the newest bronze snapshot)."""
    with eng.begin() as con:
        con.execute(text("DELETE FROM silver.missing_quarter WHERE ticker = ANY(:t)"), {"t": tickers})
        con.execute(text("DELETE FROM silver.drop_summary"))
        if len(missing):
            missing.to_sql("missing_quarter", con, schema="silver", if_exists="append", index=False, method="multi")
        if summary:
            pd.DataFrame(summary).to_sql("drop_summary", con, schema="silver", if_exists="append", index=False, method="multi")
    return {"dropped": int(sum(r["n"] for r in summary)), "missing_quarter": len(missing)}


def run(s: Settings, eng: Engine, bronze: Path) -> dict:
    ensure_tables(eng)
    start = s.project.start_date
    report: dict = {}

    # ---- FRED (incremental: only recent rows after the first load)
    with eng.connect() as con:
        stored = {r[0]: (r[1], r[2]) for r in con.execute(text(
            "SELECT series_id, max(obs_date), count(*) FROM silver.fred_observation GROUP BY series_id")).all()}
    frames, files = [], []
    drop_summary: list[dict] = []
    for rf in s.risk_factors:
        f = latest_file(bronze / "fred" / rf.series, "*.csv")
        if not f:
            continue
        df = parse_fred(f.read_bytes(), rf.series, start)
        drop_summary.append(fred_missing(f.read_bytes(), rf.series, start))
        # incremental: re-send only recent rows - but only if the stored history looks complete,
        # otherwise (e.g. an interrupted first load) reload the whole series
        if rf.series in stored and stored[rf.series][1] >= 0.98 * len(df):
            df = df[df["obs_date"] >= stored[rf.series][0] - timedelta(days=FRED_RESEND_DAYS)]
        frames.append(df)
        files.append(f.name)
    fred = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    report["fred_observation"] = upsert(eng, "silver.fred_observation", fred, ["series_id", "obs_date"])
    _log(eng, "fred_observation", report["fred_observation"], sorted(set(files)))

    # ---- SEC numbers + filings
    facts_frames, filing_frames, share_frames, files, rejected_frames = [], [], [], [], []
    for c in s.in_scope:
        folder = f"{c.ticker}_{c.cik10}"
        f = latest_file(bronze / "sec" / "companyfacts" / folder, "*.json")
        if f:
            facts_json = json.loads(f.read_bytes())
            kept_c = build_sec_facts(facts_json, c.ticker, s)
            facts_frames.append(kept_c)
            rej_c, summ_c = audit_sec(facts_json, c.ticker, s, kept_c)
            rejected_frames.append(rej_c)
            drop_summary += summ_c
            share_frames.append(parse_shares(facts_json, c.ticker))
            files.append(f"{folder}/{f.name}")
        g = latest_file(bronze / "sec" / "submissions" / folder, "*.json")
        if g:
            filing_frames.append(parse_filings(g.read_bytes(), c.ticker, c.cik, start))
    facts = pd.concat([x for x in facts_frames if not x.empty], ignore_index=True) if facts_frames else pd.DataFrame()
    filings = pd.concat([x for x in filing_frames if not x.empty], ignore_index=True) if filing_frames else pd.DataFrame()
    report["sec_fact"] = upsert(eng, "silver.sec_fact", facts, ["ticker", "metric", "period_type", "period_end"])
    report["filing"] = upsert(eng, "silver.filing", filings, ["accn"])
    _log(eng, "sec_fact", report["sec_fact"], files)
    rejected = _concat(rejected_frames)
    missing = missing_quarters(facts, rejected, s)
    report.update(write_audit(eng, missing, drop_summary, [c.ticker for c in s.in_scope]))
    shares = _concat(share_frames)
    report["share_count"] = upsert(eng, "silver.share_count", shares, ["ticker", "as_of"])

    # ---- Share prices (only if bronze has them: needs FMP_API_KEY)
    frames, files = [], []
    for c in s.in_scope:
        f = latest_file(bronze / "prices" / "fmp" / c.ticker, "*.json")
        if f:
            frames.append(parse_prices(f.read_bytes(), c.ticker, start))
            files.append(f"{c.ticker}/{f.name}")
    prices = _concat(frames)
    report["stock_price"] = upsert(eng, "silver.stock_price", prices, ["ticker", "trade_date"])
    _log(eng, "stock_price", report["stock_price"], files)

    # ---- News
    frames = []
    for key in [c.ticker for c in s.in_scope] + ["INDUSTRY"] + [f"MARKET_{t}" for t in s.market_news_terms]:
        f = latest_file(bronze / "news" / "gdelt" / key, "*.json")
        if f:   # market news is stored as industry news (it concerns every company)
            frames.append(parse_news(f.read_bytes(), "INDUSTRY" if key.startswith("MARKET_") else key))
    for c in s.in_scope:                                     # Finnhub: same table, provider = finnhub
        f = latest_file(bronze / "news" / "finnhub" / c.ticker, "*.json")
        if f:
            frames.append(parse_finnhub_news(f.read_bytes(), c.ticker, s.news))
    news = combine_news(frames)
    report["news_article"] = upsert(eng, "silver.news_article", news, ["company_key", "url"])
    report["filing_passage"] = load_filing_text(eng, s, bronze)
    report["news_funnel"] = refilter_news(eng, s)
    return report


def load_filing_text(eng: Engine, s: Settings, bronze: Path) -> int:
    """Replace each company's passages with those of its latest 10-K and 10-Q (older ones removed).
    A company whose documents are missing today keeps yesterday's passages."""
    from dashboard.bronze import SEC_DOC_URL, latest_text_filings
    frames, keep, done = [], [], set()
    for c in s.in_scope:
        folder = f"{c.ticker}_{c.cik10}"
        sub = latest_file(bronze / "sec" / "submissions" / folder, "*.json")
        if not sub:
            continue
        for m in latest_text_filings(sub.read_bytes()):
            doc = bronze / "sec" / "documents" / folder / f"{m['accn']}.htm"
            if doc.exists():
                url = SEC_DOC_URL.format(cik=c.cik, accn=m["accn"].replace("-", ""), doc=m["doc"])
                frames.append(filing_passages(doc.read_bytes(), m, c.ticker, url))
                keep.append(m["accn"])
                done.add(c.ticker)
    df = _concat(frames)
    if not keep:
        return 0
    with eng.begin() as con:                                 # all or nothing
        con.execute(text("DELETE FROM silver.filing_passage WHERE ticker = ANY(:t)"), {"t": sorted(done)})
        if not df.empty:
            con.execute(text("""INSERT INTO silver.filing_passage (accn, ticker, form, period_end, filed, section, seq, text, url)
                                VALUES (:accn, :ticker, :form, :period_end, :filed, :section, :seq, :text, :url)"""),
                        df.astype(object).where(df.notna(), None).to_dict("records"))
    _log(eng, "filing_passage", len(df), keep)
    return len(df)


def coverage(eng: Engine, s: Settings) -> pd.DataFrame:
    """Quality check: for every company x metric, how many quarters, from when to when, which tag."""
    q = text("""
        SELECT ticker, metric,
               count(*) FILTER (WHERE period_type IN ('Q','I'))            AS periods,
               count(*) FILTER (WHERE derived)                              AS derived,
               count(*) FILTER (WHERE period_type IN ('Q','I'))
                 - (count(DISTINCT date_trunc('quarter', period_end))
                    FILTER (WHERE period_type IN ('Q','I')))                AS dupes,
               ((extract(year FROM max(period_end) FILTER (WHERE period_type IN ('Q','I')))
                 - extract(year FROM min(period_end) FILTER (WHERE period_type IN ('Q','I')))) * 4
                + extract(quarter FROM max(period_end) FILTER (WHERE period_type IN ('Q','I')))
                - extract(quarter FROM min(period_end) FILTER (WHERE period_type IN ('Q','I'))) + 1)::int
                 - count(DISTINCT date_trunc('quarter', period_end))
                   FILTER (WHERE period_type IN ('Q','I'))                  AS gaps,
               min(period_end)::text AS first, max(period_end)::text AS last,
               string_agg(DISTINCT xbrl_tag, ' + ')                         AS tags
        FROM silver.sec_fact GROUP BY ticker, metric""")
    with eng.connect() as con:
        df = pd.DataFrame(con.execute(q).mappings().all())
    grid = pd.MultiIndex.from_product([[c.ticker for c in s.in_scope], list(s.financial_metrics)],
                                      names=["ticker", "metric"]).to_frame(index=False)
    return grid.merge(df, how="left", on=["ticker", "metric"])


def main() -> None:
    from dashboard.db import engine, masked, database_url
    s = load_settings()
    print(f"Loading silver into {masked(database_url())}")
    rep = run(s, engine(), s.data_path / "bronze")
    funnel = rep.pop("news_funnel", {})
    print("\nROWS SENT (upsert: new or updated)")
    for k, v in rep.items():
        print(f"  silver.{k:<18}{v:>7}")
    if funnel.get("total"):
        print("\nNEWS FILTER FUNNEL (all stored articles)")
        print(f"  downloaded                     {funnel['total']:>5}")
        print(f"  company/industry in headline   {funnel['relevant']:>5}  ({funnel['relevant'] / funnel['total']:.0%})")
        print(f"  not spam / state media         {funnel['not_blocked']:>5}")
        print(f"  unique (duplicates removed)    {funnel['kept']:>5}  -> tier 1: {funnel['tier1']}, "
              f"tier 2: {funnel['tier2']}, tier 3: {funnel['tier3']}")
        topics = ", ".join(f"{k} {v}" for k, v in funnel.get("usable_by_topic", {}).items()) or "none"
        print(f"  passed the news test (AI may use) {funnel.get('usable', 0):>2}  -> {topics}")
        print(f"::notice title=News test::{funnel['total']} downloaded -> {funnel['relevant']} relevant -> "
              f"{funnel['kept']} unique -> {funnel.get('usable', 0)} passed (tier 1-2 + topic): {topics}")
        if funnel.get("usable_sample"):
            print("::notice title=News passed (newest)::" + " | ".join(funnel["usable_sample"]))

    cov = coverage(engine(), s)
    print(f"\nFINANCIALS COVERAGE (quarters or balance-sheet dates since {s.project.start_date})")
    print(f"{'TICKER':<7}{'METRIC':<21}{'N':>4}{'DERIVED':>8}{'GAPS':>6}  {'FIRST':<11}{'LAST':<11}TAG")
    for r in cov.itertuples():
        if pd.isna(r.periods):
            print(f"{r.ticker:<7}{r.metric:<21}{'-':>4}{'':>8}{'':>6}  MISSING: no tag matched")
        else:
            flag = "" if r.gaps == 0 else "  <-- check"
            print(f"{r.ticker:<7}{r.metric:<21}{int(r.periods):>4}{int(r.derived):>8}{int(r.gaps):>6}  "
                  f"{r.first:<11}{r.last:<11}{r.tags}{flag}")
    missing = int(cov["periods"].isna().sum())
    gappy = int((cov["gaps"].fillna(0) > 0).sum())
    late = cov[cov["first"].notna() & (cov["first"].astype(str) > f"{s.project.start_date.year}-06-30")]
    print(f"\n{len(cov) - missing}/{len(cov)} pairs found | {gappy} with gaps inside | "
          f"{len(late)} starting after {s.project.start_date.year} Q2")
    print("Find a company's real tag names:  python -m dashboard.tags <TICKER> <word>")


if __name__ == "__main__":
    main()
