"""Step 2 - Bronze layer: download raw data and save it UNTOUCHED.

Sources (all free):
  FRED  - one CSV per risk factor in settings.yaml                         (no key)
  SEC   - companyfacts JSON (every XBRL number from 10-K / 10-Q filings)  (no key)
        - submissions JSON (filing history: latest 10-Q / 10-K, and 8-K announcements)
  GDELT - news articles per company + one industry query (last N days)    (no key)
  FMP   - daily share prices per company (free key in .env as FMP_API_KEY; skipped if missing).
          The key is masked in every log line and file: it never leaves .env.
  Finnhub - company news WITH a short summary per article (free key FINNHUB_API_KEY; skipped if missing).
  SEC documents - the latest 10-K and 10-Q of each company as published (HTML), for the
          chatbot's text search (risk factors, management's discussion, market-risk section).
          A filing never changes, so each document is downloaded once (named by accession number).

Rules of the bronze layer
  1. Never edit raw data. Files are saved exactly as received.
  2. Every download is logged in _manifest.jsonl (what, when, from where, checksum).
  3. One failing source never stops the others; it is logged as FAILED.
  4. A freshness report says, for every source, how old its latest value is.

Run:  python -m dashboard.bronze            (skips files already fetched today)
      python -m dashboard.bronze --force    (re-downloads)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import requests

from dashboard.config import Settings, load_settings

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
GDELT_URL = ("https://api.gdeltproject.org/api/v2/doc/doc?query={query}&mode=artlist"
             "&format=json&maxrecords={n}&sort=DateDesc&timespan={days}d")
FMP_URL = ("https://financialmodelingprep.com/stable/historical-price-eod/full"
           "?symbol={symbol}&from={start}&to={end}&apikey={key}")
FINNHUB_URL = "https://finnhub.io/api/v1/company-news?symbol={symbol}&from={start}&to={end}&token={key}"
SEC_DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{doc}"
FILING_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}
TEXT_FORMS = ("10-K", "10-Q")          # latest original of each (amendments often hold only exhibits)


# --------------------------------------------------------------------------- HTTP
class Fetcher:
    """Small HTTP client: polite to SEC (User-Agent, <=10 requests/s) and retries."""

    def __init__(self, user_agent: str, session: Optional[requests.Session] = None,
                 retries: int = 3, backoff: float = 2.0, min_interval: float = 0.15):
        self.session = session or requests.Session()
        self.headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self.retries, self.backoff, self.min_interval = retries, backoff, min_interval
        self._last = 0.0

    def get(self, url: str) -> bytes:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(url, headers=self.headers, timeout=60)
                if r.status_code == 200:
                    return r.content
                last_error = RuntimeError(f"HTTP {r.status_code} for {url}")
                if r.status_code not in (429, 500, 502, 503, 504):
                    break                                  # 403/404: retrying won't help
            except requests.RequestException as e:
                last_error = e
            time.sleep(self.backoff * (attempt + 1))
        raise last_error or RuntimeError(f"failed: {url}")


# --------------------------------------------------------------------------- results
@dataclass
class FetchResult:
    source: str            # fred | sec_facts | sec_submissions
    key: str               # series id or ticker
    status: str            # OK | SKIPPED | FAILED
    url: str = ""
    path: str = ""
    bytes: int = 0
    sha256: str = ""
    latest: Optional[str] = None       # date of the newest observation / filing
    frequency: str = ""                # daily | monthly | quarterly | filings
    detail: str = ""                   # rows, last form, or the error message
    fetched_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


# --------------------------------------------------------------------------- parsers
def parse_fred_csv(raw: bytes, series: str) -> tuple[int, Optional[str]]:
    """Return (number of non-missing rows, latest date). FRED marks missing values with '.'."""
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    header = next(reader, None)
    if not header or len(header) < 2 or header[1].strip() != series:
        raise ValueError(f"unexpected FRED header for {series}: {header}")
    rows, latest = 0, None
    for row in reader:
        if len(row) >= 2 and row[1].strip() not in ("", "."):
            rows, latest = rows + 1, row[0].strip()
    if rows == 0:
        raise ValueError(f"FRED returned no values for {series}")
    return rows, latest


def parse_sec_facts(raw: bytes) -> tuple[int, str]:
    data = json.loads(raw)
    if "facts" not in data:
        raise ValueError("SEC companyfacts payload has no 'facts' key")
    n = sum(len(tags) for tags in data["facts"].values())
    return n, data.get("entityName", "")


def parse_sec_latest_filing(raw: bytes) -> tuple[Optional[str], str]:
    """Return (filing date, 'FORM for period REPORTDATE') of the newest 10-K/10-Q."""
    recent = json.loads(raw).get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    n_8k = sum(f == "8-K" for f in forms[:40])
    for i, form in enumerate(forms):            # SEC lists newest first
        if form in FILING_FORMS:
            return (recent["filingDate"][i],
                    f"{form} for period {recent['reportDate'][i]} · {n_8k} recent 8-Ks")
    return None, "no 10-K/10-Q found"


def gdelt_query(terms: list[str], language: str) -> str:
    """["United Airlines"] -> '"United Airlines" sourcelang:english'; several terms are OR-ed."""
    phrases = [f'"{t}"' for t in terms]
    core = phrases[0] if len(phrases) == 1 else "(" + " OR ".join(phrases) + ")"
    return f"{core} sourcelang:{language}"


def parse_gdelt(raw: bytes) -> tuple[int, Optional[str]]:
    """Return (number of articles, date of the newest one). GDELT answers its
    rate limit with plain text instead of JSON, which raises here."""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return 0, None                                   # no articles in the window
    try:
        articles = json.loads(text).get("articles", [])
    except json.JSONDecodeError:
        raise ValueError(f"GDELT did not return JSON: {text[:80]}")
    dates = [a["seendate"][:8] for a in articles if a.get("seendate")]   # 20261018T121500Z
    latest = max(dates) if dates else None
    return len(articles), (f"{latest[:4]}-{latest[4:6]}-{latest[6:]}" if latest else None)


def parse_fmp_prices(raw: bytes, symbol: str) -> tuple[int, Optional[str]]:
    """Return (number of trading days, latest date). FMP answers errors (bad key, plan limit)
    with a JSON object or text instead of a list, which raises here."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"FMP did not return JSON: {raw[:80]!r}")
    if isinstance(data, dict):                    # {"Error Message": "..."} or {"historical": [...]}
        data = data.get("historical", data)
    if not isinstance(data, list):
        raise ValueError(f"FMP error: {str(data)[:120]}")
    rows = [r for r in data if r.get("date") and r.get("close") is not None]
    if not rows:
        raise ValueError(f"FMP returned no prices for {symbol}")
    bad = {r.get("symbol") for r in rows if r.get("symbol")} - {symbol}
    if bad:
        raise ValueError(f"FMP returned prices for {bad}, expected {symbol}")
    return len(rows), max(r["date"] for r in rows)


def api_key(name: str) -> str:
    """Read a key from the environment / .env. Tolerates a pasted whole line ('NAME=...') and quotes."""
    from dotenv import load_dotenv
    from dashboard.config import PROJECT_ROOT
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.environ.get(name, "").strip().strip('"').strip("'")
    if key.upper().startswith(name + "="):              # pasted the whole .env line as a secret
        key = key.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def fmp_key() -> str:
    return api_key("FMP_API_KEY")


def parse_finnhub(raw: bytes, symbol: str) -> tuple[int, Optional[str]]:
    """Return (number of articles, date of the newest). Finnhub answers errors (bad key, plan
    limit) with a JSON object instead of a list, which raises here."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError(f"Finnhub did not return JSON: {raw[:80]!r}")
    if not isinstance(data, list):
        raise ValueError(f"Finnhub error for {symbol}: {str(data)[:120]}")
    stamps = [a["datetime"] for a in data if isinstance(a, dict) and a.get("datetime")]
    latest = datetime.fromtimestamp(max(stamps), tz=timezone.utc).date().isoformat() if stamps else None
    return len(data), latest


def latest_text_filings(raw: bytes) -> list[dict]:
    """From SEC submissions JSON: the newest 10-K and the newest 10-Q (accession, form, dates, document)."""
    recent = json.loads(raw).get("filings", {}).get("recent", {})
    out, seen, docs = [], set(), recent.get("primaryDocument") or []
    for i, form in enumerate(recent.get("form", [])):          # newest first
        if form in TEXT_FORMS and form not in seen and i < len(docs) and docs[i]:
            seen.add(form)
            out.append({"form": form, "accn": recent["accessionNumber"][i], "filed": recent["filingDate"][i],
                        "period": recent["reportDate"][i], "doc": recent["primaryDocument"][i]})
    return out


def _mask(text: str, secret: str) -> str:
    return text.replace(secret, "*****") if secret else text


# --------------------------------------------------------------------------- saving
def _save(out_dir: Path, rel: str, raw: bytes) -> tuple[str, str]:
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return str(path.relative_to(out_dir)), hashlib.sha256(raw).hexdigest()


def _already_fetched(out_dir: Path, rel: str, force: bool) -> bool:
    return (out_dir / rel).exists() and not force


# --------------------------------------------------------------------------- steps
def fetch_fred(s: Settings, f: Fetcher, out_dir: Path, today: str, force=False) -> list[FetchResult]:
    results = []
    for rf in s.risk_factors:
        rel = f"fred/{rf.series}/{today}.csv"
        url = FRED_URL.format(series=rf.series, start=s.project.start_date.isoformat())
        res = FetchResult("fred", rf.series, "OK", url=url, frequency=rf.frequency)
        try:
            if _already_fetched(out_dir, rel, force):
                raw, res.status = (out_dir / rel).read_bytes(), "SKIPPED"
            else:
                raw = f.get(url)
            rows, res.latest = parse_fred_csv(raw, rf.series)      # validate BEFORE saving
            if res.status == "OK":
                res.path, res.sha256 = _save(out_dir, rel, raw)
            else:
                res.path = rel
            res.bytes, res.detail = len(raw), f"{rows} values"
        except Exception as e:                                       # one failure != stop
            res.status, res.detail = "FAILED", str(e)
        results.append(res)
    return results


def fetch_sec(s: Settings, f: Fetcher, out_dir: Path, today: str, force=False) -> list[FetchResult]:
    results = []
    for c in s.in_scope:
        folder = f"{c.ticker}_{c.cik10}"
        jobs = [
            ("sec_facts", SEC_FACTS_URL, f"sec/companyfacts/{folder}/{today}.json"),
            ("sec_submissions", SEC_SUBMISSIONS_URL, f"sec/submissions/{folder}/{today}.json"),
        ]
        for source, tmpl, rel in jobs:
            url = tmpl.format(cik10=c.cik10)
            res = FetchResult(source, c.ticker, "OK", url=url)
            try:
                if _already_fetched(out_dir, rel, force):
                    raw, res.status, res.path = (out_dir / rel).read_bytes(), "SKIPPED", rel
                else:
                    raw = f.get(url)
                if source == "sec_facts":
                    n, name = parse_sec_facts(raw)
                    res.detail = f"{n} XBRL tags · {name}"
                else:
                    res.latest, res.detail = parse_sec_latest_filing(raw)
                    res.frequency = "filings"
                if res.status == "OK":
                    res.path, res.sha256 = _save(out_dir, rel, raw)
                res.bytes = len(raw)
            except Exception as e:
                res.status, res.detail = "FAILED", str(e)
            results.append(res)
    return results


def fetch_news(s: Settings, f: Fetcher, out_dir: Path, today: str, force=False) -> list[FetchResult]:
    """One GDELT query per company (+ one for the industry). Raw JSON saved as received."""
    jobs = [(c.ticker, c.search_terms) for c in s.in_scope]
    if s.news.industry_terms:
        jobs.append(("INDUSTRY", s.news.industry_terms))
    # market news: one search per news topic of the market drivers (oil, interest rates, the economy...),
    # so a headline does not need to name an airline. Stored as industry news (MARKET_<topic> files).
    # (GDELT refuses very short words, so 1-3 letter terms are only used to tag headlines, not to search)
    jobs += [(f"MARKET_{topic}", [t for t in terms if len(t) >= 4]) for topic, terms in s.market_news_terms.items()]
    jobs = [(k, t) for k, t in jobs if t]
    results = []
    for key, terms in jobs:
        rel = f"news/gdelt/{key}/{today}.json"
        url = GDELT_URL.format(query=quote(gdelt_query(terms, s.news.language)),
                               n=s.news.max_articles, days=s.news.lookback_days)
        res = FetchResult("news", key, "OK", url=url, frequency="news")
        try:
            if _already_fetched(out_dir, rel, force):
                raw, res.status, res.path = (out_dir / rel).read_bytes(), "SKIPPED", rel
                n, res.latest = parse_gdelt(raw)
            else:
                for attempt in range(2):                 # GDELT: 1 request / 5 s, else plain-text error
                    raw = f.get(url)
                    try:
                        n, res.latest = parse_gdelt(raw)
                        break
                    except ValueError:
                        if attempt == 1:
                            raise
                        time.sleep(f.backoff * 3)
                res.path, res.sha256 = _save(out_dir, rel, raw)
            res.bytes, res.detail = len(raw), f"{n} articles in {s.news.lookback_days} days"
        except Exception as e:
            res.status, res.detail = "FAILED", str(e)
        results.append(res)
    return results


def fetch_prices(s: Settings, f: Fetcher, out_dir: Path, today: str, force=False,
                 key: str = "") -> list[FetchResult]:
    """One FMP call per company: ~5 years of daily prices. No key -> skipped (nothing else breaks)."""
    if not key:
        return []
    end = date.fromisoformat(today)
    start = end.replace(year=end.year - s.stocks.history_years)
    results = []
    for c in s.in_scope:
        rel = f"prices/fmp/{c.ticker}/{today}.json"
        url = FMP_URL.format(symbol=c.ticker, start=start, end=end, key=key)
        res = FetchResult("prices", c.ticker, "OK", url=_mask(url, key), frequency="daily")
        try:
            if _already_fetched(out_dir, rel, force):
                raw, res.status, res.path = (out_dir / rel).read_bytes(), "SKIPPED", rel
            else:
                raw = f.get(url)
            n, res.latest = parse_fmp_prices(raw, c.ticker)       # validate BEFORE saving
            if res.status == "OK":
                res.path, res.sha256 = _save(out_dir, rel, raw)
            res.bytes, res.detail = len(raw), f"{n} trading days"
        except Exception as e:
            res.status, res.detail = "FAILED", _mask(str(e), key)
        results.append(res)
    return results


def fetch_finnhub(s: Settings, f: Fetcher, out_dir: Path, today: str, force=False,
                  key: str = "") -> list[FetchResult]:
    """One Finnhub call per company: news of the last `lookback_days`, each with a summary.
    No key, or switched off in settings -> skipped (nothing else breaks). The key is masked everywhere."""
    if not key or not s.news.finnhub:
        return []
    end = date.fromisoformat(today)
    start = end.fromordinal(end.toordinal() - s.news.lookback_days)
    results = []
    for c in s.in_scope:
        rel = f"news/finnhub/{c.ticker}/{today}.json"
        url = FINNHUB_URL.format(symbol=c.ticker, start=start, end=end, key=key)
        res = FetchResult("news_finnhub", c.ticker, "OK", url=_mask(url, key), frequency="news")
        try:
            if _already_fetched(out_dir, rel, force):
                raw, res.status, res.path = (out_dir / rel).read_bytes(), "SKIPPED", rel
            else:
                raw = f.get(url)
            n, res.latest = parse_finnhub(raw, c.ticker)            # validate BEFORE saving
            if res.status == "OK":
                res.path, res.sha256 = _save(out_dir, rel, raw)
            res.bytes, res.detail = len(raw), f"{n} articles with summaries in {s.news.lookback_days} days"
        except Exception as e:
            res.status, res.detail = "FAILED", _mask(str(e), key)
        results.append(res)
    return results


def fetch_filing_docs(s: Settings, f: Fetcher, out_dir: Path, today: str) -> list[FetchResult]:
    """The latest 10-K and 10-Q document of each company, read from today's submissions file.
    Saved as sec/documents/<company>/<accession>.htm: downloaded once, never again."""
    results = []
    for c in s.in_scope:
        folder = f"{c.ticker}_{c.cik10}"
        sub = out_dir / "sec" / "submissions" / folder / f"{today}.json"
        if not sub.exists():
            continue
        for x in latest_text_filings(sub.read_bytes()):
            rel = f"sec/documents/{folder}/{x['accn']}.htm"
            url = SEC_DOC_URL.format(cik=c.cik, accn=x["accn"].replace("-", ""), doc=x["doc"])
            res = FetchResult("sec_document", c.ticker, "OK", url=url, latest=x["filed"],
                              detail=f"{x['form']} for period {x['period']}")
            try:
                if (out_dir / rel).exists():
                    res.status, res.path = "SKIPPED", rel
                    res.bytes = (out_dir / rel).stat().st_size
                else:
                    raw = f.get(url)
                    if b"<" not in raw[:2000]:
                        raise ValueError("SEC document is not HTML")
                    res.path, res.sha256 = _save(out_dir, rel, raw)
                    res.bytes = len(raw)
            except Exception as e:
                res.status, res.detail = "FAILED", str(e)
            results.append(res)
    return results


# --------------------------------------------------------------------------- freshness
def freshness(results: list[FetchResult], s: Settings, today: date) -> list[dict]:
    report = []
    for r in results:
        if not r.frequency:                      # companyfacts has no single "latest" date
            continue
        limit = s.project.max_age_days[r.frequency]
        if r.status == "FAILED" or not r.latest:
            age, verdict = None, "FAILED"
        else:
            age = (today - date.fromisoformat(r.latest)).days
            verdict = "OK" if age <= limit else "STALE"
        report.append({"source": r.source, "key": r.key, "latest": r.latest,
                       "age_days": age, "limit_days": limit, "status": verdict})
    return report


# --------------------------------------------------------------------------- run
def run(s: Settings, fetcher: Fetcher, out_dir: Path, today: Optional[date] = None,
        force: bool = False, news_fetcher: Optional[Fetcher] = None,
        price_key: Optional[str] = None, news_key: Optional[str] = None) -> tuple[list[FetchResult], list[dict]]:
    today = today or date.today()
    stamp = today.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = (fetch_fred(s, fetcher, out_dir, stamp, force)
               + fetch_sec(s, fetcher, out_dir, stamp, force)
               + fetch_news(s, news_fetcher or fetcher, out_dir, stamp, force)
               + fetch_prices(s, Fetcher("exec-dashboard thesis", session=fetcher.session,   # no SEC email sent to FMP
                                         backoff=fetcher.backoff, min_interval=fetcher.min_interval),
                              out_dir, stamp, force, key=price_key or ""))
    other = Fetcher("exec-dashboard thesis", session=fetcher.session, backoff=fetcher.backoff,
                    min_interval=max(fetcher.min_interval, 1.1))       # Finnhub free plan: 60 calls/minute
    results += fetch_finnhub(s, other, out_dir, stamp, force, key=news_key or "")
    results += fetch_filing_docs(s, fetcher, out_dir, stamp)        # needs today's submissions file (above)

    with open(out_dir / "_manifest.jsonl", "a", encoding="utf-8") as fh:   # append-only log
        for r in results:
            if r.status != "SKIPPED":
                fh.write(json.dumps(asdict(r)) + "\n")

    report = freshness(results, s, today)
    with open(out_dir / "_freshness.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "key", "latest", "age_days", "limit_days", "status"])
        w.writeheader()
        w.writerows(report)
    return results, report


def _print(results: list[FetchResult], report: list[dict]) -> None:
    print(f"\n{'SOURCE':<16}{'KEY':<14}{'STATUS':<9}DETAIL")
    for r in results:
        print(f"{r.source:<16}{r.key:<14}{r.status:<9}{r.detail[:70]}")
    print(f"\n{'FRESHNESS':<16}{'KEY':<14}{'LATEST':<12}{'AGE':>5}{'LIMIT':>7}  STATUS")
    for x in report:
        age = "-" if x["age_days"] is None else x["age_days"]
        print(f"{x['source']:<16}{x['key']:<14}{str(x['latest']):<12}{age:>5}{x['limit_days']:>7}  {x['status']}")
    failed = sum(r.status == "FAILED" for r in results)
    stale = sum(x["status"] == "STALE" for x in report)
    print(f"\n{len(results)} downloads · {failed} failed · {stale} stale")
    if not any(r.source == "prices" for r in results):
        print("Share prices skipped: FMP_API_KEY is not set (run scripts\\set_fmp_key.bat, or add the GitHub secret).")
    if not any(r.source == "news_finnhub" for r in results):
        print("Finnhub news skipped: FINNHUB_API_KEY is not set (add it to .env, or add the GitHub secret).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: download raw data into the bronze layer")
    ap.add_argument("--force", action="store_true", help="re-download files already fetched today")
    args = ap.parse_args()
    s = load_settings()
    if "example.com" in s.project.sec_user_agent:
        raise SystemExit("Put your real email in sec_user_agent (config/settings.yaml) first - SEC requires it.")
    out = s.data_path / "bronze"
    print("Downloading... (news is slow on purpose: GDELT blocks fast requests, about 1 minute)")
    # GDELT throttles bursts with HTTP 429 even at 1 request / 5 s, so go slower and wait longer
    news = Fetcher(s.project.sec_user_agent, min_interval=10.0, backoff=15.0, retries=4)
    results, report = run(s, Fetcher(s.project.sec_user_agent), out, force=args.force, news_fetcher=news,
                          price_key=fmp_key(), news_key=api_key("FINNHUB_API_KEY"))
    _print(results, report)
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
