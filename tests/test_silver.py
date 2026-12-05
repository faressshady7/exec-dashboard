"""Step 3 tests.

Pure-logic tests always run. Database tests run ONLY if TEST_DATABASE_URL is set,
so `pytest` on your laptop can never touch your real Supabase data.
"""
import json
import os
from datetime import date

import pandas as pd
import pytest

from dashboard.config import FinancialMetric, load_settings
from dashboard.silver import (build_sec_facts, extract_candidates, parse_filings, parse_fred,
                              parse_news, to_periods, combine_news)


def fact(start, end, val, filed, fy=2025, fp="Q1", form="10-Q", accn="0001"):
    e = {"end": end, "val": val, "filed": filed, "fy": fy, "fp": fp, "form": form, "accn": accn}
    if start:
        e["start"] = start
    return e


def facts_json(tags: dict) -> dict:
    return {"entityName": "Test Air", "facts": {"us-gaap": {
        tag: {"units": {"USD": entries}} for tag, entries in tags.items()}}}


CF = FinancialMetric(label="Operating cash flow", kind="duration",
                     tags=["NetCashProvidedByUsedInOperatingActivities"])

# Cash flow is filed YEAR-TO-DATE only: Q1 (3M), H1 (6M), 9M, FY
CASHFLOW_YTD = facts_json({"NetCashProvidedByUsedInOperatingActivities": [
    fact("2025-01-01", "2025-03-31", 100, "2025-04-20", fp="Q1"),
    fact("2025-01-01", "2025-06-30", 250, "2025-07-20", fp="Q2"),
    fact("2025-01-01", "2025-09-30", 420, "2025-10-20", fp="Q3"),
    fact("2025-01-01", "2025-12-31", 600, "2026-02-15", fp="FY", form="10-K"),
]})


# ---------------------------------------------------------------- FRED
def test_fred_drops_missing_and_old_rows():
    raw = b"observation_date,VIXCLS\n2014-12-31,20\n2015-01-02,.\n2015-01-05,17.5\n"
    df = parse_fred(raw, "VIXCLS", date(2015, 1, 1))
    assert df.to_dict("records") == [{"series_id": "VIXCLS", "obs_date": date(2015, 1, 5), "value": 17.5}]


# ---------------------------------------------------------------- SEC quarters
def test_year_to_date_becomes_true_quarters():
    df = to_periods(extract_candidates(CASHFLOW_YTD, "operating_cash_flow", CF))
    q = df[df.period_type == "Q"].sort_values("period_end")
    assert list(q["value"]) == [100, 150, 170, 180]           # 250-100, 420-250, 600-420
    assert list(q["derived"]) == [False, True, True, True]
    assert list(q["fiscal_period"]) == ["Q1", "Q2", "Q3", "Q4"]
    assert (df.period_type == "FY").sum() == 1


def test_reported_quarter_is_preferred_over_derived():
    # income statements report the 3-month figure directly -> use it, don't derive
    j = facts_json({"Revenues": [
        fact("2025-01-01", "2025-03-31", 100, "2025-04-20"),
        fact("2025-04-01", "2025-06-30", 160, "2025-07-20", fp="Q2"),
        fact("2025-01-01", "2025-06-30", 999, "2025-07-20", fp="Q2"),   # YTD (inconsistent on purpose)
    ]})
    spec = FinancialMetric(label="Revenue", kind="duration", tags=["Revenues"])
    q = to_periods(extract_candidates(j, "revenue", spec))
    q2 = q[(q.period_type == "Q") & (q.period_end == pd.Timestamp("2025-06-30"))]
    assert len(q2) == 1 and q2.iloc[0]["value"] == 160 and not q2.iloc[0]["derived"]


def test_q4_from_three_quarters_when_no_9m_filed():
    j = facts_json({"Revenues": [
        fact("2025-01-01", "2025-03-31", 100, "2025-04-20"),
        fact("2025-04-01", "2025-06-30", 110, "2025-07-20"),
        fact("2025-07-01", "2025-09-30", 120, "2025-10-20"),
        fact("2025-01-01", "2025-12-31", 500, "2026-02-15", form="10-K", fp="FY"),
    ]})
    spec = FinancialMetric(label="Revenue", kind="duration", tags=["Revenues"])
    q = to_periods(extract_candidates(j, "revenue", spec))
    q4 = q[(q.period_type == "Q") & (q.period_end == pd.Timestamp("2025-12-31"))].iloc[0]
    assert q4["value"] == 170 and q4["derived"]


def test_restated_value_newest_filing_wins():
    j = facts_json({"Revenues": [
        fact("2025-01-01", "2025-03-31", 100, "2025-04-20"),
        fact("2025-01-01", "2025-03-31", 105, "2026-04-20", accn="0009"),   # restated a year later
    ]})
    spec = FinancialMetric(label="Revenue", kind="duration", tags=["Revenues"])
    df = extract_candidates(j, "revenue", spec)
    assert len(df) == 1 and df.iloc[0]["value"] == 105


def test_tag_switch_over_time_is_combined_and_first_tag_wins_on_overlap():
    j = facts_json({
        "Revenues": [fact("2016-01-01", "2016-03-31", 90, "2016-04-20")],
        "RevenueFromContractWithCustomerExcludingAssessedTax": [
            fact("2016-01-01", "2016-03-31", 91, "2016-04-21"),            # same period, 2nd tag
            fact("2019-01-01", "2019-03-31", 120, "2019-04-20")],          # only the new tag
    })
    spec = FinancialMetric(label="Revenue", kind="duration",
                           tags=["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"])
    df = extract_candidates(j, "revenue", spec).sort_values("period_end")
    assert list(df["value"]) == [90, 120]


def test_build_sec_facts_filters_before_start_and_keeps_instants():
    s = load_settings()
    j = facts_json({
        "Assets": [fact(None, "2014-12-31", 1, "2015-02-01", form="10-K"),
                   fact(None, "2025-12-31", 2, "2026-02-15", form="10-K")],
        "NetCashProvidedByUsedInOperatingActivities": CASHFLOW_YTD["facts"]["us-gaap"]
            ["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"],
    })
    out = build_sec_facts(j, "UAL", s)
    assets = out[out.metric == "total_assets"]
    assert list(assets["period_end"]) == [date(2025, 12, 31)] and assets.iloc[0]["period_type"] == "I"
    assert out[(out.metric == "operating_cash_flow") & (out.period_type == "Q")].shape[0] == 4


# ---------------------------------------------------------------- filings & news
def test_8k_earnings_release_is_flagged():
    raw = json.dumps({"filings": {"recent": {
        "form": ["8-K", "10-Q", "4"], "filingDate": ["2026-10-15", "2026-07-16", "2026-07-01"],
        "reportDate": ["2026-10-15", "2026-06-30", ""], "accessionNumber": ["a-1", "a-2", "a-3"],
        "items": ["2.02,9.01", "", ""], "primaryDocument": ["ex99.htm", "q2.htm", "f4.xml"]}}}).encode()
    df = parse_filings(raw, "UAL", 100517, date(2015, 1, 1))
    assert list(df["form"]) == ["8-K", "10-Q"]                     # Form 4 ignored
    assert df.iloc[0]["is_earnings"] and not df.iloc[1]["is_earnings"]
    assert df.iloc[0]["url"].endswith("/100517/a1/ex99.htm")


def test_news_dedupes_by_url():
    a = {"url": "https://x/1", "title": "T", "seendate": "20261018T121500Z", "domain": "x"}
    raw = json.dumps({"articles": [a, a]}).encode()
    df = parse_news(raw, "UAL")
    assert len(df) == 1 and str(df.iloc[0]["seen_at"]).startswith("2026-10-18 12:15")


def test_combined_news_has_one_row_per_company_and_url():
    """3 Dec 2026: the same article came from the industry feed and a market feed (both stored as INDUSTRY),
    and the upsert failed with 'ON CONFLICT DO UPDATE command cannot affect row a second time'."""
    a = {"url": "https://x/oil", "title": "Oil jumps", "seendate": "20261202T080000Z", "domain": "x"}
    industry = parse_news(json.dumps({"articles": [a]}).encode(), "INDUSTRY")
    market = parse_news(json.dumps({"articles": [a]}).encode(), "INDUSTRY")
    gdelt_ual = parse_news(json.dumps({"articles": [{**a, "url": "https://x/ual"}]}).encode(), "UAL")
    finnhub_ual = gdelt_ual.assign(provider="finnhub", summary="United adds routes.")
    df = combine_news([industry, market, gdelt_ual, finnhub_ual, pd.DataFrame()])
    assert not df.duplicated(["company_key", "url"]).any() and len(df) == 2
    assert df.set_index("company_key").loc["UAL", "summary"] == "United adds routes."   # the summary is kept
    assert combine_news([]).empty


# ---------------------------------------------------------------- database (opt-in)
DB = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not DB, reason="set TEST_DATABASE_URL to run database tests")
def test_full_load_is_idempotent(tmp_path):
    from sqlalchemy import create_engine, text
    from dashboard.silver import run

    eng = create_engine(DB.replace("postgresql://", "postgresql+psycopg://"))
    with eng.begin() as con:
        con.execute(text("DROP SCHEMA IF EXISTS silver CASCADE"))
    s = load_settings()
    b = tmp_path / "bronze"
    (b / "fred/VIXCLS").mkdir(parents=True)
    (b / "fred/VIXCLS/2026-10-19.csv").write_bytes(b"observation_date,VIXCLS\n2026-10-15,17.5\n2026-10-16,18\n")
    sec = b / "sec/companyfacts/UAL_0000100517"
    sec.mkdir(parents=True)
    (sec / "2026-10-19.json").write_text(json.dumps(CASHFLOW_YTD))
    news = b / "news/gdelt/UAL"
    news.mkdir(parents=True)
    (news / "2026-10-19.json").write_text(json.dumps({"articles": [
        {"url": "https://x/1", "title": "T", "seendate": "20261018T121500Z"}]}))

    first = run(s, eng, b)
    second = run(s, eng, b)                                     # re-run: no duplicates
    with eng.connect() as con:
        n_fred = con.execute(text("select count(*) from silver.fred_observation")).scalar()
        n_q = con.execute(text("select count(*) from silver.sec_fact where period_type='Q'")).scalar()
        n_news = con.execute(text("select count(*) from silver.news_article")).scalar()
    assert first["fred_observation"] == 2 and (n_fred, n_q, n_news) == (2, 4, 1)
    assert second["sec_fact"] == first["sec_fact"]
    with eng.connect() as con:                                  # only counts are stored, rebuilt not doubled
        rows = con.execute(text("select reason, n from silver.drop_summary where source = 'sec'")).all()
        has_rejected = con.execute(text("select to_regclass('silver.sec_rejected')")).scalar()
    assert dict(rows) == {"ytd_total_used_to_derive_quarter": 2} and has_rejected is None
    assert second["dropped"] == first["dropped"]


def test_minus_tag_flips_sign_and_is_only_a_fallback():
    j = facts_json({
        "InterestExpense": [fact("2017-01-01", "2017-03-31", 100, "2017-04-20")],
        "InterestIncomeExpenseNonoperatingNet": [
            fact("2017-01-01", "2017-03-31", -95, "2017-04-20"),     # same period: gross tag wins
            fact("2024-01-01", "2024-03-31", -150, "2024-04-20")],   # only net exists -> flipped
    })
    spec = FinancialMetric(label="Interest", kind="duration",
                           tags=["InterestExpense", "-InterestIncomeExpenseNonoperatingNet"])
    df = extract_candidates(j, "interest_expense", spec).sort_values("period_end")
    assert list(df["value"]) == [100, 150]
    assert list(df["xbrl_tag"]) == ["InterestExpense", "-InterestIncomeExpenseNonoperatingNet"]


def test_config_parses_minus_tags():
    tags = load_settings().financial_metrics["interest_expense"].tags
    assert "-InterestIncomeExpenseNet" in tags and tags[0] == "InterestExpenseNonoperating"


def test_plus_tag_sums_parts_only_when_all_present():
    j = facts_json({
        "PaymentsForFlightEquipment": [fact("2026-01-01", "2026-06-30", 2000, "2026-07-20"),
                                       fact("2026-01-01", "2026-09-30", 3000, "2026-10-20")],
        "PaymentsToAcquireOtherProductiveAssets": [fact("2026-01-01", "2026-06-30", 658, "2026-07-20")],
    })
    spec = FinancialMetric(label="Capex", kind="duration",
                           tags=["PaymentsForFlightEquipment+PaymentsToAcquireOtherProductiveAssets"])
    df = extract_candidates(j, "capex", spec)
    assert list(df["value"]) == [2658]          # 9M dropped: "other" part missing


def test_news_filter_tags_relevance_tier_block_and_duplicates():
    import pandas as pd
    from dashboard.silver import classify_news
    s = load_settings()
    ts = pd.Timestamp("2026-10-18", tz="UTC")
    df = pd.DataFrame([
        {"company_key": "UAL", "url": "u1", "title": "United Airlines raises fares - Reuters", "domain": "reuters.com", "seen_at": ts},
        {"company_key": "UAL", "url": "u2", "title": "United Airlines raises fares | KTVU", "domain": "ktvu.com", "seen_at": ts},
        {"company_key": "UAL", "url": "u3", "title": "Texas elections preview", "domain": "cnbc.com", "seen_at": ts},
        {"company_key": "UAL", "url": "u4", "title": "United Airlines (UAL) consensus target price", "domain": "tickerreport.com", "seen_at": ts},
        {"company_key": "UAL", "url": "u5", "title": "UAL stock moves", "domain": "skift.com", "seen_at": ts},
        {"company_key": "INDUSTRY", "url": "i1", "title": "Airlines scrap routes as jet fuel soars", "domain": "perthnow.com.au", "seen_at": ts},
    ])
    out = classify_news(df, s).set_index("url")
    assert out.loc["u1", "kept"] and out.loc["u1", "tier"] == 1
    assert out.loc["u2", "duplicate"] and not out.loc["u2", "kept"]          # same story, worse tier
    assert not out.loc["u3", "relevant"]                                      # name not in headline
    assert out.loc["u4", "blocked"] and not out.loc["u4", "kept"]            # stock-spam site
    assert out.loc["u5", "kept"] and out.loc["u5", "tier"] == 2              # ticker as a whole word
    assert out.loc["i1", "kept"] and out.loc["i1", "tier"] == 3


def test_news_test_topics_near_duplicates_and_usable():
    import pandas as pd
    from dashboard.silver import classify_news
    s = load_settings()
    ts = pd.Timestamp("2026-10-20", tz="UTC")
    df = pd.DataFrame([
        {"company_key": "UAL", "url": "a", "title": "United Airlines warns jet fuel costs will hit profit - Reuters", "domain": "reuters.com", "seen_at": ts},
        {"company_key": "UAL", "url": "b", "title": "Jet fuel costs will hit United Airlines profit, airline warns", "domain": "cnbc.com", "seen_at": ts + pd.Timedelta(days=1)},
        {"company_key": "UAL", "url": "c", "title": "United Airlines pilots vote to authorize strike", "domain": "skift.com", "seen_at": ts},
        {"company_key": "UAL", "url": "d", "title": "United Airlines unveils new lounge design", "domain": "reuters.com", "seen_at": ts},
        {"company_key": "UAL", "url": "e", "title": "United Airlines fuel surcharge story", "domain": "localnews.example", "seen_at": ts},
    ])
    out = classify_news(df, s).set_index("url")
    assert out.loc["a", "topic"] == "fuel" and out.loc["a", "usable"]
    assert out.loc["b", "duplicate"] and not out.loc["b", "usable"]         # same story in other words
    assert out.loc["c", "topic"] == "labour" and out.loc["c", "usable"]
    assert out.loc["d", "topic"] == "other" and not out.loc["d", "usable"]  # no dashboard topic
    assert out.loc["e", "kept"] and not out.loc["e", "usable"]              # tier 3: shown, never used by AI


def test_market_news_is_kept_without_an_airline_name_and_tagged_with_its_driver_topic():
    """Market news (oil, interest rates, war, the economy) need not name an airline; its topic comes from the
    driver's news_terms in settings, so any driver given news_terms works the same way."""
    import pandas as pd
    from dashboard.silver import classify_news
    s = load_settings()
    ts = pd.Timestamp("2026-11-12", tz="UTC")
    df = pd.DataFrame([
        {"company_key": "INDUSTRY", "url": "m1", "title": "Oil prices jump after attacks on Red Sea shipping", "domain": "reuters.com", "seen_at": ts},
        {"company_key": "INDUSTRY", "url": "m2", "title": "Federal Reserve holds interest rates steady", "domain": "cnbc.com", "seen_at": ts},
        {"company_key": "INDUSTRY", "url": "m3", "title": "Markets slide as trade war fears grow", "domain": "wsj.com", "seen_at": ts},
        {"company_key": "INDUSTRY", "url": "m4", "title": "Singer wins award for new album", "domain": "cnn.com", "seen_at": ts},
        {"company_key": "INDUSTRY", "url": "m5", "title": "Consumers fed up with streaming prices", "domain": "cnn.com", "seen_at": ts},
        {"company_key": "UAL", "url": "m6", "title": "Oil prices fall on supply hopes", "domain": "reuters.com", "seen_at": ts},
    ])
    out = classify_news(df, s).set_index("url")
    assert out.loc["m1", "usable"] and out.loc["m1", "topic"] == "fuel"
    assert out.loc["m2", "usable"] and out.loc["m2", "topic"] == "finance"
    assert out.loc["m3", "usable"] and out.loc["m3", "topic"] == "uncertainty"   # 'war' -> policy uncertainty
    assert not out.loc["m4", "relevant"]                                         # 'award' is not 'war'
    assert not out.loc["m5", "relevant"]                                         # 'fed up' is not the Fed
    assert not out.loc["m6", "relevant"]          # company searches still need the company named


def test_news_audit_scores_precision_per_tier(tmp_path):
    import pandas as pd
    from dashboard.news_audit import score
    p = tmp_path / "audit.csv"
    pd.DataFrame({"relevant": ["y", "n", "Y", "yes", ""], "tier": [2, 2, 3, 3, 3],
                  "title": list("abcde")}).to_csv(p, index=False)
    res = score(p)
    assert res.loc[2, "precision"] == 0.5 and res.loc[3, "precision"] == 1.0
    assert res.loc["all", "rated"] == 4                 # blank answers are ignored


def test_prices_and_cover_page_shares():
    import json as _j
    from datetime import date as _d
    from dashboard.silver import parse_prices, parse_shares
    raw = _j.dumps([{"symbol": "UAL", "date": "2026-10-16", "close": 60.5, "volume": 10},
                    {"symbol": "UAL", "date": "2014-01-02", "close": 40.0, "volume": 10},   # before start_date
                    {"symbol": "UAL", "date": "2026-10-15", "close": None}]).encode()
    p = parse_prices(raw, "UAL", _d(2015, 1, 1))
    assert len(p) == 1 and p["close"].iloc[0] == 60.5
    facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2026-04-16", "val": 300, "form": "10-Q", "filed": "2026-04-22"},
        {"end": "2026-04-16", "val": 301, "form": "10-Q/A", "filed": "2026-05-01"},   # amendment wins
        {"end": "2026-05-01", "val": 999, "form": "S-8", "filed": "2026-05-02"},     # not a 10-K/10-Q
        {"end": "2027-07-17", "val": 302, "form": "10-Q", "filed": "2026-07-23"}]}}}}}  # typo in the filing
    sh = parse_shares(facts, "UAL")
    assert sh["shares"].tolist() == [301.0, 302.0] and str(sh["as_of"].iloc[-1]) == "2026-07-23"
    assert parse_shares({"facts": {}}, "UAL").empty


# ---------------------------------------------------------------- audit trail (every dropped number has a reason)
def _audit(j, metric_tags):
    from dashboard.silver import audit_sec
    s = load_settings()
    s = s.model_copy(update={"financial_metrics": metric_tags})
    kept = build_sec_facts(j, "UAL", s)
    rej, summary = audit_sec(j, "UAL", s, kept)
    return kept, rej, summary


def test_audit_restatement_shows_old_and_kept_value():
    j = facts_json({"Revenues": [
        fact("2025-01-01", "2025-03-31", 100, "2025-04-20"),
        fact("2025-01-01", "2025-03-31", 105, "2026-04-20", accn="0009")]})
    kept, rej, _ = _audit(j, {"revenue": FinancialMetric(label="Revenue", kind="duration", tags=["Revenues"])})
    assert len(kept) == 1 and len(rej) == 1
    r = rej.iloc[0]
    assert r.reason == "restated_in_newer_filing" and r.value == 100 and r.kept_value == 105 and r.kept_accn == "0009"


def test_audit_ytd_totals_explained_and_kept_values_not_listed():
    kept, rej, _ = _audit(CASHFLOW_YTD, {"operating_cash_flow": CF})
    assert sorted(rej["reason"]) == ["ytd_total_used_to_derive_quarter"] * 2       # 6M and 9M; 3M and FY are kept
    assert set(rej["months"]) == {6, 9}


def test_audit_other_form_lower_tag_and_before_start():
    j = facts_json({
        "Revenues": [fact("2016-01-01", "2016-03-31", 90, "2016-04-20"),
                     fact("2016-01-01", "2016-03-31", 90, "2016-04-25", form="8-K", accn="0002"),
                     fact("2010-01-01", "2010-03-31", 50, "2010-04-20")],                 # before 2015 start
        "RevenueFromContractWithCustomerExcludingAssessedTax": [fact("2016-01-01", "2016-03-31", 91, "2016-04-21")]})
    spec = FinancialMetric(label="Revenue", kind="duration",
                           tags=["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"])
    kept, rej, summary = _audit(j, {"revenue": spec})
    assert sorted(rej["reason"]) == ["form_not_used", "lower_priority_tag"]
    assert {"source": "sec", "entity": "UAL", "metric": "revenue", "reason": "before_project_start", "n": 1} in summary


def test_audit_incomplete_sum_is_logged():
    j = facts_json({
        "PaymentsForFlightEquipment": [fact("2026-01-01", "2026-06-30", 2000, "2026-07-20"),
                                       fact("2026-01-01", "2026-09-30", 3000, "2026-10-20")],
        "PaymentsToAcquireOtherProductiveAssets": [fact("2026-01-01", "2026-06-30", 658, "2026-07-20")]})
    spec = FinancialMetric(label="Capex", kind="duration",
                           tags=["PaymentsForFlightEquipment+PaymentsToAcquireOtherProductiveAssets"])
    _, rej, _ = _audit(j, {"capex": spec})
    assert "needed_incomplete_sum" in set(rej["reason"])                         # nothing else covers Q3 -> needed
    assert rej[rej.reason == "needed_incomplete_sum"].iloc[0]["value"] == 3000


def test_missing_quarters_and_fred_gaps():
    from dashboard.silver import fred_missing, missing_quarters
    s = load_settings()
    kept = pd.DataFrame([
        {"ticker": "UAL", "metric": "revenue", "period_type": "Q", "period_end": date(2025, 3, 31), "value": 5.0},
        {"ticker": "UAL", "metric": "revenue", "period_type": "Q", "period_end": date(2025, 9, 30), "value": 6.0}])
    rej = pd.DataFrame([{"ticker": "UAL", "metric": "revenue", "period_end": date(2025, 6, 30), "reason": "odd_period_length"}])
    m = missing_quarters(kept, rej, s.model_copy(update={"financial_metrics": {"revenue": s.financial_metrics["revenue"]}}))
    assert list(m["quarter_end"]) == [date(2025, 6, 30)] and "odd_period_length" in m.iloc[0]["reason"]
    raw = b"observation_date,VIXCLS\n2014-12-31,.\n2015-01-02,.\n2015-01-05,17.5\n"
    assert fred_missing(raw, "VIXCLS", date(2015, 1, 1))["n"] == 1


def test_missing_quarter_reasons_zero_line_and_year_end_only():
    from dashboard.silver import missing_quarters
    s = load_settings()
    s1 = s.model_copy(update={"financial_metrics": {"short_term_investments": s.financial_metrics["short_term_investments"]}})
    kept = pd.DataFrame([{"ticker": "DAL", "metric": "short_term_investments", "period_type": "I", "period_end": d, "value": v}
                         for d, v in [(date(2018, 12, 31), 3.0), (date(2019, 12, 31), 2.0), (date(2024, 12, 31), 0.0)]] +
                        [{"ticker": "DAL", "metric": "revenue", "period_type": "Q", "period_end": date(2025, 6, 30), "value": 9.0}])
    m = missing_quarters(kept, pd.DataFrame(), s1).set_index("quarter_end")["reason"]
    assert "year-end" in m[date(2019, 6, 30)]
    assert "counted as 0" in m[date(2025, 6, 30)]


# ---------------------------------------------------------------- drop checker: is the value needed?
def test_drop_checker_flags_needed_value_that_breaks_a_rule():
    j = facts_json({"Revenues": [fact("2016-01-01", "2016-03-31", 90, "2016-04-25", form="8-K", accn="0002")]})
    kept, rej, summary = _audit(j, {"revenue": FinancialMetric(label="Revenue", kind="duration", tags=["Revenues"])})
    assert list(rej["reason"]) == ["needed_form_not_used"]                       # only value for Q1 2016
    assert {"source": "sec", "entity": "UAL", "metric": "revenue", "reason": "needed_form_not_used", "n": 1} in summary


def test_drop_checker_stops_run_if_covered_drop_leaves_a_gap():
    from dashboard.silver import DropCheckError, check_drops
    rej = pd.DataFrame([{"ticker": "UAL", "metric": "revenue", "period_end": date(2025, 3, 31), "reason": "repeated_in_newer_filing"}])
    kept = pd.DataFrame(columns=["metric", "period_type", "period_end"])
    with pytest.raises(DropCheckError):
        check_drops(rej, kept, {("revenue", "repeated_in_newer_filing"): 1})


def test_drop_checker_passes_when_quarter_is_covered():
    kept, rej, _ = _audit(CASHFLOW_YTD, {"operating_cash_flow": CF})
    assert not rej["needed"].any()


# --------------------------------------------------------------------------- Finnhub news + filing text
def test_finnhub_news_maps_outlet_and_drops_boilerplate_summaries():
    import json as _json
    from dashboard.silver import classify_news, parse_finnhub_news
    s = load_settings()
    raw = _json.dumps([
        {"datetime": 1793000000, "headline": "Is It Too Early To Buy United Airlines Stock?", "source": "Yahoo",
         "url": "https://finnhub.io/api/news?id=1", "summary": "For questions about this article or underlying research, email help@trefis.com."},
        {"datetime": 1793000500, "headline": "SpaceX's Starlink Gives Airlines a Big Edge", "source": "Yahoo",
         "url": "https://finnhub.io/api/news?id=2",
         "summary": "Citi analyst John Godyn pointed out that United Airlines is rolling the satellite internet service out at scale."},
        {"datetime": 1793001000, "headline": "FedEx Q3 Earnings Top Estimates", "source": "Benzinga",
         "url": "https://finnhub.io/api/news?id=3", "summary": "FedEx beat estimates on higher package yields and volume growth."},
        {"datetime": 1793001500, "headline": "", "source": "CNBC", "url": "https://x"}]).encode()
    df = parse_finnhub_news(raw, "UAL", s.news)
    assert len(df) == 3 and set(df["provider"]) == {"finnhub"}
    assert pd.isna(df["summary"].iloc[0])                                   # boilerplate -> empty
    assert list(df["domain"]) == ["finance.yahoo.com", "finance.yahoo.com", "benzinga.com"]
    tagged = classify_news(df, s).set_index("url")
    assert tagged.loc["https://finnhub.io/api/news?id=1", "relevant"]       # name in the headline
    assert tagged.loc["https://finnhub.io/api/news?id=2", "relevant"]       # name only in the summary
    assert not tagged.loc["https://finnhub.io/api/news?id=3", "relevant"]   # FedEx story: not about United
    assert tagged.loc["https://finnhub.io/api/news?id=2", "tier"] == 2      # Yahoo Finance = tier 2 in settings


TEN_K = b"""<html><head><title>10-K</title></head><body>
<div style="display:none"><ix:header><ix:hidden>dei:EntityRegistrantName United</ix:hidden></ix:header></div>
<p>TABLE OF CONTENTS</p><table><tr><td>Item 1A. Risk Factors</td><td>12</td></tr>
<tr><td>Item 7. Management's Discussion and Analysis</td><td>40</td></tr>
<tr><td>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</td><td>60</td></tr></table>
<p>Item 1. Business</p><p>We fly planes.</p>
<p>Item 1A. Risk Factors</p>
<p>The airline industry is highly competitive and fuel prices are volatile. """ + b"Fuel risk sentence. " * 60 + b"""</p>
<p>Our pilots are represented by unions and a strike could disrupt operations. """ + b"Labour sentence. " * 60 + b"""</p>
<p>Item 1B. Unresolved Staff Comments</p><p>None.</p>
<p>Item 7. Management&#8217;s Discussion and Analysis of Financial Condition</p>
<p>Revenue grew because demand stayed strong. """ + b"MD&amp;A sentence. " * 80 + b"""</p>
<p>Item 7A. Quantitative and Qualitative Disclosures About Market Risk</p>
<p>A one-dollar change in the price per gallon would change annual fuel expense by about $4.6 billion. """ + b"Risk sentence. " * 40 + b"""</p>
<p>Item 8. Financial Statements</p><p>Numbers.</p></body></html>"""


def test_filing_text_sections_skip_the_contents_and_hidden_xbrl():
    from dashboard.silver import filing_passages, find_sections, html_to_text, passages
    txt = html_to_text(TEN_K)
    assert "EntityRegistrantName" not in txt                                 # hidden inline-XBRL header skipped
    sec = find_sections(txt, "10-K")
    assert set(sec) == {"Risk factors", "Management's discussion (MD&A)", "Market risk"}
    assert "pilots are represented" in sec["Risk factors"] and "Unresolved" not in sec["Risk factors"]
    assert "Management’s" in sec["Management's discussion (MD&A)"]      # curly apostrophe still matched
    assert "$4.6 billion" in sec["Market risk"] and "Financial Statements" not in sec["Market risk"]
    assert all(v.startswith("Item") and "We fly planes" not in v for v in sec.values())   # never the contents page
    ps = passages(sec["Risk factors"])
    assert len(ps) >= 2 and all(len(p) <= 1600 for p in ps)
    df = filing_passages(TEN_K, {"form": "10-K", "accn": "0001-26-1", "filed": "2026-02-20", "period": "2025-12-31"},
                         "UAL", "https://sec.gov/x")
    assert set(df["section"]) == set(sec) and df.groupby("section")["seq"].min().eq(1).all()


def test_ten_q_sections_use_the_quarterly_item_numbers():
    from dashboard.silver import find_sections
    txt = ("Item 2. Management's Discussion and Analysis\n" + "Quarter went well. " * 30 +
           "\nItem 3. Quantitative and Qualitative Disclosures About Market Risk\n" + "Fuel is not hedged. " * 30 +
           "\nItem 4. Controls and Procedures\nFine.\nPART II\nItem 1A. Risk Factors\n" + "No material changes. " * 20 +
           "\nItem 2. Unregistered Sales of Equity Securities\nNone.")
    sec = find_sections(txt, "10-Q")
    assert "Fuel is not hedged" in sec["Market risk"] and "Controls" not in sec["Market risk"]
    assert "Unregistered" not in sec["Risk factors"]
