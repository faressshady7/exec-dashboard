"""Read-only export of the numbers reported in thesis Chapter 5.

Writes CSV files to thesis/documents/results_<date>/ . Nothing in the database is changed:
the session is set to READ ONLY before any query runs. The connection string is never printed.
"""
import datetime as dt
import pathlib
import re

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = pathlib.Path(__file__).resolve().parents[1]
env = dict(l.split("=", 1) for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines()
           if "=" in l and not l.lstrip().startswith("#"))
url = env["DATABASE_URL"].strip().strip('"')
url = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", url)
OUT = ROOT.parent / "documents" / f"results_{dt.date.today():%Y%m%d}"
OUT.mkdir(parents=True, exist_ok=True)

Q = {
    "load_log": "SELECT * FROM silver.load_log ORDER BY 1 DESC LIMIT 200",
    "drop_summary": "SELECT * FROM silver.drop_summary",
    "missing_quarter": "SELECT * FROM silver.missing_quarter",
    "news_funnel": """SELECT provider, company_key, count(*) AS downloaded,
        count(*) FILTER (WHERE relevant) AS relevant,
        count(*) FILTER (WHERE relevant AND NOT blocked) AS not_blocked,
        count(*) FILTER (WHERE kept) AS kept_unique,
        count(*) FILTER (WHERE usable) AS usable,
        count(*) FILTER (WHERE kept AND tier = 1) AS kept_tier1,
        count(*) FILTER (WHERE kept AND tier = 2) AS kept_tier2,
        count(*) FILTER (WHERE kept AND tier = 3) AS kept_tier3,
        min(seen_at) AS first_seen, max(seen_at) AS last_seen
        FROM silver.news_article GROUP BY ROLLUP (provider, company_key) ORDER BY 1, 2""",
    "news_topics": "SELECT topic, count(*) FILTER (WHERE kept) AS kept, count(*) FILTER (WHERE usable) AS usable FROM silver.news_article GROUP BY topic ORDER BY 2 DESC",
    "row_counts": """SELECT 'fact_financials' t, count(*) n FROM gold.fact_financials UNION ALL
        SELECT 'fact_market', count(*) FROM gold.fact_market UNION ALL SELECT 'fact_stock', count(*) FROM gold.fact_stock UNION ALL
        SELECT 'fact_news', count(*) FROM gold.fact_news UNION ALL SELECT 'fact_filing', count(*) FROM gold.fact_filing UNION ALL
        SELECT 'fact_shares', count(*) FROM gold.fact_shares UNION ALL SELECT 'fact_filing_passage', count(*) FROM gold.fact_filing_passage UNION ALL
        SELECT 'silver.sec_fact', count(*) FROM silver.sec_fact UNION ALL SELECT 'silver.fred_observation', count(*) FROM silver.fred_observation""",
    "kpi_quarterly": "SELECT * FROM gold.kpi_quarterly",
    "peer_gap": "SELECT * FROM gold.peer_gap",
    "sensitivity": "SELECT * FROM gold.sensitivity",
    "robustness": "SELECT * FROM gold.robustness",
    "scenario": "SELECT * FROM gold.scenario",
    "past_range": "SELECT * FROM gold.past_range",
    "valuation": "SELECT * FROM gold.valuation",
    "market_snapshot": "SELECT * FROM gold.market_snapshot",
    "attention": "SELECT * FROM gold.attention",
    "ai_brief": """SELECT brief_id, created_at, company, model, prompt_version, headline, brief, check_passed,
        unmatched, n_attempts, fallback_used, latency_ms, frozen, wording_flags, narrative_passed,
        narrative_flags, narrative_fallback, start_page, start_reason, pages, recommendations, selected
        FROM ai.brief ORDER BY created_at""",
    "ai_attempt": "SELECT * FROM ai.attempt ORDER BY attempt_id",
    "ai_chat": "SELECT * FROM ai.chat ORDER BY created_at",
}

eng = create_engine(url, connect_args={"connect_timeout": 20})
with eng.connect() as con:
    con.execute(text("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY"))
    for name, sql in Q.items():
        try:
            df = pd.read_sql(text(sql), con)
            df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
            print(f"{name:16s} {len(df):6d} rows")
        except Exception as e:  # keep going; one missing table should not stop the export
            con.rollback(); con.execute(text("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY"))
            print(f"{name:16s} SKIPPED ({type(e).__name__})")
print(f"\nSaved to {OUT}")
