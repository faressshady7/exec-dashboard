"""Final evaluation: replay every daily run from 3 Nov 2026 until today with the final, frozen system (Section 6.8).

Same days, same inputs, final code. For each stored brief since 3 Nov 2026 (the 75 v9 briefs of 3-23 Nov are the
before/after set; later days were written by v10/v11) this runs the whole daily
AI step exactly as the pipeline does (`_brief_one` in dashboard.ai): the brief (round 2) AND the story layer
(round 3: page notes, page-1 chapters, chart titles and captions, options and the news links of v11).
  - candidate insights and their numbers: ai.brief.candidates, i.e. exactly what that day's run computed;
  - round 1 is not asked again: the relevance each insight got that day is reused, so the same insights are
    picked and only the writing and checking differ;
  - news: the headlines that pass the news test and were seen in the 30 days up to that day (the same window
    the live run uses), so each day gets its own news;
  - the other page facts (calculated 'why', valuation, scenarios, peer KPIs) are read as they are now. The
    'why' is the Q3 2026 split the v9 days also used (all airlines filed Q3 before 3 Nov; the quarter is
    written to the output). Valuation and scenario numbers use current prices: the checks still compare each
    sentence with exactly the facts it was given, but these are not the prices of that day.
  - the models are the system's own chain from config/settings.yaml (3.8 Flash -> 3.5 Flash -> 3.5 Flash-Lite:
    the best model first, a lower one when it is busy or out of quota), as in the live run.

Read only: the database session is READ ONLY and nothing is stored in ai.brief, so the dashboard and the
evaluation data are untouched. Results: thesis/documents/results_replay_<date>_<version>_<tag>/.
Resumable: a day is done once it ran without a model error (busy / out of quota); others are run again
next time, and the newest row per day counts. Usage: python scripts/replay_v11.py [--limit N] [--out DIR]
"""
import argparse
import datetime as dt
import json
import pathlib
import re
import sys
import time

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dashboard import ai                                                       # noqa: E402
from dashboard.config import load_settings                                     # noqa: E402
from dashboard.insights import Fact, Insight, narrative_facts, outlet_name     # noqa: E402

START = "2026-11-03"     # every daily run from the first evaluated day (v9) until today
CODE_TAG = "final2"      # which code this replay measures; each tag gets its own results folder
BRIEF_BUDGET_S = 300     # per day and airline (the live run has 900 s for three airlines); then code text is used
MODEL_ERROR = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "timed out", "timeout", "DEADLINE", "time budget")


def insight_from(d: dict) -> Insight:
    """An Insight as stored by ai.store (Insight.to_dict); missing newer fields keep their defaults."""
    facts = [Fact(id=f["id"], label=f.get("label", ""), value=f["value"], unit=f.get("unit", ""))
             for f in d.get("facts") or []]
    keep = {k: d[k] for k in ("relevance", "score", "group", "sources") if k in d and d[k] is not None}
    return Insight(id=d["id"], type=d["type"], title=d.get("title", ""), summary=d.get("summary", ""),
                   facts=facts, significance=float(d.get("significance") or 0), impact=float(d.get("impact") or 0),
                   **keep)


class StoredRound1(ai.LLM):
    """Round 1 answers with the relevance stored for that day; every other call goes to the real model.
    Model errors (busy, out of quota, timeout) are counted, so those days can be run again."""

    def __init__(self, inner: ai.LLM, relevance: dict[str, float]):
        self.inner, self.relevance, self.name = inner, relevance, inner.name
        self.deadline = inner.deadline
        self.errors: list[str] = []

    def json(self, prompt, schema):
        if schema is ai.Round1:
            return ai.Round1(ranking=[ai.Ranked(id=k, relevance=min(max(v, 0.0), 1.0), why="stored (that day's run)")
                                      for k, v in self.relevance.items()])
        try:
            self.check_time()
            out = self.inner.json(prompt, schema)
        except Exception as e:
            msg = f"{type(e).__name__} {e}"
            if any(k.lower() in msg.lower() for k in MODEL_ERROR):
                self.errors.append(msg[:120])
            raise
        self.name = self.inner.name
        return out


def read_only_engine():
    env = dict(l.split("=", 1) for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines()
               if "=" in l and not l.lstrip().startswith("#"))
    url = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", env["DATABASE_URL"].strip().strip('"'))
    return create_engine(url, connect_args={"connect_timeout": 20,
                                            "options": "-c default_transaction_read_only=on"})


def news_as_of(eng, focal: str, as_of: dt.date, days: int = 30, limit: int = 8) -> list[dict]:
    """insights.news_items as it would have answered on `as_of`: headlines that pass the news test, for this
    airline or the industry, seen in the `days` before that day (the live run uses the newest date instead)."""
    q = text("""
        SELECT n.title, n.domain, d.full_date, n.topic, n.url, n.summary FROM gold.fact_news n
        LEFT JOIN gold.dim_company c USING (company_key) JOIN gold.dim_date d USING (date_key)
        WHERE n.usable AND (c.ticker = :t OR n.scope = 'industry')
          AND d.full_date <= :d AND d.full_date >= :start
        ORDER BY d.full_date DESC, n.tier LIMIT 40""")
    with eng.connect() as con:
        rows = con.execute(q, {"t": focal, "d": as_of, "start": as_of - dt.timedelta(days=days)}).mappings().all()
    seen, out = set(), []
    for r in rows:
        key = (r["title"] or "").lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": f"n{len(out) + 1}", "title": r["title"], "outlet": outlet_name(r["domain"]),
                    "date": r["full_date"], "topic": r["topic"], "url": r["url"],
                    "summary": (r.get("summary") or "")[:300]})
        if len(out) >= limit:
            break
    return out


def load(eng) -> pd.DataFrame:
    with eng.connect() as con:
        return pd.DataFrame(con.execute(text(
            """SELECT brief_id, created_at, company, model, prompt_version AS orig_version, headline, brief,
                      fallback_used, n_attempts, candidates, recommendations, narrative_fallback
               FROM ai.brief WHERE created_at >= :start ORDER BY created_at"""), {"start": START}).mappings().all())


def _j(x) -> str:
    return json.dumps(x, default=str, ensure_ascii=False)


def replay_one(base, row, eng) -> tuple[dict, list[dict]]:
    """One day and airline, the same steps as ai._brief_one, without storing anything."""
    s = ai.settings_for(base, row["company"])
    cands_raw = row["candidates"] if isinstance(row["candidates"], list) else json.loads(row["candidates"])
    cands = [insight_from(d) for d in cands_raw]
    relevance = {c.id: float(c.relevance or 0.0) for c in cands}
    as_of = pd.Timestamp(row["created_at"]).date()
    inner = ai.make_llm(base.ai)                      # the live settings: model chain and timeouts unchanged
    inner.deadline = time.time() + BRIEF_BUDGET_S
    llm = StoredRound1(inner, relevance)
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    t0 = time.time()
    try:
        items = narrative_facts(s, eng, cands)
        news = news_as_of(eng, row["company"], as_of)
        r = ai.generate(s, cands, llm, [c for c in items if c.type == "driver"])
        n = ai.narrate(s, items, llm, news, r.headline)
    except Exception as e:                                   # a crash is recorded, not hidden
        return ({"brief_id": row["brief_id"], "replayed_at": stamp, "error": f"{type(e).__name__}: {str(e)[:200]}",
                 "model_errors": len(llm.errors)}, [])
    whys = [c for c in items if c.type == "driver"]
    quarters = sorted({q for c in whys for f in c.facts if f.id.endswith(".now")
                       for q in re.findall(r"Q[1-4] \d{4}", f.label)})
    out = {"brief_id": row["brief_id"], "replayed_at": stamp, "created_at": row["created_at"], "as_of": as_of,
           "company": row["company"], "orig_model": row["model"], "orig_headline": row["headline"],
           "orig_version": row.get("orig_version"), "orig_fallback": bool(row["fallback_used"]), "orig_attempts": int(row["n_attempts"]),
           "orig_narrative_fallback": row.get("narrative_fallback"),
           "orig_recommendations": _j(row.get("recommendations")),
           "prompt_version": ai.PROMPT_VERSION, "code_tag": CODE_TAG, "model_used": r.model,
           # the brief (round 2)
           "headline": r.headline, "brief": r.brief, "fallback_used": r.fallback_used,
           "check_passed": r.check.passed, "n_attempts": len(r.attempts),
           "first_draft_passed": bool(r.attempts and r.attempts[0]["passed"]),
           "unmatched": _j(r.check.unmatched), "wording_flags": _j(r.flags),
           # the story layer (round 3)
           "narrative_passed": n.check.passed, "narrative_fallback": n.fallback_used,
           "narrative_unmatched": _j(n.check.unmatched), "narrative_flags": _j(n.flags),
           "narrative_attempts": n.attempts, "coverage": _j(n.coverage),
           "n_options": len(n.recommendations), "recommendations": _j(n.recommendations),
           "start_page": n.start_page, "start_reason": n.start_reason,
           "chapters": _j(n.chapters), "stories": _j(n.stories), "pages": _j(n.pages),
           "titles": _j(n.titles), "captions": _j(n.captions),
           "news_given": len(news),
           "news_used": sum(1 for st in n.stories.values() if isinstance(st, dict) and st.get("news")),
           # context
           "driver_quarters": ", ".join(quarters), "model_errors": len(llm.errors),
           "model_error_detail": " | ".join(llm.errors)[:300], "latency_s": round(time.time() - t0, 1), "error": ""}
    attempts = [{"brief_id": row["brief_id"], "replayed_at": stamp, "attempt_no": a["attempt"], "model": a["model"],
                 "headline": a["headline"], "brief": a["brief"], "passed": a["passed"],
                 "unmatched": _j(a["unmatched"]), "wording_flags": _j(a.get("flags", []))} for a in r.attempts]
    return out, attempts


def append(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():                     # keep one header: a crash row has fewer columns than a full row
        old = pd.read_csv(path)
        pd.concat([old, new], ignore_index=True).to_csv(path, index=False, encoding="utf-8")
    else:
        new.to_csv(path, index=False, encoding="utf-8")


def latest(path: pathlib.Path) -> pd.DataFrame:
    """The newest replay of each day (a day hit by a model error is run again later)."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path).drop_duplicates("brief_id", keep="last")


def complete(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    # a busy model that the chain stepped around is part of the system; only a day where it forced code text
    # (brief or page notes) is run again
    hit = (df["model_errors"].fillna(0) > 0) & (df["fallback_used"].fillna(True).astype(bool)
                                                 | df["narrative_fallback"].fillna(True).astype(bool))
    ok = (df["error"].isna() | (df["error"] == "")) & ~hit
    return df[ok]


def summary(path: pathlib.Path) -> None:
    df = latest(path)
    done = complete(df)
    print(f"\n{len(done)} days replayed cleanly; {len(df) - len(done)} hit a model error or crash (run again).")
    if done.empty:
        return
    n = len(done)
    print(f"REPLAY {done['prompt_version'].iloc[0]} ({done['code_tag'].iloc[0]}, {done['model_used'].iloc[0]}) on {n} days")
    print(f"  brief: code text   that day {int(done.orig_fallback.sum())}/{n}  ->  final {int(done.fallback_used.sum())}/{n}")
    print(f"  brief: first draft passed (final) {int(done.first_draft_passed.sum())}/{n}")
    print(f"  story layer: code text used (final) {int(done.narrative_fallback.sum())}/{n}; "
          f"options shown {int((done.n_options > 0).sum())}/{n}")
    for c, g in done.groupby("company"):
        print(f"    {c}: brief code text {int(g.orig_fallback.sum())}/{len(g)} -> {int(g.fallback_used.sum())}/{len(g)}")
    print(f"  'why' quarter used: {sorted(set(', '.join(done.driver_quarters.fillna('')).split(', ')) - {''})}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="replay at most N days this time (resumable)")
    ap.add_argument("--out", help="output folder (default: documents/results_replay_<today>_<version>_<tag>)")
    args = ap.parse_args()
    docs = ROOT.parent / "documents"
    found = sorted(docs.glob(f"results_replay_*_{ai.PROMPT_VERSION}_{CODE_TAG}"))   # continue the same folder
    out = pathlib.Path(args.out) if args.out else \
        (found[-1] if found else docs / f"results_replay_{dt.date.today():%Y%m%d}_{ai.PROMPT_VERSION}_{CODE_TAG}")
    out.mkdir(parents=True, exist_ok=True)
    bpath, apath = out / "replay_brief.csv", out / "replay_attempt.csv"
    done = set(complete(latest(bpath))["brief_id"]) if bpath.exists() else set()

    base = load_settings()
    eng = read_only_engine()
    briefs = load(eng)
    todo = briefs[~briefs["brief_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(briefs)} runs since {START}, {len(done)} already replayed, {len(todo)} to do now "
          f"(prompt {ai.PROMPT_VERSION}, model {base.ai.model}) -> {out}")
    quota_hits = 0
    for i, row in enumerate(todo.to_dict("records"), 1):
        res, att = replay_one(base, row, eng)
        append(bpath, [res])
        append(apath, att)
        if res.get("error"):
            tag = res["error"]
        else:
            tag = (f"brief {'code' if res['fallback_used'] else 'AI'}, pages {'code' if res['narrative_fallback'] else 'AI'}, "
                   f"{res['n_options']} options" + (f", MODEL ERROR x{res['model_errors']}" if res["model_errors"] else ""))
        print(f"[{i}/{len(todo)}] brief {row['brief_id']} {row['company']} {str(row['created_at'])[:10]}: "
              f"{row.get('orig_version')} {'code' if row['fallback_used'] else 'AI'} -> final {tag}", flush=True)
        quota_hits = quota_hits + 1 if "429" in str(res.get("model_error_detail", "")) else 0
        if quota_hits >= 3:
            print("Daily model quota looks used up (3 days in a row): stopping. Run again after it resets.")
            break
    summary(bpath)


if __name__ == "__main__":
    main()
