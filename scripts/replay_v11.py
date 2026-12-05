"""Replay the evaluated v9 briefs with today's code (thesis Section 6.8, before/after check).

Same inputs, new version: for each of the 75 v9 briefs (3-23 Nov 2026) this re-runs the brief step
(`generate`) with the CURRENT prompt and checks on the candidate facts stored with that brief:
  - the candidate insights and their numbers come from ai.brief.candidates (exactly what the v9 run saw);
  - round 1 is NOT asked again: the relevance each insight got on that day is reused, so the same
    insights are ranked and picked, and only the writing and checking step differs;
  - the same model the original brief used is tried first (gemini-3.5-flash-lite as backup);
  - the calculated 'why' (gold.driver) is read as it is today, because it was not stored per brief.
    It is the Q3 2026 decomposition, and all three airlines filed Q3 before 3 Nov, so it should be the
    one the v9 briefs saw; the quarter is written to the output so this can be checked.

Not replayed: the page notes, options and news (round 3), because the news of each day was not stored.

Read only: the database session is READ ONLY and nothing is stored in ai.brief, so the dashboard and
the evaluation data are untouched. Results go to thesis/documents/results_replay_<date>/.
Resumable: briefs already in replay_brief.csv are skipped. Usage: python scripts/replay_v11.py [--limit N]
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

from dashboard import ai                                          # noqa: E402
from dashboard.config import load_settings                        # noqa: E402
from dashboard.insights import Fact, Insight, driver_insights     # noqa: E402

BACKUP = "gemini-3.5-flash-lite"
CODE_TAG = "pagefix"     # which code this replay measures; each tag gets its own results folder
CALL_TIMEOUT_S = 30     # a hanging model call is dropped after this and the backup model is tried
BRIEF_BUDGET_S = 180    # per brief; a model that is down cannot stall the replay (5 Dec 2026: 3.5 Flash hung)


def insight_from(d: dict) -> Insight:
    """An Insight as stored by ai.store (Insight.to_dict); missing newer fields keep their defaults."""
    facts = [Fact(id=f["id"], label=f.get("label", ""), value=f["value"], unit=f.get("unit", ""))
             for f in d.get("facts") or []]
    keep = {k: d[k] for k in ("relevance", "score", "group", "sources") if k in d and d[k] is not None}
    return Insight(id=d["id"], type=d["type"], title=d.get("title", ""), summary=d.get("summary", ""),
                   facts=facts, significance=float(d.get("significance") or 0), impact=float(d.get("impact") or 0),
                   **keep)


class StoredRound1(ai.LLM):
    """Round 1 answers with the relevance stored for that brief; every other call goes to the real model."""

    def __init__(self, inner: ai.LLM, relevance: dict[str, float]):
        self.inner, self.relevance, self.name = inner, relevance, inner.name
        self.deadline = inner.deadline

    def json(self, prompt, schema):
        if schema is ai.Round1:
            return ai.Round1(ranking=[ai.Ranked(id=k, relevance=min(max(v, 0.0), 1.0), why="stored (v9 run)")
                                      for k, v in self.relevance.items()])
        self.check_time()
        out = self.inner.json(prompt, schema)
        self.name = self.inner.name
        return out


def read_only_engine():
    env = dict(l.split("=", 1) for l in (ROOT / ".env").read_text(encoding="utf-8").splitlines()
               if "=" in l and not l.lstrip().startswith("#"))
    url = re.sub(r"^postgres(ql)?://", "postgresql+psycopg://", env["DATABASE_URL"].strip().strip('"'))
    return create_engine(url, connect_args={"connect_timeout": 20,
                                            "options": "-c default_transaction_read_only=on"})


def load(eng) -> tuple[pd.DataFrame, pd.DataFrame]:
    with eng.connect() as con:
        briefs = pd.DataFrame(con.execute(text(
            """SELECT brief_id, created_at, company, model, headline, brief, fallback_used, n_attempts, candidates
               FROM ai.brief WHERE prompt_version = 'v9' ORDER BY created_at""")).mappings().all())
        drivers = pd.DataFrame(con.execute(text("SELECT * FROM gold.driver")).mappings().all())
    return briefs, drivers


def replay_one(base, row, drivers: pd.DataFrame) -> tuple[dict, list[dict]]:
    s = ai.settings_for(base, row["company"])
    cands_raw = row["candidates"] if isinstance(row["candidates"], list) else json.loads(row["candidates"])
    cands = [insight_from(d) for d in cands_raw]
    relevance = {c.id: float(c.relevance or 0.0) for c in cands}
    whys = driver_insights(drivers, row["company"])
    cfg = base.ai.model_copy(update={"model": row["model"], "middle_model": None, "request_timeout_s": CALL_TIMEOUT_S,
                                     "fallback_model": BACKUP if row["model"] != BACKUP else None})
    inner = ai.make_llm(cfg)
    inner.deadline = time.time() + BRIEF_BUDGET_S       # like the daily run's time budget: then code text is used
    llm = StoredRound1(inner, relevance)
    t0 = time.time()
    try:
        r = ai.generate(s, cands, llm, whys)
        err = ""
    except Exception as e:                                   # a crash is recorded, not hidden
        return ({"brief_id": row["brief_id"], "error": f"{type(e).__name__}: {str(e)[:200]}"}, [])
    quarters = sorted({q for c in whys for f in c.facts if f.id.endswith(".now")
                       for q in re.findall(r"Q[1-4] \d{4}", f.label)})
    out = {"brief_id": row["brief_id"], "created_at": row["created_at"], "company": row["company"],
           "orig_model": row["model"], "orig_headline": row["headline"], "orig_fallback": bool(row["fallback_used"]),
           "orig_attempts": int(row["n_attempts"]), "prompt_version": ai.PROMPT_VERSION, "model_used": r.model,
           "headline": r.headline, "brief": r.brief, "fallback_used": r.fallback_used,
           "check_passed": r.check.passed, "n_attempts": len(r.attempts),
           "first_draft_passed": bool(r.attempts and r.attempts[0]["passed"]),
           "unmatched": json.dumps(r.check.unmatched), "wording_flags": json.dumps(r.flags),
           "driver_quarters": ", ".join(quarters), "latency_s": round(time.time() - t0, 1), "error": err}
    attempts = [{"brief_id": row["brief_id"], "attempt_no": a["attempt"], "model": a["model"], "headline": a["headline"],
                 "brief": a["brief"], "passed": a["passed"], "unmatched": json.dumps(a["unmatched"]),
                 "wording_flags": json.dumps(a.get("flags", []))} for a in r.attempts]
    return out, attempts


def append(path: pathlib.Path, rows: list[dict]) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False, encoding="utf-8")


def summary(path: pathlib.Path) -> None:
    df = pd.read_csv(path)
    df = df[df["error"].isna() | (df["error"] == "")] if "error" in df else df
    if df.empty:
        print("No replayed briefs yet.")
        return
    n = len(df)
    print(f"\nREPLAY ({df['prompt_version'].iloc[0]}) on {n} v9 briefs")
    print(f"  code text used:     v9 {df.orig_fallback.sum()}/{n} ({df.orig_fallback.mean():.0%})"
          f"  ->  now {df.fallback_used.sum()}/{n} ({df.fallback_used.mean():.0%})")
    print(f"  first draft passed: now {df.first_draft_passed.sum()}/{n}")
    print("  by airline (code text used, v9 -> now):")
    for c, g in df.groupby("company"):
        print(f"    {c}: {g.orig_fallback.sum()}/{len(g)} -> {g.fallback_used.sum()}/{len(g)}")
    print(f"  driver quarters seen: {sorted(set(', '.join(df.driver_quarters.fillna('')).split(', ')) - {''})}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="replay at most N briefs this time (resumable)")
    ap.add_argument("--out", help="output folder (default: documents/results_replay_<today>)")
    args = ap.parse_args()
    out = pathlib.Path(args.out) if args.out else ROOT.parent / "documents" / f"results_replay_{dt.date.today():%Y%m%d}_{ai.PROMPT_VERSION}_{CODE_TAG}"
    out.mkdir(parents=True, exist_ok=True)
    bpath, apath = out / "replay_brief.csv", out / "replay_attempt.csv"
    done = set(pd.read_csv(bpath)["brief_id"]) if bpath.exists() else set()

    base = load_settings()
    briefs, drivers = load(read_only_engine())
    todo = briefs[~briefs["brief_id"].isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(briefs)} v9 briefs, {len(done)} already replayed, {len(todo)} to do now (prompt {ai.PROMPT_VERSION})")
    for i, row in enumerate(todo.to_dict("records"), 1):
        res, att = replay_one(base, row, drivers)
        append(bpath, [res])
        append(apath, att)
        tag = res.get("error") or ("code text" if res["fallback_used"] else "AI text")
        print(f"[{i}/{len(todo)}] brief {row['brief_id']} {row['company']} {str(row['created_at'])[:10]}: "
              f"v9 {'code' if row['fallback_used'] else 'AI'} -> now {tag}", flush=True)
    summary(bpath)


if __name__ == "__main__":
    main()
