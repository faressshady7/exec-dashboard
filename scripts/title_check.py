"""Title check (thesis Section 6.8): does each brief headline state a finding, not just a topic?

Rule, after Shao et al. (CHI '24), who build data stories with "an explanatory title that summarises the key
insights" (after Knaflic): a headline passes when it names a measure AND says how it moved or where it stands
(a direction, comparison or ranking word). A headline that only names a topic ("Exposure to jet fuel") fails.
Reads the read-only export; writes title_check.csv next to it. Usage: python scripts/title_check.py <results folder>
"""
import re, sys, pathlib
import pandas as pd

MEASURES = r"margin|cash flow|fuel|coverage|debt|revenue|income|liquidity|cost|price|valuation|share"
FINDING = (r"\b(fell|falls?|rose|rises?|up|down|lags?|lagging|trail(s|ed)?|leads?|leading|led|tops|behind|below|above|"
           r"best|worst|ranks?|ranking|outpaces?|outperform(s|ed)?|higher|lower|high|low|changed|cut|weighed|"
           r"increased?|decreased?|grew|shrank|beats?|misses?)\b")

def check(title: str) -> dict:
    t = str(title).lower()
    m, f = bool(re.search(MEASURES, t)), bool(re.search(FINDING, t))
    return {"names_measure": m, "states_finding": f, "has_number": bool(re.search(r"\d", t)), "passes": m and f}

def main(folder: str) -> None:
    p = pathlib.Path(folder)
    b = pd.read_csv(p / "ai_brief.csv")
    b = b[b["prompt_version"] == "v9"].copy()
    rows = pd.DataFrame([check(h) for h in b["headline"]], index=b.index)
    out = pd.concat([b[["brief_id", "company", "fallback_used", "headline"]], rows], axis=1)
    out["written_by"] = out["fallback_used"].map({True: "code", False: "AI"})
    out.to_csv(p / "title_check.csv", index=False)
    print(f"{out.passes.sum()} of {len(out)} headlines state a finding ({out.passes.mean():.1%})")
    print(out.groupby("written_by")["passes"].agg(["sum", "count"]).to_string())
    print(out.groupby("company")["passes"].agg(["sum", "count"]).to_string())
    print("\nFailing headlines:")
    print(out[~out.passes].groupby(["headline", "written_by"]).size().to_string())

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
