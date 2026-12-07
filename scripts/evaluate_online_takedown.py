"""Evaluate saved July alerts against removal, in the full month and replay window.

    python scripts/evaluate_online_takedown.py
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starsentry import config

T = Path(config.TABLES)
R = Path(config.DATA) / "results"
START = pd.Timestamp("2024-07-08")
DETECTORS = ["online_alert", "lockstep_rule", "all_stars_within_24h", "starscout_campaign"]


def population():
    risk = pd.read_parquet(T / "repo_risk.parquet")
    alerts = pd.read_parquet(T / "online_alerts.parquet", columns=["repo_name"])
    assert not alerts.repo_name.duplicated().any()
    assert risk.repo_name.isin(alerts.repo_name).equals(risk.online_alert)
    with duckdb.connect() as db:
        db.register("risk", risk[["repo_name"]])
        shares = db.execute("""
            SELECT repo_name, count(*) AS july, count(*) FILTER (WHERE created_at >= ?) AS replay,
                   min(created_at) AS first_star FROM read_parquet(?) SEMI JOIN risk USING(repo_name)
            GROUP BY repo_name
        """, [START, str(T / "stars.parquet")]).df()
    pop = risk.merge(shares, on="repo_name", validate="one_to_one")
    assert len(pop) == len(risk) and pop.july.eq(pop.n_stars).all()
    pop["in_window"] = 2 * pop.replay > pop.july
    return pop


def sample(pop):
    checks = pd.read_parquet(T / "takedown_uniform.parquet")
    known = checks[checks.http_status.isin([200, 301, 404, 451])]
    s = pop.merge(known, on=["repo_name", "split"], validate="one_to_one")
    s["gone"] = s.http_status.eq(404)
    sizes = pop.groupby("split").size()
    counts = s.groupby("split").size()
    if not sizes.index.isin(counts.index).all():
        raise ValueError("No takedown observations in a population stratum")
    s["weight"] = s.split.map(sizes / counts)
    return s


def metrics(pred, gone, weights):
    pred, gone, w = np.asarray(pred, bool), np.asarray(gone, bool), np.asarray(weights, float)
    tp, fp = w[pred & gone].sum(), w[pred & ~gone].sum()
    def ratio(a, b):
        return float(a / b) if b else None
    return {"precision": ratio(tp, tp+fp), "recall": ratio(tp, w[gone].sum()),
            "flagged_still_up": ratio(fp, w[~gone].sum())}


def summarize(pop):
    s = sample(pop)
    sets = {k: s[s.split.eq(k)] for k in ["tune", "test", "small"]}
    sets.update(at_least_50=s[s.split.ne("small")], all_scored=s)
    out = {}
    for name, part in sets.items():
        out[name] = {"population": round(part.weight.sum()), "sampled": len(part),
                     "gone_in_sample": int(part.gone.sum()),
                     "detectors": {d: metrics(part[d], part.gone, part.weight) for d in DETECTORS}}
    return out


def main():
    pop = population()
    s = sample(pop)
    late = s[s.split.eq("tune") & s.first_star.ge(START)]
    results = {"criterion": "strict majority of July stars at or after 2024-07-08 00:00 UTC",
               "month": summarize(pop), "window": summarize(pop[pop.in_window]),
               "late_tune": {"sampled": len(late), **metrics(late.online_alert, late.gone, late.weight)}}
    with (R / "online_takedown_eval.json").open("x", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, allow_nan=False)
    for scope in ["month", "window"]:
        for part, payload in results[scope].items():
            print(scope, part, payload["population"], payload["sampled"], payload["detectors"]["online_alert"])
    print("late tune", results["late_tune"])


if __name__ == "__main__":
    main()
