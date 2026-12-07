"""Evaluate the online replay: what it catches, how early, and how fast it runs.

    python scripts/evaluate_online.py [--start 2024-07-08]

Reads the alerts written by scripts/replay.py and compares them with
  - the batch lockstep rule (whole-month graph, scripts/run_graph.py), and
  - StarScout's campaign label.
Delay is measured from the first star of the burst to the end of the tick that raised the alert.
"""
import argparse
import json
import os
import sys

import duckdb
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import config, evaluate, labels  # noqa: E402

BATCH_SHARE = 0.3


def q(series, ps=(0.1, 0.5, 0.9)):
    return {f"p{int(p*100)}": round(float(series.quantile(p)), 2) for p in ps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-07-08")
    ap.add_argument("--alerts", default="online_alerts")
    a = ap.parse_args()
    T = config.TABLES
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")

    alerts = pd.read_parquet(f"{T}/{a.alerts}.parquet")
    con.register("alerts", alerts)
    # Recompute the burst start and the stars seen so far from the star table, independently of
    # what the detector reported.
    chk = con.sql(f"""
        SELECT a.repo_name, a.alert_time,
               min(s.created_at) FILTER (WHERE s.created_at >= a.alert_time - INTERVAL 24 HOUR
                                           AND s.created_at < a.alert_time)           AS burst_start_check,
               count(*) FILTER (WHERE s.created_at < a.alert_time)                    AS stars_before_alert,
               count(*)                                                               AS stars_month
        FROM alerts a JOIN '{T}/stars.parquet' s ON s.repo_name = a.repo_name
        GROUP BY 1, 2""").df()
    al = alerts.merge(chk, on=["repo_name", "alert_time"])
    al["delay_h"] = (al.alert_time - al.burst_start_check).dt.total_seconds() / 3600
    al["share_delivered"] = al.stars_before_alert / al.stars_month
    out = {"alerts": int(len(al)),
           "burst_start_agrees_with_detector": bool((al.burst_start_check == al.burst_start).all())}

    # population: repos with at least 50 stars inside the replayed days
    pop = con.sql(f"""
        SELECT repo_name, count(*) AS n_win, min(created_at) AS first_star
        FROM '{T}/stars.parquet' WHERE created_at >= TIMESTAMP '{a.start}'
        GROUP BY 1 HAVING count(*) >= {config.MIN_FAKE_STARS}""").df()
    feats = pd.read_parquet(f"{T}/repo_graph_features.parquet")[["repo_name", "n_lockstep", "p_lockstep"]]
    lab = labels.repo_month()[["repo_name", "campaign"]]
    pop = pop.merge(feats, on="repo_name", how="left").merge(lab, on="repo_name", how="left")
    pop["campaign"] = pop.campaign.fillna(False).astype(bool)
    pop["batch"] = (pop.n_lockstep >= config.MIN_FAKE_STARS) & (pop.p_lockstep >= BATCH_SHARE)
    pop["online"] = pop.repo_name.isin(set(al.repo_name))
    out["population_repos_ge50_in_window"] = int(len(pop))
    out["online_vs_starscout_campaign"] = evaluate.prf(pop.online, pop.campaign)
    out["online_vs_batch_rule"] = evaluate.prf(pop.online, pop.batch)
    out["online_vs_either"] = evaluate.prf(pop.online, pop.batch | pop.campaign)
    out["alerts_on_repos_below_50_stars"] = int((~al.repo_name.isin(set(pop.repo_name))).sum())

    caught = al[al.repo_name.isin(set(pop[pop.batch | pop.campaign].repo_name))]
    out["delay_hours_all_alerts"] = q(al.delay_h)
    out["delay_hours_true_alerts"] = q(caught.delay_h)
    out["true_alerts_within"] = {f"{h}h": round(float((caught.delay_h <= h).mean()), 3) for h in (1, 2, 3, 6, 24)}
    out["share_of_month_stars_already_delivered_at_alert"] = q(caught.share_delivered)
    out["n_recent_at_alert"] = q(caught.n_recent)

    # StarScout runs at fixed cut-offs (240701, 241001, 250101). A July burst is first covered by
    # the 2024-10-01 run.
    days_to_cutoff = (pd.Timestamp("2024-10-01") - caught.burst_start_check).dt.total_seconds() / 86400
    out["days_from_burst_to_starscout_cutoff_2024_10_01"] = q(days_to_cutoff)

    tm_path = f"{config.DATA}/results/{a.alerts}_timing.csv"
    if os.path.exists(tm_path):
        tm = pd.read_csv(tm_path)
        out["replay"] = {"ticks": int(len(tm)), "stars": int(tm.stars_in.sum()),
                         "seconds_per_tick": q(tm.seconds, (0.5, 0.95)), "total_minutes": round(float(tm.seconds.sum() / 60), 1),
                         "one_hour_of_stars_processed_in_seconds_median": round(float(tm.seconds.median()), 1)}
    with open(f"{config.DATA}/results/online.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
