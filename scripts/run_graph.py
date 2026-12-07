"""Lockstep groups, repo graph features and evaluation.

    python scripts/run_graph.py --stage edges      # MinHash LSH + exact Jaccard (Spark)
    python scripts/run_graph.py --stage features   # groups, repo features, propagation, evaluation
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from starsentry import config, evaluate, graph, labels, spark as sp  # noqa: E402

SPLIT_DAY = "2024-07-16"  # repos whose first star is before this day are used for tuning


def stage_edges():
    spark = sp.session()
    t0 = time.time()
    e, tok = graph.edges(sp.load(spark, "stars"))
    n_accounts = tok.select("actor_id").distinct().count()
    path, n = sp.save(e, "lockstep_edges")
    print(f"accounts compared: {n_accounts:,}; edges with Jaccard >= {graph.JACCARD_FLOOR}: {n:,} "
          f"-> {path} ({time.time()-t0:.0f}s)")
    spark.stop()


def evaluate_scores(df, tune, test):
    out = {}
    for col in ("n_lockstep", "p_lockstep", "risk_propagated", "n_low_activity"):
        out[col] = {"tune_pr_auc": evaluate.pr_auc(tune[col], tune.campaign),
                    "test_pr_auc": evaluate.pr_auc(test[col], test.campaign),
                    **{f"test_{k}": v for k, v in evaluate.precision_at_k(test[col], test.campaign).items()}}
    return out


def stage_features(threshold, min_size):
    edges = pd.read_parquet(f"{config.TABLES}/lockstep_edges.parquet")
    grp = graph.groups(edges, threshold=threshold, min_size=min_size)
    summary = {"jaccard_threshold": threshold, "min_group_size": min_size,
               "edges_total": int(len(edges)), "edges_used": int((edges.jaccard >= threshold).sum()),
               "groups": int(grp.group_id.nunique()), "lockstep_accounts": int(len(grp)),
               "largest_groups": sorted(grp.groupby("group_id").size().tolist(), reverse=True)[:10]}
    grp.to_parquet(f"{config.TABLES}/lockstep_accounts.parquet", index=False)

    spark = sp.session()
    feats = graph.repo_features(spark, sp.load(spark, "stars"), sp.load(spark, "lockstep_accounts"))
    path, n = sp.save(feats, "repo_graph_features")
    spark.stop()

    f = pd.read_parquet(path)
    base = pd.read_parquet(f"{config.TABLES}/baseline_repo_scores.parquet")[["repo_name", "n_low_activity"]]
    lab = labels.repo_month()[["repo_name", "campaign"]]
    df = f.merge(base, on="repo_name", how="left").merge(lab, on="repo_name", how="left")
    df["campaign"] = df.campaign.fillna(False).astype(bool)
    df["risk_propagated"] = df.risk_propagated.fillna(0.0)
    pop = df[df.n_stars >= config.MIN_FAKE_STARS].copy()
    pop["tune"] = pop.first_star.dt.strftime("%Y-%m-%d") < SPLIT_DAY
    tune, test = pop[pop.tune], pop[~pop.tune]
    summary["repos_ge50_stars"] = {"tune": int(len(tune)), "test": int(len(test)),
                                   "campaign_tune": int(tune.campaign.sum()), "campaign_test": int(test.campaign.sum())}
    summary["ranking"] = evaluate_scores(pop, tune, test)

    # Rule in the spirit of the paper's post-processing: enough lockstep stars and a large share.
    best = None
    for share in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        m = evaluate.prf((tune.n_lockstep >= config.MIN_FAKE_STARS) & (tune.p_lockstep >= share), tune.campaign)
        if best is None or m["f1"] > best[1]["f1"]:
            best = (share, m)
    share = best[0]
    summary["rule"] = {"n_lockstep_min": config.MIN_FAKE_STARS, "p_lockstep_min_chosen_on_tune": share,
                       "tune": best[1],
                       "test": evaluate.prf((test.n_lockstep >= config.MIN_FAKE_STARS) & (test.p_lockstep >= share),
                                            test.campaign),
                       "all": evaluate.prf((pop.n_lockstep >= config.MIN_FAKE_STARS) & (pop.p_lockstep >= share),
                                           pop.campaign)}
    summary["baseline_low_activity_rule_test"] = evaluate.prf(test.n_low_activity >= config.MIN_FAKE_STARS,
                                                              test.campaign)
    os.makedirs(f"{config.DATA}/results", exist_ok=True)
    with open(f"{config.DATA}/results/graph_t{threshold}_m{min_size}.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["edges", "features"], required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-size", type=int, default=10)
    a = ap.parse_args()
    if a.stage == "edges":
        stage_edges()
    else:
        stage_features(a.threshold, a.min_size)
