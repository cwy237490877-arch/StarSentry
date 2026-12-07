"""Run the low-activity baseline and compare it with StarScout labels.

    python scripts/run_baseline.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import baseline, config, evaluate, labels, spark as sp  # noqa: E402


def main():
    spark = sp.session()
    scores_df = baseline.repo_scores(spark, sp.load(spark, "stars"), sp.load(spark, "actor_activity"))
    path, n = sp.save(scores_df, "baseline_repo_scores")
    spark.stop()

    import pandas as pd
    scores = pd.read_parquet(path)
    lab = labels.repo_month()
    df = scores.merge(lab, on="repo_name", how="left")
    for c in ("campaign", "label_low_activity", "label_clustered"):
        df[c] = df[c].fillna(False).astype(bool)

    seen = set(scores.repo_name)
    out = {
        "month": config.MONTH,
        "repos_with_stars": int(n),
        "stars": int(scores.n_stars.sum()),
        "low_activity_stars": int(scores.n_low_activity.sum()),
        "flagged_repos": int(scores.flagged.sum()),
        "label_repos": {
            "campaign": int(lab.campaign.sum()),
            "low_activity_ge50": int(lab.label_low_activity.sum()),
            "clustered_ge50": int(lab.label_clustered.sum()),
            "campaign_seen_in_our_data": int(lab[lab.campaign].repo_name.isin(seen).sum()),
        },
    }
    # The paper only considers repos with at least 50 stars in the month.
    pop = df[df.n_stars >= config.MIN_FAKE_STARS]
    out["repos_ge50_stars"] = int(len(pop))
    for name in ("label_low_activity", "campaign"):
        out[f"flag_vs_{name}"] = evaluate.prf(pop.flagged, pop[name])
        out[f"rank_vs_{name}"] = {"pr_auc": evaluate.pr_auc(pop.n_low_activity, pop[name]),
                                  **evaluate.precision_at_k(pop.n_low_activity, pop[name])}
    os.makedirs(f"{config.DATA}/results", exist_ok=True)
    with open(f"{config.DATA}/results/baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
