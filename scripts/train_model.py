"""Train and evaluate the supervised repo model (Spark MLlib).

    python scripts/train_model.py                      # label: StarScout's campaign flag
    python scripts/train_model.py --label takedown     # label: the repo is gone from GitHub

Two label sources. `campaign` is StarScout's flag, known for every repo. `takedown` is the outcome
of scripts/sample_takedown.py (HTTP 404), known only for the sampled repos.

Split by the day of a repo's first star, as in the graph stage: tune before 2024-07-16, test from
that day on. The model is trained on the labelled tune repos and scored on everything else.
Labelled tune repos get out-of-fold scores from 5-fold cross-validation. Folds follow the main
lockstep group (most stars), or the owner for repos without a group. Owners can therefore span folds.
Rounds, depth and the kept feature set use these scores. The feature-selection rule was fixed after
the full model's test results were seen. Only repos with at least
50 stars in the month are used for training and testing.

The kept model and the full model are also refitted with four other random seeds, to show how much
a result moves from one fit to the next.

Writes tables/repo_scores[_takedown].parquet and results/model[_takedown].json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from scripts.run_graph import SPLIT_DAY  # noqa: E402
from starsentry import config, evaluate, features, labels, model, spark as sp  # noqa: E402

K = 5
G = features.GROUPS
VARIANTS = {
    "all": features.ALL,
    "no_graph": G["behaviour"] + G["burst"] + G["activity"],
    "graph_only": G["graph"],
    "behaviour_only": G["behaviour"],
    "burst_activity": G["burst"] + G["activity"],
    # nothing that depends on how long the stars kept coming: a repo that was removed during the
    # month stops collecting stars, so the burst group can partly reflect the removal itself
    "no_burst": G["behaviour"] + G["activity"] + G["graph"],
}
GRID = [(60, 3), (120, 3), (60, 5), (120, 5)]  # (boosting rounds, tree depth)
SINGLE = ["n_lockstep", "p_lockstep", "risk_propagated", "n_low_activity"]
SEEDS = [7, 11, 13, 17, 19]  # the first one is the model that is kept; the others show the spread


def load(label):
    f = pd.read_parquet(f"{config.TABLES}/repo_features.parquet")
    lab = labels.repo_month()[["repo_name", "campaign", "n_stars_fake"]]
    base = pd.read_parquet(f"{config.TABLES}/baseline_repo_scores.parquet")[["repo_name", "n_low_activity"]]
    df = f.merge(lab, on="repo_name", how="left").merge(base, on="repo_name", how="left")
    df["campaign"] = df.campaign.fillna(False).astype(bool)
    df["n_stars_fake"] = df.n_stars_fake.fillna(0)
    day = df.first_star.dt.strftime("%Y-%m-%d")
    df["split"] = np.where(df.n_stars < config.MIN_FAKE_STARS, "small", np.where(day < SPLIT_DAY, "tune", "test"))
    df["fold"] = features.fold_of(df, K)
    if label == "campaign":
        df["y"] = df.campaign.astype("int64")
        df["has_y"] = True
    else:
        t = pd.read_parquet(f"{config.TABLES}/takedown_uniform.parquet")
        gone = t[t.http_status.isin([200, 301, 404, 451])].set_index("repo_name").http_status.eq(404)
        df["has_y"] = df.repo_name.isin(gone.index)
        df["y"] = df.repo_name.map(gone).fillna(False).astype("int64")
    return df


def best_f1_threshold(score, truth):
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return float(max(grid, key=lambda th: evaluate.prf(score >= th, truth)["f1"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=["campaign", "takedown"], default="campaign")
    a = ap.parse_args()
    suffix = "" if a.label == "campaign" else f"_{a.label}"
    df = load(a.label)
    tune = df[(df.split == "tune") & df.has_y]
    test = df[df.split == "test"]
    out = {"label": a.label, "split_day": SPLIT_DAY,
           "repos": {"scored": int(len(df)), "tune_labelled": int(len(tune)), "tune_positive": int(tune.y.sum()),
                     "test": int(len(test)), "test_campaign": int(test.campaign.sum())},
           "folds": {str(i): {"repos": int((tune.fold == i).sum()), "positive": int(tune.y[tune.fold == i].sum())}
                     for i in range(K)}}
    print(json.dumps(out["repos"]), json.dumps(out["folds"]), flush=True)

    spark = sp.session(app="starsentry-model", cores="8", memory="6g", shuffle=8)
    everything, s_tune = model.frame(spark, df), model.frame(spark, tune, label="y")
    lin_everything, lin_tune = model.frame(spark, model.linear_view(df)), model.frame(spark, model.linear_view(tune), label="y")
    parts = [(model.frame(spark, tune[tune.fold != i], label="y"), model.frame(spark, tune[tune.fold == i]))
             for i in range(K)]
    lin_parts = [(model.frame(spark, model.linear_view(tune[tune.fold != i]), label="y"),
                  model.frame(spark, model.linear_view(tune[tune.fold == i]))) for i in range(K)]
    truth = tune.set_index("repo_name").y

    def out_of_fold(make, frames, name):
        got = pd.concat([model.scores(make().fit(tr), ho, name) for tr, ho in frames], ignore_index=True)
        return got, evaluate.pr_auc(got[name], truth.reindex(got.repo_name))

    # 1. boosting rounds and depth, chosen on out-of-fold scores of the tune part
    grid, oof = [], {}
    for rounds, depth in GRID:
        t0 = time.time()
        got, ap_ = out_of_fold(lambda: model.gbt(features.ALL, max_iter=rounds, max_depth=depth), parts, "oof_all")
        grid.append({"rounds": rounds, "depth": depth, "oof_pr_auc": ap_, "seconds": round(time.time() - t0, 1)})
        oof[(rounds, depth)] = got
        print(grid[-1], flush=True)
    chosen = max(grid, key=lambda g: g["oof_pr_auc"])
    rounds, depth = chosen["rounds"], chosen["depth"]
    out["grid"], out["chosen"] = grid, {"rounds": rounds, "depth": depth}

    # 2. one model per feature set: out-of-fold scores for the tune part, a final model for the rest
    keep = ["repo_name", "n_stars", "split", "fold", "has_y", "y", "campaign", "first_star"] + SINGLE + ["n_stars_fake"]
    scored = df[keep].merge(oof[(rounds, depth)], on="repo_name", how="left")
    out["importance"], out["oof"] = {}, {}
    oof_ap = {"all": chosen["oof_pr_auc"]}
    for name, cols in VARIANTS.items():
        t0 = time.time()
        if name != "all":
            got, oof_ap[name] = out_of_fold(lambda: model.gbt(cols, max_iter=rounds, max_depth=depth), parts,
                                            f"oof_{name}")
            scored = scored.merge(got, on="repo_name", how="left")
        final = model.gbt(cols, max_iter=rounds, max_depth=depth).fit(s_tune)
        scored = scored.merge(model.scores(final, everything, f"score_{name}"), on="repo_name")
        out["importance"][name] = model.importances(final, cols)
        print(f"gbt {name}: {len(cols)} features, {time.time() - t0:.0f}s", flush=True)
    # 3. the feature set that is kept: best out-of-fold PR-AUC. Other seeds for it and for the full model.
    kept = max(oof_ap, key=oof_ap.get)
    out["kept"], out["oof_pr_auc_by_feature_set"] = kept, oof_ap
    for name in dict.fromkeys(["all", kept]):
        for seed in SEEDS[1:]:
            again = model.gbt(VARIANTS[name], max_iter=rounds, max_depth=depth, seed=seed).fit(s_tune)
            scored = scored.merge(model.scores(again, everything, f"score_{name}_seed{seed}"), on="repo_name")
    scored["oof_kept"], scored["score_kept"] = scored[f"oof_{kept}"], scored[f"score_{kept}"]
    for seed in SEEDS[1:]:
        scored[f"score_kept_seed{seed}"] = scored[f"score_{kept}_seed{seed}"]
    print(f"kept: {kept}", flush=True)

    got, _ = out_of_fold(lambda: model.logistic(features.ALL), lin_parts, "oof_logistic")
    scored = scored.merge(got, on="repo_name", how="left")
    final = model.logistic(features.ALL).fit(lin_tune)
    scored = scored.merge(model.scores(final, lin_everything, "score_logistic"), on="repo_name")
    spark.stop()

    names = list(VARIANTS) + ["logistic", "kept"]
    lab = scored[scored.has_y & (scored.split == "tune")]
    for n in names:
        out["oof"][n] = {"pr_auc": evaluate.pr_auc(lab[f"oof_{n}"], lab.y),
                         "roc_auc": round(float(roc_auc_score(lab.y, lab[f"oof_{n}"])), 4)}
    for c in SINGLE:
        out["oof"][c] = {"pr_auc": evaluate.pr_auc(lab[c].fillna(0), lab.y),
                         "roc_auc": round(float(roc_auc_score(lab.y, lab[c].fillna(0))), 4)}
    threshold = best_f1_threshold(lab.oof_kept, lab.y)
    out["threshold_best_f1_out_of_fold"] = threshold

    # 4. against StarScout's campaign flag on the test part (the flag is incomplete, see README)
    te = scored[scored.split == "test"]
    cols = [f"score_{n}" for n in names] + SINGLE
    out["test_vs_campaign"] = {c: {"pr_auc": evaluate.pr_auc(te[c].fillna(0), te.campaign),
                                   **evaluate.precision_at_k(te[c].fillna(0), te.campaign)} for c in cols}
    out["test_vs_campaign_pr_auc_by_seed"] = {
        str(SEEDS[0]): out["test_vs_campaign"]["score_kept"]["pr_auc"],
        **{str(sd): evaluate.pr_auc(te[f"score_kept_seed{sd}"], te.campaign) for sd in SEEDS[1:]}}
    out["test_vs_campaign_at_threshold"] = {str(th): evaluate.prf(te.score_kept >= th, te.campaign)
                                            for th in sorted({0.5, threshold})}
    rule = (te.n_lockstep >= config.MIN_FAKE_STARS) & (te.p_lockstep >= 0.3)
    out["test_vs_campaign_lockstep_rule"] = evaluate.prf(rule, te.campaign)

    scored["first_star"] = scored.first_star.astype("datetime64[us]")
    scored.to_parquet(f"{config.TABLES}/repo_scores{suffix}.parquet", index=False, compression="zstd")
    os.makedirs(f"{config.DATA}/results", exist_ok=True)
    with open(f"{config.DATA}/results/model{suffix}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "importance"}, indent=2))
    print(f"importance ({kept}):", json.dumps(out["importance"][kept]))


if __name__ == "__main__":
    main()
