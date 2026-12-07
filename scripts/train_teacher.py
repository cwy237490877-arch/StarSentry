"""Fit the month-end takedown teacher inside TRAIN and score every repository.

    python scripts/train_teacher.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starsentry.publish import publish_table_and_summary
from scripts.train_model import GRID, VARIANTS
from starsentry import config, features, model, spark as sp


def main():
    tables, results = Path(config.TABLES), Path(config.DATA)/"results"
    out, stats = tables/"repo_scores_teacher.parquet", results/"model_teacher.json"
    if out.exists() or stats.exists():
        raise FileExistsError("Teacher output already exists")
    f = pd.read_parquet(tables/"repo_features.parquet").merge(pd.read_parquet(tables/"split.parquet"),
                                                             on="repo_name",validate="one_to_one")
    checks = pd.read_parquet(tables/"takedown_uniform.parquet")
    known = checks[checks.split.isin(["tune","test"]) & checks.http_status.isin([200,301,404,451])]
    fit = f[f.half.eq("TRAIN") & f.n_stars.ge(50)].merge(known,on="repo_name",validate="one_to_one")
    fit["y"] = fit.http_status.eq(404).astype(int)
    cv = GroupKFold(n_splits=5)
    fit["fold"] = -1
    for fold, (_, valid) in enumerate(cv.split(fit,fit.y,fit.component)):
        fit.loc[fit.index[valid],"fold"] = fold
    assert fit.groupby("component").fold.nunique().max() == 1 and fit.fold.min()==0
    truth = fit.set_index("repo_name").y
    spark = sp.session(app="starsentry-train-teacher",cores="8",memory="4g",shuffle=8)
    try:
        tr = model.frame(spark,fit,label="y")
        all_repos = model.frame(spark,f)
        folds = [(model.frame(spark,fit[fit.fold!=i],label="y"),model.frame(spark,fit[fit.fold==i])) for i in range(5)]
        def cross(cols, rounds, depth):
            pred = pd.concat([model.scores(model.gbt(cols,max_iter=rounds,max_depth=depth).fit(a),b)
                              for a,b in folds]).set_index("repo_name").score.reindex(truth.index)
            assert pred.notna().all()
            return pred,float(average_precision_score(truth,pred))
        grid, preds = [], {}
        for rounds,depth in GRID:
            pred,ap = cross(features.ALL,rounds,depth)
            grid.append({"rounds":rounds,"depth":depth,"pr_auc":ap})
            preds[(rounds,depth)] = pred
            print("teacher grid",grid[-1],flush=True)
        best = max(grid,key=lambda row:row["pr_auc"])
        rounds,depth = best["rounds"],best["depth"]
        scores = f[["repo_name","half","component","n_stars"]].set_index("repo_name")
        scores["fold"] = fit.set_index("repo_name").fold
        ranking = {}
        for name,cols in VARIANTS.items():
            if name == "all":
                pred,ap = preds[(rounds,depth)],best["pr_auc"]
            else:
                pred,ap = cross(cols,rounds,depth)
            ranking[name] = ap
            scores["oof_"+name] = pred
            final = model.gbt(cols,max_iter=rounds,max_depth=depth).fit(tr)
            scores["score_"+name] = model.scores(final,all_repos).set_index("repo_name").score
            print("teacher feature set",name,ap,flush=True)
        kept = max(ranking,key=ranking.get)
        scores["oof_kept"] = scores["oof_"+kept]
        scores["score_kept"] = scores["score_"+kept]
        scores["teacher_score"] = scores.oof_kept.fillna(scores.score_kept)
        assert scores.teacher_score.notna().all() and scores.oof_kept.notna().sum()==len(fit)
        summary = {"source":"HTTP 404 on TRAIN tune and test samples, >=50 stars","training":len(fit),
                   "gone":int(fit.y.sum()),"scored":len(scores),"grid":grid,"chosen":best,
                   "oof_pr_auc":ranking,"kept":kept,"fold_sizes":fit.fold.value_counts().sort_index().tolist()}
        publish_table_and_summary(scores.reset_index(), out, stats, summary)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
