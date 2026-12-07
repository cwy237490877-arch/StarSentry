"""Train grouped hourly models and publish held-out scores. CPU count is optional.

    python scripts/train_student.py --threads 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from starsentry.publish import publish_table_and_summary
from starsentry import config
from starsentry.hourly_model import operating_points, first_alerts
from starsentry.snapshots import COHESION, BURST, ACCOUNT

SETS = {"all":COHESION+BURST+ACCOUNT, "without_cohesion":BURST+ACCOUNT, "cohesion_only":COHESION}
LOG = {"n_recent","n_cohesive","n_shared_repos","burst_age_h","n_last_1h","n_last_3h","med_gap_s",
       "repo_stars_before_burst_7d","med_age_days","med_repos_7d"}


def predict(x, y, weight, future_x, spec, cols):
    if spec["type"]=="logistic":
        transform = np.array([c in LOG for c in cols])
        x, future_x = x.copy(), future_x.copy()
        x[:,transform] = np.log1p(x[:,transform])
        future_x[:,transform] = np.log1p(future_x[:,transform])
        scale = StandardScaler().fit(x,sample_weight=weight)
        x, future_x = scale.transform(x), scale.transform(future_x)
        model = LogisticRegression(max_iter=400,random_state=7)
    else:
        model = HistGradientBoostingClassifier(max_iter=spec["rounds"],max_depth=spec["depth"],
                 max_leaf_nodes=None,max_bins=64,early_stopping=False,random_state=7)
    model.fit(x,y,sample_weight=weight)
    return model.predict_proba(future_x)[:,1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads",type=int,default=5)
    a = ap.parse_args()
    t, r = Path(config.TABLES), Path(config.DATA)/"results"
    score_out, summary_out = t/"student_scores.parquet",r/"student.json"
    if score_out.exists() or summary_out.exists():
        raise FileExistsError("Student output already exists")
    scores = pd.read_parquet(t/"repo_scores_teacher.parquet",columns=["repo_name","half","component","n_stars","teacher_score"])
    risk = pd.read_parquet(t/"repo_risk.parquet",columns=["repo_name","online_alert"])
    train_repos = scores[scores.half.eq("TRAIN")].merge(risk,on="repo_name",validate="one_to_one")
    known = pd.read_parquet(t/"takedown_uniform.parquet",columns=["repo_name","http_status"])
    known = known[known.http_status.isin([200,301,404,451])]
    labels = train_repos.merge(known,how="left",on="repo_name",validate="one_to_one")
    labels["gone"] = labels.http_status.eq(404)
    checked = labels[labels.http_status.notna()].copy()
    labels = labels[labels.http_status.notna() | labels.n_stars.ge(50)].copy()
    labels["y"] = labels.gone.where(labels.http_status.notna(), labels.teacher_score.ge(0.5))
    cv = GroupKFold(5)
    labels["fold"] = -1
    for fold,(_,vi) in enumerate(cv.split(labels,groups=labels.component)):
        labels.iloc[vi,labels.columns.get_loc("fold")] = fold
    assert labels.groupby("component").fold.nunique().max()==1 and labels.fold.min()==0
    snaps = pd.read_parquet(t/"online_snapshots.parquet")
    train = snaps.merge(labels[["repo_name","fold","y","http_status"]],on="repo_name",validate="many_to_one")
    test = snaps[snaps.repo_name.isin(scores.loc[scores.half.eq("EVAL"),"repo_name"])].copy()
    y = train.y.to_numpy(bool)
    weight = 1/train.groupby("repo_name").repo_name.transform("size").to_numpy()
    folds = train.fold.to_numpy()
    observed = train.http_status.notna().to_numpy()
    grid = [{"type":"logistic"}]+[{"type":"gbt","rounds":it,"depth":d} for it in (60,120) for d in (3,5)]
    summary = {"training_snapshots":len(train),"training_repos":train.repo_name.nunique(),
               "train_observed_repos_with_snapshots":train.loc[observed,"repo_name"].nunique(),
               "eval_snapshots":len(test),"threshold_sample":len(checked),
               "selection":"Five TRAIN component folds; repository-level F1 on observed takedowns only. Each training repo has total weight one.",
               "sets":{}}
    out = test[["repo_name","tick","burst_start"]].copy()
    with threadpool_limits(limits=a.threads):
        for name,cols in SETS.items():
            x = train[cols].to_numpy(np.float32)
            best_f1, best_spec, best_points = -1,None,None
            records = []
            for spec in grid:
                oof = np.full(len(train),np.nan)
                for k in range(5):
                    tr, va = folds!=k, (folds==k) & observed
                    if va.any():
                        oof[va]=predict(x[tr],y[tr],weight[tr],x[va],spec,cols)
                assert np.isfinite(oof[observed]).all()
                peaks = pd.Series(oof[observed],index=train.repo_name[observed]).groupby(level=0).max()
                pts=operating_points(peaks,checked)
                records.append({**spec,**pts})
                print(name,spec,"OOF F1",pts["oof_f1"],flush=True)
                if pts["oof_f1"]>best_f1:
                    best_f1, best_spec, best_points = pts["oof_f1"],spec,pts
            out["score_"+name]=predict(x,y,weight,test[cols].to_numpy(np.float32),best_spec,cols)
            summary["sets"][name]={"features":cols,"cv":records,"selected":best_spec,**best_points}
    out["score"] = out["score_all"]
    # Store each first crossing on its snapshot row, so delays and times are reproducible.
    for name in SETS:
        for mode in (["best_f1","matched"] if name=="all" else ["best_f1"]):
            hit=first_alerts(out,out["score_"+name]>=summary["sets"][name][mode])
            marked=out.repo_name.map(hit.alert_time).eq(out.tick)
            out.loc[marked,"alert_time_"+name+"_"+mode]=out.loc[marked,"tick"]
            out.loc[marked,"delay_hours_"+name+"_"+mode]=(out.loc[marked,"tick"]-out.loc[marked,"burst_start"]).dt.total_seconds()/3600
    publish_table_and_summary(out, score_out, summary_out, summary, compression="zstd")


if __name__=="__main__":
    main()
