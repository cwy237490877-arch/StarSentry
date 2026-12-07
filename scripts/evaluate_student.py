"""Compare hourly and month-end detectors against held-out HTTP outcomes.

    python scripts/evaluate_student.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from starsentry.publish import publish_json
from scripts.evaluate_online_takedown import population, sample, metrics, T, R
from starsentry.hourly_model import delay_summary, first_alerts


def by_size(s):
    return {"at_least_50": s[s.split.ne("small")], "small":s[s.split.eq("small")]}


def paired_intervals(s, pred, reference, draws=1000):
    # Resample whole observed components, retaining every repo and its design weight.
    component, ids = pd.factorize(s.component,sort=True)
    y, w = s.gone.to_numpy(bool), s.weight.to_numpy()
    arrays = [w*y, w*pred*y, w*pred, w*reference*y, w*reference]
    sums = np.column_stack([np.bincount(component,weights=v,minlength=len(ids)) for v in arrays])
    rng = np.random.default_rng(7)
    results = []
    for _ in range(draws):
        pos,tp,n,rtp,rn = sums[rng.integers(len(ids),size=len(ids))].sum(axis=0)
        if pos and n and rn:
            results.append((tp/n-rtp/rn, (tp-rtp)/pos))
    ci=np.quantile(results,[.025,.975],axis=0) if results else np.full((2,2),np.nan)
    return {"resamples":draws,"valid":len(results),"precision_ci95":ci[:,0].tolist(),"recall_ci95":ci[:,1].tolist()}


def evaluate(s, targets, delays):
    actual = s.set_index("repo_name")
    rows, comparisons, curves = {},{},{}
    for name,indicator in targets.items():
        pred = indicator.reindex(actual.index,fill_value=False).to_numpy(bool)
        row=metrics(pred,actual.gone,actual.weight)
        row.update(sampled_flagged=int(pred.sum()),median_h=None,within_1h=None)
        if name in delays:
            d=delays[name].reindex(actual.index)[pred]
            assert d.notna().all()
            w=actual.weight[pred]
            row.update(delay_summary(d,w))
            ecdf=pd.DataFrame({"h":d,"w":w}).groupby("h",sort=True).w.sum()
            curves[name]={"hours":ecdf.index.tolist(),"cdf":(ecdf.cumsum()/ecdf.sum()).tolist()}
        rows[name]=row
        if name.startswith("student"):
            ref=targets["fixed_rule"].reindex(actual.index,fill_value=False).to_numpy(bool)
            extra=sorted(actual.index[actual.gone & pred & ~ref])
            missed=sorted(actual.index[actual.gone & ~pred & ref])
            comparisons[name]={**paired_intervals(actual,pred,ref),
                "student_only":{"count":len(extra),"examples":extra[:5]},
                "rule_only":{"count":len(missed),"examples":missed[:5]}}
    return {"population":round(s.weight.sum()),"sampled":len(s),"gone":int(s.gone.sum()),"rows":rows,
            "comparisons":comparisons,"delay_ecdf":curves}


def main():
    path=R/"student_eval.json"
    if path.exists(): raise FileExistsError(path)
    pop=population().merge(pd.read_parquet(T/"split.parquet"),on="repo_name",validate="one_to_one")
    s=sample(pop[pop.in_window & pop.half.eq("EVAL")])
    alerts=pd.read_parquet(T/"online_alerts.parquet").set_index("repo_name")
    modes=json.loads((R/"student.json").read_text())["sets"]
    scores=pd.read_parquet(T/"student_scores.parquet")
    teacher=pd.read_parquet(T/"repo_scores_teacher.parquet").set_index("repo_name")
    baseline=pd.read_parquet(T/"baseline_repo_scores.parquet",columns=["repo_name","n_low_activity"]).set_index("repo_name")
    d=pop.set_index("repo_name")
    targets={"fixed_rule":d.online_alert}
    delays={"fixed_rule":alerts.delay_hours}
    for feature_set,mode,name in [("all","best_f1","student_f1"),("all","matched","student_matched"),
                      ("without_cohesion","best_f1","student_without_cohesion"),("cohesion_only","best_f1","student_cohesion_only")]:
        hit=first_alerts(scores,scores["score_"+feature_set]>=modes[feature_set][mode])
        targets[name]=pd.Series(True,index=hit.index)
        delays[name]=hit.delay_hours
    targets.update(teacher=teacher.teacher_score.ge(.5),batch=d.lockstep_rule,burst_24h=d.all_stars_within_24h,
                   starscout=d.starscout_campaign,low_activity=baseline.n_low_activity.ge(50))
    out={k:evaluate(part,targets,delays) for k,part in by_size(s).items()}
    owners = pop.repo_name.str.partition("/")[0]
    train_owners = set(owners[pop.half.eq("TRAIN")])
    eligible = pop[pop.half.eq("EVAL") & pop.in_window & pop.n_stars.ge(50)]
    independent = eligible[~eligible.repo_name.str.partition("/")[0].isin(train_owners)]
    no_overlap = sample(independent)
    out["owner_overlap_sensitivity"] = evaluate(no_overlap, targets, delays)
    out["owner_overlap_sensitivity"]["excluded_sampled"] = len(by_size(s)["at_least_50"]) - len(no_overlap)
    out["owner_overlap_sensitivity"]["excluded_population"] = len(eligible) - len(independent)
    out["rule_by_half"] = {}
    for half in ("TRAIN","EVAL"):
        sampled = sample(pop[pop.in_window & pop.half.eq(half) & pop.n_stars.ge(50)])
        out["rule_by_half"][half] = metrics(sampled.online_alert, sampled.gone, sampled.weight)
    def teacher_quality(part):
        data=teacher.reindex(part.repo_name)
        return {key:float(average_precision_score(part.gone,data["score_"+key],sample_weight=part.weight))
                for key in ("all","kept")}
    large=by_size(s)["at_least_50"]
    gone_names = pd.Index(large.loc[large.gone, "repo_name"])
    out["ablation_overlap"] = {}
    for key, left, right in [("full_vs_without","student_f1","student_without_cohesion"),
                             ("cohesion_vs_fixed","student_cohesion_only","fixed_rule")]:
        first = targets[left].reindex(gone_names, fill_value=False).to_numpy(bool)
        second = targets[right].reindex(gone_names, fill_value=False).to_numpy(bool)
        out["ablation_overlap"][key] = {"both":int((first & second).sum()),
                                      "left_only":int((first & ~second).sum()),
                                      "right_only":int((~first & second).sum())}
    out["teacher_pr_auc"]={"eval_window":teacher_quality(large),"eval_test":teacher_quality(large[large.split.eq("test")])}
    out["bootstrap_method"]="1,000 draws of EVAL sample split keys with replacement, with original within-split population weights. Paired percentile intervals."
    out["snapshot_runtime"]={}
    tm=pd.read_csv(R/"online_snapshots_timing.csv")
    out["snapshot_runtime"]={"ticks":len(tm),"snapshots":int(tm.candidates.sum()),
      "rule_alerts_reproduced":len(alerts),"median_tick_s":float(tm.seconds.median()),
      "p95_tick_s":float(tm.seconds.quantile(.95)),"total_minutes":float(tm.elapsed_seconds.iloc[-1]/60),
      "load_seconds":float(tm.spark_block_load_seconds.sum())}
    publish_json(path, out)
    for k in by_size(s):
        print(k, json.dumps(out[k]["rows"]),flush=True)


if __name__=="__main__":
    main()
