"""Repository-level decisions and TRAIN-only operating points for hourly scores."""
import numpy as np
import pandas as pd


def first_alerts(snapshots, passed):
    hits = snapshots.loc[np.asarray(passed),["repo_name","tick","burst_start"]]
    hits = hits.sort_values(["tick","repo_name"]).drop_duplicates("repo_name").copy()
    hits["delay_hours"] = (hits.tick-hits.burst_start).dt.total_seconds()/3600
    return hits.rename(columns={"tick":"alert_time"}).set_index("repo_name")


def operating_points(peaks, sampled):
    """Optimize over realizable, tied repo-level scores. Never-seen repos stay negative."""
    y = sampled.set_index("repo_name").gone
    scores = peaks.reindex(y.index)
    ranked = pd.DataFrame({"score":scores,"gone":y}).dropna().groupby("score").gone.agg(["sum","size"])
    ranked = ranked.sort_index(ascending=False)
    tp, flagged = ranked["sum"].cumsum(), ranked["size"].cumsum()
    far = (flagged-tp)/(~y).sum()
    f1 = 2*tp/(flagged+y.sum())
    target = sampled.loc[~sampled.gone,"online_alert"].mean()
    # Include the all-negative operating point; resolve ties toward higher recall.
    none = np.nextafter(1.,2.)
    curve = pd.DataFrame({"f1":f1,"far":far,"recall":tp/y.sum()})
    curve.loc[none] = [0.,0.,0.]
    curve["distance"] = abs(curve.far-target)
    best = curve.sort_values(["f1","recall"],ascending=False).iloc[0]
    equal = curve.sort_values(["distance","recall"],ascending=[True,False]).iloc[0]
    return {"best_f1":float(best.name),"matched":float(equal.name),"oof_f1":float(best.f1),
            "train_rule_far":float(target),"train_matched_far":float(equal.far)}


def delay_summary(values, weights):
    values, weights = np.asarray(values,float), np.asarray(weights,float)
    if not len(values):
        return {"median_h":None,"within_1h":None}
    order = np.argsort(values)
    median = values[order][np.searchsorted(np.cumsum(weights[order]), weights.sum()/2)]
    return {"median_h":float(median),"within_1h":float(np.average(values<=1,weights=weights))}
