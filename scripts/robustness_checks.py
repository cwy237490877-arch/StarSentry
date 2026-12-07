"""Three checks asked for in review. Reads tables only; sends no request; writes one new file.

    python scripts/robustness_checks.py --threads 5
    python scripts/robustness_checks.py --skip-teacher      # parts B and C only (a few minutes)

A  Teacher feature set. The report's teacher keeps the feature set with the highest out-of-fold
   average precision in TRAIN ("no_burst"). train_teacher.py also saved the scores of the other
   feature sets. Here the detector is retrained with the labels of each of them, most importantly
   "all" (every feature, nothing selected), and counted on the full evaluation set. Everything
   else is as in compare_label_sources.py, variant "teacher".

B  Fixed rule, default and retuned cut-offs, counted on the full evaluation set (rule_sensitivity.py
   used the earlier sample of checks), with paired differences against the StarSentry detector.

C  Delay on the repositories that both the fixed rule and StarSentry alerted on: the difference in
   hourly ticks, the delay of each, and the share of the month's stars that had arrived by the alert.

Output: results/robustness_checks.json
"""
import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_online_takedown import population, metrics, T, R
from scripts.evaluate_student import by_size, paired_intervals
from scripts.evaluate_full import census
from scripts.train_student import SETS, predict
from starsentry.hourly_model import delay_summary, first_alerts, operating_points

TEACHER_SETS = ["no_burst", "all", "burst_activity", "no_graph"]   # no_burst is the report's teacher


def count(part, pred):
    """Metrics of one set of alerts on one part of the census (every repository has weight one)."""
    actual = part.set_index("repo_name")
    hit = actual.index.isin(pred)
    m = metrics(hit, actual.gone, actual.weight)
    m.update(repos=int(len(actual)), gone=int(actual.gone.sum()), flagged=int(hit.sum()),
             flagged_gone=int((hit & actual.gone.to_numpy(bool)).sum()))
    return m


def paired(part, pred, ref):
    """Precision and recall of `pred` minus `ref`, with 95% intervals over EVAL split groups."""
    actual = part.set_index("repo_name")
    a, b = actual.index.isin(pred), actual.index.isin(ref)
    ma, mb = metrics(a, actual.gone, actual.weight), metrics(b, actual.gone, actual.weight)
    gone = actual.gone.to_numpy(bool)
    return {"precision_difference": ma["precision"] - mb["precision"], "recall_difference": ma["recall"] - mb["recall"],
            **paired_intervals(actual, a, b),
            "gone_found_by_both": int((gone & a & b).sum()), "gone_found_only_by_first": int((gone & a & ~b).sum()),
            "gone_found_only_by_second": int((gone & ~a & b).sum())}


def teacher_feature_sets(parts, rule_alerts, report_alerts, threads):
    cols_t = ["repo_name", "half", "component", "n_stars"] + [f"{k}_{n}" for n in TEACHER_SETS for k in ("oof", "score")]
    scores = pd.read_parquet(T / "repo_scores_teacher.parquet", columns=cols_t)
    base = scores[scores.half.eq("TRAIN")].copy()
    checks = pd.read_parquet(T / "takedown_uniform.parquet", columns=["repo_name", "http_status"])
    checks = checks[checks.http_status.isin([200, 301, 404, 451])]
    base = base.merge(checks, how="left", on="repo_name", validate="one_to_one")
    base["gone"] = base.http_status.eq(404)
    risk = pd.read_parquet(T / "repo_risk.parquet", columns=["repo_name", "online_alert"])
    base = base.merge(risk, on="repo_name", validate="one_to_one")       # operating_points needs online_alert
    checked = base[base.http_status.notna()].copy()
    snaps = pd.read_parquet(T / "online_snapshots.parquet")
    test = snaps[snaps.repo_name.isin(scores.loc[scores.half.eq("EVAL"), "repo_name"])].copy()
    cols = SETS["all"]
    x_test = test[cols].to_numpy(np.float32)
    grid = [{"type": "logistic"}] + [{"type": "gbt", "rounds": it, "depth": d} for it in (60, 120) for d in (3, 5)]
    out = {}
    with threadpool_limits(limits=threads):
        for name in TEACHER_SETS:
            teacher_score = base["oof_" + name].fillna(base["score_" + name])
            labels = base[base.http_status.notna() | base.n_stars.ge(50)].copy()
            seen = labels.http_status.notna()
            labels["y"] = labels.gone.where(seen, teacher_score.reindex(labels.index).ge(0.5)).astype(bool)
            labels["fold"] = -1
            for fold, (_, vi) in enumerate(GroupKFold(5).split(labels, groups=labels.component)):
                labels.iloc[vi, labels.columns.get_loc("fold")] = fold
            train = snaps.merge(labels[["repo_name", "fold", "y", "http_status"]], on="repo_name", validate="many_to_one")
            y = train.y.to_numpy(bool)
            weight = 1 / train.groupby("repo_name").repo_name.transform("size").to_numpy()
            folds = train.fold.to_numpy()
            observed = train.http_status.notna().to_numpy()
            x = train[cols].to_numpy(np.float32)
            best_f1, best_spec, best_points = -1, None, None
            for spec in grid:
                oof = np.full(len(train), np.nan)
                for k in range(5):
                    tr, va = folds != k, (folds == k) & observed
                    if va.any() and len(np.unique(y[tr])) == 2:
                        oof[va] = predict(x[tr], y[tr], weight[tr], x[va], spec, cols)
                if not np.isfinite(oof[observed]).all():
                    continue
                peaks = pd.Series(oof[observed], index=train.repo_name[observed]).groupby(level=0).max()
                pts = operating_points(peaks, checked)
                if pts["oof_f1"] > best_f1:
                    best_f1, best_spec, best_points = pts["oof_f1"], spec, pts
            hit = first_alerts(test, predict(x, y, weight, x_test, best_spec, cols) >= best_points["best_f1"])
            by_repo = train.drop_duplicates("repo_name")
            filled = by_repo[by_repo.http_status.isna()]
            big = checked[checked.n_stars.ge(50)]
            row = {"training_repos": int(len(by_repo)), "repos_with_filled_label": int(len(filled)),
                   "filled_labels_positive": int(filled.y.sum()), "selected": best_spec,
                   "threshold": best_points["best_f1"], "oof_f1": best_points["oof_f1"], "eval_alerts": int(len(hit)),
                   "teacher_out_of_fold_on_checked_train": metrics(big["oof_" + name].ge(0.5), big.gone, np.ones(len(big))),
                   "eval": {}, "against_fixed_rule": {}, "against_report_detector": {}}
            for size, part in parts.items():
                row["eval"][size] = count(part, hit.index)
                row["against_fixed_rule"][size] = paired(part, hit.index, rule_alerts)
                row["against_report_detector"][size] = paired(part, hit.index, report_alerts)
            out[name] = row
            print("teacher feature set", name, json.dumps(row["eval"]), flush=True)
    return out


def rule_cutoffs(parts, report_alerts):
    f = pd.read_parquet(T / "online_snapshots.parquet", columns=[
        "repo_name", "tick", "burst_start", "n_recent", "n_cohesive", "n_cohesive_20", "n_cohesive_40", "n_cohesive_50"])
    chosen = json.loads((R / "rule_sensitivity.json").read_text())["chosen"]
    column = {0.2: "n_cohesive_20", 0.3: "n_cohesive", 0.4: "n_cohesive_40", 0.5: "n_cohesive_50"}
    out = {"retuned_setting": {"min_cohesive": chosen["min_cohesive"], "share": chosen["share"]}, "settings": {}}
    for label, minimum, share in [("default_20_accounts_30_percent", 20, 0.3),
                                  ("retuned_on_train", chosen["min_cohesive"], chosen["share"])]:
        col = column[share]
        hits = first_alerts(f, (f.n_recent >= 20) & (f[col] >= minimum) & (f[col] / f.n_recent >= share))
        row = {"eval": {}, "starsentry_minus_this_rule": {}}
        for size, part in parts.items():
            m = count(part, hits.index)
            d = hits.delay_hours.reindex(part.repo_name).dropna()
            m.update(delay_summary(d, np.ones(len(d))))
            row["eval"][size] = m
            row["starsentry_minus_this_rule"][size] = paired(part, report_alerts, hits.index)
        out["settings"][label] = row
    return out


def delays_on_common_alerts(parts, rule, detector):
    """rule, detector: frames indexed by repo_name with alert_time, burst_start, delay_hours."""
    def naive(frame):       # the two tables may differ in time-zone awareness
        frame = frame.copy()
        frame["alert_time"] = pd.to_datetime(frame.alert_time, utc=True).dt.tz_localize(None)
        return frame
    rule, detector = naive(rule), naive(detector)
    alerted = pd.Index(rule.index).union(detector.index)
    with duckdb.connect() as db:
        frames = []
        for name, table in (("rule", rule), ("detector", detector)):
            t = table.reset_index()[["repo_name", "alert_time"]]
            db.register("alerts_" + name, t)
            frames.append(db.execute(f"""
                SELECT a.repo_name, count(*) AS july, count(*) FILTER (WHERE s.created_at < a.alert_time) AS arrived
                FROM alerts_{name} a JOIN read_parquet(?) s USING (repo_name) GROUP BY a.repo_name
            """, [str(T / "stars.parquet")]).df().set_index("repo_name").add_suffix("_" + name))
    arrived = pd.concat(frames, axis=1)
    out = {}
    for size, part in parts.items():
        names = pd.Index(part.repo_name)
        r, d = rule.reindex(names).dropna(subset=["alert_time"]), detector.reindex(names).dropna(subset=["alert_time"])
        both = r.index.intersection(d.index)
        ticks = (d.alert_time.reindex(both) - r.alert_time.reindex(both)).dt.total_seconds() / 3600
        row = {"rule_alerts": int(len(r)), "detector_alerts": int(len(d)), "both": int(len(both)),
               "rule_only": int(len(r.index.difference(d.index))), "detector_only": int(len(d.index.difference(r.index))),
               "on_both": {
                   "same_tick": int((ticks == 0).sum()), "detector_earlier": int((ticks < 0).sum()),
                   "detector_later": int((ticks > 0).sum()),
                   "tick_difference_hours_quantiles": {q: float(ticks.quantile(float(q))) for q in ("0.05", "0.25", "0.5", "0.75", "0.95")} if len(ticks) else None,
                   "rule_delay": delay_summary(r.delay_hours.reindex(both), np.ones(len(both))),
                   "detector_delay": delay_summary(d.delay_hours.reindex(both), np.ones(len(both)))},
               "on_own_alerts": {"rule_delay": delay_summary(r.delay_hours, np.ones(len(r))),
                                 "detector_delay": delay_summary(d.delay_hours, np.ones(len(d)))},
               "stars_arrived_by_alert": {}}
        for name, idx in (("rule", r.index), ("detector", d.index)):
            a = arrived.reindex(idx)
            share = (a["arrived_" + name] / a["july_" + name]).dropna()
            row["stars_arrived_by_alert"][name] = {
                "repos": int(len(share)), "median_share": float(share.median()) if len(share) else None,
                "share_of_repos_with_at_least_90_percent_arrived": float((share >= 0.9).mean()) if len(share) else None,
                "share_of_repos_with_under_50_percent_arrived": float((share < 0.5).mean()) if len(share) else None}
        out[size] = row
    out["alerted_repos_looked_up"] = int(len(alerted))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--skip-teacher", action="store_true", help="skip part A, which retrains the detector four times")
    a = ap.parse_args()
    path = R / "robustness_checks.json"
    if path.exists():
        raise FileExistsError(path)

    pop = population().merge(pd.read_parquet(T / "split.parquet"), on="repo_name", validate="one_to_one")
    parts = by_size(census(pop))
    rule = pd.read_parquet(T / "online_alerts.parquet").drop_duplicates("repo_name").set_index("repo_name")
    threshold = json.loads((R / "student.json").read_text())["sets"]["all"]["best_f1"]
    scores = pd.read_parquet(T / "student_scores.parquet", columns=["repo_name", "tick", "burst_start", "score_all"])
    detector = first_alerts(scores, scores.score_all >= threshold)

    out = {"basis": "census: every in-window EVAL repository, weight one each",
           "reference": {size: {"fixed_rule": count(part, rule.index), "starsentry": count(part, detector.index)}
                         for size, part in parts.items()}}
    out["B_rule_cutoffs_on_census"] = rule_cutoffs(parts, detector.index)
    out["C_delay_on_common_alerts"] = delays_on_common_alerts(parts, rule, detector)
    if not a.skip_teacher:
        out["A_teacher_feature_sets"] = teacher_feature_sets(parts, rule.index, detector.index, a.threads)
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(out["reference"]))
    print("wrote", path)


if __name__ == "__main__":
    main()
