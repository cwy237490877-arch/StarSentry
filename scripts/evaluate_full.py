"""Every result of evaluate_student.py again, on all evaluation repositories instead of a sample.

    python scripts/evaluate_full.py --threads 5

evaluate_student.py scores each detector on the uniform sample of checked repositories and weights
the sample to the population. After check_full_eval.py, every repository in the evaluation set
(EVAL half, starred mostly during replay) has an answer from GitHub, so the same quantities can be
counted directly: each repository has weight one and no estimate is involved.

The output, results/student_eval_full.json, has the layout of results/student_eval.json, plus
"label_sources": the four label variants of compare_label_sources.py scored on the same census.
Reads tables only; sends no request; writes that one file.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_full_eval import known
from scripts.compare_label_sources import VARIANTS, label_frame
from scripts.evaluate_online_takedown import population, metrics, T, R
from scripts.evaluate_student import by_size, evaluate, paired_intervals
from scripts.train_student import SETS, predict
from starsentry.hourly_model import delay_summary, first_alerts, operating_points


def census(pop):
    """All in-window EVAL repositories with their GitHub answer; weight one each."""
    s = pop[pop.in_window & pop.half.eq("EVAL")].copy()
    have = known()
    s["http_status"] = s.repo_name.map(lambda r: have.get(r, (None,))[0])
    s["checked_on"] = s.repo_name.map(lambda r: have.get(r, (None, None))[1])
    missing = int(s.http_status.isna().sum())
    if missing:
        raise SystemExit(f"{missing} evaluation repositories have no answer yet; run check_full_eval.py first")
    s["gone"] = s.http_status.eq(404)
    s["weight"] = 1.0
    return s


def label_variants(s, threads):
    """Retrain the detector with each source of TRAIN labels and count its alerts on the census."""
    scores = pd.read_parquet(T / "repo_scores_teacher.parquet",
                             columns=["repo_name", "half", "component", "n_stars", "teacher_score"])
    risk = pd.read_parquet(T / "repo_risk.parquet", columns=["repo_name", "online_alert", "starscout_campaign"])
    risk["starscout_campaign"] = risk.starscout_campaign.fillna(False).astype(bool)
    base = scores[scores.half.eq("TRAIN")].merge(risk, on="repo_name", validate="one_to_one")
    checks = pd.read_parquet(T / "takedown_uniform.parquet", columns=["repo_name", "http_status"])
    checks = checks[checks.http_status.isin([200, 301, 404, 451])]
    base = base.merge(checks, how="left", on="repo_name", validate="one_to_one")
    base["gone"] = base.http_status.eq(404)
    checked = base[base.http_status.notna()].copy()
    snaps = pd.read_parquet(T / "online_snapshots.parquet")
    test = snaps[snaps.repo_name.isin(scores.loc[scores.half.eq("EVAL"), "repo_name"])].copy()
    cols = SETS["all"]
    x_test = test[cols].to_numpy(np.float32)
    grid = [{"type": "logistic"}] + [{"type": "gbt", "rounds": it, "depth": d} for it in (60, 120) for d in (3, 5)]
    parts = by_size(s)
    out, alerts = {"variants": {}, "difference_from_teacher": {}}, {}
    with threadpool_limits(limits=threads):
        for variant in VARIANTS:
            labels = label_frame(variant, base)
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
            alerts[variant] = hit
            by_repo = train.drop_duplicates("repo_name")
            filled = by_repo[by_repo.http_status.isna()]
            row = {"training_repos": int(len(by_repo)), "repos_with_filled_label": int(len(filled)),
                   "filled_labels_positive": int(filled.y.sum()), "selected": best_spec,
                   "threshold": best_points["best_f1"], "eval_alerts": int(len(hit)), "eval": {}}
            for size, part in parts.items():
                actual = part.set_index("repo_name")
                pred = actual.index.isin(hit.index)
                m = metrics(pred, actual.gone, actual.weight)
                m.update(repos=int(len(actual)), gone=int(actual.gone.sum()), flagged=int(pred.sum()),
                         flagged_gone=int((pred & actual.gone.to_numpy(bool)).sum()),
                         **delay_summary(hit.delay_hours.reindex(actual.index)[pred], actual.weight[pred]))
                row["eval"][size] = m
            out["variants"][variant] = row
            print(variant, json.dumps(row["eval"]), flush=True)
    for variant in VARIANTS[1:]:
        out["difference_from_teacher"][variant] = {}
        for size, part in parts.items():
            actual = part.set_index("repo_name")
            pred = actual.index.isin(alerts[variant].index)
            ref = actual.index.isin(alerts["teacher"].index)
            gone = actual.gone.to_numpy(bool)
            out["difference_from_teacher"][variant][size] = {
                **paired_intervals(actual, pred, ref),
                "gone_found_by_both": int((gone & pred & ref).sum()),
                "gone_found_only_by_this": int((gone & pred & ~ref).sum()),
                "gone_found_only_by_teacher": int((gone & ~pred & ref).sum())}
    return out, alerts["teacher"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    path = R / "student_eval_full.json"
    if path.exists():
        raise FileExistsError(path)

    pop = population().merge(pd.read_parquet(T / "split.parquet"), on="repo_name", validate="one_to_one")
    s = census(pop)
    alerts = pd.read_parquet(T / "online_alerts.parquet").set_index("repo_name")
    modes = json.loads((R / "student.json").read_text())["sets"]
    scores = pd.read_parquet(T / "student_scores.parquet")
    teacher = pd.read_parquet(T / "repo_scores_teacher.parquet").set_index("repo_name")
    baseline = pd.read_parquet(T / "baseline_repo_scores.parquet", columns=["repo_name", "n_low_activity"]).set_index("repo_name")
    d = pop.set_index("repo_name")
    targets = {"fixed_rule": d.online_alert}
    delays = {"fixed_rule": alerts.delay_hours}
    for feature_set, mode, name in [("all", "best_f1", "student_f1"), ("all", "matched", "student_matched"),
                                    ("without_cohesion", "best_f1", "student_without_cohesion"),
                                    ("cohesion_only", "best_f1", "student_cohesion_only")]:
        hit = first_alerts(scores, scores["score_" + feature_set] >= modes[feature_set][mode])
        targets[name] = pd.Series(True, index=hit.index)
        delays[name] = hit.delay_hours
    targets.update(teacher=teacher.teacher_score.ge(.5), batch=d.lockstep_rule, burst_24h=d.all_stars_within_24h,
                   starscout=d.starscout_campaign, low_activity=baseline.n_low_activity.ge(50))

    out = {"basis": "census: every in-window EVAL repository, weight one each; no sampling weights",
           "answers_by_date": {str(k): int(v) for k, v in s.checked_on.value_counts().sort_index().items()}}
    out.update({k: evaluate(part, targets, delays) for k, part in by_size(s).items()})
    for k in by_size(s):
        for name, row in out[k]["rows"].items():
            row["flagged"] = row.pop("sampled_flagged")

    large = by_size(s)["at_least_50"]
    owners = pop.repo_name.str.partition("/")[0]
    train_owners = set(owners[pop.half.eq("TRAIN")])
    independent = large[~large.repo_name.str.partition("/")[0].isin(train_owners)]
    out["owner_overlap_sensitivity"] = evaluate(independent, targets, delays)
    out["owner_overlap_sensitivity"]["excluded"] = int(len(large) - len(independent))
    out["rule_on_eval_census"] = metrics(large.online_alert, large.gone, large.weight)

    def teacher_quality(part):
        data = teacher.reindex(part.repo_name)
        return {key: float(average_precision_score(part.gone, data["score_" + key])) for key in ("all", "kept")}
    out["teacher_pr_auc"] = {"eval_window": teacher_quality(large), "eval_test": teacher_quality(large[large.split.eq("test")])}

    gone_names = pd.Index(large.loc[large.gone, "repo_name"])
    out["ablation_overlap"] = {}
    for key, left, right in [("full_vs_without", "student_f1", "student_without_cohesion"),
                             ("cohesion_vs_fixed", "student_cohesion_only", "fixed_rule")]:
        first = targets[left].reindex(gone_names, fill_value=False).to_numpy(bool)
        second = targets[right].reindex(gone_names, fill_value=False).to_numpy(bool)
        out["ablation_overlap"][key] = {"both": int((first & second).sum()), "left_only": int((first & ~second).sum()),
                                        "right_only": int((~first & second).sum())}
    out["bootstrap_method"] = "1,000 draws of EVAL split groups with replacement over the census. Paired percentile intervals."

    out["label_sources"], teacher_alerts = label_variants(s, a.threads)
    same = set(teacher_alerts.index) == set(targets["student_f1"].index)
    out["label_sources"]["teacher_variant_equals_report_detector"] = bool(same)

    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    for k in by_size(s):
        print(k, json.dumps({n: {m: r[m] for m in ("precision", "recall", "flagged_still_up", "median_h")} for n, r in out[k]["rows"].items()}), flush=True)
    print("teacher-label variant gives the report's alerts:", same)
    print("wrote", path)


if __name__ == "__main__":
    main()
