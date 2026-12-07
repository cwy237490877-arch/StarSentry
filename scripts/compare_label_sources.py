"""Which labels should fill in for TRAIN repositories that were never checked?

Retrains the full StarSentry detector four times. Only the labels of TRAIN repositories change;
snapshots, features, folds, model grid, threshold choice and the EVAL scoring are those of
train_student.py and evaluate_student.py.

    teacher          checked outcome where there is one; teacher label otherwise   (the report's detector)
    starscout_fill   checked outcome where there is one; StarScout flag otherwise
    checks_only      checked outcome only; unchecked repositories are left out
    starscout_all    StarScout flag for every repository, checks not used as labels

Reads tables only. Writes one new file, results/label_source_comparison.json.

    python scripts/compare_label_sources.py --threads 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluate_online_takedown import population, sample, metrics, T, R
from scripts.evaluate_student import by_size, paired_intervals
from scripts.train_student import SETS, predict
from starsentry.hourly_model import delay_summary, first_alerts, operating_points

VARIANTS = ["teacher", "starscout_fill", "checks_only", "starscout_all"]
REPORTED = {"precision": 0.915, "recall": 0.946}       # StarSentry, at least 50 stars, Table 5


def label_frame(variant, base):
    """Repositories used for training under one variant, with their label y."""
    checked = base.http_status.notna()
    large = base.n_stars.ge(50)
    if variant == "checks_only":
        out = base[checked].copy()
        out["y"] = out.gone
        return out
    out = base[checked | large].copy()
    seen = out.http_status.notna()
    if variant == "teacher":
        out["y"] = out.gone.where(seen, out.teacher_score.ge(0.5))
    elif variant == "starscout_fill":
        out["y"] = out.gone.where(seen, out.starscout_campaign)
    else:
        out["y"] = out.starscout_campaign
    out["y"] = out.y.astype(bool)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    path = R / "label_source_comparison.json"
    if path.exists():
        raise FileExistsError(path)

    scores = pd.read_parquet(T / "repo_scores_teacher.parquet",
                             columns=["repo_name", "half", "component", "n_stars", "teacher_score"])
    risk = pd.read_parquet(T / "repo_risk.parquet", columns=["repo_name", "online_alert", "starscout_campaign"])
    risk["starscout_campaign"] = risk.starscout_campaign.fillna(False).astype(bool)
    base = scores[scores.half.eq("TRAIN")].merge(risk, on="repo_name", validate="one_to_one")
    known = pd.read_parquet(T / "takedown_uniform.parquet", columns=["repo_name", "http_status"])
    known = known[known.http_status.isin([200, 301, 404, 451])]
    base = base.merge(known, how="left", on="repo_name", validate="one_to_one")
    base["gone"] = base.http_status.eq(404)
    checked = base[base.http_status.notna()].copy()       # thresholds are always chosen on real outcomes

    snaps = pd.read_parquet(T / "online_snapshots.parquet")
    test = snaps[snaps.repo_name.isin(scores.loc[scores.half.eq("EVAL"), "repo_name"])].copy()
    cols = SETS["all"]
    x_test = test[cols].to_numpy(np.float32)
    grid = [{"type": "logistic"}] + [{"type": "gbt", "rounds": it, "depth": d} for it in (60, 120) for d in (3, 5)]

    pop = population().merge(pd.read_parquet(T / "split.parquet"), on="repo_name", validate="one_to_one")
    s = sample(pop[pop.in_window & pop.half.eq("EVAL")])
    parts = by_size(s)

    out = {"design": __doc__.strip().split("\n\n")[1], "variants": {}}
    alerts = {}
    with threadpool_limits(limits=a.threads):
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
                print(variant, spec, "OOF F1", round(pts["oof_f1"], 4), flush=True)
                if pts["oof_f1"] > best_f1:
                    best_f1, best_spec, best_points = pts["oof_f1"], spec, pts
            score = predict(x, y, weight, x_test, best_spec, cols)
            hit = first_alerts(test, score >= best_points["best_f1"])
            alerts[variant] = hit
            by_repo = train.drop_duplicates("repo_name")
            filled = by_repo[by_repo.http_status.isna()]
            row = {"training_repos": int(len(by_repo)), "training_snapshots": int(len(train)),
                   "repos_with_checked_outcome": int(by_repo.http_status.notna().sum()),
                   "repos_with_filled_label": int(len(filled)),
                   "filled_labels_positive": int(filled.y.sum()),
                   "all_labels_positive": int(by_repo.y.sum()),
                   "selected": best_spec, "threshold": best_points["best_f1"], "oof_f1": best_points["oof_f1"],
                   "eval_alerts": int(len(hit)), "eval": {}}
            for size, part in parts.items():
                actual = part.set_index("repo_name")
                pred = actual.index.isin(hit.index)
                m = metrics(pred, actual.gone, actual.weight)
                d = hit.delay_hours.reindex(actual.index)[pred]
                m.update(sampled=int(len(actual)), sampled_gone=int(actual.gone.sum()), sampled_flagged=int(pred.sum()),
                         **delay_summary(d, actual.weight[pred]))
                row["eval"][size] = m
            out["variants"][variant] = row
            print(variant, json.dumps(row["eval"]), flush=True)

    # How the other variants differ from the report's detector, on the same EVAL sample.
    out["difference_from_teacher"] = {}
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

    # Agreement of the two fill-in labels with real outcomes, where both exist (checked TRAIN, >= 50 stars).
    big = checked[checked.n_stars.ge(50)]
    out["fill_label_quality_on_checked_train"] = {
        "repos": int(len(big)), "gone": int(big.gone.sum()),
        "note": "teacher_score here may include in-sample scores; read it as an upper bound for the teacher",
        "teacher": metrics(big.teacher_score.ge(0.5), big.gone, np.ones(len(big))),
        "starscout": metrics(big.starscout_campaign, big.gone, np.ones(len(big)))}

    got = out["variants"]["teacher"]["eval"]["at_least_50"]
    out["reproduces_report"] = bool(abs(got["precision"] - REPORTED["precision"]) < 0.0015
                                    and abs(got["recall"] - REPORTED["recall"]) < 0.0015)
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    print("teacher variant reproduces the report:", out["reproduces_report"], got["precision"], got["recall"])
    print("wrote", path)


if __name__ == "__main__":
    main()
