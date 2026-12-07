"""Test the July detector, unchanged, on a month it has never seen.

Everything about the detector is fixed before this script looks at the new month: the features,
the model type and size and the alert threshold are read from the July results (results/student.json),
the model is fitted on the July TRAIN labels exactly as train_student.py does, and the two fixed-rule
settings are the default one and the one rule_sensitivity.py chose on July TRAIN. Nothing is tuned on
the new month. The primary outcome is precision and recall on new-month repositories with at least
50 stars that were starred mostly during the replay window, StarSentry minus the fixed rule.

Run with STARSENTRY_DATA pointing at the NEW month's data folder; --train-data is the July folder,
which is only read.

    python scripts/new_month_test.py ages     --train-data <july>
    python scripts/new_month_test.py replay   --start 2024-08-08 --end 2024-08-31
    python scripts/new_month_test.py population --month-start 2024-08-01 --replay-start 2024-08-08
    python scripts/new_month_test.py check    --min-stars 50 --threads 4      # asks github.com; can be rerun, resumes
    python scripts/new_month_test.py evaluate --train-data <july> --threads 5

Writes, all under the new month's folder: tables/actor_created.parquet, tables/online_snapshots.parquet,
tables/new_month_population.parquet, tables/takedown_new_month.parquet, results/new_month_test.json.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starsentry import config

T = Path(config.TABLES)
R = Path(config.DATA) / "results"
ANSWERS = [200, 301, 404, 451]


def ages(a):
    """Estimated creation time of every account seen in the new month (anchors come from the July folder)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from starsentry import features
    config.LABELS = f"{a.train_data}/labels/StarScout/data"
    anchors = features.creation_anchors()
    ids = pq.read_table(T / "actor_activity.parquet", columns=["actor_id"]).column(0).to_numpy()
    created = features.estimate_created(ids, anchors).astype("int64")
    path = T / "actor_created.parquet"
    if path.exists():
        raise FileExistsError(path)
    pq.write_table(pa.table({"actor_id": ids, "created_ts": created}), path, compression="zstd")
    print(f"actor_created: {len(ids):,} accounts; ids above the last anchor: {int((ids > anchors.id.max()).sum()):,}")


def replay(a):
    """The loop of replay_snapshots.py for another range of days. Same blocks, same ticks per day."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from starsentry import online, spark as sp
    from starsentry.snapshots import ReplayIndex
    output = T / "online_snapshots.parquet"
    if output.exists():
        raise FileExistsError(output)
    staged = T / "online_snapshots.partial.parquet"
    spark = sp.session(app="starsentry-new-month", cores="6", memory="4g", shuffle=8)
    writer, ticks, rows = None, 0, 0
    try:
        sp.load(spark, "stars").createOrReplaceTempView("stars")
        sp.load(spark, "actor_created").createOrReplaceTempView("actor_created")
        for day in pd.date_range(a.start, a.end, freq="2D"):
            index = ReplayIndex.read(spark, day - pd.Timedelta(days=8), day + pd.Timedelta(days=2))
            for h in range(1, 49):
                tick = day + pd.Timedelta(hours=h)
                f = online.snapshot_tick(spark, tick, index)
                table = pa.Table.from_pandas(f, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(staged, table.schema, compression="zstd")
                writer.write_table(table)
                ticks, rows = ticks + 1, rows + len(f)
            print("through", tick, "ticks", ticks, "snapshots", rows, flush=True)
            del index
    finally:
        if writer is not None:
            writer.close()
        spark.stop()
    staged.rename(output)
    print(f"wrote {output}: {ticks} ticks, {rows:,} snapshots")


def population(a):
    """Every repository with at least 20 stars in the month, and whether most of them fall in the replay window."""
    import duckdb
    path = T / "new_month_population.parquet"
    if path.exists():
        raise FileExistsError(path)
    with duckdb.connect() as db:
        pop = db.execute("""
            SELECT repo_name, count(*) AS n_stars, count(*) FILTER (WHERE created_at >= ?) AS replay,
                   min(created_at) AS first_star
            FROM read_parquet(?) WHERE created_at >= ? GROUP BY repo_name HAVING count(*) >= 20
        """, [pd.Timestamp(a.replay_start), str(T / "stars.parquet"), pd.Timestamp(a.month_start)]).df()
    pop["in_window"] = 2 * pop.replay > pop.n_stars
    pop["size"] = np.where(pop.n_stars >= 50, "at_least_50", "small")
    pop["owner"] = pop.repo_name.str.partition("/")[0]
    pop.to_parquet(path, index=False, compression="zstd")
    print(pop.groupby(["size", "in_window"]).size())


def check(a):
    """Ask github.com whether each in-window repository still exists. Resumes; never asks twice."""
    from scripts.check_takedown import status
    pop = pd.read_parquet(T / "new_month_population.parquet")
    want = pop[pop.in_window & pop.n_stars.ge(a.min_stars)].repo_name.tolist()
    path = T / "takedown_new_month.parquet"
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["repo_name", "http_status", "checked_on"])
    have = set(done.loc[done.http_status.isin(ANSWERS), "repo_name"])
    todo = [r for r in want if r not in have]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(want):,} wanted, {len(have & set(want)):,} already answered, {len(todo):,} to ask", flush=True)
    for start in range(0, len(todo), a.batch):
        part = todo[start:start + a.batch]
        with ThreadPoolExecutor(a.threads) as ex:
            codes = list(ex.map(status, part))
        new = pd.DataFrame({"repo_name": part, "http_status": codes, "checked_on": time.strftime("%Y-%m-%d")})
        done = pd.concat([done[~done.repo_name.isin(part)], new], ignore_index=True)
        done["http_status"] = pd.to_numeric(done.http_status, errors="coerce").astype("Int64")
        done.to_parquet(path, index=False, compression="zstd")
        bad = int((~new.http_status.isin(ANSWERS)).sum())
        print(f"{start + len(part):,}/{len(todo):,} asked; no answer for {bad} in this batch", flush=True)
        if bad > len(part) // 2:
            print("more than half unanswered: waiting 60 s", flush=True)
            time.sleep(60)


def counts(pred, gone):
    pred, gone = np.asarray(pred, bool), np.asarray(gone, bool)
    tp, fp = int((pred & gone).sum()), int((pred & ~gone).sum())
    return {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / int(gone.sum()) if gone.sum() else None,
            "flagged_still_up": fp / int((~gone).sum()) if (~gone).sum() else None,
            "repos": int(len(gone)), "gone": int(gone.sum()), "flagged": tp + fp, "flagged_gone": tp}


def paired(part, a, b, draws=1000):
    """Precision and recall of a minus b; 95% intervals from resampling owners (seed 7)."""
    group, ids = pd.factorize(part.owner, sort=True)
    y = part.gone.to_numpy(bool)
    cols = [y, a & y, a, b & y, b]
    sums = np.column_stack([np.bincount(group, weights=c.astype(float), minlength=len(ids)) for c in cols])
    rng, out = np.random.default_rng(7), []
    for _ in range(draws):
        pos, tp, n, rtp, rn = sums[rng.integers(len(ids), size=len(ids))].sum(axis=0)
        if pos and n and rn:
            out.append((tp / n - rtp / rn, (tp - rtp) / pos))
    ci = np.quantile(out, [.025, .975], axis=0)
    ma, mb = counts(a, y), counts(b, y)
    return {"precision_difference": ma["precision"] - mb["precision"], "recall_difference": ma["recall"] - mb["recall"],
            "precision_ci95": ci[:, 0].tolist(), "recall_ci95": ci[:, 1].tolist(), "resamples": draws, "valid": len(out),
            "gone_found_by_both": int((y & a & b).sum()), "gone_found_only_by_first": int((y & a & ~b).sum()),
            "gone_found_only_by_second": int((y & ~a & b).sum())}


def july_training(july, teacher_set):
    """The training frame of train_student.py: July TRAIN snapshots, labels and weights."""
    t = Path(july) / "tables"
    cols = ["repo_name", "half", "component", "n_stars", "teacher_score"]
    if teacher_set:
        cols += ["oof_" + teacher_set, "score_" + teacher_set]
    scores = pd.read_parquet(t / "repo_scores_teacher.parquet", columns=cols)
    if teacher_set:
        scores["teacher_score"] = scores["oof_" + teacher_set].fillna(scores["score_" + teacher_set])
    known = pd.read_parquet(t / "takedown_uniform.parquet", columns=["repo_name", "http_status"])
    known = known[known.http_status.isin(ANSWERS)]
    labels = scores[scores.half.eq("TRAIN")].merge(known, how="left", on="repo_name", validate="one_to_one")
    labels["gone"] = labels.http_status.eq(404)
    labels = labels[labels.http_status.notna() | labels.n_stars.ge(50)].copy()
    labels["y"] = labels.gone.where(labels.http_status.notna(), labels.teacher_score.ge(0.5)).astype(bool)
    snaps = pd.read_parquet(t / "online_snapshots.parquet")
    train = snaps.merge(labels[["repo_name", "y"]], on="repo_name", validate="many_to_one")
    weight = 1 / train.groupby("repo_name").repo_name.transform("size").to_numpy()
    return train, weight


def evaluate(a):
    from threadpoolctl import threadpool_limits
    from scripts.train_student import SETS, predict
    from starsentry.hourly_model import first_alerts, delay_summary
    path = R / "new_month_test.json"
    if path.exists():
        raise FileExistsError(path)
    july_results = Path(a.train_data) / "results"
    student = json.loads((july_results / "student.json").read_text())["sets"]["all"]
    spec, threshold, cols = student["selected"], student["best_f1"], SETS["all"]
    assert student["features"] == cols
    chosen = json.loads((july_results / "rule_sensitivity.json").read_text())["chosen"]
    rb = json.loads((july_results / "robustness_checks.json").read_text())["A_teacher_feature_sets"]["all"]

    new = pd.read_parquet(T / "online_snapshots.parquet")
    x_new = new[cols].to_numpy(np.float32)
    alerts = {}
    with threadpool_limits(limits=a.threads):
        train, weight = july_training(a.train_data, None)
        score = predict(train[cols].to_numpy(np.float32), train.y.to_numpy(bool), weight, x_new, spec, cols)
        alerts["starsentry"] = first_alerts(new, score >= threshold)
        # The same detector with the teacher that uses every feature (model and threshold as selected in July for it).
        train, weight = july_training(a.train_data, "all")
        score = predict(train[cols].to_numpy(np.float32), train.y.to_numpy(bool), weight, x_new, rb["selected"], cols)
        alerts["starsentry_all_feature_teacher"] = first_alerts(new, score >= rb["threshold"])
    alerts["fixed_rule"] = first_alerts(new, (new.n_recent >= 20) & (new.n_cohesive >= 20) & (new.n_cohesive / new.n_recent >= 0.3))
    col = {0.2: "n_cohesive_20", 0.3: "n_cohesive", 0.4: "n_cohesive_40", 0.5: "n_cohesive_50"}[chosen["share"]]
    alerts["fixed_rule_retuned_on_july_train"] = first_alerts(
        new, (new.n_recent >= 20) & (new[col] >= chosen["min_cohesive"]) & (new[col] / new.n_recent >= chosen["share"]))

    pop = pd.read_parquet(T / "new_month_population.parquet")
    seen = pd.read_parquet(T / "takedown_new_month.parquet")
    seen = seen[seen.http_status.isin(ANSWERS)]
    s = pop[pop.in_window].merge(seen, on="repo_name", how="left", validate="one_to_one")
    out = {"design": __doc__.strip().split("\n\n")[1],
           "detector": {"model": spec, "threshold": threshold, "features": cols,
                        "retuned_rule": {"min_cohesive": chosen["min_cohesive"], "share": chosen["share"]}},
           "snapshots": int(len(new)), "alerts": {k: int(len(v)) for k, v in alerts.items()}, "sizes": {}}
    for size, part in s.groupby("size"):
        unanswered = int(part.http_status.isna().sum())
        part = part[part.http_status.notna()].copy()
        if not len(part):
            out["sizes"][size] = {"in_window_repos": unanswered, "checked": 0}
            continue
        part["gone"] = part.http_status.eq(404)
        names = pd.Index(part.repo_name)
        flag = {k: names.isin(v.index) for k, v in alerts.items()}
        row = {"in_window_repos": int(len(part) + unanswered), "checked": int(len(part)), "not_checked": unanswered,
               "answers_by_date": {str(k): int(v) for k, v in part.checked_on.value_counts().sort_index().items()},
               "rows": {}, "differences": {}}
        for k, f in flag.items():
            m = counts(f, part.gone)
            d = alerts[k].delay_hours.reindex(names)[f]
            m.update(delay_summary(d, np.ones(len(d))))
            row["rows"][k] = m
        for first, second in [("starsentry", "fixed_rule"), ("starsentry", "fixed_rule_retuned_on_july_train"),
                              ("starsentry_all_feature_teacher", "fixed_rule"),
                              ("starsentry_all_feature_teacher", "fixed_rule_retuned_on_july_train")]:
            row["differences"][f"{first}_minus_{second}"] = paired(part, flag[first], flag[second])
        both = alerts["starsentry"].index.intersection(alerts["fixed_rule"].index).intersection(names)
        ticks = (alerts["starsentry"].alert_time.reindex(both) - alerts["fixed_rule"].alert_time.reindex(both)).dt.total_seconds()
        row["common_alerts"] = {"both": int(len(both)), "same_tick": int((ticks == 0).sum()),
                                "starsentry_earlier": int((ticks < 0).sum()), "starsentry_later": int((ticks > 0).sum())}
        out["sizes"][size] = row
    R.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf8")
    for size, row in out["sizes"].items():
        if "rows" in row:
            print(size, json.dumps({k: {m: v[m] for m in ("precision", "recall", "flagged")} for k, v in row["rows"].items()}))
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("ages"); p.add_argument("--train-data", required=True)
    p = sub.add_parser("replay"); p.add_argument("--start", required=True); p.add_argument("--end", required=True)
    p = sub.add_parser("population"); p.add_argument("--month-start", required=True); p.add_argument("--replay-start", required=True)
    p = sub.add_parser("check"); p.add_argument("--min-stars", type=int, default=50); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=200); p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("evaluate"); p.add_argument("--train-data", required=True); p.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    {"ages": ages, "replay": replay, "population": population, "check": check, "evaluate": evaluate}[a.stage](a)


if __name__ == "__main__":
    main()
