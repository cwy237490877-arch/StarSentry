"""Build the repo feature table for the supervised model.

    python scripts/build_features.py --min-stars 20

Writes tables/actor_created.parquet (estimated creation time per account id) and
tables/repo_features.parquet (one row per repo with at least --min-stars stars in the month).
Needs the star, activity and repo-day tables and the graph features (scripts/run_graph.py).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from starsentry import config, features, spark as sp  # noqa: E402


def account_ages():
    anchors = features.creation_anchors()
    # Check on held-out anchors: fit on every second one, predict the others.
    fit, held = anchors.iloc[::2], anchors.iloc[1::2]
    err = np.abs(features.estimate_created(held.id, fit) - held.created) / 86400
    out_of_order = int((np.diff(anchors.created) < 0).sum())
    print(f"creation anchors: {len(anchors):,} accounts, ids {anchors.id.min():,} .. {anchors.id.max():,}; "
          f"pairs out of order: {out_of_order}; held-out error in days: median {np.median(err):.2f}, "
          f"99th percentile {np.quantile(err, 0.99):.2f}, max {err.max():.1f}", flush=True)
    ids = pq.read_table(f"{config.TABLES}/actor_activity.parquet", columns=["actor_id"]).column(0).to_numpy()
    created = features.estimate_created(ids, anchors).astype("int64")
    path = f"{config.TABLES}/actor_created.parquet"
    pq.write_table(pa.table({"actor_id": ids, "created_ts": created}), path, compression="zstd")
    beyond = int((ids > anchors.id.max()).sum())
    print(f"actor_created: {len(ids):,} accounts -> {path}; ids above the last anchor: {beyond}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-stars", type=int, default=20)
    a = ap.parse_args()
    account_ages()

    t0 = time.time()
    spark = sp.session()
    f = features.repo_features(spark, sp.load(spark, "stars"), sp.load(spark, "actor_activity"),
                               sp.load(spark, "actor_created"), sp.load(spark, "repo_day"), a.min_stars).toPandas()
    groups = features.top_group(spark, sp.load(spark, "stars"), sp.load(spark, "lockstep_accounts")).toPandas()
    spark.stop()
    graph = pd.read_parquet(f"{config.TABLES}/repo_graph_features.parquet")
    out = features.add_graph(f, graph, groups)
    path = f"{config.TABLES}/repo_features.parquet"
    out.to_parquet(path, index=False, compression="zstd")
    print(f"repo_features: {len(out):,} repos, {len(features.ALL)} features -> {path} ({time.time()-t0:.0f}s)")
    same = (out.n_stars == graph.set_index("repo_name").n_stars.reindex(out.repo_name).to_numpy()).mean()
    print(f"n_stars agrees with the graph table for {same:.4%} of the repos")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(out[features.ALL].describe(percentiles=[0.5]).T[["mean", "min", "50%", "max"]].round(3))


if __name__ == "__main__":
    main()
