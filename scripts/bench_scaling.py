"""Time the heaviest Spark job, the lockstep edge search, with a given number of local cores.

    python scripts/bench_scaling.py --cores 4

One run per call, because the core count is fixed when the Spark session starts. The job is the
same as `run_graph.py --stage edges` (MinHash signatures, LSH buckets, exact Jaccard) on the star
table of the month; the edges are counted, not saved. Results are appended to
results/scaling.json.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import config, graph, spark as sp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", type=int, required=True)
    a = ap.parse_args()
    spark = sp.session(app=f"scaling-{a.cores}", cores=str(a.cores))
    t0 = time.time()
    e, tok = graph.edges(sp.load(spark, "stars"))
    n_edges = e.count()
    seconds = time.time() - t0
    n_accounts = tok.select("actor_id").distinct().count()
    spark.stop()
    row = {"cores": a.cores, "seconds": round(seconds, 1), "edges": n_edges, "accounts_compared": n_accounts,
           "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = f"{config.DATA}/results/scaling.json"
    rows = json.load(open(path)) if os.path.exists(path) else []
    rows.append(row)
    with open(path, "w") as fh:
        json.dump(rows, fh, indent=2)
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
