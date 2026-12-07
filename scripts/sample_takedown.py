"""Is the repo still on GitHub? A uniform random sample, independent of every detector.

    python scripts/sample_takedown.py --split test --n 2000

The population is every repo with at least 50 stars in the month, split by the day of its first
star like the rest of the evaluation (tune: before 2024-07-16, test: from that day on). A third
part, `small`, is the repos with 20 to 49 stars, below the floor of StarScout and of the batch rule.
The sample is drawn without looking at any score or label, so rates measured on it hold for the
whole part.

Results are appended to tables/takedown_uniform.parquet (repo_name, split, http_status,
checked_on). Repos already in that file are not requested again.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.check_takedown import status  # noqa: E402
from scripts.run_graph import SPLIT_DAY  # noqa: E402
from starsentry import config  # noqa: E402

PATH = f"{config.TABLES}/takedown_uniform.parquet"
MIN_SCORED = 20  # the feature table's floor


def population():
    f = pd.read_parquet(f"{config.TABLES}/repo_graph_features.parquet", columns=["repo_name", "n_stars", "first_star"])
    f = f[f.n_stars >= MIN_SCORED].copy()
    f["split"] = (f.first_star.dt.strftime("%Y-%m-%d") < SPLIT_DAY).map({True: "tune", False: "test"})
    f.loc[f.n_stars < config.MIN_FAKE_STARS, "split"] = "small"
    return f[["repo_name", "split"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["tune", "test", "small"], default="test")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    pop = population()
    pop = pop[pop.split == a.split]
    # The first n of one fixed shuffle: asking for a larger n later extends the same sample.
    want = pop.sample(frac=1.0, random_state=a.seed).head(a.n)
    done = pd.read_parquet(PATH) if os.path.exists(PATH) else pd.DataFrame(
        columns=["repo_name", "split", "http_status", "checked_on"])
    todo = want[~want.repo_name.isin(done.repo_name)]
    print(f"{a.split}: population {len(pop):,}, sample {len(want):,}, to request {len(todo):,}", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), 200):
        part = todo.iloc[i:i + 200]
        with ThreadPoolExecutor(a.threads) as ex:
            codes = list(ex.map(status, part.repo_name))
        new = part.assign(http_status=codes, checked_on=time.strftime("%Y-%m-%d"))
        done = pd.concat([done, new], ignore_index=True)
        done["http_status"] = done.http_status.astype("int64")
        done.to_parquet(PATH, index=False)
        print(f"  {min(i + 200, len(todo)):,} / {len(todo):,}  ({time.time() - t0:.0f}s)  "
              f"last block: {pd.Series(codes).value_counts().to_dict()}", flush=True)
    got = done[done.repo_name.isin(want.repo_name)]
    ok = got[got.http_status.isin([200, 301, 404, 451])]
    print(f"answered {len(ok):,} of {len(want):,}; gone (404): {(ok.http_status == 404).mean():.3f}; "
          f"codes: {got.http_status.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
