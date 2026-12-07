"""Is each flagged repo still on GitHub? For the dashboard only.

    python scripts/check_display_status.py

The evaluation uses tables/takedown_uniform.parquet: a random sample drawn without looking at any
detector, checked on one day. That file is never touched here, and nothing written here enters a
number in the report. This script only fills the "What happened afterwards" line on the dashboard
for the repos people open most: every repo the StarSentry detector or the fixed hourly rule
flagged and that the sample did not already cover.

It requests https://github.com/<repo> the same way as check_takedown.py and appends to
tables/takedown_display.parquet (repo_name, http_status, checked_on). It can be stopped and run
again: repos already answered are skipped, and requests that got no answer are tried again.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.check_takedown import status  # noqa: E402
from starsentry import config  # noqa: E402

ANSWERS = [200, 301, 404, 451]
COLUMNS = ["repo_name", "http_status", "checked_on"]


def flagged():
    """Repos with a page that either hourly method flagged, the detector's first."""
    t = config.TABLES
    pages = set(pd.read_parquet(f"{t}/repo_features.parquet", columns=["repo_name"]).repo_name)
    scores = pd.read_parquet(f"{t}/student_scores.parquet", columns=["repo_name", "alert_time_all_best_f1"])
    detector = scores[scores.alert_time_all_best_f1.notna()].repo_name.drop_duplicates().tolist()
    rule = pd.read_parquet(f"{t}/online_alerts.parquet", columns=["repo_name"]).repo_name.drop_duplicates().tolist()
    seen, order = set(), []
    for repo in detector + rule:
        if repo in pages and repo not in seen:
            seen.add(repo)
            order.append(repo)
    return order, set(detector), set(rule)


def save(frame, path):
    tmp = path + ".tmp"
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="check at most this many repos in this run")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--summary", default=None, help="also write the counts to this JSON file")
    a = ap.parse_args()
    path = f"{config.TABLES}/takedown_display.parquet"
    sampled = pd.read_parquet(f"{config.TABLES}/takedown_uniform.parquet", columns=["repo_name", "http_status"])
    sampled = set(sampled[sampled.http_status.isin(ANSWERS)].repo_name)
    done = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame(columns=COLUMNS)
    order, detector, rule = flagged()
    answered = set(done.repo_name)
    todo = [r for r in order if r not in sampled and r not in answered]
    print(f"{len(order)} flagged repos with a page: {len(sampled & set(order))} in the evaluation sample, "
          f"{len(done)} answered earlier, {len(todo)} to check", flush=True)
    if a.limit is not None:
        todo = todo[:a.limit]
    unanswered, bad_batches, stopped = 0, 0, None
    for start in range(0, len(todo), a.batch):
        part = todo[start:start + a.batch]
        with ThreadPoolExecutor(a.threads) as ex:
            codes = list(ex.map(status, part))
        today = time.strftime("%Y-%m-%d")
        rows = [(r, c, today) for r, c in zip(part, codes) if c in ANSWERS]
        unanswered += len(part) - len(rows)
        if rows:
            done = pd.concat([done, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
            done["http_status"] = done.http_status.astype("int64")
            save(done, path)
        print(f"{min(start + a.batch, len(todo))}/{len(todo)} requested, {len(done)} answered in the file, "
              f"{len(part) - len(rows)} without an answer in this batch", flush=True)
        # GitHub is refusing or the network is down: wait, then give up rather than hammer it.
        if len(rows) < len(part) / 2:
            bad_batches += 1
            if bad_batches >= 3:
                stopped = "three batches in a row mostly failed; run the script again later to continue"
                print("Stopping:", stopped, flush=True)
                break
            time.sleep(60)
        else:
            bad_batches = 0
    counts = done.http_status.value_counts().to_dict()
    mine = done.set_index("repo_name").http_status
    summary = {
        "file": path, "flagged_repos_with_a_page": len(order), "already_in_evaluation_sample": len(sampled & set(order)),
        "answered_in_file": int(len(done)), "requested_this_run": len(todo), "unanswered_this_run": int(unanswered),
        "still_to_check": len(set(order) - sampled - set(done.repo_name)),
        "stopped_early": stopped, "by_status": {str(k): int(v) for k, v in counts.items()},
        "gone_share_detector_flagged": float((mine[mine.index.isin(detector)] == 404).mean()) if mine.index.isin(detector).any() else None,
        "gone_share_rule_flagged": float((mine[mine.index.isin(rule)] == 404).mean()) if mine.index.isin(rule).any() else None,
        "checked_on": sorted(set(done.checked_on.astype(str))),
        "note": "Display only. Not a random sample; not used in any evaluation number.",
    }
    print(json.dumps(summary, indent=2), flush=True)
    if a.summary:
        with open(a.summary, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
