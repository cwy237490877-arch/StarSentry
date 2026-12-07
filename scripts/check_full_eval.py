"""A robustness check: every in-window EVAL repo checked on GitHub, not a sample.

    python scripts/check_full_eval.py            # ask GitHub about the repos not checked yet, then evaluate
    python scripts/check_full_eval.py --no-check # evaluate with the answers already on disk

The report's numbers come from uniform samples (tables/takedown_uniform.parquet) weighted to the
population. This script asks whether they hold without sampling. It takes every repository in the
evaluation population (EVAL half, in the replay window) and uses, in this order, the sample's
answer, the display-only answer of check_display_status.py, and for the rest a new request to
github.com, saved in tables/takedown_eval_full.parquet. It then computes unweighted precision,
recall and false-alarm share for StarSentry, the fixed rule and the month-end methods on the full
census, next to the sample estimates of results/student_eval.json.

Nothing here changes a table or a result the report already uses. The run can be stopped and
started again; repos already answered are skipped. Answers come from up to three dates.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_takedown import status  # noqa: E402
from scripts.evaluate_online_takedown import population, metrics, T, R  # noqa: E402
from starsentry.hourly_model import first_alerts  # noqa: E402

ANSWERS = [200, 301, 404, 451]
COLUMNS = ["repo_name", "http_status", "checked_on"]
PATH = T / "takedown_eval_full.parquet"


def known():
    """repo -> (status, date, source) from the three files, the earliest source winning."""
    out = {}
    for name, source in (("takedown_eval_full.parquet", "full"), ("takedown_display.parquet", "display"), ("takedown_uniform.parquet", "sample")):
        if (T / name).exists():
            t = pd.read_parquet(T / name, columns=COLUMNS)
            t = t[t.http_status.isin(ANSWERS)]
            for repo, code, day in zip(t.repo_name, t.http_status, t.checked_on.astype(str)):
                out[repo] = (int(code), day, source)
    return out


def check(todo, threads, batch):
    done = pd.read_parquet(PATH) if PATH.exists() else pd.DataFrame(columns=COLUMNS)
    bad, stopped = 0, None
    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]
        with ThreadPoolExecutor(threads) as ex:
            codes = list(ex.map(status, part))
        rows = [(r, c, time.strftime("%Y-%m-%d")) for r, c in zip(part, codes) if c in ANSWERS]
        if rows:
            done = pd.concat([done, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
            done["http_status"] = done.http_status.astype("int64")
            tmp = str(PATH) + ".tmp"
            done.to_parquet(tmp, index=False)
            os.replace(tmp, PATH)
        print(f"{min(start + batch, len(todo))}/{len(todo)} requested, {len(part) - len(rows)} without an answer in this batch", flush=True)
        if len(rows) < len(part) / 2:
            bad += 1
            if bad >= 3:
                stopped = "three batches in a row mostly failed; run the script again later to continue"
                print("Stopping:", stopped, flush=True)
                break
            time.sleep(60)
        else:
            bad = 0
    return stopped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true", help="do not send requests; evaluate with the answers on disk")
    ap.add_argument("--limit", type=int, default=None, help="request at most this many repos in this run")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--out", default=str(R / "full_eval_check.json"))
    a = ap.parse_args()

    pop = population().merge(pd.read_parquet(T / "split.parquet"), on="repo_name", validate="one_to_one")
    target = pop[pop.in_window & pop.half.eq("EVAL")].copy()
    have = known()
    todo = [r for r in target.repo_name if r not in have]
    print(f"{len(target)} in-window EVAL repos: {len(target) - len(todo)} already answered, {len(todo)} to check", flush=True)
    stopped = None
    if not a.no_check and todo:
        stopped = check(todo if a.limit is None else todo[:a.limit], a.threads, a.batch)
        have = known()

    target["answer"] = target.repo_name.map(lambda r: have.get(r, (None,))[0])
    target["source"] = target.repo_name.map(lambda r: have.get(r, (None, None, None))[2])
    target["day"] = target.repo_name.map(lambda r: have.get(r, (None, None))[1])
    seen = target[target.answer.notna()].copy()
    seen["gone"] = seen.answer.eq(404)

    modes = json.loads((R / "student.json").read_text())["sets"]
    scores = pd.read_parquet(T / "student_scores.parquet")
    teacher = pd.read_parquet(T / "repo_scores_teacher.parquet").set_index("repo_name")
    d = pop.set_index("repo_name")
    flags = {"student_f1": pd.Series(True, index=first_alerts(scores, scores["score_all"] >= modes["all"]["best_f1"]).index),
             "fixed_rule": d.online_alert, "teacher": teacher.teacher_score.ge(.5),
             "batch": d.lockstep_rule, "starscout": d.starscout_campaign}
    sample_rows = json.loads((R / "student_eval.json").read_text())

    out = {"population": "EVAL half, in the replay window", "repos": int(len(target)), "answered": int(len(seen)),
           "unanswered": int(len(target) - len(seen)), "stopped_early": stopped,
           "answers_by_source": {str(k): int(v) for k, v in seen.source.value_counts().items()},
           "answers_by_date": {str(k): int(v) for k, v in seen.day.value_counts().sort_index().items()},
           "note": "Unweighted, on every answered repo. A robustness check; the report's estimates use the uniform samples.", "cohorts": {}}
    for cohort, part in (("at_least_50", seen[seen.split.ne("small")]), ("small", seen[seen.split.eq("small")])):
        total = target[target.split.ne("small")] if cohort == "at_least_50" else target[target.split.eq("small")]
        rows = {}
        for name, flag in flags.items():
            pred = flag.reindex(part.repo_name, fill_value=False).to_numpy(bool)
            row = metrics(pred, part.gone, [1.0] * len(part))
            est = sample_rows[cohort]["rows"][name]
            row.update(flagged=int(pred.sum()), flagged_gone=int((pred & part.gone.to_numpy()).sum()),
                       sample_estimate={k: est[k] for k in ("precision", "recall", "flagged_still_up")})
            rows[name] = row
        out["cohorts"][cohort] = {"repos": int(len(total)), "answered": int(len(part)), "gone": int(part.gone.sum()),
                                  "gone_share": float(part.gone.mean()) if len(part) else None, "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    print("Wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
