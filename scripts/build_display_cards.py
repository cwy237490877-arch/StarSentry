"""Write evidence cards ahead of time for the repos the dashboard shows as flagged.

    python scripts/build_display_cards.py --first owner/name --limit 20     # a trial
    python scripts/build_display_cards.py                                   # every flagged repo

The report's card evaluation uses tables/evidence_cards.jsonl (348 cards on a fixed set). That
file is not touched here. This script writes the same kind of card, with the same prompt, model
and checker, for repos outside that set, so that their pages have a summary without anyone
clicking "Write the summary" during a demo. Cards go to tables/evidence_cards_display.jsonl,
which only the dashboard reads.

Order: the repos named with --first, then every repo the StarSentry detector flagged, newest
alert first (the order of the dashboard's list). A repo that already has a card in either file is
skipped, so the script can be stopped and run again. A card that fails the citation check is
written again (--tries) and kept only if a try passes.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from starsentry import cards, config, evidence, llm  # noqa: E402

EVAL_PATH = f"{config.TABLES}/evidence_cards.jsonl"
PATH = f"{config.TABLES}/evidence_cards_display.jsonl"


def have(model):
    done = set()
    for p in (EVAL_PATH, PATH):
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        if row.get("model") == model and row.get("card") is not None:
                            done.add(row["repo"])
    return done


def flagged(store):
    """Repos with a page that the detector flagged, newest alert first, larger bursts first within an hour."""
    if store.detector is None:
        sys.exit("The detector's tables are not loaded (student_scores.parquet); nothing to do.")
    d = store.detector[store.detector.index.isin(store.features.index)].reset_index()
    return d.sort_values(["alert_time", "n_recent"], ascending=[False, False]).repo_name.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", nargs="*", default=[], help="repos to write before the flagged ones")
    ap.add_argument("--limit", type=int, default=None, help="write at most this many cards in this run")
    ap.add_argument("--backend", choices=["claude-code", "claude-api"], default="claude-code")
    ap.add_argument("--model", default=llm.MODEL)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tries", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=40)
    ap.add_argument("--summary", default=None, help="also write the counts to this JSON file")
    a = ap.parse_args()
    backend = (llm.ClaudeCode if a.backend == "claude-code" else llm.ClaudeAPI)(model=a.model, effort=a.effort)
    store = evidence.Store.open()
    done = have(a.model)
    order, seen = [], set()
    for repo in list(a.first) + flagged(store):
        if repo in store.features.index and repo not in seen:
            seen.add(repo)
            order.append(repo)
    todo = [r for r in order if r not in done]
    print(f"{len(order)} repos wanted, {len(order) - len(todo)} already have a card, {len(todo)} to write", flush=True)
    if a.limit is not None:
        todo = todo[:a.limit]

    def one(pack):
        row = None
        for _ in range(max(1, a.tries)):
            row = cards.write(backend, pack)
            if row["card"] is None or row["check"]["valid"]:
                break
        row.update(part="display", pack=pack["items"], written_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        return row

    t0, written, invalid, no_answer, streak, cost, stopped, last_error = time.time(), 0, 0, 0, 0, 0.0, None, None
    with open(PATH, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), a.chunk):
            packs = store.packs(todo[start:start + a.chunk])
            with ThreadPoolExecutor(a.workers) as ex:
                rows = list(ex.map(one, packs))
            for row in rows:
                cost += row.get("cost_usd") or 0.0
                if row["card"] is None:
                    no_answer += 1
                    streak += 1
                    last_error = row.get("error")
                elif not row["check"]["valid"]:
                    invalid += 1
                    streak = 0
                else:
                    fh.write(json.dumps(row, default=str) + "\n")
                    fh.flush()
                    written += 1
                    streak = 0
            print(f"  {min(start + a.chunk, len(todo))}/{len(todo)} tried: {written} written, {invalid} failed the check, "
                  f"{no_answer} got no answer, list price so far ${cost:.2f}, {(time.time() - t0) / 60:.1f} min", flush=True)
            # The model stopped answering (usage limit, login, network): do not burn through the list.
            if streak >= 8:
                stopped = f"{streak} requests in a row got no answer; last error: {last_error}"
                print("Stopping:", stopped, flush=True)
                break
    left = len([r for r in order if r not in have(a.model)])
    summary = {"file": PATH, "model": a.model, "backend": a.backend, "wanted": len(order), "written_this_run": written,
               "failed_check_this_run": invalid, "no_answer_this_run": no_answer, "still_without_a_card": left,
               "stopped_early": stopped, "minutes": round((time.time() - t0) / 60, 1), "list_price_usd": round(cost, 2),
               "note": "Display only. Not part of the 348-card evaluation in the report."}
    print(json.dumps(summary, indent=2), flush=True)
    if a.summary:
        with open(a.summary, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
