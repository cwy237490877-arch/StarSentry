"""Second pass over GH Archive: the text that events carry about the scored repos.

A repo that was removed from GitHub has no README to fetch any more. GH Archive recorded its events
when they happened, and several event types carry text: the repo description, release notes and
asset names, issue and pull-request titles and bodies, commit messages. This pass keeps that text
for the repos in the feature table, one Parquet file per hour. The raw .json.gz is never saved.

    python scripts/ingest_text.py --start 2024-07-01 --end 2024-07-31 --workers 8
    python scripts/ingest_text.py --consolidate        # one table: tables/repo_text.parquet

Per hour and repo at most PER_HOUR items of each kind are kept, and a text is cut at MAX_CHARS
(the `truncated` column says so). Commit author names and e-mail addresses are not stored.
"""
import argparse
import datetime as dt
import glob
import gzip
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import config  # noqa: E402

URL = "https://data.gharchive.org/{day}-{hour}.json.gz"
OUT = f"{config.DATA}/text"
PER_HOUR = 5
MAX_CHARS = 2000
TYPES = (b'"CreateEvent"', b'"ReleaseEvent"', b'"IssuesEvent"', b'"PushEvent"', b'"PullRequestEvent"', b'"ForkEvent"')
SCHEMA = pa.schema([
    ("event_id", pa.int64()), ("repo_name", pa.string()), ("kind", pa.string()),
    ("created_at", pa.timestamp("s", tz="UTC")), ("text", pa.string()), ("truncated", pa.bool_()),
])
_targets = None


def targets():
    global _targets
    if _targets is None:
        _targets = set(pq.read_table(f"{config.TABLES}/repo_features.parquet", columns=["repo_name"])
                       .column(0).to_pylist())
    return _targets


def describe(repo):
    """Description, topics and language of a repo object inside a payload."""
    if not isinstance(repo, dict):
        return None
    parts = []
    if repo.get("description"):
        parts.append(str(repo["description"]))
    if repo.get("topics"):
        parts.append("topics: " + ", ".join(map(str, repo["topics"])))
    if repo.get("language"):
        parts.append("language: " + str(repo["language"]))
    return "\n".join(parts) or None


def texts(event):
    """(kind, text) pairs carried by one event."""
    kind, p = event["type"], event.get("payload") or {}
    if kind == "CreateEvent":
        if p.get("description"):
            yield "description", str(p["description"])
    elif kind == "ForkEvent":
        d = describe(p.get("forkee"))
        if d:
            yield "description", d
    elif kind == "ReleaseEvent":
        r = p.get("release") or {}
        lines = [str(r.get("name") or r.get("tag_name") or "")]
        if r.get("body"):
            lines.append(str(r["body"]))
        assets = [str(a.get("name")) for a in (r.get("assets") or []) if a.get("name")]
        if assets:
            lines.append("assets: " + ", ".join(assets))
        text = "\n".join(x for x in lines if x)
        if text:
            yield "release", text
    elif kind == "IssuesEvent":
        if p.get("action") == "opened":
            i = p.get("issue") or {}
            text = "\n".join(str(x) for x in (i.get("title"), i.get("body")) if x)
            if text:
                yield "issue", text
    elif kind == "PullRequestEvent":
        pr = p.get("pull_request") or {}
        if p.get("action") == "opened":
            text = "\n".join(str(x) for x in (pr.get("title"), pr.get("body")) if x)
            if text:
                yield "pull_request", text
        d = describe((pr.get("base") or {}).get("repo"))
        if d:
            yield "description", d
    elif kind == "PushEvent":
        msgs = [str(c.get("message")) for c in (p.get("commits") or []) if c.get("message")]
        if msgs:
            yield "commit", "\n".join(msgs)


def ingest_hour(day, hour, retries=4):
    dest = os.path.join(OUT, f"date={day}", f"hour={hour:02d}.parquet")
    if os.path.exists(dest):
        return -1, 0, 0.0
    want, t0, last = targets(), time.time(), None
    for attempt in range(retries):
        try:
            rows, seen, raw = [], Counter(), 0
            with requests.get(URL.format(day=day, hour=hour), stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                raw = int(r.headers.get("Content-Length", 0))
                with gzip.GzipFile(fileobj=r.raw) as gz:
                    for line in gz:
                        head = line[:90]
                        if not any(t in head for t in TYPES):
                            continue
                        try:
                            e = orjson.loads(line)
                            name = (e.get("repo") or {}).get("name")
                            if name not in want:
                                continue
                            ts = dt.datetime.strptime(e["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                                tzinfo=dt.timezone.utc)
                            for kind, text in texts(e):
                                if seen[(name, kind)] >= PER_HOUR:
                                    continue
                                seen[(name, kind)] += 1
                                text = text.replace("\x00", " ").strip()
                                rows.append((int(e["id"]), name, kind, ts, text[:MAX_CHARS], len(text) > MAX_CHARS))
                        except Exception:
                            continue
            cols = {name: [row[i] for row in rows] for i, name in enumerate(SCHEMA.names)}
            table = pa.table(cols, schema=SCHEMA)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            pq.write_table(table, dest + ".tmp", compression="zstd")
            os.replace(dest + ".tmp", dest)
            return table.num_rows, raw, time.time() - t0
        except Exception as exc:  # network errors: back off and retry
            last = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{day}-{hour}: {last}")


def consolidate():
    """One table for the month. The same text repeated in a repo (a description on every fork) is
    kept once, with the time it was first seen and how often it appeared."""
    import duckdb
    files = sorted(glob.glob(f"{OUT}/date=*/hour=*.parquet"))
    path = f"{config.TABLES}/repo_text.parquet"
    duckdb.sql(f"""
        COPY (
          SELECT repo_name, kind, text, bool_or(truncated) AS truncated, min(created_at) AS first_seen,
                 count(*) AS n_events, min(event_id) AS event_id
          FROM read_parquet({[f.replace(os.sep, '/') for f in files]})
          GROUP BY repo_name, kind, text
          ORDER BY repo_name, first_seen
        ) TO '{path}' (FORMAT parquet, COMPRESSION zstd)""")
    n = duckdb.sql(f"SELECT count(*) AS texts, count(DISTINCT repo_name) AS repos FROM '{path}'").fetchall()[0]
    by = duckdb.sql(f"SELECT kind, count(*) AS n, count(DISTINCT repo_name) AS repos FROM '{path}' GROUP BY 1 ORDER BY 2 DESC").fetchall()
    print(f"repo_text: {n[0]:,} texts for {n[1]:,} repos from {len(files)} hourly files -> {path}")
    for kind, k, repos in by:
        print(f"  {kind:13s} {k:>9,} texts  {repos:>7,} repos")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-07-01")
    ap.add_argument("--end", default="2024-07-31")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--consolidate", action="store_true")
    a = ap.parse_args()
    if a.consolidate:
        return consolidate()
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    jobs = [((d0 + dt.timedelta(days=i)).isoformat(), h) for i in range((d1 - d0).days + 1) for h in range(24)]
    done = rows = raw = 0
    failed, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(ingest_hour, d, h): (d, h) for d, h in jobs}
        for f in as_completed(futs):
            d, h = futs[f]
            try:
                n, b, secs = f.result()
            except Exception as exc:
                failed.append((d, h))
                print(f"FAILED {d}-{h}: {exc}", flush=True)
                continue
            done += 1
            if n >= 0:
                rows, raw = rows + n, raw + b
            if done % 24 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {rows:,} texts, {raw/1e9:.1f} GB read, {(time.time()-t0)/60:.1f} min", flush=True)
    print(f"DONE hours={done} texts={rows} raw_gb={raw/1e9:.2f} failed={len(failed)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
