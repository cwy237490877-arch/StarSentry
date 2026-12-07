"""Stream GH Archive hourly files, keep a few columns, write one Parquet file per hour.

The raw .json.gz is never saved. Finished hours are skipped, so the script can be rerun.

    python ingest_gharchive.py --start 2024-07-01 --end 2024-07-31 --out D:/starsentry_data/events --workers 8
"""
import argparse
import datetime as dt
import gzip
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import requests

URL = "https://data.gharchive.org/{day}-{hour}.json.gz"
SCHEMA = pa.schema([
    ("event_id", pa.int64()),
    ("type", pa.string()),
    ("actor_id", pa.int64()),
    ("actor_login", pa.string()),
    ("repo_id", pa.int64()),
    ("repo_name", pa.string()),
    ("created_at", pa.timestamp("s", tz="UTC")),
])


def out_path(out, day, hour):
    return os.path.join(out, f"date={day}", f"hour={hour:02d}.parquet")


def ingest_hour(day, hour, out, retries=4):
    dest = out_path(out, day, hour)
    if os.path.exists(dest):
        return day, hour, -1, 0, 0.0
    t0 = time.time()
    last = None
    for attempt in range(retries):
        try:
            cols = {name: [] for name in SCHEMA.names}
            raw = 0
            bad = 0
            with requests.get(URL.format(day=day, hour=hour), stream=True, timeout=(20, 120)) as r:
                if r.status_code == 404:
                    return day, hour, -2, 0, time.time() - t0
                r.raise_for_status()
                raw = int(r.headers.get("Content-Length", 0))
                with gzip.GzipFile(fileobj=r.raw) as gz:
                    for line in gz:
                        try:
                            e = orjson.loads(line)
                            actor = e.get("actor") or {}
                            repo = e.get("repo") or {}
                            ts = dt.datetime.strptime(e["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
                                tzinfo=dt.timezone.utc)
                            row = (int(e["id"]), e["type"], actor.get("id"), actor.get("login"), repo.get("id"),
                                   repo.get("name"), ts)
                        except Exception:
                            bad += 1
                            continue
                        for name, value in zip(SCHEMA.names, row):
                            cols[name].append(value)
            table = pa.table(cols, schema=SCHEMA)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp = dest + ".tmp"
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, dest)
            return day, hour, table.num_rows, raw, time.time() - t0
        except Exception as exc:  # network errors: back off and retry
            last = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{day}-{hour}: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--hours", default="0-23")
    a = ap.parse_args()
    lo, hi = [int(x) for x in a.hours.split("-")]
    d0 = dt.date.fromisoformat(a.start)
    d1 = dt.date.fromisoformat(a.end)
    jobs = [((d0 + dt.timedelta(days=i)).isoformat(), h) for i in range((d1 - d0).days + 1) for h in range(lo, hi + 1)]
    done = rows = raw = 0
    failed = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(ingest_hour, d, h, a.out): (d, h) for d, h in jobs}
        for f in as_completed(futs):
            d, h = futs[f]
            try:
                _, _, n, b, secs = f.result()
            except Exception as exc:
                failed.append((d, h, str(exc)))
                print(f"FAILED {d}-{h}: {exc}", flush=True)
                continue
            done += 1
            if n >= 0:
                rows += n
                raw += b
            tag = "skip" if n == -1 else ("missing" if n == -2 else f"{n} rows {b/1e6:.0f} MB {secs:.0f}s")
            print(f"[{done}/{len(jobs)}] {d}-{h:02d} {tag} | total {rows/1e6:.1f}M rows, {raw/1e9:.1f} GB, "
                  f"{(time.time()-t0)/60:.1f} min", flush=True)
    print(f"DONE hours={done} rows={rows} raw_gb={raw/1e9:.2f} failed={len(failed)}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
