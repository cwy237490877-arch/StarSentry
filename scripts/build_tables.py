"""Build stars / actor_activity / repo_day from the hourly event files.

    python scripts/build_tables.py [--start 2024-07-01 --end 2024-07-31]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import spark as sp, tables  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    spark = sp.session()
    files = sp.event_files(a.start, a.end)
    print(f"{len(files)} hourly files")
    events = sp.read_events(spark, a.start, a.end)
    t0 = time.time()
    n = events.count()
    print(f"events: {n:,} rows ({time.time()-t0:.0f}s)")
    for name, df in tables.build(spark, events).items():
        t0 = time.time()
        path, rows = sp.save(df, name + a.suffix)
        print(f"{name}: {rows:,} rows -> {path} ({time.time()-t0:.0f}s, {os.path.getsize(path)/1e6:.0f} MB)")
    spark.stop()


if __name__ == "__main__":
    main()
