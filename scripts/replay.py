"""Replay stars in event-time order, one hourly micro-batch per tick, and run the online detector.

At tick T the detector can only see stars with created_at < T. Seven days of history are
visible from the start, so the first alerts can come on the first replayed day.

    python scripts/replay.py --start 2024-07-08 --end 2024-07-31
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from starsentry import config, online, spark as sp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-07-08")
    ap.add_argument("--end", default="2024-07-31")
    ap.add_argument("--max-ticks", type=int, default=0)
    ap.add_argument("--out", default="online_alerts")
    a = ap.parse_args()

    spark = sp.session(app="replay", shuffle=8)
    stars = online.prepare(sp.load(spark, "stars"))
    stars.createOrReplaceTempView("stars")
    # Keyed by a UTC string: collect() would hand back timestamps in the machine's local zone.
    per_hour = {r["h"]: r["n"] for r in spark.sql(
        "SELECT date_format(created_at, 'yyyy-MM-dd HH') AS h, count(*) AS n FROM stars GROUP BY 1").collect()}

    t = dt.datetime.fromisoformat(a.start)
    end = dt.datetime.fromisoformat(a.end) + dt.timedelta(days=1)
    alerts, alerted, timings = [], set(), []
    k = 0
    while t < end:
        tick_end = t + dt.timedelta(hours=1)
        t0 = time.time()
        new = online.score_tick(spark, tick_end, alerted)
        secs = time.time() - t0
        n_in = per_hour.get(t.strftime("%Y-%m-%d %H"), 0)
        timings.append((t, n_in, len(new), secs))
        alerts += new
        alerted |= {x["repo_name"] for x in new}
        k += 1
        if k % 12 == 0 or new:
            print(f"{t:%m-%d %H}:00 stars_in={n_in} new_alerts={len(new)} total={len(alerts)} {secs:.1f}s", flush=True)
        t = tick_end
        if a.max_ticks and k >= a.max_ticks:
            break
    spark.stop()

    os.makedirs(f"{config.DATA}/results", exist_ok=True)
    df = pd.DataFrame(alerts)
    if len(df):
        df["burst_start"] = pd.to_datetime(df.burst_start, utc=True).dt.tz_localize(None)
        df["delay_hours"] = (df.alert_time - df.burst_start).dt.total_seconds() / 3600
        df.to_parquet(f"{config.TABLES}/{a.out}.parquet", index=False)
    tm = pd.DataFrame(timings, columns=["tick", "stars_in", "new_alerts", "seconds"])
    tm.to_csv(f"{config.DATA}/results/{a.out}_timing.csv", index=False)
    print(json.dumps({"ticks": k, "alerts": len(df), "seconds_per_tick_median": round(float(tm.seconds.median()), 2),
                      "seconds_per_tick_p95": round(float(tm.seconds.quantile(0.95)), 2),
                      "total_minutes": round(float(tm.seconds.sum() / 60), 1)}, indent=2))


if __name__ == "__main__":
    main()
