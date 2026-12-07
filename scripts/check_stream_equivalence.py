"""Check that the streaming micro-batch body gives the same alerts as the replay driver.

Both start fresh on the same day with the same seven days of history. The streaming side is fed
the raw hourly event files as ordinary DataFrames, so this runs without a streaming engine.

    python scripts/check_stream_equivalence.py --date 2024-07-10 --hours 6

With --sink it also compares the alerts a real Structured Streaming run wrote (the JSON-lines file of
scripts/stream_structured.py) with the replay, for the same hours:

    python scripts/check_stream_equivalence.py --date 2024-07-10 --hours 24 \\
        --sink $STARSENTRY_DATA/results/stream_alerts_2024-07-10.jsonl
"""
import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.stream_structured import history  # noqa: E402
from starsentry import config, online, spark as sp, streaming  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2024-07-10")
    ap.add_argument("--hours", type=int, default=6)
    ap.add_argument("--sink", help="JSON-lines alert file written by scripts/stream_structured.py")
    ap.add_argument("--sink-only", action="store_true", help="compare only the sink file with the replay")
    a = ap.parse_args()
    spark = sp.session(app="stream-check", cores=4, memory="4g", shuffle=8)
    day = dt.datetime.fromisoformat(a.date)

    hist = history(a.date)
    print(f"history: {len(hist):,} stars, {online.utc(hist.ts.min())} .. {online.utc(hist.ts.max())}", flush=True)

    # streaming side: one hourly file per batch (skipped with --sink-only)
    st = streaming.StreamState(spark, history=hist)
    stream = {}
    for h in range(0 if a.sink_only else a.hours):
        batch = spark.read.parquet(f"{config.EVENTS}/date={a.date}/hour={h:02d}.parquet")
        for al in st.process(batch, h):
            stream[al["repo_name"]] = al["alert_time"]
        print(f"stream  hour {h:02d}: {st.log[-1]['alerts']} alerts, {st.log[-1]['events']:,} events, "
              f"{st.log[-1]['seconds']:.1f}s", flush=True)

    # replay side: the star table, same days
    lo = (day - dt.timedelta(days=online.HISTORY_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    hi = (day + dt.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    stars = online.prepare(sp.load(spark, "stars").where(
        f"created_at >= TIMESTAMP '{lo}' AND created_at < TIMESTAMP '{hi}'"))
    stars.createOrReplaceTempView("stars")
    replay, alerted = {}, set()
    for h in range(a.hours):
        tick_end = day + dt.timedelta(hours=h + 1)
        new = online.score_tick(spark, tick_end, alerted)
        for al in new:
            replay[al["repo_name"]] = al["alert_time"]
            alerted.add(al["repo_name"])
        print(f"replay  hour {h:02d}: {len(new)} alerts", flush=True)
    spark.stop()

    ok = a.sink_only or compare("stream body", stream, replay)
    if a.sink:
        last = str(day + dt.timedelta(hours=a.hours))
        rows = [json.loads(line) for line in open(a.sink, encoding="utf-8") if line.strip()]
        rows = [r for r in rows if r["alert_time"] <= last]
        engine = {r["repo_name"]: r["alert_time"] for r in rows}
        print(f"engine sink: {len(rows)} lines, {len(engine)} repos")
        ok = compare("streaming engine", engine, {r: str(t) for r, t in replay.items()}) and len(rows) == len(engine) and ok
    if not ok:
        sys.exit(1)


def compare(name, got, replay):
    same = got == replay
    print(f"{name} alerts: {len(got)}, replay alerts: {len(replay)}, identical repos and times: {same}")
    if not same:
        only_g = sorted(set(got) - set(replay))[:10]
        only_r = sorted(set(replay) - set(got))[:10]
        diff_t = [r for r in set(got) & set(replay) if got[r] != replay[r]][:10]
        print(f"only in {name}:", only_g, "\nonly in replay:", only_r, "\ndifferent time:", diff_t)
    return same


if __name__ == "__main__":
    main()
