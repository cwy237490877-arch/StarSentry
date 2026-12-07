"""Structured Streaming job: one hourly event file per micro-batch, alerts from the online detector.

    python scripts/stream_structured.py --date 2024-07-10

Source: the hourly Parquet files of one day, read as a file stream (maxFilesPerTrigger = 1). The
files are first copied into an inbox folder in hour order, one second apart, because the file source
takes files by modification time and the ingest wrote them in parallel.
State: the seven days before that day are loaded from the star table as history.
Sink: alerts appended to $STARSENTRY_DATA/results/stream_alerts_<date>.jsonl.

Needs a working Hadoop file system for the checkpoint directory. On Windows that means HADOOP_HOME
with winutils.exe. Swapping the source for Kafka only changes `source()`.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

from starsentry import config, online, spark as sp, streaming  # noqa: E402

EVENT_SCHEMA = ("event_id long, type string, actor_id long, actor_login string, repo_id long, "
                "repo_name string, created_at timestamp")


def history(day):
    """Stars from the seven days before `day`, from the star table, with times as epoch seconds."""
    data = ds.dataset(f"{config.TABLES}/stars.parquet")
    # The star table stores UTC wall-clock times without a zone; the bounds must match that.
    tz = "UTC" if data.schema.field("created_at").type.tz else None
    end = pd.Timestamp(day, tz=tz)
    start = end - pd.Timedelta(days=online.HISTORY_DAYS)
    t = data.to_table(
        columns=["repo_name", "actor_id", "created_at"],
        filter=(ds.field("created_at") >= start.to_pydatetime()) & (ds.field("created_at") < end.to_pydatetime()))
    pdf = t.to_pandas()
    when = pdf.created_at.dt.tz_convert("UTC").dt.tz_localize(None) if tz else pdf.created_at
    pdf["ts"] = when.astype("datetime64[s]").astype("int64")  # naive values are UTC, so this is the epoch
    return pdf[streaming.STATE_COLS]


def stage(day):
    """Copy the day's hourly files into an empty inbox, oldest hour first."""
    inbox = f"{config.DATA}/stream_inbox/{day}"
    shutil.rmtree(inbox, ignore_errors=True)
    os.makedirs(inbox)
    base = time.time() - 3600
    for h in range(24):
        src = f"{config.EVENTS}/date={day}/hour={h:02d}.parquet"
        if not os.path.exists(src):
            continue
        dst = f"{inbox}/events-{day}-{h:02d}.parquet"
        shutil.copyfile(src, dst)
        os.utime(dst, (base + h, base + h))
    return inbox


def source(spark, inbox, files_per_trigger):
    return (spark.readStream.schema(EVENT_SCHEMA)
            .option("maxFilesPerTrigger", files_per_trigger)
            .parquet(inbox))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2024-07-10")
    ap.add_argument("--files-per-trigger", type=int, default=1)
    a = ap.parse_args()

    spark = sp.session(app="starsentry-stream", cores=4, memory="4g", shuffle=8)
    os.makedirs(f"{config.DATA}/results", exist_ok=True)
    sink = f"{config.DATA}/results/stream_alerts_{a.date}.jsonl"
    open(sink, "w").close()
    state = streaming.StreamState(spark, history=history(a.date), sink=sink)
    print(f"history: {len(state.stars):,} stars from the 7 days before {a.date}", flush=True)

    inbox = stage(a.date)
    print(f"inbox: {len(os.listdir(inbox))} files in {inbox}", flush=True)
    checkpoint = f"{config.DATA}/tmp/checkpoint_stream_{a.date}_{dt.datetime.now():%H%M%S}"
    query = (source(spark, inbox, a.files_per_trigger).writeStream
             .foreachBatch(state.process)
             .option("checkpointLocation", checkpoint)
             .trigger(availableNow=True)
             .start())
    query.awaitTermination()

    log = pd.DataFrame(state.log)
    log.to_csv(f"{config.DATA}/results/stream_batches_{a.date}.csv", index=False)
    print(log[["batch_id", "tick_end", "events", "stars", "alerts", "seconds"]].to_string(index=False))
    print(json.dumps({"batches": len(log), "events": int(log.events.sum()), "alerts": len(state.alerts),
                      "events_per_second": round(float(log.events.sum() / log.seconds.sum()), 0),
                      "seconds_per_batch_median": round(float(log.seconds.median()), 2),
                      "seconds_per_batch_p95": round(float(log.seconds.quantile(0.95)), 2),
                      "sink": sink}, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
