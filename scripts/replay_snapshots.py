"""Replay July once, verify every first rule alert, then publish candidate snapshots and timings.

    python scripts/replay_snapshots.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starsentry import config, online, spark as sp
from starsentry.snapshots import ReplayIndex


def main():
    tables = Path(config.TABLES)
    results = Path(config.DATA) / "results"
    output, timing = tables / "online_snapshots.parquet", results / "online_snapshots_timing.csv"
    if output.exists() or timing.exists():
        raise FileExistsError("Snapshot or timing output already exists")
    timings, first = [], {}
    origin = time.perf_counter()
    spark = sp.session(app="starsentry-snapshots", cores="6", memory="4g", shuffle=8)
    try:
        sp.load(spark,"stars").createOrReplaceTempView("stars")
        sp.load(spark,"actor_created").createOrReplaceTempView("actor_created")
        with tempfile.TemporaryDirectory(dir=tables) as tmp:
            staged = Path(tmp) / output.name
            writer = None
            try:
                for day in pd.date_range("2024-07-08", "2024-07-31", freq="2D"):
                    start = time.perf_counter()
                    index = ReplayIndex.read(spark, day-pd.Timedelta(days=8), day+pd.Timedelta(days=2))
                    load_seconds = time.perf_counter()-start
                    for h in range(1,49):
                        tick = day + pd.Timedelta(hours=h)
                        start = time.perf_counter()
                        f = online.snapshot_tick(spark,tick,index)
                        table = pa.Table.from_pandas(f,preserve_index=False)
                        if writer is None:
                            writer = pq.ParquetWriter(staged,table.schema,compression="zstd")
                        writer.write_table(table)
                        hit = f[(f.n_recent>=20) & (f.n_cohesive>=20) & (f.p_cohesive>=0.3)]
                        for name in hit.repo_name:
                            first.setdefault(name,tick)
                        timings.append((tick,len(f),time.perf_counter()-start,load_seconds if h==1 else 0,
                                        time.perf_counter()-origin))
                    print("through",tick,"ticks",len(timings),"alerts",len(first),flush=True)
                    del index
            finally:
                if writer is not None:
                    writer.close()
            old = pd.read_parquet(tables/"online_alerts.parquet").set_index("repo_name").alert_time
            actual = pd.Series(first,dtype="datetime64[ns]").reindex(old.index)
            if set(first)!=set(old.index) or not actual.eq(old).all():
                raise ValueError(f"Rule mismatch: extra={len(set(first)-set(old.index))}, missing={actual.isna().sum()}, different={actual.ne(old).sum()}")
            times = pd.DataFrame(timings,columns=["tick","candidates","seconds","spark_block_load_seconds","elapsed_seconds"])
            temp_csv = Path(tmp)/timing.name
            times.to_csv(temp_csv,index=False)
            os.link(staged,output)
            try:
                os.link(temp_csv,timing)
            except Exception:
                output.unlink()
                raise
            print(f"Verified {len(first)} first alerts, {len(times)} ticks, {times.candidates.sum()} snapshots",flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
