"""Spark session and local I/O helpers.

This Windows machine has no Hadoop winutils, so Spark can read lists of Parquet files but cannot
write or list local folders. Results are collected and written with pyarrow instead. On Linux or
Dataproc the same SQL runs unchanged and the writes can go back to df.write.parquet.
"""
import glob
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from . import config


def session(app="starsentry", cores="8", memory="10g", shuffle=200):
    if os.path.isdir(config.JAVA_HOME):
        os.environ.setdefault("JAVA_HOME", config.JAVA_HOME)
    hadoop = os.environ.get("HADOOP_HOME")
    if hadoop and os.path.isfile(os.path.join(hadoop, "bin", "winutils.exe")):
        # Windows only: when the caller's shell has HADOOP_HOME, Spark can write folders and run
        # Structured Streaming. hadoop.dll must be on PATH for that.
        os.environ["PATH"] = os.path.join(hadoop, "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.appName(app).master(f"local[{cores}]")
             .config("spark.driver.memory", memory)
             .config("spark.sql.shuffle.partitions", shuffle)
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.driver.maxResultSize", "8g")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             # If Arrow fails, PySpark would quietly switch to a path that reads naive timestamps
             # as local time. Fail instead.
             .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.local.dir", os.environ.get("STARSENTRY_TMP", f"{config.DATA}/tmp"))
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def from_pandas(spark, pdf):
    """pandas -> Spark, through Arrow only.

    Timestamp columns are refused: pass epoch seconds and rebuild them with timestamp_seconds().
    A naive pandas timestamp has no single meaning on the Spark side, and the two conversion paths
    disagree about it. String columns are made plain objects, because pandas 3 keeps them as
    chunked Arrow arrays that PySpark 3.5 cannot convert.
    """
    import pandas as pd

    pdf = pdf.copy(deep=False)
    for c in pdf.columns:
        if pd.api.types.is_datetime64_any_dtype(pdf[c]):
            raise TypeError(f"column {c!r} is a timestamp; pass epoch seconds instead")
        if pdf[c].dtype != object and pd.api.types.is_string_dtype(pdf[c]):
            pdf[c] = pdf[c].astype(object)
    return spark.createDataFrame(pdf)


def event_files(start=None, end=None):
    """Hourly Parquet files, optionally limited to dates in [start, end] (YYYY-MM-DD)."""
    out = []
    for d in sorted(glob.glob(f"{config.EVENTS}/date=*")):
        day = os.path.basename(d).split("=")[1]
        if (start and day < start) or (end and day > end):
            continue
        out.extend(sorted(glob.glob(f"{d}/hour=*.parquet")))
    return [p.replace("\\", "/") for p in out]


def read_events(spark, start=None, end=None):
    files = event_files(start, end)
    if not files:
        raise FileNotFoundError(f"no event files under {config.EVENTS}")
    return spark.read.parquet(*files)


def save(df, name):
    """Collect a Spark DataFrame through Arrow and write one Parquet file."""
    os.makedirs(config.TABLES, exist_ok=True)
    path = f"{config.TABLES}/{name}.parquet"
    pdf = df.toPandas()
    pq.write_table(pa.Table.from_pandas(pdf, preserve_index=False), path, compression="zstd")
    return path, len(pdf)


def load(spark, name):
    return spark.read.parquet(f"{config.TABLES}/{name}.parquet")
