"""Micro-batch state for the streaming job.

`StreamState.process(batch_df, batch_id)` has the signature Structured Streaming's foreachBatch
expects. It keeps the last days of stars on the driver, re-registers them as the `stars` view and
calls the same `online.score_tick` the replay driver uses.

The state is small (about 1.8 million stars for 8 days), so it is held as a pandas frame. On a
cluster this would be a table that foreachBatch appends to.

Times are kept as epoch seconds (`ts`) and turned back into timestamps inside Spark. A naive pandas
timestamp sent to Spark can be read as local time, which moved every star by four hours here.
"""
import datetime as dt
import json
import time

import pandas as pd

from . import online
from .spark import from_pandas

STATE_COLS = ["repo_name", "actor_id", "ts"]
VIEW_SQL = ["repo_name", "actor_id", "timestamp_seconds(ts) AS created_at"]
FOLD_ROWS = 400_000  # new stars kept beside the cached base before the base is rebuilt
BATCH_SQL = ["repo_name", "actor_id", "unix_timestamp(created_at) AS ts"]


class StreamState:
    def __init__(self, spark, history=None, sink=None):
        """`history`: frame with repo_name, actor_id, ts (epoch seconds)."""
        self.spark = spark
        if history is None:
            self.stars = pd.DataFrame({"repo_name": pd.Series(dtype=object),
                                       "actor_id": pd.Series(dtype="int64"),
                                       "ts": pd.Series(dtype="int64")})
        else:
            self.stars = history[STATE_COLS].copy()
        self.alerted = set()
        self.alerts = []
        self.log = []
        self.sink = sink
        self._base = None                       # cached Spark copy of the state at the last fold
        self._fresh = self.stars.iloc[0:0]      # stars that arrived since then

    def _register(self, new):
        """Expose the state as the `stars` view without converting all of it on every batch.

        A star can sit in both parts after a fold boundary; the detector counts distinct
        (repo, account) pairs, so that changes nothing.
        """
        self._fresh = pd.concat([self._fresh, new], ignore_index=True)
        if self._base is None or len(self._fresh) > FOLD_ROWS:
            base = from_pandas(self.spark, self.stars).selectExpr(*VIEW_SQL).cache()
            base.count()
            if self._base is not None:
                self._base.unpersist()
            self._base, self._fresh = base, self.stars.iloc[0:0]
            view = base
        else:
            view = self._base.unionByName(from_pandas(self.spark, self._fresh).selectExpr(*VIEW_SQL))
        view.createOrReplaceTempView("stars")

    def process(self, batch_df, batch_id):
        t0 = time.time()
        n_events = batch_df.count()
        new = (batch_df.where("type = 'WatchEvent' AND actor_id IS NOT NULL AND repo_name IS NOT NULL")
               .selectExpr(*BATCH_SQL).toPandas())
        if new.empty:
            self.log.append({"batch_id": batch_id, "events": n_events, "stars": 0, "alerts": 0,
                             "seconds": time.time() - t0})
            return []
        # The tick ends at the next full hour after the newest star of this batch. Files that
        # arrive out of order are still judged at their own hour.
        newest = online.utc(new.ts.max())
        tick_end = newest.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
        cut_at = tick_end - dt.timedelta(days=online.HISTORY_DAYS, hours=1)
        cut = int(cut_at.replace(tzinfo=dt.timezone.utc).timestamp())
        self.stars = (pd.concat([self.stars[self.stars.ts >= cut], new], ignore_index=True)
                      .drop_duplicates(ignore_index=True))
        self._register(new)
        alerts = online.score_tick(self.spark, tick_end, self.alerted)
        self.alerted |= {a["repo_name"] for a in alerts}
        self.alerts += alerts
        secs = time.time() - t0
        self.log.append({"batch_id": batch_id, "tick_end": tick_end, "events": n_events, "stars": len(new),
                         "alerts": len(alerts), "seconds": secs})
        if self.sink and alerts:
            with open(self.sink, "a", encoding="utf-8") as fh:
                for a in alerts:
                    row = {k: (str(v) if isinstance(v, (dt.datetime, pd.Timestamp)) else v) for k, v in a.items()}
                    fh.write(json.dumps(row) + "\n")
        return alerts
