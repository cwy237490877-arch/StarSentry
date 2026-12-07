"""The micro-batch body is tested with ordinary DataFrames, so it needs no streaming engine."""
import datetime as dt
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import spark as sp, streaming  # noqa: E402

U1 = dt.datetime(2024, 7, 10, tzinfo=dt.timezone.utc)
SCHEMA = ("event_id long, type string, actor_id long, actor_login string, repo_id long, repo_name string, "
          "created_at timestamp")


@pytest.fixture(scope="module")
def spark():
    s = sp.session(app="test-stream", cores=2, memory="2g", shuffle=2)
    yield s
    s.stop()


def hour_batch(spark, hour, repos):
    """30 accounts star each repo early in `hour`, plus pushes that must be ignored."""
    t = U1 + dt.timedelta(hours=hour)
    rows, i = [], hour * 10_000
    for repo in repos:
        for a in range(1, 31):
            i += 1
            rows.append((i, "WatchEvent", a, f"u{a}", 0, repo, t + dt.timedelta(seconds=a)))
    rows += [(i + k, "PushEvent", 900 + k, "p", 0, "noise/repo", t + dt.timedelta(minutes=k)) for k in range(1, 40)]
    return spark.createDataFrame(rows, SCHEMA)


def test_batches_arrive_in_order(spark):
    st = streaming.StreamState(spark)
    assert st.process(hour_batch(spark, 1, ["scam/r0"]), 0) == []
    assert st.process(hour_batch(spark, 2, ["scam/r1"]), 1) == []
    alerts = st.process(hour_batch(spark, 3, ["scam/r2"]), 2)
    # With the third repo the group has enough shared history. The two earlier repos were starred
    # within ACTIVE_HOURS, so they are re-checked and alerted in the same tick.
    assert {a["repo_name"] for a in alerts} == {"scam/r0", "scam/r1", "scam/r2"}
    assert {a["alert_time"] for a in alerts} == {dt.datetime(2024, 7, 10, 4)}
    assert st.log[2]["events"] == 30 + 39 and st.log[2]["stars"] == 30
    # a repo is not alerted twice
    again = st.process(hour_batch(spark, 4, ["scam/r2", "scam/r3"]), 3)
    assert [a["repo_name"] for a in again] == ["scam/r3"]
    assert st.alerted == {"scam/r0", "scam/r1", "scam/r2", "scam/r3"}


def test_view_keeps_utc_times_and_survives_chunked_strings(spark):
    """Regression: a large state used to reach Spark four hours late.

    pandas 3 keeps strings as chunked Arrow arrays, PySpark 3.5 cannot convert those, and its
    fallback read naive timestamps as local time. The state now carries epoch seconds.
    """
    import pandas as pd
    import pyarrow as pa

    from starsentry.spark import from_pandas

    ts = int(U1.timestamp()) + 3600  # 2024-07-10 01:00:00 UTC
    table = pa.table({"repo_name": pa.chunked_array([["a/b"] * 3, ["c/d"] * 3]),
                      "actor_id": pa.chunked_array([[1, 2, 3], [4, 5, 6]]),
                      "ts": pa.chunked_array([[ts] * 3, [ts + 60] * 3])})
    hist = table.to_pandas()
    st = streaming.StreamState(spark, history=hist)
    st.process(hour_batch(spark, 2, ["scam/r1"]), 0)
    got = spark.sql("SELECT date_format(min(created_at), 'yyyy-MM-dd HH:mm:ss') AS lo, count(*) AS n "
                    "FROM stars WHERE repo_name IN ('a/b', 'c/d')").collect()[0]
    assert (got.lo, got.n) == ("2024-07-10 01:00:00", 6)

    with pytest.raises(TypeError):
        from_pandas(spark, pd.DataFrame({"when": pd.to_datetime(["2024-07-10 01:00:00"])}))


def test_state_folds_into_the_base(spark, monkeypatch):
    monkeypatch.setattr(streaming, "FOLD_ROWS", 40)
    st = streaming.StreamState(spark)
    st.process(hour_batch(spark, 1, ["scam/r0"]), 0)          # first batch builds the base
    assert len(st._fresh) == 0
    st.process(hour_batch(spark, 2, ["scam/r1"]), 1)          # 30 new stars stay beside it
    assert len(st._fresh) == 30
    alerts = st.process(hour_batch(spark, 3, ["scam/r2"]), 2)  # 60 > 40: folded again
    assert len(st._fresh) == 0
    assert {a["repo_name"] for a in alerts} == {"scam/r0", "scam/r1", "scam/r2"}
    assert spark.sql("SELECT count(*) AS n FROM stars").collect()[0].n == 90


def test_state_is_trimmed(spark):
    st = streaming.StreamState(spark)
    st.process(hour_batch(spark, 1, ["scam/r0"]), 0)
    st.process(hour_batch(spark, 1 + 24 * 9, ["scam/r9"]), 1)
    assert set(st.stars.repo_name) == {"scam/r9"}
