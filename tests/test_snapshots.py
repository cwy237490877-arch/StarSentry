import datetime as dt
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.build_split import build
from starsentry import online, spark as sp


def test_main_group_precedes_owner_without_transitive_merges():
    frame = pd.DataFrame({"repo_name":["a/x","a/y","b/z","a/q","a/u","2/n"],
                          "top_group":[1,2,2,-1,-1,-1]})
    result = build(frame).set_index("repo_name")
    assert result.loc["a/y","component"] == result.loc["b/z","component"] == "group:2"
    assert result.loc["a/q","component"] == result.loc["a/u","component"] == "owner:a"
    assert result.component.nunique() == 4
    assert result.groupby("component").half.nunique().max() == 1
    pd.testing.assert_frame_equal(build(frame), build(frame.iloc[::-1]))


def test_future_stars_do_not_change_a_snapshot():
    spark = sp.session(app="test-snapshot",cores="2",memory="2g",shuffle=2)
    try:
        tick = dt.datetime(2024,7,8,12)
        epoch = int(pd.Timestamp(tick,tz="UTC").timestamp())
        rows = [(r,i,epoch-lag) for i in range(22)
                for r,lag in [("a",60+i),("b",3601+i),("c",3700+i)]]
        rows.extend([("none",100+i,epoch-15) for i in range(10)])
        actors = sorted({i for _,i,_ in rows})
        sp.from_pandas(spark,pd.DataFrame({"actor_id":actors,"created_ts":[0]*len(actors)})).createOrReplaceTempView("actor_created")
        def compute(data):
            f=sp.from_pandas(spark,pd.DataFrame(data,columns=["repo_name","actor_id","epoch"]))
            f.selectExpr("repo_name","actor_id","timestamp_seconds(epoch) AS created_at").createOrReplaceTempView("stars")
            return online.snapshot_tick(spark,tick).sort_values("repo_name").reset_index(drop=True)
        original=compute(rows)
        future=rows+[("new",i,epoch) for i in actors]+[("a",i,epoch+3600) for i in actors]
        pd.testing.assert_frame_equal(original,compute(future))
        assert original.set_index("repo_name").loc["a","n_cohesive"]==22
        assert original.set_index("repo_name").loc["none","n_cohesive"]==0
    finally:
        spark.stop()


def test_first_alert_is_unique_and_uses_first_crossing():
    from starsentry.hourly_model import first_alerts
    t = pd.Timestamp("2024-07-08T03:00")
    data = pd.DataFrame({"repo_name":["a","b","a","a","b"], "score":[.5,.1,.4,.9,.2],
                         "tick":[t,t,t-pd.Timedelta(hours=1),t+pd.Timedelta(hours=1),t+pd.Timedelta(hours=1)],
                         "burst_start":[t-pd.Timedelta(minutes=90)]*5})
    hits = first_alerts(data,data.score>=.5)
    assert hits.index.tolist()==["a"]
    assert hits.loc["a","alert_time"]==t and hits.loc["a","delay_hours"]==1.5
