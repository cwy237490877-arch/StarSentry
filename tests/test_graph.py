import datetime as dt
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import graph, spark as sp  # noqa: E402

T = dt.datetime(2024, 7, 10, 12, 0, tzinfo=dt.timezone.utc)


@pytest.fixture(scope="module")
def spark():
    s = sp.session(app="test-graph", cores=2, memory="2g", shuffle=4)
    yield s
    s.stop()


def star(actor, repo, minutes=0, days=0):
    ts = T + dt.timedelta(minutes=minutes, days=days)
    return (actor, f"u{actor}", 0, repo, ts, ts.date())


def make_stars(spark):
    rows = []
    # planted group: 30 accounts star the same 8 repos on the same day, plus one repo of their own
    for a in range(1, 31):
        rows += [star(a, f"scam/r{k}", minutes=a) for k in range(8)]
        rows.append(star(a, f"own/a{a}", days=1))
    # 30 ordinary accounts with 6 unrelated repos each
    for a in range(101, 131):
        rows += [star(a, f"lib/{a}-{k}", days=k % 5) for k in range(6)]
    # a popular repo starred by every ordinary account on different days: overlap of 1, no link
    rows += [star(a, "popular/repo", days=a % 7) for a in range(101, 131)]
    # 5 one-star accounts on a scam repo: too small to compare
    rows += [star(a, "scam/r0") for a in range(201, 206)]
    return spark.createDataFrame(rows, "actor_id long, actor_login string, repo_id long, repo_name string, "
                                       "created_at timestamp, day date")


def test_planted_group_is_found(spark):
    stars = make_stars(spark)
    e, _ = graph.edges(stars)
    edges = e.toPandas()
    grp = graph.groups(edges, threshold=0.5, min_size=10)
    assert set(grp.actor_id) == set(range(1, 31))
    assert grp.group_id.nunique() == 1
    # every kept edge is inside the planted group and has the exact similarity 8 / 10
    assert set(edges.a).union(edges.b) <= set(range(1, 31))
    assert edges.jaccard.round(6).eq(0.8).all()

    feats = graph.repo_features(spark, stars, spark.createDataFrame(grp), min_repo_stars=5).toPandas()
    f = feats.set_index("repo_name")
    assert f.loc["scam/r1", "n_lockstep"] == 30 and f.loc["scam/r1", "p_lockstep"] == 1.0
    assert f.loc["scam/r0", "n_stars"] == 35 and abs(f.loc["scam/r0", "p_lockstep"] - 30 / 35) < 1e-9
    assert f.loc["popular/repo", "n_lockstep"] == 0
    assert f.loc["scam/r1", "risk_propagated"] > 0.8
    assert f.loc["popular/repo", "risk_propagated"] == 0.0


def test_groups_respects_threshold_and_size():
    edges = pd.DataFrame({"a": [1, 2, 10, 20], "b": [2, 3, 11, 21], "jaccard": [0.9, 0.9, 0.9, 0.3]})
    g = graph.groups(edges, threshold=0.5, min_size=3)
    assert set(g.actor_id) == {1, 2, 3}
    assert graph.groups(edges, threshold=0.95, min_size=2).empty
