import datetime as dt
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import online, spark as sp  # noqa: E402

D1 = dt.datetime(2024, 7, 10)                        # ticks are naive UTC
U1 = D1.replace(tzinfo=dt.timezone.utc)              # event times carry their zone, as in the real data


@pytest.fixture(scope="module")
def spark():
    s = sp.session(app="test-online", cores=2, memory="2g", shuffle=2)
    yield s
    s.stop()


def test_group_is_alerted_on_its_third_repo_and_viral_repo_is_not(spark):
    rows = []
    # 30 accounts hit four repos, each within minutes
    jobs = {"scam/r0": U1 + dt.timedelta(hours=10), "scam/r1": U1 + dt.timedelta(hours=14),
            "scam/r2": U1 + dt.timedelta(days=1, hours=9), "scam/r3": U1 + dt.timedelta(days=1, hours=15)}
    for repo, t in jobs.items():
        rows += [(repo, a, t + dt.timedelta(seconds=10 * a)) for a in range(1, 31)]
    # a viral repo: 60 unrelated accounts in one hour, each with its own history
    v = U1 + dt.timedelta(days=1, hours=9)
    for a in range(1000, 1060):
        rows.append(("viral/repo", a, v + dt.timedelta(seconds=30 * (a - 1000))))
        rows += [(f"misc/{a}-{k}", a, U1 + dt.timedelta(hours=k)) for k in range(3)]
    stars = online.prepare(spark.createDataFrame(rows, "repo_name string, actor_id long, created_at timestamp"))
    stars.createOrReplaceTempView("stars")

    alerted, log = set(), {}
    t = D1
    while t < D1 + dt.timedelta(days=2):
        tick_end = t + dt.timedelta(hours=1)
        for al in online.score_tick(spark, tick_end, alerted):
            log[al["repo_name"]] = al
            alerted.add(al["repo_name"])
        t = tick_end

    # the group has no shared history on r0 and only one shared repo on r1
    assert set(log) == {"scam/r2", "scam/r3"}
    assert log["scam/r2"]["alert_time"] == D1 + dt.timedelta(days=1, hours=10)
    assert log["scam/r2"]["n_cohesive"] == 30 and log["scam/r2"]["n_shared_repos"] == 2
    assert log["scam/r3"]["n_shared_repos"] == 3
    assert "viral/repo" not in log
