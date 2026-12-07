import datetime as dt
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import features, spark as sp  # noqa: E402

T = dt.datetime(2024, 7, 5, 12, 0, tzinfo=dt.timezone.utc)
DAY = 86400


@pytest.fixture(scope="module")
def spark():
    s = sp.session(app="test-features", cores=2, memory="2g", shuffle=4)
    yield s
    s.stop()


def test_creation_time_is_interpolated_between_anchors():
    anchors = pd.DataFrame({"id": [100, 200, 300, 400], "created": [1000.0, 2000.0, 1900.0, 3000.0]})
    got = features.estimate_created([50, 100, 150, 300, 350, 999], anchors)
    # 300 is "older" than 200 in the anchors; the curve never goes back in time
    assert got.tolist() == [1000.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]
    assert (np.diff(features.estimate_created(np.arange(50, 500), anchors)) >= 0).all()


def test_repo_features_separate_a_burst_of_new_accounts_from_slow_organic_stars(spark):
    stars, act, born, repo_day = [], [], [], []
    # fake/repo: 20 accounts made yesterday star within 20 seconds and do nothing else all month
    for a in range(1, 21):
        ts = T + dt.timedelta(seconds=a)
        stars.append((a, "fake/repo", ts, ts.date()))
        act.append((a, 1, 1, 1, 1, 1))
        born.append((a, int(ts.timestamp()) - DAY))
    repo_day.append(("fake/repo", T.date(), 0, 0, 0, 20))
    # real/repo: 20 busy, old accounts, one star a day
    for k, a in enumerate(range(101, 121)):
        ts = T + dt.timedelta(days=k)
        stars.append((a, "real/repo", ts, ts.date()))
        act.append((a, 100, 5, 4, 30, 20))
        born.append((a, int(ts.timestamp()) - 1000 * DAY))
        repo_day.append(("real/repo", ts.date(), 1, 2, 3, 5))
    # too small to be scored
    stars += [(a, "tiny/repo", T, T.date()) for a in range(101, 106)]
    f = features.repo_features(
        spark,
        spark.createDataFrame(stars, "actor_id long, repo_name string, created_at timestamp, day date"),
        spark.createDataFrame(act, "actor_id long, n_events long, n_stars long, n_types long, n_repos long, n_days long"),
        spark.createDataFrame(born, "actor_id long, created_ts long"),
        spark.createDataFrame(repo_day, "repo_name string, day date, n_forks long, n_pushes long, "
                                        "n_collab long, n_actors long"),
        min_stars=20).toPandas().set_index("repo_name")
    assert set(f.index) == {"fake/repo", "real/repo"}

    fake, real = f.loc["fake/repo"], f.loc["real/repo"]
    assert fake.n_stars == 20 and fake.n_stargazers == 20
    assert fake.p_low_activity == 1.0 and fake.p_star_only == 1.0 and fake.p_one_day == 1.0
    assert abs(fake.med_age_days - 1.0) < 1e-6 and fake.p_age_lt_30d == 1.0
    assert fake.n_star_days == 1 and fake.p_max_1d == 1.0
    assert fake.med_gap_s == 1 and fake.p_gap_le_60s == 1.0
    assert abs(fake.span_hours - 19 / 3600) < 1e-9
    assert fake.forks_per_star == 0 and fake.actor_days_per_star == 1.0

    assert real.p_low_activity == 0.0 and real.p_star_only == 0.0 and real.med_events == 100
    assert abs(real.med_age_days - 1000.0) < 1e-6 and real.p_age_lt_1y == 0.0
    assert real.n_star_days == 20 and real.p_max_1d == 0.05
    assert real.med_gap_s == DAY and real.p_gap_le_60s == 0.0
    assert real.forks_per_star == 1.0 and real.pushes_per_star == 2.0
    assert real.collab_per_star == 3.0 and real.actor_days_per_star == 5.0

    graph = pd.DataFrame({"repo_name": ["fake/repo"], "n_lockstep": [20], "p_lockstep": [1.0], "n_groups": [1],
                          "p_top_group": [1.0], "risk_propagated": [0.9], "p_max_1h": [1.0], "n_active_hours": [1],
                          "first_star": [pd.Timestamp("2024-07-05")], "last_star": [pd.Timestamp("2024-07-05")]})
    full = features.add_graph(f.reset_index(), graph).set_index("repo_name")
    assert full.loc["fake/repo", "n_lockstep"] == 20
    assert full.loc["real/repo", "n_lockstep"] == 0 and full.loc["real/repo", "risk_propagated"] == 0
    assert not full[features.ALL].isna().any().any()
