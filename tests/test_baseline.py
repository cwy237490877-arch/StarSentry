import datetime as dt
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import baseline, evaluate, spark as sp, tables  # noqa: E402

T = dt.datetime(2024, 7, 10, 12, 0, tzinfo=dt.timezone.utc)


def ev(i, typ, actor, repo, minutes=0, days=0):
    return (i, typ, actor, f"u{actor}", hash(repo) % 10**6, repo, T + dt.timedelta(minutes=minutes, days=days))


@pytest.fixture(scope="module")
def spark():
    s = sp.session(app="test", cores=2, memory="2g", shuffle=2)
    yield s
    s.stop()


def test_low_activity_rule(spark):
    rows, i = [], 0
    # 60 throwaway accounts: one star on bad/repo, nothing else
    for a in range(1, 61):
        i += 1
        rows.append(ev(i, "WatchEvent", a, "bad/repo", minutes=a))
    # account 100: one star plus one fork in the same repo on the same day -> still low activity
    rows += [ev(1000, "WatchEvent", 100, "bad/repo"), ev(1001, "ForkEvent", 100, "bad/repo", minutes=5)]
    # account 200: one star but active elsewhere -> not low activity
    rows += [ev(2000, "WatchEvent", 200, "bad/repo"), ev(2001, "PushEvent", 200, "own/code", days=1)]
    # account 300: two stars -> not low activity
    rows += [ev(3000, "WatchEvent", 300, "bad/repo"), ev(3001, "WatchEvent", 300, "good/repo")]
    # good/repo: 3 more stars from normal accounts
    for a in (301, 302, 303):
        rows += [ev(4000 + a, "WatchEvent", a, "good/repo"), ev(5000 + a, "PushEvent", a, "x/y", days=2),
                 ev(6000 + a, "IssuesEvent", a, "x/z", days=3)]
    events = spark.createDataFrame(rows, "event_id long, type string, actor_id long, actor_login string, "
                                         "repo_id long, repo_name string, created_at timestamp")
    t = tables.build(spark, events)
    out = {r.repo_name: r for r in baseline.repo_scores(spark, t["stars"], t["actor_activity"]).collect()}
    assert out["bad/repo"].n_stars == 63
    assert out["bad/repo"].n_low_activity == 61
    assert out["bad/repo"].flagged is True
    assert out["good/repo"].n_low_activity == 0
    assert out["good/repo"].flagged is False


def test_metrics():
    m = evaluate.prf([1, 1, 0, 0], [1, 0, 1, 0])
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert evaluate.precision_at_k([0.9, 0.8, 0.1], [1, 0, 1], ks=(2,)) == {"p@2": 0.5}
