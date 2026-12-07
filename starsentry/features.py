"""Repo-level features for the supervised model.

One row per repo with at least `min_stars` stars in the month. The features come in four groups,
so the model can be trained with and without each of them:

  behaviour  who the stargazers are: how little else they did in the month, how old the accounts are
  burst      how the stars arrived: how many, over how many hours and days, how close together
  activity   what else happened in the repo on the days it got stars: forks, pushes, issues
  graph      lockstep groups among the stargazers (from starsentry.graph)

Account age. GitHub hands out account ids in order of creation. The StarScout package holds the
profile of about 17,000 accounts with their id and creation time; among them a larger id is never
an older account, and interpolating between them gives the creation time of any other id to within
a day (see `creation_anchors`). GH Archive itself has no account creation time.
"""
import json

import numpy as np
import pandas as pd

from . import config

GROUPS = {
    "behaviour": ["p_low_activity", "p_star_only", "p_one_day", "p_heavy_starrer", "med_events",
                  "med_stars_given", "med_repos", "med_age_days", "p_age_lt_30d", "p_age_lt_1y"],
    "burst": ["n_stars", "n_stargazers", "n_star_days", "p_max_1d", "p_max_1h", "n_active_hours",
              "span_hours", "spread_hours", "med_gap_s", "p_gap_le_60s"],
    "activity": ["forks_per_star", "pushes_per_star", "collab_per_star", "actor_days_per_star"],
    "graph": ["n_lockstep", "p_lockstep", "n_groups", "p_top_group", "risk_propagated"],
}
ALL = [c for g in GROUPS.values() for c in g]
# Heavy-tailed columns; the linear model sees log(1 + x) of these.
LOG = ["med_events", "med_stars_given", "med_repos", "med_age_days", "n_stars", "n_stargazers",
       "n_active_hours", "span_hours", "spread_hours", "med_gap_s", "forks_per_star", "pushes_per_star",
       "collab_per_star", "actor_days_per_star", "n_lockstep", "n_groups"]


def creation_anchors(snapshot="250101"):
    """(id, created) pairs from the account profiles in the StarScout package, sorted by id.

    `created` is epoch seconds. Profiles that could not be fetched (deleted accounts) are skipped.
    """
    rows = []
    for name in ("fake_user_info.csv", "sample_user_info.csv"):
        raw = pd.read_csv(f"{config.LABELS}/{snapshot}/{name}", usecols=["raw_response"]).raw_response.dropna()
        for text in raw:
            try:
                j = json.loads(text)
            except ValueError:
                continue
            if isinstance(j, dict) and j.get("id") and j.get("created_at"):
                rows.append((int(j["id"]), pd.Timestamp(j["created_at"]).timestamp()))
    a = pd.DataFrame(rows, columns=["id", "created"]).drop_duplicates("id").sort_values("id")
    return a.reset_index(drop=True)


def estimate_created(ids, anchors):
    """Creation time (epoch seconds) of each account id, by interpolation between the anchors.

    Ids outside the anchors' range get the nearest anchor's time.
    """
    created = np.maximum.accumulate(anchors.created.to_numpy(dtype="float64"))  # never decreasing
    return np.interp(np.asarray(ids, dtype="float64"), anchors.id.to_numpy(dtype="float64"), created)


# Expects the views stars(repo_name, actor_id, created_at, day),
# act(actor_id, n_events, n_stars, n_types, n_repos, n_days), born(actor_id, created_ts) and
# repo_day(repo_name, day, n_forks, n_pushes, n_collab, n_actors).
FEATURES_SQL = """
WITH big AS (
  SELECT repo_name FROM stars GROUP BY repo_name HAVING count(*) >= {min_stars}
),
s AS (
  SELECT /*+ BROADCAST(b) */ st.repo_name, st.actor_id, st.created_at, st.day
  FROM stars st JOIN big b ON st.repo_name = b.repo_name
),
gazer AS (
  SELECT repo_name, actor_id, min(created_at) AS ts FROM s GROUP BY repo_name, actor_id
),
gz AS (
  SELECT g.repo_name, a.n_events, a.n_stars AS given, a.n_types, a.n_repos, a.n_days,
         greatest((unix_timestamp(g.ts) - c.created_ts) / 86400D, 0D) AS age_days
  FROM gazer g JOIN act a ON g.actor_id = a.actor_id
               LEFT JOIN born c ON g.actor_id = c.actor_id
),
behaviour AS (
  SELECT repo_name,
         count(*)                                                        AS n_stargazers,
         avg(CASE WHEN given = 1 AND n_events <= 2 AND n_repos = 1 AND n_days = 1
                  THEN 1D ELSE 0D END)                                 AS p_low_activity,
         avg(CASE WHEN n_types = 1 THEN 1D ELSE 0D END)                AS p_star_only,
         avg(CASE WHEN n_days = 1 THEN 1D ELSE 0D END)                 AS p_one_day,
         avg(CASE WHEN given >= 50 THEN 1D ELSE 0D END)                AS p_heavy_starrer,
         percentile_approx(n_events, 0.5)                                AS med_events,
         percentile_approx(given, 0.5)                                   AS med_stars_given,
         percentile_approx(n_repos, 0.5)                                 AS med_repos,
         percentile_approx(age_days, 0.5)                                AS med_age_days,
         avg(CASE WHEN age_days < 30 THEN 1D ELSE 0D END)              AS p_age_lt_30d,
         avg(CASE WHEN age_days < 365 THEN 1D ELSE 0D END)             AS p_age_lt_1y
  FROM gz GROUP BY repo_name
),
gaps AS (
  SELECT repo_name,
         unix_timestamp(created_at)
           - lag(unix_timestamp(created_at)) OVER (PARTITION BY repo_name ORDER BY created_at) AS gap
  FROM s
),
gap AS (
  SELECT repo_name, percentile_approx(gap, 0.5) AS med_gap_s,
         avg(CASE WHEN gap <= 60 THEN 1D ELSE 0D END) AS p_gap_le_60s
  FROM gaps WHERE gap IS NOT NULL GROUP BY repo_name
),
daily AS (
  SELECT repo_name, day, count(*) AS n FROM s GROUP BY repo_name, day
),
days AS (
  SELECT repo_name, sum(n) AS n_stars, count(*) AS n_star_days, max(n) / sum(n) AS p_max_1d
  FROM daily GROUP BY repo_name
),
span AS (
  SELECT repo_name,
         (max(unix_timestamp(created_at)) - min(unix_timestamp(created_at))) / 3600D AS span_hours,
         percentile_approx(unix_timestamp(created_at), array(0.1, 0.9))               AS q
  FROM s GROUP BY repo_name
),
actv AS (
  SELECT /*+ BROADCAST(b) */ d.repo_name, sum(d.n_forks) AS n_forks, sum(d.n_pushes) AS n_pushes,
         sum(d.n_collab) AS n_collab, sum(d.n_actors) AS n_actor_days
  FROM repo_day d JOIN big b ON d.repo_name = b.repo_name GROUP BY d.repo_name
)
SELECT b.*, d.n_stars, d.n_star_days, d.p_max_1d, g.med_gap_s, g.p_gap_le_60s,
       sp.span_hours, (sp.q[1] - sp.q[0]) / 3600D AS spread_hours,
       coalesce(a.n_forks, 0) / d.n_stars      AS forks_per_star,
       coalesce(a.n_pushes, 0) / d.n_stars     AS pushes_per_star,
       coalesce(a.n_collab, 0) / d.n_stars     AS collab_per_star,
       coalesce(a.n_actor_days, 0) / d.n_stars AS actor_days_per_star
FROM behaviour b
JOIN days d ON b.repo_name = d.repo_name
JOIN span sp ON b.repo_name = sp.repo_name
LEFT JOIN gap g ON b.repo_name = g.repo_name
LEFT JOIN actv a ON b.repo_name = a.repo_name
"""


def repo_features(spark, stars, actor_activity, actor_created, repo_day, min_stars=20):
    """Behaviour, burst and activity features. The graph group is joined on by the caller."""
    stars.createOrReplaceTempView("stars")
    actor_activity.createOrReplaceTempView("act")
    actor_created.createOrReplaceTempView("born")
    repo_day.createOrReplaceTempView("repo_day")
    return spark.sql(FEATURES_SQL.format(min_stars=min_stars))


TOP_GROUP_SQL = """
SELECT repo_name, max_by(group_id, n) AS top_group
FROM (SELECT st.repo_name, g.group_id, count(*) AS n
      FROM stars st JOIN lock_accounts g ON st.actor_id = g.actor_id
      GROUP BY st.repo_name, g.group_id)
GROUP BY repo_name
"""


def top_group(spark, stars, lock_accounts):
    """The lockstep group that gave each repo most stars. Not a feature: it keeps repos of the same
    group in the same cross-validation fold."""
    stars.createOrReplaceTempView("stars")
    lock_accounts.createOrReplaceTempView("lock_accounts")
    return spark.sql(TOP_GROUP_SQL)


def add_graph(feats: pd.DataFrame, graph: pd.DataFrame, groups: pd.DataFrame = None) -> pd.DataFrame:
    """Join the graph table (pandas) and fill the gaps a repo without any group leaves."""
    cols = ["repo_name", "n_lockstep", "p_lockstep", "n_groups", "p_top_group", "risk_propagated",
            "p_max_1h", "n_active_hours", "first_star", "last_star"]
    out = feats.merge(graph[cols], on="repo_name", how="left")
    out[ALL] = out[ALL].astype("float64").fillna(0.0)
    if groups is not None:
        out = out.merge(groups, on="repo_name", how="left")
        out["top_group"] = out.top_group.fillna(-1).astype("int64")
    return out


def fold_of(df: pd.DataFrame, k=5):
    """Cross-validation fold per repo. Use the main lockstep group (most stars), or the owner
    for repos without a group. Repos of one owner can therefore span folds."""
    owner = df.repo_name.str.split("/").str[0]
    key = pd.Series(np.where(df.top_group >= 0, "group " + df.top_group.astype(str), "owner " + owner))
    return (pd.util.hash_pandas_object(key, index=False) % k).to_numpy().astype("int64")
