"""Build the star table and the account activity table from raw events (Spark SQL)."""

STARS_SQL = """
SELECT actor_id, actor_login, repo_id, repo_name, created_at,
       to_date(created_at) AS day
FROM events
WHERE type = 'WatchEvent' AND actor_id IS NOT NULL AND repo_name IS NOT NULL
"""

# One row per account: how much it did in the window, and how concentrated that activity was.
ACTIVITY_SQL = """
SELECT actor_id,
       max(actor_login)                                         AS actor_login,
       count(*)                                                 AS n_events,
       sum(CASE WHEN type = 'WatchEvent' THEN 1 ELSE 0 END)     AS n_stars,
       count(DISTINCT type)                                     AS n_types,
       count(DISTINCT repo_name)                                AS n_repos,
       count(DISTINCT to_date(created_at))                      AS n_days,
       min(created_at)                                          AS first_seen,
       max(created_at)                                          AS last_seen
FROM events
WHERE actor_id IS NOT NULL
GROUP BY actor_id
"""

# One row per repo and day: all stars and everything else that happened in the repo.
REPO_DAY_SQL = """
SELECT repo_name, to_date(created_at) AS day,
       sum(CASE WHEN type = 'WatchEvent' THEN 1 ELSE 0 END)  AS n_stars,
       sum(CASE WHEN type = 'ForkEvent' THEN 1 ELSE 0 END)   AS n_forks,
       sum(CASE WHEN type = 'PushEvent' THEN 1 ELSE 0 END)   AS n_pushes,
       sum(CASE WHEN type IN ('IssuesEvent','IssueCommentEvent','PullRequestEvent',
                              'PullRequestReviewEvent','PullRequestReviewCommentEvent')
                THEN 1 ELSE 0 END)                           AS n_collab,
       count(DISTINCT actor_id)                              AS n_actors
FROM events
WHERE repo_name IS NOT NULL
GROUP BY repo_name, to_date(created_at)
HAVING sum(CASE WHEN type = 'WatchEvent' THEN 1 ELSE 0 END) > 0
"""


def build(spark, events):
    events.createOrReplaceTempView("events")
    return {
        # Count one star per account, repository and timestamp. Activity totals use
        # all event rows.
        "stars": spark.sql(STARS_SQL).dropDuplicates(["actor_id", "repo_name", "created_at"]),
        "actor_activity": spark.sql(ACTIVITY_SQL),
        "repo_day": spark.sql(REPO_DAY_SQL),
    }
