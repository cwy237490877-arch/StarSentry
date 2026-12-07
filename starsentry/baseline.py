"""StarScout's low-activity heuristic, reproduced in Spark SQL.

Paper definition: an account whose only activity is one star, plus at most one other event in
the same repo on the same day. A repo is flagged once it has at least 50 such stars.

Difference from the paper: StarScout looks at an account's whole history since 2019. We only see
the window that was ingested (one month), so an account that was active before or after the
window still looks low-activity here. That makes this version flag more accounts.
"""
from . import config

LOW_ACTIVITY_ACTORS_SQL = """
SELECT actor_id
FROM actor_activity
WHERE n_stars = 1 AND n_events <= 2 AND n_repos = 1 AND n_days = 1
"""

REPO_SCORES_SQL = """
SELECT s.repo_name,
       count(*)                                              AS n_stars,
       count(DISTINCT s.actor_id)                            AS n_stargazers,
       sum(CASE WHEN l.actor_id IS NOT NULL THEN 1 ELSE 0 END) AS n_low_activity,
       min(s.created_at)                                     AS first_star,
       max(s.created_at)                                     AS last_star
FROM stars s
LEFT JOIN low_actors l ON s.actor_id = l.actor_id
GROUP BY s.repo_name
"""


def repo_scores(spark, stars, actor_activity):
    stars.createOrReplaceTempView("stars")
    actor_activity.createOrReplaceTempView("actor_activity")
    spark.sql(LOW_ACTIVITY_ACTORS_SQL).createOrReplaceTempView("low_actors")
    df = spark.sql(REPO_SCORES_SQL)
    return df.selectExpr("*", "n_low_activity / n_stars AS p_low_activity",
                         f"n_low_activity >= {config.MIN_FAKE_STARS} AS flagged")
