"""Online lockstep detection, one micro-batch at a time.

At each tick the detector only sees stars that happened before the tick. For every repo that
collected at least MIN_BURST stars in the last 24 hours it asks: did these stargazers also star
the same other repos during the last 7 days?

  shared repo    another repo starred by at least max(MIN_SHARED, SHARE * burst size) of the
                 burst's stargazers
  cohesive       a stargazer that starred at least MIN_SUPPORT of the shared repos

A repo is alerted when it has at least MIN_COHESIVE cohesive stargazers and they are at least
SHARE of the burst. Each repo is alerted once. Only repos that received a star in the last ACTIVE_HOURS
are checked, which keeps a tick cheap.

`score_tick` is the body of a micro-batch: the same function is called by the local replay driver
(scripts/replay.py) and by the Structured Streaming entry point (scripts/stream_structured.py).
"""
import datetime as dt

from .spark import from_pandas

MIN_BURST = 20        # stars in the last 24 h before a repo is looked at
MIN_SHARED = 10       # stargazers two repos must share
SHARE = 0.3           # ... and as a share of the burst
MIN_SUPPORT = 2       # shared repos a stargazer must have starred to count as cohesive
MIN_COHESIVE = 20     # cohesive stargazers needed for an alert
MAX_ACTOR_REPOS = 500  # accounts above this in 7 days are skipped in the overlap join
BURST_HOURS = 24
ACTIVE_HOURS = 3      # only repos that got a star this recently are re-checked
HISTORY_DAYS = 7

# Step 1: bursts that are worth a look. Small result, taken to the driver.
CAND_SQL = """
WITH recent AS (
  SELECT repo_name, actor_id, min(created_at) AS ts
  FROM stars WHERE created_at >= TIMESTAMP '{t_recent}' AND created_at < TIMESTAMP '{t1}'
  GROUP BY repo_name, actor_id
),
active AS (
  SELECT DISTINCT repo_name FROM stars
  WHERE created_at >= TIMESTAMP '{t_active}' AND created_at < TIMESTAMP '{t1}'
),
cand AS (
  SELECT r.repo_name, count(*) AS n_recent, min(r.ts) AS burst_start
  FROM recent r LEFT SEMI JOIN active ac ON r.repo_name = ac.repo_name
  GROUP BY r.repo_name HAVING count(*) >= {min_burst}
)
SELECT r.repo_name, r.actor_id, c.n_recent, unix_timestamp(c.burst_start) AS burst_ts
FROM recent r JOIN cand c ON r.repo_name = c.repo_name
"""

# Step 2: do the stargazers of each burst share other repos? `s` is broadcast, so the 7-day
# history is scanned once per use and only rows of these accounts survive the join.
SCORE_SQL = """
WITH s_actors AS (SELECT DISTINCT actor_id FROM s),
hist AS (
  SELECT /*+ BROADCAST(a) */ DISTINCT st.actor_id, st.repo_name
  FROM stars st JOIN s_actors a ON st.actor_id = a.actor_id
  WHERE st.created_at >= TIMESTAMP '{t_hist}' AND st.created_at < TIMESTAMP '{t1}'
),
light AS (
  SELECT actor_id FROM hist GROUP BY actor_id HAVING count(*) <= {max_actor_repos}
),
sh AS (
  SELECT s.repo_name, s.n_recent, s.actor_id, h.repo_name AS other
  FROM s JOIN light l ON s.actor_id = l.actor_id
         JOIN hist h ON s.actor_id = h.actor_id AND h.repo_name <> s.repo_name
),
shared AS (
  SELECT repo_name, other FROM sh
  GROUP BY repo_name, other, n_recent
  HAVING count(*) >= greatest({min_shared}, {share} * n_recent)
),
cohesive AS (
  SELECT sh.repo_name, sh.actor_id
  FROM sh JOIN shared x ON sh.repo_name = x.repo_name AND sh.other = x.other
  GROUP BY sh.repo_name, sh.actor_id HAVING count(*) >= {min_support}
),
agg AS (SELECT repo_name, count(*) AS n_cohesive FROM cohesive GROUP BY repo_name),
nshared AS (SELECT repo_name, count(*) AS n_shared_repos FROM shared GROUP BY repo_name)
SELECT a.repo_name, a.n_cohesive, n.n_shared_repos
FROM agg a JOIN nshared n ON a.repo_name = n.repo_name
WHERE a.n_cohesive >= {min_cohesive}
"""


def _ts(t):
    return t.strftime("%Y-%m-%d %H:%M:%S")


def utc(epoch_seconds):
    """Epoch seconds -> naive UTC datetime."""
    return dt.datetime.fromtimestamp(int(epoch_seconds), dt.timezone.utc).replace(tzinfo=None)


def prepare(stars):
    """Sort and cache the star log by time, so a time filter skips most of the cache."""
    return (stars.select("repo_name", "actor_id", "created_at")
            .repartitionByRange(128, "created_at").sortWithinPartitions("created_at").cache())


def score_tick(spark, tick_end, alerted):
    """Run the rule for the micro-batch that ends at `tick_end` (UTC, naive).

    Expects a temp view `stars(repo_name, actor_id, created_at)` holding everything seen so far.
    `alerted` is the set of repos already alerted. Returns new alerts as a list of dicts.
    """
    fmt = dict(
        t1=_ts(tick_end), t_recent=_ts(tick_end - dt.timedelta(hours=BURST_HOURS)),
        t_hist=_ts(tick_end - dt.timedelta(days=HISTORY_DAYS)),
        t_active=_ts(tick_end - dt.timedelta(hours=ACTIVE_HOURS)), min_burst=MIN_BURST, min_shared=MIN_SHARED,
        share=SHARE, min_support=MIN_SUPPORT, min_cohesive=MIN_COHESIVE, max_actor_repos=MAX_ACTOR_REPOS)
    s = spark.sql(CAND_SQL.format(**fmt)).toPandas()
    s = s[~s.repo_name.isin(alerted)]
    if s.empty:
        return []
    cand = s.drop_duplicates("repo_name").set_index("repo_name")[["n_recent", "burst_ts"]]
    from_pandas(spark, s[["repo_name", "actor_id", "n_recent"]]).createOrReplaceTempView("s")
    out = []
    for r in spark.sql(SCORE_SQL.format(**fmt)).collect():
        n_recent = int(cand.loc[r.repo_name, "n_recent"])
        if r.n_cohesive / n_recent < SHARE:
            continue
        out.append({"repo_name": r.repo_name, "n_recent": n_recent,
                    "burst_start": utc(cand.loc[r.repo_name, "burst_ts"]), "n_cohesive": int(r.n_cohesive),
                    "n_shared_repos": int(r.n_shared_repos), "p_cohesive": r.n_cohesive / n_recent,
                    "alert_time": tick_end})
    return out


def snapshot_tick(spark, tick_end, index=None):
    """Snapshot every active candidate using strictly earlier events."""
    from .snapshots import ReplayIndex
    if index is None:
        index = ReplayIndex.read(spark, tick_end - dt.timedelta(days=8), tick_end)
    return index.at(tick_end)
