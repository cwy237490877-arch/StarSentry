"""Lockstep groups on the account-repo graph.

Each account is the set of (repo, day) pairs it starred. Two accounts are linked when those sets
overlap heavily (Jaccard). Connected components of the links are the groups.

Finding the pairs without comparing every account with every other one:
1. MinHash signature per account (Spark SQL aggregate, one min per hash function).
2. LSH banding: accounts that share a band hash land in the same bucket.
3. Candidate pairs inside each bucket. A large bucket is near a clique, so each member is only
   paired with a few hub members instead of all of them.
4. Exact Jaccard for every candidate pair; keep the pairs above a floor.

Connected components run on the driver with SciPy. GraphFrames needs a checkpoint directory,
which Spark cannot write on Windows without winutils; the edge list is small enough for one machine.
"""
import numpy as np
import pandas as pd
from pyspark.sql import Window, functions as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MIN_TOKENS = 5       # an account needs this many (repo, day) pairs to be compared
MAX_TOKENS = 2000    # accounts above this are mass-starring tools; set overlap means little
ROWS = 3             # hash functions per band
BANDS = 20           # bands; P(candidate) = 1 - (1 - s^ROWS)^BANDS
SMALL_BUCKET = 20    # buckets up to this size: all pairs
HUBS = 5             # larger buckets: every member against this many hubs
JACCARD_FLOOR = 0.2  # edges below this are not kept


def tokens(stars):
    tok = (stars.select("actor_id", F.concat_ws("|", "repo_name", F.col("day").cast("string")).alias("tok"))
           .distinct())
    n = tok.groupBy("actor_id").agg(F.count("*").alias("n_tok"))
    keep = n.where((F.col("n_tok") >= MIN_TOKENS) & (F.col("n_tok") <= MAX_TOKENS))
    return tok.join(keep, "actor_id")


def signatures(tok):
    hashes = [F.min(F.xxhash64("tok", F.lit(i))).alias(f"h{i}") for i in range(ROWS * BANDS)]
    return tok.groupBy("actor_id").agg(*hashes)


def candidate_pairs(sig):
    bands = F.array(*[
        F.struct(F.lit(j).alias("band"),
                 F.xxhash64(*[F.col(f"h{j * ROWS + k}") for k in range(ROWS)]).alias("bh"))
        for j in range(BANDS)])
    b = sig.select("actor_id", F.explode(bands).alias("x")).select("actor_id", "x.band", "x.bh")
    w = Window.partitionBy("band", "bh")
    b = (b.withColumn("n", F.count("*").over(w))
         .where(F.col("n") >= 2)
         .withColumn("rn", F.row_number().over(w.orderBy("actor_id"))))
    left = b.alias("l")
    right = b.alias("r")
    cond = ((F.col("l.band") == F.col("r.band")) & (F.col("l.bh") == F.col("r.bh"))
            & (F.col("l.actor_id") != F.col("r.actor_id"))
            & (((F.col("l.n") <= SMALL_BUCKET) & (F.col("l.actor_id") < F.col("r.actor_id")))
               | ((F.col("l.n") > SMALL_BUCKET) & (F.col("r.rn") <= HUBS))))
    return (left.join(right, cond)
            .select(F.least("l.actor_id", "r.actor_id").alias("a"),
                    F.greatest("l.actor_id", "r.actor_id").alias("b"))
            .distinct())


def edges(stars):
    """Verified account pairs with their exact Jaccard similarity."""
    tok = tokens(stars).cache()
    pairs = candidate_pairs(signatures(tok))
    ta = tok.select(F.col("actor_id").alias("a"), "tok", F.col("n_tok").alias("na"))
    tb = tok.select(F.col("actor_id").alias("b"), "tok", F.col("n_tok").alias("nb"))
    inter = (pairs.join(ta, "a").join(tb, ["b", "tok"])
             .groupBy("a", "b").agg(F.count("*").alias("inter"), F.first("na").alias("na"),
                                    F.first("nb").alias("nb")))
    out = inter.withColumn("jaccard", F.col("inter") / (F.col("na") + F.col("nb") - F.col("inter")))
    return out.where(F.col("jaccard") >= JACCARD_FLOOR), tok


def groups(edge_df: pd.DataFrame, threshold=0.5, min_size=10) -> pd.DataFrame:
    """Connected components over edges with Jaccard >= threshold. Returns actor_id, group_id, group_size."""
    e = edge_df[edge_df.jaccard >= threshold]
    if e.empty:
        return pd.DataFrame({"actor_id": pd.Series(dtype="int64"), "group_id": pd.Series(dtype="int64"),
                             "group_size": pd.Series(dtype="int64")})
    ids, inv = np.unique(np.concatenate([e.a.values, e.b.values]), return_inverse=True)
    n = len(ids)
    ia, ib = inv[:len(e)], inv[len(e):]
    g = coo_matrix((np.ones(len(e), dtype=np.int8), (ia, ib)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab)
    out = pd.DataFrame({"actor_id": ids, "group_id": lab, "group_size": size[lab]})
    return out[out.group_size >= min_size].reset_index(drop=True)


REPO_FEATURES_SQL = """
WITH s AS (
  SELECT st.repo_name, st.actor_id, st.created_at, g.group_id
  FROM stars st LEFT JOIN lock_accounts g ON st.actor_id = g.actor_id
),
per_group AS (
  SELECT repo_name, group_id, count(*) AS n FROM s WHERE group_id IS NOT NULL GROUP BY repo_name, group_id
),
top_group AS (
  SELECT repo_name, max(n) AS n_top_group, count(*) AS n_groups FROM per_group GROUP BY repo_name
),
hourly AS (
  SELECT repo_name, date_trunc('hour', created_at) AS h, count(*) AS n FROM s GROUP BY repo_name, date_trunc('hour', created_at)
),
burst AS (
  SELECT repo_name, max(n) AS max_stars_1h, count(*) AS n_active_hours FROM hourly GROUP BY repo_name
)
SELECT r.repo_name, r.n_stars, r.n_lockstep,
       r.n_lockstep / r.n_stars                 AS p_lockstep,
       coalesce(t.n_groups, 0)                  AS n_groups,
       coalesce(t.n_top_group, 0) / r.n_stars   AS p_top_group,
       b.max_stars_1h / r.n_stars               AS p_max_1h,
       b.n_active_hours,
       r.first_star, r.last_star
FROM (SELECT repo_name, count(*) AS n_stars,
             sum(CASE WHEN group_id IS NOT NULL THEN 1 ELSE 0 END) AS n_lockstep,
             min(created_at) AS first_star, max(created_at) AS last_star
      FROM s GROUP BY repo_name) r
LEFT JOIN top_group t ON r.repo_name = t.repo_name
LEFT JOIN burst b ON r.repo_name = b.repo_name
"""

# Two rounds of propagation: a repo is as risky as its stargazers, an account as risky as the
# repos it stars. Accounts too small to be compared in the lockstep step still get a score.
PROPAGATE_SQL = """
WITH repo_risk AS (
  SELECT repo_name, p_lockstep AS risk, n_stars FROM repo_features WHERE n_stars >= {min_repo_stars}
),
actor_risk AS (
  SELECT st.actor_id, avg(rr.risk) AS risk, count(*) AS n
  FROM stars st JOIN repo_risk rr ON st.repo_name = rr.repo_name
  GROUP BY st.actor_id
)
SELECT st.repo_name, avg(coalesce(ar.risk, 0)) AS risk_propagated
FROM stars st LEFT JOIN actor_risk ar ON st.actor_id = ar.actor_id
GROUP BY st.repo_name
"""


def repo_features(spark, stars, lock_accounts, min_repo_stars=20):
    stars.createOrReplaceTempView("stars")
    lock_accounts.createOrReplaceTempView("lock_accounts")
    feats = spark.sql(REPO_FEATURES_SQL).cache()
    feats.createOrReplaceTempView("repo_features")
    prop = spark.sql(PROPAGATE_SQL.format(min_repo_stars=min_repo_stars))
    return feats.join(prop, "repo_name", "left")
