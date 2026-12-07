"""Hourly features from a time-indexed Spark extract. Bound every event slice at the tick."""
import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix

from . import online

DAY = 86400
SHARES = np.array([0.2, 0.3, 0.4, 0.5])
COHESION = ["n_cohesive", "p_cohesive", "n_shared_repos", "max_shared_share", "p_heavy_7d"]
BURST = ["n_recent", "burst_age_h", "n_last_1h", "n_last_3h", "med_gap_s",
         "p_gap_le_60s", "p_max_1h", "repo_stars_before_burst_7d"]
ACCOUNT = ["med_age_days", "p_age_lt_30d", "med_repos_7d"]
OUTPUT = ["repo_id", "burst_start"] + BURST + ACCOUNT + COHESION + ["n_cohesive_20", "n_cohesive_40", "n_cohesive_50"]


@njit
def summarize(tick, repos, actors, times, newest, born, ptr, neighbours,
              repo_ptr, repo_times, shares, min_shared, min_support, max_actor):
    # The recent list is unique by (repo, actor). The CSR holds one entry per
    # (actor, repo) in the seven-day prefix, so an actor counts once per neighbour.
    rows = np.empty((len(repos) // 10 + 1, 21))
    degree = np.diff(ptr)
    counts = np.zeros(len(repo_ptr) - 1, np.int32)
    used = np.empty(len(counts), np.int32)
    first = nrows = 0
    while first < len(repos):
        repo = repos[first]
        end = first + 1
        while end < len(repos) and repos[end] == repo:
            end += 1
        n = end - first
        if n >= 10 and newest[first:end].max() >= tick - 10800:
            g = actors[first:end]
            t = times[first:end]
            distinct = degree[g]
            n_used = 0
            for actor in g:
                if degree[actor] <= max_actor:
                    for other in neighbours[ptr[actor]:ptr[actor+1]]:
                        if other != repo:
                            if counts[other] == 0:
                                used[n_used] = other
                                n_used += 1
                            counts[other] += 1
            bounds = np.maximum(min_shared, shares*n)
            cohesive = np.zeros(4, np.int64)
            n_shared = maximum = 0
            for other in used[:n_used]:
                maximum = max(maximum, counts[other])
                n_shared += counts[other] >= bounds[1]
            for actor in g:
                if degree[actor] > max_actor:
                    continue
                support = np.zeros(4, np.int32)
                for other in neighbours[ptr[actor]:ptr[actor+1]]:
                    if other != repo and counts[other] >= bounds[0]:
                        for k in range(4):
                            support[k] += counts[other] >= bounds[k]
                cohesive += support >= min_support
            for other in used[:n_used]:
                counts[other] = 0
            # Burst shape uses the first star from each distinct recent stargazer.
            sorted_t = np.sort(t)
            burst = sorted_t[0]
            gaps = np.diff(sorted_t)
            ages = np.maximum(0., (t - born[g]) / 86400.)
            history = repo_times[repo_ptr[repo]:repo_ptr[repo+1]]
            before = np.searchsorted(history, burst) - np.searchsorted(history, burst-7*86400)
            hours = (t - (tick-86400)) // 3600
            row = rows[nrows]
            row[0], row[1] = repo, burst
            row[2], row[3] = n, (tick-burst)/3600.
            row[4], row[5] = np.sum(t>=tick-3600), np.sum(t>=tick-10800)
            row[6], row[7] = np.median(gaps), np.mean(gaps<=60)
            row[8], row[9] = np.bincount(hours).max()/n, before
            row[10], row[11], row[12] = np.median(ages), np.mean(ages<30.), np.median(distinct)
            row[13], row[14], row[15] = cohesive[1], cohesive[1]/n, n_shared
            row[16], row[17] = maximum/n, np.mean(distinct>max_actor)
            row[18], row[19], row[20] = cohesive[0], cohesive[2], cohesive[3]
            nrows += 1
        first = end
    return rows[:nrows]


class ReplayIndex:
    """Index raw timestamps and IDs for a block. No month-end feature is loaded."""
    def __init__(self, frame):
        frame = frame.sort_values("epoch", kind="stable")
        self.ts = frame.epoch.to_numpy(np.int64)
        r, self.names = pd.factorize(frame.repo_name)
        a, actor_names = pd.factorize(frame.actor_id)
        self.repo = r.astype(np.int32)
        self.actor = a.astype(np.int32)
        self.born = np.empty(len(actor_names), dtype=np.int64)
        if frame.created_ts.isna().any():
            raise ValueError("Missing reference creation time")
        self.born[a] = frame.created_ts.to_numpy(np.int64)
        by_repo = np.lexsort((self.ts, self.repo))
        self.repo_times = self.ts[by_repo]
        self.repo_ptr = np.r_[0, np.cumsum(np.bincount(self.repo, minlength=len(self.names)))]

    @classmethod
    def read(cls, spark, start, stop):
        frame = spark.sql("""
            SELECT s.repo_name, s.actor_id, unix_timestamp(s.created_at) AS epoch, a.created_ts
            FROM stars s LEFT JOIN actor_created a ON s.actor_id = a.actor_id
            WHERE s.created_at >= TIMESTAMP '{start}' AND s.created_at < TIMESTAMP '{stop}'
        """.format(start=start, stop=stop)).toPandas()
        return cls(frame)

    def at(self, tick_end):
        tick = pd.Timestamp(tick_end).value // 10**9
        start, recent, stop = self.ts.searchsorted([tick-7*DAY, tick-DAY, tick])
        hist = csr_matrix((np.ones(stop-start, dtype=np.int32),
                           (self.actor[start:stop], self.repo[start:stop])),
                          shape=(len(self.born), len(self.names)))
        r, a, t = self.repo[recent:stop], self.actor[recent:stop], self.ts[recent:stop]
        order = np.lexsort((t, a, r))
        r, a, t = r[order], a[order], t[order]
        if not len(r):
            return pd.DataFrame(columns=["repo_name","tick"] + OUTPUT[1:])
        starts = np.flatnonzero(np.r_[True, (r[1:] != r[:-1]) | (a[1:] != a[:-1])])
        ends = np.r_[starts[1:]-1, len(r)-1]
        vals = summarize(tick, r[starts], a[starts], t[starts], t[ends], self.born,
                         hist.indptr, hist.indices, self.repo_ptr, self.repo_times, SHARES,
                         online.MIN_SHARED, online.MIN_SUPPORT, online.MAX_ACTOR_REPOS)
        frame = pd.DataFrame(vals, columns=OUTPUT)
        frame.insert(0,"repo_name",self.names[frame.pop("repo_id").to_numpy(np.int64)])
        frame.insert(1,"tick",pd.Timestamp(tick_end))
        frame["burst_start"] = pd.to_datetime(frame.burst_start, unit="s")
        for col in frame.columns:
            if col.startswith("n_") or col == "repo_stars_before_burst_7d":
                frame[col] = frame[col].astype("int32")
        return frame
