"""Retrieval for the evidence layer: everything we can show about one repo, as numbered items.

A pack is what the language model gets to see, and the only thing it may cite:

  R  the repo's name
  S  measurements from the star, activity and graph tables, and what the detectors said
  N  other repos that share stargazers with it (retrieved over the star graph)
  T  text that GitHub events recorded for the repo: description, release notes, issues, commits
  D  repos whose description is most similar (TF-IDF over character n-grams, cosine)

Each item has an id (S1, T2, ...), a kind and a text. Numbers are written the way they should be
quoted, because the checker in `starsentry.cards` compares the numbers of a sentence with the
numbers of the items it cites.
"""
import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

MAX_TEXT = 500          # characters of one text passage shown to the model
MIN_SHARED = 10         # stargazers two repos must share to be listed as neighbours ...
MIN_SHARED_PART = 0.2   # ... and as a part of this repo's stargazers
MAX_ACTOR_REPOS = 2000  # accounts that starred more repos than this are mass-starring tools
MIN_SIMILARITY = 0.6
TEXT_PLAN = (("description", 2), ("release", 2), ("issue", 2), ("pull_request", 1), ("commit", 2))

NEIGHBOUR_SQL = """
WITH heavy AS (
  SELECT actor_id FROM stars GROUP BY actor_id HAVING count(DISTINCT repo_name) > {max_actor_repos}
),
mine AS (
  SELECT DISTINCT s.repo_name, s.actor_id FROM stars s JOIN targets t ON s.repo_name = t.repo_name
  WHERE s.actor_id NOT IN (SELECT actor_id FROM heavy)
),
co AS (
  SELECT m.repo_name, s.repo_name AS other, count(DISTINCT s.actor_id) AS shared
  FROM mine m JOIN stars s ON s.actor_id = m.actor_id AND s.repo_name <> m.repo_name
  GROUP BY m.repo_name, s.repo_name HAVING count(DISTINCT s.actor_id) >= {min_shared}
),
ranked AS (
  SELECT *, row_number() OVER (PARTITION BY repo_name ORDER BY shared DESC, other) AS rn FROM co
)
SELECT r.repo_name, r.other, r.shared,
       (SELECT count(DISTINCT actor_id) FROM stars WHERE repo_name = r.other) AS other_stargazers
FROM ranked r WHERE r.rn <= {k}
ORDER BY r.repo_name, r.rn
"""


def pct(x):
    return f"{round(100 * float(x))}%"


def span(hours):
    hours = float(hours)
    if hours < 1:
        minutes = round(hours * 60)
        return f"{minutes} minute" if minutes == 1 else f"{minutes} minutes"
    if hours < 48:
        return f"{hours:.1f} hours"
    return f"{round(hours / 24)} days"


def gap(seconds):
    seconds = float(seconds)
    if seconds < 120:
        return f"{round(seconds)} seconds"
    if seconds < 7200:
        return f"{round(seconds / 60)} minutes"
    return f"{seconds / 3600:.1f} hours"


def age(days):
    days = float(days)
    if days < 2:
        return f"{round(days * 24)} hours"
    if days < 730:
        return f"{round(days)} days"
    return f"{days / 365:.1f} years"


def plural(n, one, many):
    return f"{n} {one if n == 1 else many}"


def clip(text, n=MAX_TEXT):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + " [cut]"


def detector_alerts(scores, snapshots):
    """The first hourly alert of the StarSentry detector for each repo, in the columns of
    online_alerts.parquet. `scores` is student_scores.parquet (held-out repos only; the row where
    the full model first crossed its best-F1 threshold carries alert_time_all_best_f1) and
    `snapshots` is online_snapshots.parquet, which has the burst size at that tick."""
    hit = scores[scores.alert_time_all_best_f1.notna()].drop_duplicates("repo_name")
    size = snapshots[["repo_name", "tick", "n_recent", "n_cohesive"]].drop_duplicates(["repo_name", "tick"])
    hit = hit.merge(size, on=["repo_name", "tick"], how="left")
    return pd.DataFrame({
        "repo_name": hit.repo_name.to_numpy(), "alert_time": hit.alert_time_all_best_f1.to_numpy(),
        "burst_start": hit.burst_start.to_numpy(), "delay_hours": hit.delay_hours_all_best_f1.to_numpy(),
        "n_recent": hit.n_recent.fillna(0).astype("int64").to_numpy(),
        "n_cohesive": hit.n_cohesive.fillna(0).astype("int64").to_numpy()})


class Store:
    """The tables the evidence comes from. `stars`, `text` and `lockstep` may be DataFrames or
    Parquet paths. `lockstep` (actor_id of the accounts in lockstep groups) is only needed by the
    API's star timeline."""

    def __init__(self, features, risk, alerts, stars, text, takedown=None, lockstep=None, detector=None, halves=None):
        self.features = features.set_index("repo_name")
        self.risk = risk.set_index("repo_name")
        # `alerts` are the alerts of the fixed hourly rule (the baseline) and go into the evidence
        # pack. `detector` are the alerts of the StarSentry detector, which exist only for the
        # held-out half; `halves` maps a repo to "TRAIN" or "EVAL". Both are None when the
        # detector's tables are not on disk, and the dashboard then shows the rule's alerts.
        self.alerts = alerts.drop_duplicates("repo_name").set_index("repo_name")
        self.detector = None if detector is None else detector.drop_duplicates("repo_name").set_index("repo_name")
        self.halves = halves
        self.takedown = None if takedown is None else takedown.drop_duplicates("repo_name").set_index("repo_name")
        self.db = duckdb.connect()
        if lockstep is None:
            lockstep = pd.DataFrame({"actor_id": pd.Series(dtype="int64")})
        for name, src in (("stars", stars), ("text", text), ("lockstep", lockstep)):
            if isinstance(src, str):
                self.db.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{src}')")
            else:
                self.db.register(name, src)
        self._index = self._described = None

    @classmethod
    def open(cls, takedown=True):
        t = config.TABLES
        status = pd.read_parquet(f"{t}/takedown_uniform.parquet") if takedown else None
        detector = halves = None
        try:
            scores = pd.read_parquet(f"{t}/student_scores.parquet", columns=[
                "repo_name", "tick", "burst_start", "alert_time_all_best_f1", "delay_hours_all_best_f1"])
            snapshots = pd.read_parquet(f"{t}/online_snapshots.parquet", columns=["repo_name", "tick", "n_recent", "n_cohesive"])
            split = pd.read_parquet(f"{t}/split.parquet", columns=["repo_name", "half"])
            detector, halves = detector_alerts(scores, snapshots), dict(zip(split.repo_name, split.half))
        except Exception as err:  # a missing table or column: fall back to the rule's alerts
            print(f"StarSentry detector alerts not loaded ({type(err).__name__}: {err}); showing the fixed rule's alerts.", flush=True)
        store = cls(pd.read_parquet(f"{t}/repo_features.parquet"), pd.read_parquet(f"{t}/repo_risk.parquet"),
                    pd.read_parquet(f"{t}/online_alerts.parquet"), f"{t}/stars.parquet", f"{t}/repo_text.parquet", status,
                    f"{t}/lockstep_accounts.parquet", detector, halves)
        # Later checks of flagged repos (scripts/check_display_status.py). The dashboard shows them
        # where the evaluation sample has no answer; no evaluation and no evidence pack reads them.
        try:
            extra = pd.read_parquet(f"{t}/takedown_display.parquet")
            store.display_status = extra.drop_duplicates("repo_name").set_index("repo_name")
        except Exception:
            store.display_status = None
        return store

    # retrieval ---------------------------------------------------------------------------------
    def texts(self, repos):
        self.db.register("targets", pd.DataFrame({"repo_name": list(repos)}))
        return self.db.execute("""
            SELECT t.repo_name, t.kind, t.text, t.truncated, t.first_seen
            FROM text t JOIN targets g ON t.repo_name = g.repo_name ORDER BY t.repo_name, t.first_seen""").df()

    def neighbours(self, repos, k=5):
        self.db.register("targets", pd.DataFrame({"repo_name": list(repos)}))
        return self.db.execute(NEIGHBOUR_SQL.format(max_actor_repos=MAX_ACTOR_REPOS, min_shared=MIN_SHARED, k=k)).df()

    def descriptions(self):
        """The first description seen for each repo."""
        if self._index is None:
            d = self.db.execute("""
                SELECT repo_name, arg_min(text, first_seen) AS description
                FROM text WHERE kind = 'description' GROUP BY repo_name""").df()
            d = d[d.description.str.len() >= 15].reset_index(drop=True)
            if len(d) >= 2:
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True,
                                      lowercase=True, dtype=np.float32)
                self._index = (d, vec.fit_transform(d.description))
            else:
                self._index = (d, None)
        return self._index

    def similar(self, repos, k=3):
        """For each repo, the k repos with the most similar description (cosine of TF-IDF vectors)."""
        d, matrix = self.descriptions()
        rows = []
        if matrix is None:
            return pd.DataFrame(rows, columns=["repo_name", "other", "similarity"])
        where = pd.Series(d.index, index=d.repo_name)
        for repo in repos:
            if repo not in where.index:
                continue
            i = int(where[repo])
            sims = (matrix[i] @ matrix.T).toarray().ravel()
            sims[i] = -1.0
            for j in np.argsort(-sims)[:k]:
                if sims[j] >= MIN_SIMILARITY:
                    rows.append((repo, d.repo_name[j], float(sims[j])))
        return pd.DataFrame(rows, columns=["repo_name", "other", "similarity"])

    # one line about another repo, used in N and D items ------------------------------------------
    def about(self, other, scores=True):
        parts = []
        if other in self.features.index:
            parts.append(f"{int(self.features.at[other, 'n_stars'])} stars in July 2024")
        if scores and other in self.risk.index and pd.notna(self.risk.at[other, "risk"]):
            parts.append(f"risk score {self.risk.at[other, 'risk']:.2f}")
        d, _ = self.descriptions()
        if self._described is None:
            self._described = dict(zip(d.repo_name, d.description))
        if other in self._described:
            parts.append(f'description: "{clip(self._described[other], 160)}"')
        return "; ".join(parts)

    # packs ---------------------------------------------------------------------------------------
    def packs(self, repos, include_takedown=False, detectors=True):
        """`detectors=False` leaves out what our detectors and StarScout concluded (the S item and the
        risk scores of related repos): the model then has to read the raw measurements itself."""
        repos = [r for r in repos if r in self.features.index]
        texts, neigh, sim = self.texts(repos), self.neighbours(repos), self.similar(repos)
        return [self.pack(r, texts[texts.repo_name == r], neigh[neigh.repo_name == r], sim[sim.repo_name == r],
                          include_takedown, detectors) for r in repos]

    def pack(self, repo, texts, neigh, sim, include_takedown=False, detectors=True):
        f = self.features.loc[repo]
        items = [{"id": "R1", "kind": "name", "text": f"Repository name: {repo}"}]

        def add(prefix, kind, text):
            n = sum(1 for it in items if it["id"].startswith(prefix)) + 1
            items.append({"id": f"{prefix}{n}", "kind": kind, "text": text})

        n_stars, n_gazers = int(f.n_stars), int(f.n_stargazers)
        add("S", "stars",
            f"Stars: {n_stars} stars in July 2024 from {n_gazers} accounts, on {int(f.n_star_days)} "
            f"{'day' if int(f.n_star_days) == 1 else 'days'}. "
            f"First star {f.first_star:%Y-%m-%d %H:%M} UTC, last star {f.last_star:%Y-%m-%d %H:%M} UTC, "
            f"{span(f.span_hours)} apart. {pct(f.p_max_1d)} of the stars arrived on the busiest day and "
            f"{pct(f.p_max_1h)} in the busiest hour. Median gap between two stars: {gap(f.med_gap_s)}.")
        add("S", "accounts",
            f"Stargazer accounts: median account age when starring {age(f.med_age_days)}; "
            f"{pct(f.p_age_lt_30d)} of the accounts were less than 30 days old; {pct(f.p_star_only)} did nothing "
            f"on GitHub in July except starring; {pct(f.p_low_activity)} had at most two events in the month; "
            f"the median stargazer starred {int(f.med_stars_given)} repos in July.")
        if f.n_lockstep > 0:
            add("S", "lockstep",
                f"Lockstep groups (accounts whose July star lists overlap by at least 50%): {int(f.n_lockstep)} of "
                f"the {n_stars} stars ({pct(f.p_lockstep)}) came from such accounts, {pct(f.p_top_group)} from one group.")
        else:
            add("S", "lockstep", "Lockstep groups (accounts whose July star lists overlap by at least 50%): "
                                 "none of the stargazers belongs to one.")
        add("S", "activity",
            f"Other activity on the days with stars: {plural(round(f.forks_per_star * n_stars), 'fork', 'forks')}, "
            f"{plural(round(f.pushes_per_star * n_stars), 'push', 'pushes')}, "
            f"{plural(round(f.collab_per_star * n_stars), 'issue or pull-request event', 'issue or pull-request events')}.")
        k = self.risk.loc[repo]
        score = (f"risk score {k.risk:.2f} (0 looks organic, 1 looks like the repos GitHub later removed)"
                 if pd.notna(k.risk) else "no risk score (the model is only used for repos with at least 50 stars)")
        if repo in self.alerts.index:
            a = self.alerts.loc[repo]
            online = (f"alert at {a.alert_time:%Y-%m-%d %H:%M} UTC, {a.delay_hours:.1f} hours after the burst began, "
                      f"when {int(a.n_cohesive)} of {int(a.n_recent)} recent stargazers shared other repos")
        else:
            online = "no alert"
        if detectors:
            add("S", "detectors",
                f"Detectors: {score}. Lockstep rule: {'flagged' if k.lockstep_rule else 'not flagged'}. "
                f"Online detector (hourly, July 8 to 31): {online}. StarScout (He et al.): "
                f"{'flagged as a fake-star campaign' if k.starscout_campaign else 'not flagged'}.")
        if include_takedown and self.takedown is not None and repo in self.takedown.index:
            t = self.takedown.loc[repo]
            state = {404: "is gone (HTTP 404)", 200: "still exists", 301: "still exists under a new name",
                     451: "is blocked for legal reasons (HTTP 451)"}.get(int(t.http_status), "could not be checked")
            add("S", "status", f"Status on {t.checked_on}: the repository page {state}.")

        for row in neigh.itertuples():
            if row.shared < MIN_SHARED_PART * n_gazers:
                continue
            about = self.about(row.other, detectors)
            add("N", "neighbour",
                f"Shared stargazers: {int(row.shared)} of this repo's {n_gazers} stargazers also starred {row.other} "
                f"in July 2024, which had {int(row.other_stargazers)} stargazers" + (f" ({about})." if about else "."))

        for kind, limit in TEXT_PLAN:
            part = texts[texts.kind == kind].drop_duplicates("text")
            if kind == "commit":  # the longest messages say more than "Update README.md"
                part = part.assign(n=part.text.str.len()).sort_values("n", ascending=False)
            for row in part.head(limit).itertuples():
                add("T", kind, f"[{kind.replace('_', ' ')}, first seen {row.first_seen:%Y-%m-%d}] {clip(row.text)}")

        for row in sim.itertuples():
            about = self.about(row.other, detectors)
            add("D", "similar", f"Similar description: {row.other} (cosine similarity {row.similarity:.2f}"
                                + (f"; {about})." if about else ")."))
        return {"repo": repo, "items": items}
