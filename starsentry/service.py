"""What the API answers, as plain functions over the tables.

`Service` wraps the evidence `Store` and adds what a page about one repo needs: search, a summary
with the detector outputs, the star timeline, the repos that share its stargazers, the evidence
pack with its card, the alert log and a few numbers for the month. Everything returns plain dicts
and lists, so the web layer in `starsentry.api` only maps URLs to these calls.

DuckDB connections are not safe to share between threads, and the web server answers from a pool
of threads. One lock around every query is enough at this size.
"""
import json
import os
import threading
import time

import numpy as np
import pandas as pd

from . import cards, config, llm

MEASURES = (  # shares of a repo's stars or stargazers, shown as meters next to a typical repo
    ("p_max_1d", "Stars that arrived on the busiest day"),
    ("p_lockstep", "Stars from accounts in lockstep groups"),
    ("p_age_lt_30d", "Stargazer accounts less than 30 days old"),
    ("p_star_only", "Stargazers who did nothing in July but star"),
)
DETECTORS = (  # names in results/model_takedown_eval.json -> label
    ("starscout_campaign", "StarScout flag"),
    ("all_stars_within_24h", "All stars within 24 hours"),
    ("lockstep_rule", "Lockstep rule"),
    ("model_takedown_label_at_0.5", "Risk score at least 0.5"),
    ("model_takedown_label_at_0.9", "Risk score at least 0.9"),
)
HELD_OUT_METHODS = (  # rows of results/student_eval.json -> (label, can it decide every hour?, is it ours?)
    ("student_f1", "StarSentry", True, True),
    ("fixed_rule", "Simple hourly rule (baseline)", True, False),
    ("teacher", "Month-end teacher model", False, False),
    ("starscout", "StarScout public list", False, False),
    ("low_activity", "Low-activity accounts", False, False),
)
# Well-known projects with steady pushes and stars all month, offered next to the search box as a
# normal repository to compare with. The first one that has a page is used; one the detector was
# tested on and did not flag is preferred.
NORMAL_EXAMPLES = ("microsoft/vscode", "tokio-rs/axum", "flipped-aurora/gin-vue-admin", "Wilfred/difftastic")
STATES = {404: "gone", 200: "up", 301: "renamed", 451: "blocked"}


def iso(ts):
    """A naive UTC timestamp as an ISO string with Z."""
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


def number(x):
    """A JSON-safe float: None for NaN."""
    return None if x is None or pd.isna(x) else float(x)


class NotScored(KeyError):
    """The repo is not in the tables (fewer than 20 stars in the month, or a typo)."""


class CardsOff(RuntimeError):
    """Writing cards on demand is switched off on this server."""


class Service:
    def __init__(self, store, cards_path=None, backend=None, results_dir=None, model=llm.MODEL):
        self.store, self.backend, self.model = store, backend, model
        self.cards_path, self.results_dir = cards_path, results_dir
        self.lock = threading.Lock()
        names = store.features.index.to_series()
        self._names, self._lower = names, names.str.lower()
        self._cards, self._described = self._read_cards(), None
        self._normal = None   # built on first use by compare()
        # What the dashboard shows as alerts: the StarSentry detector's on the held-out half when
        # its tables are on disk (repos below 20 stars have no page and are left out), otherwise
        # the fixed rule's on every repo.
        detector, halves = getattr(store, "detector", None), getattr(store, "halves", None)
        self.detector_on = detector is not None and halves is not None
        self.halves = halves if self.detector_on else {}
        self.shown = detector[detector.index.isin(store.features.index)] if self.detector_on else store.alerts
        low = store.risk[store.risk.risk <= 0.1].index.intersection(store.features.index)
        self._typical = {k: number(store.features.loc[low, k].median()) if len(low) else None for k, _ in MEASURES}
        # Forks and issue or pull-request events per star in the same low-risk repos: what usually
        # comes with stars. The page scales them to the size of the repo it shows.
        self._normal_activity = {k: number(store.features.loc[low, k].median()) if len(low) and k in store.features else None
                                 for k in ("forks_per_star", "collab_per_star")}

    @classmethod
    def open(cls, backend=None):
        from .evidence import Store
        service = cls(Store.open(), f"{config.TABLES}/evidence_cards.jsonl", backend, f"{config.DATA}/results")
        d, _ = service.store.descriptions()   # builds the description index now, not on the first page view
        service._described = dict(zip(d.repo_name, d.description))
        return service

    # cards on disk -----------------------------------------------------------------------------
    def _read_cards(self):
        """Cards on disk. The display file (scripts/build_display_cards.py) is read first, so a
        card of the evaluation set always wins over a later one for the same repo."""
        rows = {}
        if not self.cards_path:
            return rows
        stem, ext = os.path.splitext(self.cards_path)
        for path in (stem + "_display" + ext, self.cards_path):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        if r.get("card") is not None and r.get("model") == self.model:
                            rows[r["repo"]] = r
        return rows

    def _result(self, name):
        if not self.results_dir:
            return None
        path = os.path.join(self.results_dir, name)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def _known(self, repo):
        if repo not in self.store.features.index:
            raise NotScored(repo)

    # queries -----------------------------------------------------------------------------------
    def search(self, q, limit=10):
        q = (q or "").strip().lower()
        if not q:
            return []
        hit = self._lower[self._lower.str.contains(q, regex=False)]
        if hit.empty:
            return []
        rank = np.where(hit.str.startswith(q), 0, np.where(hit.str.split("/").str[-1].str.startswith(q), 1, 2))
        stars = self.store.features.loc[hit.index, "n_stars"].to_numpy()
        order = np.lexsort((-stars, rank))[:limit]
        return [self._brief(repo) for repo in hit.index[order]]

    def _brief(self, repo):
        k = self.store.risk.loc[repo]
        return {"repo": repo, "n_stars": int(self.store.features.at[repo, "n_stars"]), "risk": number(k.risk),
                "flagged": bool(k.lockstep_rule or k.online_alert or k.starscout_campaign
                                or (pd.notna(k.risk) and k.risk >= 0.5))}

    def repo(self, repo):
        self._known(repo)
        f, k = self.store.features.loc[repo], self.store.risk.loc[repo]

        def first_alert(table):
            if repo not in table.index:
                return None
            a = table.loc[repo]
            return {"alert_time": iso(a.alert_time), "burst_start": iso(a.burst_start),
                    "delay_hours": number(a.delay_hours), "n_recent": int(a.n_recent), "n_cohesive": int(a.n_cohesive)}

        # held_out: True when the detector never trained on this repo, False when it did, None
        # when the repo is not in the split (or the detector's tables are not loaded).
        half = self.halves.get(repo)
        held_out = None if half is None else half == "EVAL"
        rule_alert = first_alert(self.store.alerts)
        alert = rule_alert if not self.detector_on else first_alert(self.shown) if held_out else None
        # The evaluation sample first; otherwise a later check made for the dashboard only.
        status = None
        for table, sampled in ((self.store.takedown, True), (getattr(self.store, "display_status", None), False)):
            if table is not None and repo in table.index:
                t = table.loc[repo]
                status = {"state": STATES.get(int(t.http_status), "unknown"), "http_status": int(t.http_status),
                          "checked_on": str(t.checked_on), "in_evaluation_sample": sampled}
                break
        n = int(f.n_stars)
        return {
            "repo": repo, "n_stars": n, "n_stargazers": int(f.n_stargazers), "n_star_days": int(f.n_star_days),
            "first_star": iso(f.first_star), "last_star": iso(f.last_star), "span_hours": number(f.span_hours),
            "risk": number(k.risk),
            "flags": {"starscout": bool(k.starscout_campaign), "lockstep_rule": bool(k.lockstep_rule),
                      "online_alert": alert, "rule_alert": rule_alert,
                      "all_stars_within_24h": bool(k.all_stars_within_24h)},
            "detector": self.detector_on, "held_out": held_out,
            "measures": [{"key": key, "label": label, "value": number(f[key]), "typical": self._typical[key]}
                         for key, label in MEASURES],
            "facts": {"median_account_age_days": number(f.med_age_days), "median_gap_seconds": number(f.med_gap_s),
                      "n_lockstep": int(f.n_lockstep), "forks": round(f.forks_per_star * n),
                      "pushes": round(f.pushes_per_star * n), "issues_and_prs": round(f.collab_per_star * n),
                      "normal_forks_per_star": self._normal_activity["forks_per_star"],
                      "normal_issues_and_prs_per_star": self._normal_activity["collab_per_star"]},
            "status": status, "has_card": repo in self._cards, "cards_on_demand": self.backend is not None}

    def timeline(self, repo):
        """Every star of the month: time (epoch seconds, UTC) and whether a lockstep account gave it."""
        self._known(repo)
        with self.lock:
            rows = self.store.db.execute("""
                SELECT epoch(s.created_at)::BIGINT AS ts, (g.actor_id IS NOT NULL) AS lockstep
                FROM stars s LEFT JOIN (SELECT DISTINCT actor_id FROM lockstep) g ON s.actor_id = g.actor_id
                WHERE s.repo_name = ? ORDER BY 1""", [repo]).fetchall()
        return {"repo": repo, "ts": [r[0] for r in rows], "lockstep": [int(r[1]) for r in rows]}

    # a normal repo to compare with -----------------------------------------------------------------
    MIN_TOPIC_SIMILARITY = 0.3   # looser than the evidence pack's 0.6: the same kind of project is enough here

    def _normal_match(self, repo):
        """(repo, basis, similarity): the low-risk repo whose description is most like this one's,
        or, when none is close, the low-risk repo with the closest number of stars. Low risk means a
        risk score of 0.1 or less, flagged by neither hourly method, and stars on ten or more days."""
        feat, store = self.store.features, self.store
        d, matrix = store.descriptions()
        if self._normal is None:
            risk = store.risk.risk.reindex(feat.index)
            ok = (risk.notna() & (risk <= 0.1) & (feat.n_star_days >= 10)
                  & ~feat.index.isin(store.alerts.index) & ~feat.index.isin(self.shown.index))
            names = feat.index[ok.to_numpy()]
            where = pd.Series(np.arange(len(d)), index=d.repo_name.to_numpy())
            self._normal = (names, where, where.reindex(names).dropna().astype(int).to_numpy())
        names, where, rows = self._normal
        if repo in names or not len(names):
            return None, None, None
        if matrix is not None and repo in where.index and len(rows):
            sims = (matrix[int(where[repo])] @ matrix.T).toarray().ravel()
            best = rows[int(np.argmax(sims[rows]))]
            if sims[best] >= self.MIN_TOPIC_SIMILARITY:
                return str(d.repo_name.iloc[best]), "description", float(sims[best])
        stars = np.log(feat.loc[names, "n_stars"].astype(float))
        return str((stars - np.log(float(feat.at[repo, "n_stars"]))).abs().idxmin()), "size", None

    def compare(self, repo):
        """The star times of a normal repo to draw next to this one's, or other=None for a repo
        that is itself normal."""
        self._known(repo)
        with self.lock:
            other, basis, similarity = self._normal_match(repo)
            if other is not None and self._described is None:
                d, _ = self.store.descriptions()
                self._described = dict(zip(d.repo_name, d.description))
        if other is None:
            return {"repo": repo, "other": None}
        return {"repo": repo, "other": other, "basis": basis, "similarity": similarity,
                "n_stars": int(self.store.features.at[other, "n_stars"]), "risk": number(self.store.risk.at[other, "risk"]),
                "description": (self._described or {}).get(other), "ts": self.timeline(other)["ts"]}

    def graph(self, repo, k=12):
        """The repo and the repos that share most stargazers with it; edges count shared stargazers."""
        self._known(repo)
        with self.lock:
            near = self.store.neighbours([repo], k)
            names = [repo] + near.other.tolist()
            self.store.db.register("members", pd.DataFrame({"repo_name": names}))
            among = self.store.db.execute("""
                WITH s AS (SELECT DISTINCT st.repo_name, st.actor_id FROM stars st JOIN members m USING (repo_name))
                SELECT a.repo_name AS source, b.repo_name AS target, count(*) AS shared
                FROM s a JOIN s b ON a.actor_id = b.actor_id AND a.repo_name < b.repo_name
                GROUP BY 1, 2 HAVING count(*) >= 10""").df()
            gazers = dict(zip(near.other, near.other_stargazers))
            gazers[repo] = int(self.store.features.at[repo, "n_stargazers"])
            if self._described is None:
                d, _ = self.store.descriptions()
                self._described = dict(zip(d.repo_name, d.description))
            described = self._described
        nodes = []
        for name in names:
            scored = name in self.store.risk.index
            nodes.append({"id": name, "center": name == repo, "stargazers": int(gazers[name]), "scored": scored,
                          "risk": number(self.store.risk.at[name, "risk"]) if scored else None,
                          "flagged": self._brief(name)["flagged"] if scored else None,
                          "description": (described.get(name) or "")[:160]})
        edges = [{"source": r.source, "target": r.target, "shared": int(r.shared)} for r in among.itertuples()]
        return {"repo": repo, "nodes": nodes, "edges": edges}

    def evidence(self, repo):
        """The stored card with the pack it was written from, or a fresh pack when there is no card."""
        self._known(repo)
        row = self._cards.get(repo)
        if row:
            pack = {"repo": repo, "items": row["pack"]}
            return {"repo": repo, "items": row["pack"], "card": row["card"], "check": cards.check(row["card"], pack),
                    "model": row.get("model"), "written_at": row.get("written_at")}
        with self.lock:
            pack = self.store.packs([repo])[0]
        return {"repo": repo, "items": pack["items"], "card": None, "check": None, "model": None, "written_at": None}

    def write_card(self, repo):
        self._known(repo)
        if self.backend is None:
            raise CardsOff()
        with self.lock:
            pack = self.store.packs([repo])[0]
        row = cards.write(self.backend, pack)  # outside the lock: the model takes seconds
        row.update(part="on demand", pack=pack["items"], written_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        if row["card"] is not None:
            self._cards[repo] = row
            if self.cards_path:
                with self.lock, open(self.cards_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, default=str) + "\n")
        return {"repo": repo, "items": pack["items"], "card": row["card"], "check": row["check"],
                "model": row.get("model"), "written_at": row["written_at"], "error": row.get("error")}

    def alerts(self, hour=None, limit=200):
        """Alerts of the online replay, newest first. `hour` (ISO, UTC) keeps the alerts of one tick."""
        a = self.shown.reset_index()
        if hour:
            t = pd.Timestamp(hour)
            if t.tzinfo is not None:
                t = t.tz_convert("UTC").tz_localize(None)
            a = a[a.alert_time == t]
        a = a.sort_values(["alert_time", "n_recent"], ascending=[False, False]).head(limit)
        risk = self.store.risk.risk.reindex(a.repo_name).to_numpy()
        return [{"repo": r.repo_name, "alert_time": iso(r.alert_time), "n_recent": int(r.n_recent),
                 "n_cohesive": int(r.n_cohesive), "delay_hours": number(r.delay_hours), "risk": number(k)}
                for r, k in zip(a.itertuples(), risk)]

    def overview(self):
        a = self.shown
        held_out = sum(1 for r in self.store.features.index if self.halves.get(r) == "EVAL") if self.detector_on else None
        out = {"repos": int(len(self.store.features)), "with_risk_score": int(self.store.risk.risk.notna().sum()),
               "risk_at_least_0.9": int((self.store.risk.risk >= 0.9).sum()), "alerts": int(len(a)),
               "detector": self.detector_on, "held_out_repos": held_out,
               "cards": len(self._cards), "cards_on_demand": self.backend is not None,
               "median_delay_minutes": None, "alerts_by_hour": None, "gone_share": None, "detectors": [],
               "removed_offered": None}
        if len(a):
            out["median_delay_minutes"] = round(float(a.delay_hours.median()) * 60)
            hours = pd.date_range(a.alert_time.min(), a.alert_time.max(), freq="h")
            counts = a.alert_time.value_counts().reindex(hours, fill_value=0)
            out["alerts_by_hour"] = {"start": iso(hours[0]), "counts": [int(c) for c in counts]}
        ev = self._result("model_takedown_eval.json")
        if ev:
            out["gone_share"] = ev["sample"]["month"]["gone_rate_estimate"]
            if self.store.takedown is not None and len(self.store.takedown):
                out["checked_on"] = str(self.store.takedown.checked_on.max())
            for key, label in DETECTORS:
                m = ev["detectors_vs_gone"].get(key, {}).get("month")
                if m:
                    out["detectors"].append({"name": label, "precision": m["precision"], "recall": m["recall"],
                                             "flagged_among_still_up": m["false_alarm_rate"]})
        # How often a flagged repo was later gone, on the checked held-out sample (the report's Table 5).
        out["detector_precision"] = None
        checked = self._result("student_eval.json") if self.detector_on else None
        if checked:
            try:
                out["detector_precision"] = {k: float(checked[k]["rows"]["student_f1"]["precision"]) for k in ("at_least_50", "small")}
                # The comparison table on the landing page: the report's Table 5 for repos with 50+ stars.
                rows = checked["at_least_50"]["rows"]
                out["detectors"] = [{"name": label, "hourly": hourly, "ours": ours, "precision": float(rows[key]["precision"]),
                                     "recall": float(rows[key]["recall"]), "flagged_among_still_up": float(rows[key]["flagged_still_up"]),
                                     "median_delay_minutes": None if rows[key].get("median_h") is None else round(rows[key]["median_h"] * 60)}
                                    for key, label, hourly, ours in HELD_OUT_METHODS if key in rows]
                out["detectors_scope"] = "held_out"
            except (KeyError, TypeError, ValueError):
                pass
        have = [r for r in NORMAL_EXAMPLES if r in self.store.features.index]
        clean = [r for r in have if self.halves.get(r) == "EVAL" and r not in self.shown.index and r not in self.store.alerts.index]
        out["example_normal"] = (clean or have or [None])[0]
        cards_eval = self._result("evidence.json")
        if cards_eval:
            out["removed_offered"] = cards_eval["category_by_outcome"]["gone"]
        return out
