"""Evaluate every score and every detector against the takedown check on uniform samples.

    python scripts/evaluate_model.py

The StarScout flag is incomplete (see the graph stage), so it cannot be the yardstick. This uses
the uniform samples of scripts/sample_takedown.py instead: a repo counts as positive when it is
gone from GitHub (HTTP 404). Nothing in that outcome depends on our features or on StarScout.

Three populations:
  test   repos whose first star is on or after 2024-07-16; the models never saw them
  tune   repos whose first star is before that day; models are scored out-of-fold here, with
         folds assigned by main lockstep group, else by owner. An owner can span folds.
  month  both together, each sample weighted back to the size of its part
  small  repos with 20 to 49 stars, below the floor of StarScout and of the batch rule; the models
         were not trained on any of them

Writes results/model_takedown_eval.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from starsentry import config  # noqa: E402

BOOT = 200
MODELS = ["kept", "all", "no_graph", "no_burst", "graph_only", "behaviour_only", "burst_activity", "logistic"]
SINGLE = ["n_lockstep", "p_lockstep", "risk_propagated", "n_low_activity", "n_stars_fake"]
# The plainest burst signals, as scores: a shorter span and fewer star days rank higher.
PLAIN = ["short_span", "few_star_days"]
POPS = ("test", "tune", "month", "small")


def out_of_sample(t, name):
    """Out-of-fold score where the repo was used for training, the final model's score elsewhere."""
    return t[f"oof_{name}"].where(t[f"oof_{name}"].notna(), t[f"score_{name}"])


def load():
    c = pd.read_parquet(f"{config.TABLES}/repo_scores.parquet")
    t = pd.read_parquet(f"{config.TABLES}/repo_scores_takedown.parquet").set_index("repo_name")
    d = c[["repo_name", "n_stars", "split", "campaign"] + SINGLE].copy()
    for n in MODELS:
        d[f"campaign_label_{n}"] = out_of_sample(c, n)
        d[f"takedown_label_{n}"] = out_of_sample(t, n).reindex(d.repo_name).to_numpy()
    for k, tab in (("campaign", c.set_index("repo_name")), ("takedown", t)):
        for col in [x for x in tab.columns if x.startswith(("score_all_seed", "score_kept_seed"))]:
            d[f"{k}_label_{col[len('score_'):]}"] = tab[col].reindex(d.repo_name).to_numpy()
    d[SINGLE] = d[SINGLE].fillna(0)
    f = pd.read_parquet(f"{config.TABLES}/repo_features.parquet", columns=["repo_name", "span_hours", "n_star_days"])
    d = d.merge(f, on="repo_name")
    d["short_span"], d["few_star_days"] = -d.span_hours, -d.n_star_days
    size = d.split.value_counts()
    td = pd.read_parquet(f"{config.TABLES}/takedown_uniform.parquet")
    td = td[td.http_status.isin([200, 301, 404, 451])]
    s = d.merge(td[["repo_name", "http_status"]], on="repo_name")
    s["gone"] = s.http_status == 404
    s["w"] = s.split.map(size / s.split.value_counts())
    return d, s.reset_index(drop=True), size


def part(s, pop):
    return s[s.split.isin(["tune", "test"])] if pop == "month" else s[s.split == pop]


def wprf(pred, truth, w):
    pred, truth, w = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool), np.asarray(w, dtype=float)
    tp, fp = w[pred & truth].sum(), w[pred & ~truth].sum()
    fn, tn = w[~pred & truth].sum(), w[~pred & ~truth].sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r) if p + r else 0.0, 4),
            "false_alarm_rate": round(fp / (fp + tn) if fp + tn else 0.0, 4),
            "flagged_share": round((tp + fp) / w.sum(), 4), "flagged_in_sample": int(pred.sum())}


def rank(x, truth, w):
    return (float(average_precision_score(truth, x, sample_weight=w)), float(roc_auc_score(truth, x, sample_weight=w)))


def resamples(s, n=BOOT, seed=3):
    """Row positions of bootstrap samples drawn inside each split."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero((s.split == k).to_numpy()) for k in s.split.unique()]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n)]


def interval(vals):
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    d, s, size = load()
    trained = {k: json.load(open(f"{config.DATA}/results/model{sfx}.json"))
               for k, sfx in (("takedown", "_takedown"), ("campaign", ""))}
    thr = trained["takedown"]["threshold_best_f1_out_of_fold"]
    out = {"kept_feature_set": {k: v["kept"] for k, v in trained.items()}, "sample": {}}
    pops = [pop for pop in POPS if len(part(s, pop))]
    for pop in [pop for pop in pops if pop != "month"]:
        p = part(s, pop)
        out["sample"][pop] = {"population": int(size[pop]), "sampled": int(len(p)), "gone": int(p.gone.sum()),
                              "gone_rate": round(float(p.gone.mean()), 4),
                              "starscout_campaign_in_sample": int(p.campaign.sum())}
    out["sample"]["month"] = {"population": int(size["tune"] + size["test"]),
                              "gone_rate_estimate": round(float(np.average(
                                  part(s, "month").gone, weights=part(s, "month").w)), 4)}

    scorers = [f"{k}_label_{n}" for k in ("takedown", "campaign") for n in MODELS] + SINGLE + PLAIN
    out["ranking_vs_gone"] = {}
    boots = {pop: resamples(part(s, pop).reset_index(drop=True)) for pop in pops}
    for c in scorers:
        row = {}
        for pop in pops:
            p = part(s, pop).reset_index(drop=True)
            x, y, w = p[c].to_numpy(float), p.gone.to_numpy(), p.w.to_numpy()
            ap_, auc = rank(x, y, w)
            bs = [rank(x[i], y[i], w[i]) for i in boots[pop]]
            row[pop] = {"pr_auc": round(ap_, 4), "pr_auc_ci95": interval([b[0] for b in bs]),
                        "roc_auc": round(auc, 4), "roc_auc_ci95": interval([b[1] for b in bs])}
        out["ranking_vs_gone"][c] = row

    out["difference_ci95"] = {}
    for other in ("takedown_label_all", "takedown_label_no_graph", "takedown_label_no_burst",
                  "takedown_label_graph_only", "takedown_label_behaviour_only", "takedown_label_logistic",
                  "campaign_label_kept", "n_lockstep"):
        row = {}
        for pop in pops:
            p = part(s, pop).reset_index(drop=True)
            a, b, y, w = p.takedown_label_kept.to_numpy(), p[other].to_numpy(float), p.gone.to_numpy(), p.w.to_numpy()
            diffs = [np.subtract(rank(a[i], y[i], w[i]), rank(b[i], y[i], w[i])) for i in boots[pop]]
            row[pop] = {"pr_auc": interval([x[0] for x in diffs]), "roc_auc": interval([x[1] for x in diffs])}
        out["difference_ci95"][f"takedown_label_kept minus {other}"] = row

    alerts = set(pd.read_parquet(f"{config.TABLES}/online_alerts.parquet").repo_name)
    rule = (s.n_lockstep >= config.MIN_FAKE_STARS) & (s.p_lockstep >= 0.3)
    detectors = {
        "starscout_campaign": s.campaign,
        "low_activity_rule": s.n_low_activity >= config.MIN_FAKE_STARS,
        "lockstep_rule": rule,
        "online_alert": s.repo_name.isin(alerts),
        "all_stars_within_24h": s.span_hours < 24,
        "model_campaign_label_at_0.5": s.campaign_label_kept >= 0.5,
        "model_takedown_label_at_0.5": s.takedown_label_kept >= 0.5,
        f"model_takedown_label_at_best_f1_{thr}": s.takedown_label_kept >= thr,
        "model_takedown_label_at_0.9": s.takedown_label_kept >= 0.9,
        "model_takedown_label_all_features_at_0.5": s.takedown_label_all >= 0.5,
        "model_takedown_label_no_burst_at_0.5": s.takedown_label_no_burst >= 0.5,
        "lockstep_rule_or_model_at_0.5": rule | (s.takedown_label_kept >= 0.5),
    }
    out["detectors_vs_gone"] = {}
    for name, pred in detectors.items():
        # the online replay starts on July 8, so it can only be judged on the test part
        where = ("test",) if name == "online_alert" else pops
        out["detectors_vs_gone"][name] = {pop: wprf(pred[part(s, pop).index], part(s, pop).gone, part(s, pop).w)
                                          for pop in where}

    # The same model fitted with other random seeds: lowest and highest value of each number.
    # Only where no fit saw the repos (test and small).
    out["spread_over_seeds"] = {}
    for k in ("takedown_label_kept", "takedown_label_all", "campaign_label_kept"):
        cols = [k] + [c for c in s.columns if c.startswith(f"{k}_seed")]
        out["spread_over_seeds"][k] = {"fits": len(cols)}
        for pop in [pop for pop in pops if pop in ("test", "small")]:
            p = part(s, pop)
            rows = []
            for c in cols:
                ap_, auc = rank(p[c].to_numpy(float), p.gone.to_numpy(), p.w.to_numpy())
                at = wprf(p[c] >= 0.5, p.gone, p.w)
                rows.append({"pr_auc": ap_, "roc_auc": auc, "precision_at_0.5": at["precision"],
                             "recall_at_0.5": at["recall"], "false_alarm_rate_at_0.5": at["false_alarm_rate"]})
            r = pd.DataFrame(rows)
            out["spread_over_seeds"][k][pop] = {
                m: [round(float(r[m].min()), 4), round(float(r[m].max()), 4)] for m in r.columns}

    # Does the score mean what it says? Share of repos gone, by score band.
    out["gone_rate_by_score"] = {}
    for col in ("takedown_label_kept", "campaign_label_kept"):
        out["gone_rate_by_score"][col] = {}
        for pop in [pop for pop in pops if pop != "month"]:
            p = part(s, pop)
            band = pd.cut(p[col], [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0], include_lowest=True)
            g = p.groupby(band, observed=True).gone.agg(["size", "mean"])
            out["gone_rate_by_score"][col][pop] = {str(k): {"repos": int(r["size"]), "gone_rate": round(float(r["mean"]), 3)}
                                                   for k, r in g.iterrows()}

    # Where the model and the lockstep rule disagree, and what StarScout does not flag.
    m = part(s, "month")
    model, rule = m.takedown_label_kept >= 0.5, rule[m.index]

    def group(mask):
        g = m[mask]
        return {"in_sample": int(len(g)), "share_of_month": round(float(g.w.sum() / m.w.sum()), 4),
                "gone_rate": round(float(np.average(g.gone, weights=g.w)), 4) if len(g) else None}

    out["model_vs_lockstep_rule"] = {"both": group(model & rule), "model_only": group(model & ~rule),
                                     "rule_only": group(~model & rule), "neither": group(~model & ~rule)}
    rest = m[~m.campaign]
    out["not_flagged_by_starscout"] = {
        "gone_rate": round(float(np.average(rest.gone, weights=rest.w)), 4),
        "model_takedown_label_at_0.5": wprf(rest.takedown_label_kept >= 0.5, rest.gone, rest.w),
        "lockstep_rule": wprf(rule[rest.index], rest.gone, rest.w)}

    # One table for the API and the dashboard: the takedown-label model's out-of-sample score and
    # the rule outcomes, for every repo with at least 20 stars in the month. Below 50 stars the
    # model was not trained and gives high scores to ordinary small repos, so the score is left
    # empty there; the plain burst rule holds up at that size.
    risk = d[["repo_name", "n_stars", "split"]].assign(
        risk=d.takedown_label_kept.where(d.split != "small").round(4), starscout_campaign=d.campaign,
        lockstep_rule=(d.n_lockstep >= config.MIN_FAKE_STARS) & (d.p_lockstep >= 0.3),
        online_alert=d.repo_name.isin(alerts), all_stars_within_24h=d.span_hours < 24)
    risk.to_parquet(f"{config.TABLES}/repo_risk.parquet", index=False, compression="zstd")
    out["repo_risk_table"] = {"repos": int(len(risk)), "with_score": int(risk.risk.notna().sum()),
                              "risk_at_least_0.5": int((risk.risk >= 0.5).sum()),
                              "risk_at_least_0.9": int((risk.risk >= 0.9).sum()),
                              "under_50_stars_all_within_24h": int((risk.all_stars_within_24h & (risk.split == "small")).sum())}
    with open(f"{config.DATA}/results/model_takedown_eval.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
