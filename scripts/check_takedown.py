"""Independent check of flagged repos: is the repo still on GitHub?

StarScout reports that about 90% of its flagged repos were later deleted, against about 5% of
ordinary repos. This samples three groups and requests https://github.com/<repo> for each:

  both      flagged by us and labelled a campaign by StarScout
  ours_only flagged by us, never mentioned by StarScout
  neither   not flagged by either, at least 50 stars in the month

    python scripts/check_takedown.py --n 150

With --online it samples one more group instead and writes takedown_online.json:

  online_only_50_plus   alerted by the online replay, not flagged by the batch rule, never in
                        StarScout, at least 50 stars in the month
  online_only_under_50  the same with fewer than 50 stars (below the batch rule's and StarScout's floor)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import config  # noqa: E402

UA = {"User-Agent": "repo-availability-check"}


def status(repo):
    for attempt in range(4):
        try:
            r = requests.head(f"https://github.com/{repo}", headers=UA, timeout=20, allow_redirects=False)
            if r.status_code == 429:
                time.sleep(20 * (attempt + 1))
                continue
            return r.status_code
        except requests.RequestException:
            time.sleep(3)
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--online", action="store_true")
    a = ap.parse_args()
    f = pd.read_parquet(f"{config.TABLES}/repo_graph_features.parquet")
    L = config.LABELS
    m = pd.read_csv(f"{L}/model_stars.csv")
    camp = set(m[(m.month == config.MONTH) & m.campaign].repo)
    mentioned = set()
    for snap in ("240701", "241001", "250101"):
        for kind in ("clustered", "low_activity"):
            mentioned |= set(pd.read_csv(f"{L}/{snap}/fake_stars_{kind}_stars_by_month.csv").repo)
    pop = f[f.n_stars >= config.MIN_FAKE_STARS]
    flag = (pop.n_lockstep >= config.MIN_FAKE_STARS) & (pop.p_lockstep >= a.share)
    groups = {
        "both": pop[flag & pop.repo_name.isin(camp)],
        "ours_only": pop[flag & ~pop.repo_name.isin(mentioned)],
        "neither": pop[~flag & ~pop.repo_name.isin(mentioned)],
    }
    name_out = "takedown"
    if a.online:
        alerted = set(pd.read_parquet(f"{config.TABLES}/online_alerts.parquet").repo_name)
        batch = set(f[(f.n_lockstep >= config.MIN_FAKE_STARS) & (f.p_lockstep >= a.share)].repo_name)
        only = f[f.repo_name.isin(alerted - batch - mentioned)]
        groups = {"online_only_50_plus": only[only.n_stars >= config.MIN_FAKE_STARS],
                  "online_only_under_50": only[only.n_stars < config.MIN_FAKE_STARS]}
        name_out = "takedown_online"
    out, rows = {}, []
    for name, g in groups.items():
        sample = g.sample(min(a.n, len(g)), random_state=7).repo_name.tolist()
        with ThreadPoolExecutor(4) as ex:
            codes = list(ex.map(status, sample))
        s = pd.Series(codes)
        ok = s[s.isin([200, 301, 404, 451])]
        out[name] = {"population": int(len(g)), "sampled": len(sample), "answered": int(len(ok)),
                     "gone_404": int((ok == 404).sum()), "alive_200": int((ok == 200).sum()),
                     "renamed_301": int((ok == 301).sum()), "blocked_451": int((ok == 451).sum()),
                     "other": s[~s.isin([200, 301, 404, 451])].value_counts().to_dict(),
                     "gone_rate": round(float((ok == 404).mean()), 3) if len(ok) else None}
        rows += [(name, r, c) for r, c in zip(sample, codes)]
        print(name, out[name], flush=True)
    os.makedirs(f"{config.DATA}/results", exist_ok=True)
    pd.DataFrame(rows, columns=["group", "repo_name", "http_status"]).to_csv(
        f"{config.DATA}/results/{name_out}_sample.csv", index=False)
    with open(f"{config.DATA}/results/{name_out}.json", "w") as fh:
        json.dump({"checked_on": time.strftime("%Y-%m-%d"), **out}, fh, indent=2)


if __name__ == "__main__":
    main()
