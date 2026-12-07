"""StarScout labels (He et al., ICSE 2026) for one month, at repo level.

The package gives, per repo and month, how many stars each of its two heuristics flagged.
`model_stars.csv` carries the paper's post-processed `campaign` flag. Labels are "suspected",
not confirmed.
"""
import pandas as pd

from . import config


def repo_month(month=config.MONTH, snapshot="250101"):
    base = f"{config.LABELS}/{snapshot}"
    low = pd.read_csv(f"{base}/fake_stars_low_activity_stars_by_month.csv")
    clu = pd.read_csv(f"{base}/fake_stars_clustered_stars_by_month.csv")
    low = low[low.month == month][["repo", "n_stars_low_activity"]]
    clu = clu[clu.month == month][["repo", "n_stars_clustered"]]
    df = low.merge(clu, on="repo", how="outer").fillna(0)
    model = pd.read_csv(f"{config.LABELS}/model_stars.csv")
    model = model[model.month == month][["repo", "campaign", "n_stars_fake"]]
    df = df.merge(model, on="repo", how="outer")
    df["campaign"] = df["campaign"].fillna(False).astype(bool)
    for c in ("n_stars_low_activity", "n_stars_clustered", "n_stars_fake"):
        df[c] = df[c].fillna(0).astype(int)
    df["label_low_activity"] = df.n_stars_low_activity >= config.MIN_FAKE_STARS
    df["label_clustered"] = df.n_stars_clustered >= config.MIN_FAKE_STARS
    return df.rename(columns={"repo": "repo_name"})
