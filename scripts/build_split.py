"""Assign repositories by main lockstep group, falling back to owner.

    python scripts/build_split.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from starsentry import config
from starsentry.publish import publish_table_and_summary


def build(frame, seed=7):
    f = frame.sort_values("repo_name").reset_index(drop=True)
    owner = f.repo_name.str.partition("/")[0]
    f["component"] = ("group:" + f.top_group.astype(int).astype(str)).where(f.top_group.ge(0), "owner:" + owner)
    counts = f.component.value_counts().sort_index()
    keys = np.random.default_rng(seed).permutation(counts.index)
    cut = np.argmin(abs(counts.loc[keys].cumsum().to_numpy() - len(f)/2)) + 1
    f["half"] = np.where(f.component.isin(keys[:cut]), "TRAIN", "EVAL")
    return f[["repo_name", "half", "component"]]


def balance(split, outcomes):
    observed = outcomes.merge(split, on="repo_name", validate="one_to_one")
    rows = observed.groupby(["half", "split"]).gone.agg(sampled="size", gone="sum").reset_index()
    rows["up"] = rows.sampled - rows.gone
    rows["gone_share"] = rows.gone / rows.sampled
    rates = rows.pivot(index="split", columns="half", values="gone_share")
    gaps = (rates.TRAIN - rates.EVAL).abs()
    return rows, gaps, observed


def stratified(split, outcomes):
    checked = outcomes.merge(split, on="repo_name").groupby("component").gone.mean()
    keys = split.component.value_counts().rename("size").to_frame()
    keys["bucket"] = np.minimum(9, np.floor(checked.reindex(keys.index)*10)).fillna(-1)
    keys = keys.reset_index().sort_values(["bucket","size","component"],ascending=[True,False,True])
    # One key from each adjacent size-matched pair goes to each half. Orient the
    # pair to reduce the running imbalance in population and checked outcomes.
    observations = outcomes.merge(split, on="repo_name")
    counts = pd.crosstab(observations.component, [observations.split, observations.gone])
    counts = counts.reindex(keys.component, fill_value=0)
    counts.insert(0, ("all","population"), keys["size"].to_numpy())
    shares = counts.to_numpy(float) / counts.sum().to_numpy()
    difference = np.zeros(shares.shape[1])
    train = []
    for _, bucket in keys.reset_index(drop=True).groupby("bucket", sort=True):
        idx = bucket.index.to_list()
        for pos in range(0, len(idx), 2):
            first = idx[pos]
            second = idx[pos + 1] if pos + 1 < len(idx) else None
            delta = shares[first] - (shares[second] if second is not None else 0)
            if np.dot(difference, delta) <= 0:
                train.append(keys.iloc[first].component)
                difference += delta
            else:
                if second is not None:
                    train.append(keys.iloc[second].component)
                difference -= delta
    return split.assign(half=np.where(split.component.isin(train), "TRAIN", "EVAL"))


def main():
    tables = Path(config.TABLES)
    result = Path(config.DATA)/"results"/"split.json"
    features = pd.read_parquet(tables/"repo_features.parquet", columns=["repo_name","top_group"])
    risk = pd.read_parquet(tables/"repo_risk.parquet", columns=["repo_name","lockstep_rule","online_alert","starscout_campaign"])
    assert set(risk.repo_name) == set(features.repo_name)
    checks = pd.read_parquet(tables/"takedown_uniform.parquet")
    checks = checks[checks.http_status.isin([200,301,404,451])].assign(gone=lambda f: f.http_status.eq(404))
    split = build(features)
    rows, initial, observed = balance(split, checks)
    method = "Seed 7 permutation of sorted keys; prefix nearest half the repository population."
    gaps = initial
    if initial.max() > .05:
        split = stratified(split, checks)
        rows, gaps, observed = balance(split, checks)
        method += " Initial balance missed 5 percentage points. Within observed removal-rate deciles (unchecked keys separate), sorted keys by size and split each adjacent pair across halves. Chose pair orientation to minimize normalized count imbalance across population and stratum-by-outcome cells."
    assert len(gaps)==3 and gaps.max() <= .05, gaps
    assert split.groupby("component").half.nunique().max()==1
    owners = split.repo_name.str.partition("/")[0]
    crossed = set(owners[split.half.eq("TRAIN")]) & set(owners[split.half.eq("EVAL")])
    ev = observed[observed.half.eq("EVAL")]
    overlap = ev.repo_name.str.partition("/")[0].isin(crossed)
    sizes = split.component.value_counts()
    # The original comparison is historical. The split itself does not depend on
    # the old table, which is present on the audit host but optional on a clean run.
    archive = tables/"superseded_union_split"/"split.parquet"
    if archive.is_file():
        old = pd.read_parquet(archive)
        giant = old[old.component.eq(old.component.value_counts().idxmax())].merge(risk,on="repo_name",validate="one_to_one")
        old_giant = {"size":len(giant),"half":giant.half.unique().item(),
                     "flags":{k:{"in_giant":int(giant[k].sum()),"all":int(risk[k].sum())} for k in risk.columns if k!="repo_name"}}
    else:
        packaged = Path(__file__).resolve().parents[1]/"results"/"split.json"
        old_giant = json.loads(packaged.read_text(encoding="utf8"))["old_giant"] if packaged.is_file() else None
    summary = {"seed":7,"key_definition":"main lockstep group if present, otherwise repository owner; separate group and owner namespaces",
       "assignment":method,"initial_random_gaps":initial.to_dict(),"final_gaps":gaps.to_dict(),
       "components":len(sizes),"largest_component":int(sizes.max()),"largest_key":str(sizes.index[0]),
       "population":split.half.value_counts().to_dict(),"uniform_samples":rows.to_dict("records"),
       "crossing_owners":len(crossed),"crossing_main_groups":0,"overlap_eval_sampled":int(overlap.sum()),
       "overlap_eval_sampled_by_stratum":ev[overlap].split.value_counts().to_dict(),
       "reason":"The former transitive owner-and-group split concentrated most campaign flags in a single TRAIN component.",
       "old_giant":old_giant}
    publish_table_and_summary(split, tables/"split.parquet", result, summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__ == "__main__":
    main()
