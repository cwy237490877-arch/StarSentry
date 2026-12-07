"""Choose fixed-rule thresholds on TRAIN, then report the unchanged grid on EVAL.

    python scripts/rule_sensitivity.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from starsentry.publish import publish_json
from scripts.evaluate_online_takedown import population, sample, metrics, T, R
from starsentry.hourly_model import first_alerts


def main():
    dest=R/"rule_sensitivity.json"
    if dest.exists(): raise FileExistsError(dest)
    p=population().merge(pd.read_parquet(T/"split.parquet"),on="repo_name",validate="one_to_one")
    s={k:sample(p[p.half.eq(k)&p.in_window&p.split.ne("small")]) for k in ["TRAIN","EVAL"]}
    f=pd.read_parquet(T/"online_snapshots.parquet",columns=["repo_name","tick","burst_start","n_recent",
                             "n_cohesive","n_cohesive_20","n_cohesive_40","n_cohesive_50"])
    rows=[]
    for share,col in [(0.2,"n_cohesive_20"),(0.3,"n_cohesive"),(0.4,"n_cohesive_40"),(0.5,"n_cohesive_50")]:
        for minimum in [10,15,20,30,40]:
            hits=first_alerts(f,(f.n_recent>=20)&(f[col]>=minimum)&(f[col]/f.n_recent>=share))
            row={"min_cohesive":minimum,"share":share}
            for half,sub in s.items():
                m=metrics(sub.repo_name.isin(hits.index),sub.gone,sub.weight)
                pr,rec=m["precision"],m["recall"]
                row[half]={**m,"f1":2*pr*rec/(pr+rec) if pr and rec else 0.}
            rows.append(row)
    chosen=max(rows,key=lambda row:row["TRAIN"]["f1"])
    out={"population":"at least 50 July stars in W","selection":"maximum TRAIN weighted F1; first in grid breaks ties",
         "chosen":chosen,"default":next(v for v in rows if v["min_cohesive"]==20 and v["share"]==0.3),"grid":rows}
    publish_json(dest, out)
    print("selected",chosen,"default",out["default"])


if __name__=="__main__":
    main()
