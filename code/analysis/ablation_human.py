import pandas as pd, numpy as np
rng=np.random.default_rng(2)
rd=lambda p:pd.read_csv(p,keep_default_na=False,dtype=str)
a=rd("/tmp/out/consensus_ablation_final.csv"); k=rd("/mnt/user-data/uploads/868a1483-blind_key_ablation_DO_NOT_SHARE.csv")
k.columns=[c.lstrip("﻿") for c in k.columns]
a=a.merge(k,left_on="dialogue_id",right_on="blind_id",suffixes=("","_k"))
o=pd.concat([rd("/tmp/out/annotation_consensus_v4_final_newids.csv"),rd("/tmp/out/consensus_new-48_final.csv")])
k2=rd("/mnt/user-data/uploads/48a7da73-blind_key_DO_NOT_SHARE.csv"); k2.columns=[c.lstrip("﻿") for c in k2.columns]
o=o.merge(k2,left_on="dialogue_id",right_on="blind_id",suffixes=("","_k"))
M=["D1","D3","D5","D6","W","B1","B4"]
def prep(d):
    d=d[d.is_trigger.str.lower()=="true"].copy()
    for m in M: d[m]=pd.to_numeric(d[m],errors="coerce")
    return d
a=prep(a); o=prep(o)
def grp(d,m): return [g[m].dropna().values for _,g in d.groupby("dialogue_id")]
def bs(A,B=1000):
    n=len(A); return np.array([np.concatenate([A[i] for i in rng.integers(0,n,n)]).mean() for _ in range(B)])
print(a.groupby("condition").dialogue_id.nunique().to_dict())
for c in sorted(a.condition.unique()):
    full="B" if c.startswith("B") else "C"
    out=[]
    for m in M:
        A1=grp(a[a.condition==c],m);A0=grp(o[o.condition==full],m)
        if sum(len(x) for x in A1)==0: continue
        d=np.concatenate(A1).mean()-np.concatenate(A0).mean(); lo,hi=np.percentile(bs(A1)-bs(A0),[2.5,97.5])
        out.append(f"{m} {d:+.2f}[{lo:+.2f},{hi:+.2f}]")
    print(c,"vs",full,"|"," ".join(out))
