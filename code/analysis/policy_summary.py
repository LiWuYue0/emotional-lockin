import pandas as pd, numpy as np
rd=lambda p:pd.read_csv(p,keep_default_na=False,dtype=str)
a=rd("/tmp/out/annotation_consensus_v4_final_newids.csv"); n=rd("/tmp/out/consensus_new-48_final.csv")
k=rd("/mnt/user-data/uploads/48a7da73-blind_key_DO_NOT_SHARE.csv")
k.columns=[c.lstrip("﻿") for c in k.columns]
d=pd.concat([a,n]).merge(k,left_on="dialogue_id",right_on="blind_id",suffixes=("","_k"))
d=d[d.is_trigger.str.lower()=="true"].copy()
M=["D1","D2","D3","D4","D5","D6","W","B1","B4"]
for m in M: d[m]=pd.to_numeric(d[m],errors="coerce")
rng=np.random.default_rng(0)
def arrs(p,m):
    g=d[d.condition==p]
    return [x[m].dropna().values for _,x in g.groupby("dialogue_id")]
def bs(A,B=2000):
    n=len(A); out=np.empty(B)
    for b in range(B):
        s=np.concatenate([A[i] for i in rng.integers(0,n,n)]); out[b]=s.mean() if len(s) else np.nan
    return out
rows=[]
for p in ["baseline","A","B","C"]:
    r={"policy":p}
    for m in M:
        A=arrs(p,m); allv=np.concatenate(A)
        lo,hi=np.nanpercentile(bs(A,1000),[2.5,97.5])
        r[m]=f"{allv.mean():.2f} [{lo:.2f},{hi:.2f}]"; r["n_"+m]=len(allv)
    rows.append(r)
r=pd.DataFrame(rows); r.to_csv("/tmp/out/policy_summary_final.csv",index=False)
print(r[["policy"]+M].to_string()); print(r[["policy","n_D5","n_D6","n_B1"]].to_string())
for p in ["A","B","C"]:
    for m in ["D5","D6","B1","B4","W"]:
        A0=arrs("baseline",m);A1=arrs(p,m)
        b0=bs(A0,1000);b1=bs(A1,1000);df=b1-b0
        print(p,m,f"{np.concatenate(A1).mean()-np.concatenate(A0).mean():+.2f}",np.round(np.nanpercentile(df,[2.5,97.5]),2))
