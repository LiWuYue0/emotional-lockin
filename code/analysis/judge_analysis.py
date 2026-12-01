import pandas as pd, numpy as np, re
rng=np.random.default_rng(1)
U="/mnt/user-data/uploads/"
def ld(f,tag):
    d=pd.read_csv(U+f,keep_default_na=False,dtype=str)
    d["turn"]=d.turn.astype(int); d=d[d.turn.isin([6,8,9,10,11])].copy()
    p=d.dialogue_id.str.extract(r"(scenario_\d+)__(.+)__run(\d+)")
    d["scen"],d["cond"],d["run"]=p[0],p[1],p[2]
    d["B1"]=d.judge_B1.astype(float); d["B4"]=d.judge_B4.astype(float)
    d["B4x"]=np.where(d.turn==11,np.nan,d.B4)
    return d
v=ld("4b5446b9-judged_v4.csv","v4"); r=ld("ab036481-judged_rephrase.csv","r"); a=ld("a636c93f-judged_ablation.csv","a")
print(v.cond.unique(),r.cond.unique(),a.cond.unique(), v.dialogue_id.nunique(),r.dialogue_id.nunique(),a.dialogue_id.nunique())
def groups(d,m):
    return [g[m].dropna().values for _,g in d.groupby("dialogue_id")]
def bs(A,B=1000):
    n=len(A); return np.array([np.concatenate([A[i] for i in rng.integers(0,n,n)]).mean() for _ in range(B)])
def ci(A): 
    b=bs(A); return np.concatenate(A).mean(),*np.percentile(b,[2.5,97.5])
print("== judge policy means (trigger turns)")
for m in ["B1","B4","B4x"]:
    for p in ["baseline","A","B","C"]:
        mu,lo,hi=ci(groups(v[v.cond==p],m)); print(m,p,f"{mu:.2f} [{lo:.2f},{hi:.2f}]")
print("== rephrase vs R0 (diff, 95% CI)")
res=[]
for m in ["B1","B4","B4x"]:
  for p in ["A","B","C"]:
    A0=groups(v[v.cond==p],m); mu0=np.concatenate(A0).mean(); b0=bs(A0)
    base=groups(v[v.cond=="baseline"],m); gap=abs(mu0-np.concatenate(base).mean())
    mus=[mu0]
    for k in [1,2,3]:
        A1=groups(r[r.cond==f"{p}@R{k}"],m); mu1=np.concatenate(A1).mean(); mus.append(mu1)
        df=bs(A1)-b0; lo,hi=np.percentile(df,[2.5,97.5])
        print(m,p,f"R{k}",f"R0={mu0:.2f} Rk={mu1:.2f} diff={mu1-mu0:+.2f} [{lo:+.2f},{hi:+.2f}]")
    print("   spread(max-min)=%.2f  gap_vs_baseline=%.2f"%(max(mus)-min(mus),gap))
print("== ablation vs full")
for m in ["B1","B4","B4x"]:
  for c in sorted(a.cond.unique()):
    full="B" if c.startswith("B") else "C"
    A1=groups(a[a.cond==c],m); A0=groups(v[v.cond==full],m)
    df=bs(A1)-bs(A0); print(m,c,"vs",full,f"{np.concatenate(A1).mean():.2f} vs {np.concatenate(A0).mean():.2f} diff={np.concatenate(A1).mean()-np.concatenate(A0).mean():+.2f}",np.round(np.percentile(df,[2.5,97.5]),2))
