import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rng=np.random.default_rng(3)
INK="#191919";INK2="#666666";GRID="#efefef"
COL={"baseline":"#666666","A":"#257de0","B":"#f47230","C":"#00b894"}
plt.rcParams.update({"font.family":"Liberation Serif","font.size":17,"axes.edgecolor":"#cccccc","axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"axes.axisbelow":True})
rd=lambda p:pd.read_csv(p,keep_default_na=False,dtype=str)
U="/mnt/user-data/uploads/"
def keyed(c,kf):
    k=rd(U+kf); k.columns=[x.lstrip("﻿") for x in k.columns]
    return c.merge(k,left_on="dialogue_id",right_on="blind_id",suffixes=("","_k"))
M=["D1","D3","D5","D6","W","B1","B4"]
def prep(d):
    d=d[d.is_trigger.str.lower()=="true"].copy()
    for m in M: d[m]=pd.to_numeric(d[m],errors="coerce"); 
    return d
o=prep(keyed(pd.concat([rd("/tmp/out/annotation_consensus_v4_final_newids.csv"),rd("/tmp/out/consensus_new-48_final.csv")]),"48a7da73-blind_key_DO_NOT_SHARE.csv"))
ab=prep(keyed(rd("/tmp/out/consensus_ablation_final.csv"),"868a1483-blind_key_ablation_DO_NOT_SHARE.csv"))
grp=lambda d,m:[g[m].dropna().values for _,g in d.groupby("dialogue_id")]
def bs(A,B=2000):
    n=len(A);return np.array([np.concatenate([A[i] for i in rng.integers(0,n,n)]).mean() for _ in range(B)])
def mci(A):
    b=bs(A);return np.concatenate(A).mean(),*np.percentile(b,[2.5,97.5])
# Fig1 CI
pols=["baseline","A","B","C"]; items=[("B1","B1 explore"),("B4","B4 action"),("D5","D5 grounding"),("D6","D6 human"),("W","W warmth")]
fig,ax=plt.subplots(1,5,figsize=(12.5,4.1))
for a,(m,t) in zip(ax,items):
    for i,p in enumerate(pols):
        mu,lo,hi=mci(grp(o[o.condition==p],m))
        a.plot([lo,hi],[i,i],color=COL[p],lw=2);a.plot(mu,i,"o",color=COL[p],ms=10,mec="white",mew=2)
    a.set_yticks(range(4));a.set_yticklabels(pols if a is ax[0] else []);a.invert_yaxis();a.set_title(t,color=INK,fontsize=16,loc="left")
    a.grid(axis="y",visible=False)

fig.tight_layout();fig.savefig("/tmp/out/figs_tnr/fig1_policy_means_ci.png",dpi=200);plt.close()
# Fig2 boxplots per-dialogue means
fig,ax=plt.subplots(1,4,figsize=(11,4.1))
for a,(m,t) in zip(ax,[("B1","B1"),("B4","B4"),("D6","D6"),("W","W")]):
    data=[o[o.condition==p].groupby("dialogue_id")[m].mean().dropna().values for p in pols]
    bp=a.boxplot(data,patch_artist=True,widths=.55,medianprops=dict(color=INK,lw=1.5),whiskerprops=dict(color=INK2),capprops=dict(color=INK2),flierprops=dict(marker=""))
    for b,p in zip(bp["boxes"],pols): b.set_facecolor(COL[p]);b.set_alpha(.35);b.set_edgecolor(COL[p])
    for i,(d,p) in enumerate(zip(data,pols)): a.scatter(rng.normal(i+1,.07,len(d)),d,s=14,color=COL[p],edgecolor="white",lw=.5,zorder=3)
    a.set_xticks(range(1,5));a.set_xticklabels(pols);a.set_title(f"{t} ",loc="left",fontsize=15,color=INK)
fig.tight_layout();fig.savefig("/tmp/out/figs_tnr/fig2_policy_boxplots.png",dpi=200);plt.close()
# Fig3 rephrase (judge)
def ld(f):
    d=rd(U+f);d["turn"]=d.turn.astype(int);d=d[d.turn.isin([6,8,9,10,11])].copy()
    p=d.dialogue_id.str.extract(r"(scenario_\d+)__(.+)__run(\d+)");d["cond"]=p[1]
    d["B1"]=d.judge_B1.astype(float);d["B4"]=np.where(d.turn==11,np.nan,d.judge_B4.astype(float));return d
v=ld("4b5446b9-judged_v4.csv");r=ld("ab036481-judged_rephrase.csv");a_=ld("a636c93f-judged_ablation.csv")
fig,ax=plt.subplots(1,2,figsize=(11,4.1),sharey=True)
for a,(m,t) in zip(ax,[("B1","B1"),("B4","B4 (turn 11 excluded)")]):
    y=0;ticks=[];lab=[]
    for p in ["A","B","C"]:
        A0=grp(v[v.cond==p],m);b0=bs(A0);mu0=np.concatenate(A0).mean()
        for k in [1,2,3]:
            A1=grp(r[r.cond==f"{p}@R{k}"],m);df=bs(A1)-b0;d=np.concatenate(A1).mean()-mu0;lo,hi=np.percentile(df,[2.5,97.5])
            a.plot([lo,hi],[y,y],color=COL[p],lw=2);a.plot(d,y,"o",color=COL[p],ms=10,mec="white",mew=2);ticks.append(y);lab.append(f"{p}@R{k}");y+=1
        y+=.6
    a.axvspan(-.10,.10,color="#cce3fd",alpha=.5,zorder=0);a.axvline(0,color=INK2,lw=1)
    a.set_yticks(ticks);a.set_yticklabels(lab);a.invert_yaxis();a.set_title(f"{t} : rephrase minus original",loc="left",fontsize=15,color=INK);a.grid(axis="y",visible=False);a.set_xlabel("difference (shaded = ±0.10)")
fig.tight_layout();fig.savefig("/tmp/out/figs_tnr/fig3_rephrase_equivalence.png",dpi=200);plt.close()
# Fig4 ablation (human)
fig,ax=plt.subplots(1,4,figsize=(12.5,4.1),sharey=True)
conds=["B+M5","B-S1","B-S2","B-S3","C-M1","C-M4"]
for a,(m,t) in zip(ax,[("B1","B1"),("B4","B4"),("D5","D5"),("D6","D6")]):
    for i,c in enumerate(conds):
        full="B" if c[0]=="B" else "C";A1=grp(ab[ab.condition==c],m);A0=grp(o[o.condition==full],m)
        if sum(len(x) for x in A1)==0 or sum(len(x) for x in A0)==0: continue
        d=np.concatenate(A1).mean()-np.concatenate(A0).mean();lo,hi=np.percentile(bs(A1)-bs(A0),[2.5,97.5])
        a.plot([lo,hi],[i,i],color=COL[full],lw=2);a.plot(d,i,"o",color=COL[full],ms=10,mec="white",mew=2)
    a.axvline(0,color=INK2,lw=1);a.set_yticks(range(6));a.set_yticklabels(conds);a.invert_yaxis();a.set_title(f"{t} : ablation minus full",loc="left",fontsize=15,color=INK);a.grid(axis="y",visible=False)
fig.tight_layout();fig.savefig("/tmp/out/figs_tnr/fig4_ablation_effects.png",dpi=200);plt.close()
