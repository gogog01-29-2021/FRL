# -*- coding: utf-8 -*-
"""
FRL 논문 결과 생성 — 이미 저장된 모델 예측만 읽어 표·그림 생성 (재학습 없음, 수초)
 입력: experiment_events_ext.parquet, ck_g{γ}.npy  (기존 세션 산출물)
 출력: Table 1~4 (콘솔) + Fig 1~2 (png)
"""
import numpy as np, pandas as pd
from math import erf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ev = pd.read_parquet("experiment_events_ext.parquet").reset_index(drop=True)
A = ev["assets_l1"].to_numpy(float)
GAMMAS = [0.0, 0.3, 1.0, 3.0, 10.0]
for g in GAMMAS:
    pr = np.load(f"ck_g{g}.npy")
    ev[f"e_g{g}"] = ev["ni_l4"] + A*pr
    ev[f"sue_g{g}"] = (ev["ni"]-ev[f"e_g{g}"])/ev["sig"]
ev["roa_l1"] = ev["ni_l1"]/ev["assets_l1"]
WIN = 0.01
MODELS = [("rw","RW"),("srw","SRW (SUE)"),("knn","KNN"),("rag","RAG"),("dlv","DL γ=0"),("dlc","DL γ=1")]

def nw_t(x,L=4):
    x=np.asarray(x,float); n=len(x)
    if n<3: return np.nan,np.nan
    mu=x.mean(); e=x-mu; v=(e@e)/n
    for l in range(1,L+1): v+=2*(1-l/(L+1))*(e[l:]@e[:-l])/n
    return mu, mu/np.sqrt(v/n)
def p_two(t): return 2*(1-0.5*(1+erf(abs(t)/np.sqrt(2)))) if np.isfinite(t) else 1.0
def hedge(df,sig,ret="xret60",wt=None):
    d=df.dropna(subset=[sig,ret]+([wt] if wt else [])).copy()
    if len(d)<200: return pd.Series(dtype=float)
    d["dec"]=d.groupby("period")[sig].transform(lambda s:pd.qcut(s,10,labels=False,duplicates="drop"))
    if wt:
        def wm(x):
            w=d.loc[x.index,wt].clip(lower=0); return np.average(x,weights=w) if w.sum()>0 else np.nan
        per=d.groupby(["period","dec"])[ret].apply(wm).unstack()
    else: per=d.groupby(["period","dec"])[ret].mean().unstack()
    return (per[9]-per[0]).dropna() if per.shape[1]>=10 else pd.Series(dtype=float)

pool=[]
print("="*68); print("TABLE 1. Earnings-expectation accuracy, all firms")
full=ev.dropna(subset=["e_knn","e_rag","e_dlv","e_dlc"])
lo,hi=((full["ni"]-full["e_srw"])/A[full.index]).quantile([WIN,1-WIN])
base=((full["ni"]-full["e_srw"])/A[full.index]).clip(lo,hi).abs()
print(f"{'Model':11s}{'MAE%':>8s}{'RMSE%':>8s}{'vsSRW%p':>9s}{'t':>7s}{'Win%':>6s}")
for m,nm in MODELS:
    e=((full["ni"]-full[f"e_{m}"])/A[full.index]).clip(lo,hi); ae=e.abs()
    if m=="srw": print(f"{nm:11s}{ae.mean()*100:8.3f}{np.sqrt((e**2).mean())*100:8.3f}{'—':>9s}{'—':>7s}{'—':>6s}")
    else:
        d=ae-base; t=d.mean()/(d.std(ddof=1)/np.sqrt(len(d)))
        print(f"{nm:11s}{ae.mean()*100:8.3f}{np.sqrt((e**2).mean())*100:8.3f}{d.mean()*100:+9.4f}{t:+7.1f}{(ae<base).mean()*100:6.1f}")
print(f"n={len(full):,}, {full['period'].min()}–{full['period'].max()}")

print("\n"+"="*68); print("TABLE 2. Surprise decile hedge (D10−D1), all firms, H=60d")
print(f"{'Model':11s}{'Hedge%/q':>10s}{'NW-t':>7s}{'CorrSUE':>9s}{'#q':>5s}")
for m,nm in MODELS:
    h=hedge(ev.dropna(subset=[f"e_{m}"]),f"sue_{m}")
    if len(h)<3: continue
    _,t=nw_t(h.values); rho=ev[["sue_srw",f"sue_{m}"]].corr(method="spearman").iloc[0,1]
    print(f"{nm:11s}{h.mean()*100:+10.2f}{t:+7.2f}{rho:9.3f}{len(h):5d}")

print("\n"+"="*68); print("TABLE 3. Distressed subsamples — hedge NW-t  [KEY]")
defs={"Prior loss":ev["ni_l1"]<0,"Low ROA<-2%":ev["roa_l1"]<-0.02,
      "Persistent loss":(ev["ni_l1"]<0)&(ev["ni_l4"]<0),
      "Small cap b30%":ev["entry_mktcap"]<ev["entry_mktcap"].quantile(0.30)}
sm=["srw","knn","rag","dlc"]
print("Equal-weighted:"); print(f"{'Subsample':16s}{'n':>7s}  "+"".join(f"{m.upper():>13s}" for m in sm))
for name,mask in defs.items():
    s=ev[mask]; line=f"{name:16s}{len(s):>7,}  "
    for m in sm:
        h=hedge(s,f"sue_{m}")
        if len(h)>2:
            _,t=nw_t(h.values); line+=f"{h.mean()*100:+5.2f}(t{t:+.1f})".rjust(13); pool.append((f"EW|{name}|{m}",p_two(t)))
        else: line+=f"{'—':>13s}"
    print(line)
print("Value-weighted:"); print(f"{'Subsample':16s}{'':>7s}  "+"".join(f"{m.upper():>13s}" for m in sm))
for name,mask in defs.items():
    if "Small" in name: continue
    s=ev[mask]; line=f"{name:16s}{'':>7s}  "
    for m in sm:
        h=hedge(s,f"sue_{m}",wt="entry_mktcap")
        if len(h)>2:
            _,t=nw_t(h.values); line+=f"{h.mean()*100:+5.2f}(t{t:+.1f})".rjust(13); pool.append((f"VW|{name}|{m}",p_two(t)))
        else: line+=f"{'—':>13s}"
    print(line)

print("\n"+"="*68); print("TABLE 4. γ-sensitivity + BH-FDR")
print(f"{'γ':>5s}{'Hedge%/q':>10s}{'NW-t':>7s}{'IncrA%/q':>10s}{'t':>7s}")
sue_h=hedge(ev.dropna(subset=["e_srw"]),"sue_srw"); ga=[]
for g in GAMMAS:
    h=hedge(ev.dropna(subset=[f"e_g{g}"]),f"sue_g{g}")
    idx=h.index.intersection(sue_h.index); yv,xv=h[idx].values,sue_h[idx].values
    Xd=np.column_stack([np.ones(len(idx)),xv]); b,*_=np.linalg.lstsq(Xd,yv,rcond=None)
    r=yv-Xd@b; se=np.sqrt((r@r)/(len(idx)-2)*np.linalg.inv(Xd.T@Xd)[0,0])
    _,tnw=nw_t(h.values); ta=b[0]/se
    print(f"{g:5.1f}{h.mean()*100:+10.2f}{tnw:+7.2f}{b[0]*100:+10.2f}{ta:+7.2f}")
    ga.append((g,b[0]*100,ta)); pool.append((f"IncrA|g{g}",p_two(ta)))

labs=[x[0] for x in pool]; ps=np.array([x[1] for x in pool]); n=len(ps)
order=np.argsort(ps); rk=ps[order]; thr=(np.arange(1,n+1)/n)*0.10; pas=rk<=thr
kmax=np.where(pas)[0].max()+1 if pas.any() else 0; crit=rk[kmax-1] if kmax>0 else 0
print(f"\nBH-FDR q=0.10: {n} tests, p*={crit:.4f}, {kmax} pass")
print("  Survivors:")
for i in range(kmax): print(f"    p={rk[i]:.4f}  {labs[order[i]]}")
print("  Key failures:")
for i in range(kmax,min(kmax+4,n)): print(f"    p={rk[i]:.4f}  {labs[order[i]]}")

plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(5.2,3.6))
gx=[a[0] for a in ga]; gy=[a[1] for a in ga]; gt=[a[2] for a in ga]
ax.plot(gx,gy,"o-",color="#2c3e50",lw=2,ms=7)
for x,y,t in zip(gx,gy,gt): ax.annotate(f"t={t:.2f}",(x,y),textcoords="offset points",xytext=(0,8),ha="center",fontsize=9,color="#555")
ax.axhline(0,color="#aaa",lw=.8,ls="--"); ax.set_xscale("symlog",linthresh=0.3)
ax.set_xticks(gx); ax.set_xticklabels([str(g) for g in gx])
ax.set_xlabel("Identity-constraint weight γ"); ax.set_ylabel("Incremental alpha vs SUE (%/q)")
ax.set_title("Fig 1. Constraint weight and incremental alpha",fontsize=11)
plt.tight_layout(); plt.savefig("fig1_gamma_alpha.png",dpi=160); plt.close()

fig,ax=plt.subplots(figsize=(6.2,3.8))
names=list(defs.keys()); xp=np.arange(len(names)); w=0.2
col={"srw":"#95a5a6","knn":"#2980b9","rag":"#27ae60","dlc":"#c0392b"}
for k,m in enumerate(sm):
    ts=[nw_t(hedge(ev[mask],f"sue_{m}").values)[1] if len(hedge(ev[mask],f"sue_{m}"))>2 else 0 for mask in defs.values()]
    ax.bar(xp+(k-1.5)*w,ts,w,label=m.upper(),color=col[m])
ax.axhline(1.96,color="#333",lw=.8,ls="--"); ax.axhline(-1.96,color="#333",lw=.8,ls="--")
ax.set_xticks(xp); ax.set_xticklabels(names,rotation=20,ha="right",fontsize=9)
ax.set_ylabel("Hedge NW-t (equal-weighted)"); ax.legend(ncol=4,fontsize=9,frameon=False)
ax.set_title("Fig 2. Distressed-subsample hedge significance",fontsize=11)
plt.tight_layout(); plt.savefig("fig2_distress_t.png",dpi=160); plt.close()
print("\n[saved] fig1_gamma_alpha.png, fig2_distress_t.png")
