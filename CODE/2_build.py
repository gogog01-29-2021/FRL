# -*- coding: utf-8 -*-
"""
============================================================================
 FRL_build.py — 모델 예측 생성 (FRL_results.py의 입력을 만듦)
============================================================================
 입력 : fs_panel.parquet, krx_prices.csv       (전처리 산출물)
 출력 : experiment_events_ext.parquet          (6모델 예측+서프라이즈+수익률)
        ck_g{0.0,0.3,1.0,3.0,10.0}.npy         (γ 민감도용 예측)

 * 이전 탐색 세션과 '동일 설정'으로 산출물을 재현합니다:
   - 검색 특징: 8분기 궤적(ROA×8 + 매출성장×4 + ΔROA×4) = 16차원
   - KNN=수준+모양(전체풀 z표준화), RAG=윈도우내 z정규화(모양만)
   - DL: 동시예측 MLP, 수동역전파, 시드 2개, 학습캡 2만, ITERS=350
        Loss = α(L_ni+L_rev)+β·L_margin+γ·L_identity
   - PIT: 검색은 공시일(rcept_date) 이전 이벤트만, DL은 연도별 expanding
 * 체크포인트: 중간에 끊겨도 다시 실행하면 이어짐. 전체 재실행 시간 로컬 20~40분.
   → 모두 끝나면 마지막에 experiment_events_ext.parquet 저장.
 * 실행: python FRL_build.py   (완료될 때까지 필요시 여러 번 실행)
============================================================================
"""
import os, time, json
import numpy as np
import pandas as pd

PANEL = "fs_panel.parquet"
PRICE = "krx_prices.csv"
OUT   = "experiment_events_ext.parquet"

# ---- 설정 (이전 산출물과 동일) ----
K_LAGS, M_NEIGH = 8, 25
HOLDS, MIN_ASSET, WINSOR = [20, 60], 1e9, 0.01
H1, H2, ITERS, LR = 64, 32, 350, 3e-3
SEEDS, CAP = (0, 1), 20000
GAMMAS = [0.0, 0.3, 1.0, 3.0, 10.0]
GAMMA_V, GAMMA_C = 0.0, 1.0           # DLv, DLc
assert GAMMA_V in GAMMAS and GAMMA_C in GAMMAS, "DLv/DLc용 γ는 GAMMAS에 포함되어야 함"
TEST_YEARS = list(range(2019, 2027))
ALPHA, BETA, L2 = 1.0, 0.5, 1e-4
TIME_BUDGET = 100000                  # 한 번에 다 돌리려면 크게. 짧게 끊고 싶으면 줄이기
t0 = time.time()

# ======================================================================
# 0. 패널 + 시차 특징
# ======================================================================
p = pd.read_parquet(PANEL)
p["stock_code"] = p["stock_code"].astype(str).str.zfill(6)
p["pidx"] = p["year"] * 4 + (p["quarter"] - 1)
p = p.sort_values(["corp_code", "pidx"]).reset_index(drop=True)
g = p.groupby("corp_code", sort=False)
def lag(c, k):
    s = g[c].shift(k); ok = (p["pidx"] - g["pidx"].shift(k)) == k
    return s.where(ok)
p["ni"] = p["net_income_q"]
p["assets_l1"] = lag("assets", 1); p["ni_l1"] = lag("ni", 1); p["ni_l4"] = lag("ni", 4)
p["sdiff"] = p["ni"] - p["ni_l4"]
p["sig"] = g["sdiff"].shift(1).rolling(8, min_periods=4).std().reset_index(level=0, drop=True)
p["roa"] = p["ni"] / p["assets_l1"]
p["rev_g"] = p["revenue_q"] / lag("revenue_q", 4) - 1.0
p["droa"] = p["roa"] - (lag("ni", 4) / lag("assets", 5))
feat_cols = []
for k in range(K_LAGS): c = f"roa_l{k+1}"; p[c] = lag("roa", k+1); feat_cols.append(c)
for k in range(4):      c = f"revg_l{k+1}"; p[c] = lag("rev_g", k+1); feat_cols.append(c)
for k in range(4):      c = f"droa_l{k+1}"; p[c] = lag("droa", k+1); feat_cols.append(c)
p["y_innov"] = (p["ni"] - p["ni_l4"]) / p["assets_l1"]

ev = p[(p["assets_l1"] > MIN_ASSET)
       & p["ni"].notna() & p["ni_l1"].notna() & p["ni_l4"].notna()
       & p["sig"].notna() & (p["sig"] > 0)
       & p["entry_date"].notna() & p["entry_close"].notna()].copy()
ev[feat_cols] = ev[feat_cols].replace([np.inf, -np.inf], np.nan)
ev = ev[ev[feat_cols].notna().all(axis=1)].reset_index(drop=True)
ev["e_rw"] = ev["ni_l1"]; ev["e_srw"] = ev["ni_l4"]
N = len(ev)
print(f"[표본] {N:,} 이벤트 | {ev['corp_code'].nunique():,} 종목 | {ev['period'].min()}~{ev['period'].max()}")

# ======================================================================
# 1. 검색 모델 (KNN / RAG) — 공시일 PIT, 체크포인트
# ======================================================================
def retrieval(F):
    order = np.argsort(ev["rcept_date"].values.astype("datetime64[ns]"))
    Fs = F[order].astype(np.float32); ys = ev["y_innov"].to_numpy(np.float32)[order]
    cs = ev["corp_code"].to_numpy()[order]
    rs = ev["rcept_date"].values.astype("datetime64[ns]")[order]
    start = np.searchsorted(rs, rs, side="left"); Fsq = (Fs**2).sum(1)
    out = np.full(N, np.nan, np.float32); B = 512
    for c0 in range(0, N, B):
        c1 = min(c0+B, N); n = start[c0]
        if n < 200: continue
        d = Fsq[:n, None] - 2.0*(Fs[:n] @ Fs[c0:c1].T)
        for j in range(c1-c0):
            col = d[:, j].copy(); col[cs[:n] == cs[c0+j]] = np.inf
            m = min(M_NEIGH, n); idx = np.argpartition(col, m-1)[:m]
            yy = ys[idx]; yy = yy[np.isfinite(yy)]
            if len(yy) >= 10:
                lo, hi = np.percentile(yy, [10, 90]); out[c0+j] = yy[(yy>=lo)&(yy<=hi)].mean()
    res = np.full(N, np.nan, np.float32); res[order] = out; return res

def shape_norm(b):
    m = b.mean(1, keepdims=True); s = b.std(1, keepdims=True)
    return np.nan_to_num((b-m)/np.where(s < 1e-9, np.inf, s))

if not os.path.exists("ck_knn.npy"):
    Fk = ev[feat_cols].to_numpy(np.float32)
    Fk = np.clip((Fk-np.nanmean(Fk,0))/(np.nanstd(Fk,0)+1e-9), -5, 5)
    np.save("ck_knn.npy", retrieval(Fk)); print(f"[KNN] 저장 ({time.time()-t0:.0f}s)")
if not os.path.exists("ck_rag.npy"):
    ROA=[f"roa_l{k}" for k in range(1,9)][::-1]; RVG=[f"revg_l{k}" for k in range(1,5)][::-1]; DRA=[f"droa_l{k}" for k in range(1,5)][::-1]
    Fr = np.hstack([shape_norm(ev[c].to_numpy(np.float32)) for c in (ROA,RVG,DRA)])
    np.save("ck_rag.npy", retrieval(Fr.astype(np.float32))); print(f"[RAG] 저장 ({time.time()-t0:.0f}s)")
ev["e_knn"] = ev["ni_l4"] + ev["assets_l1"]*np.load("ck_knn.npy")
ev["e_rag"] = ev["ni_l4"] + ev["assets_l1"]*np.load("ck_rag.npy")

# ======================================================================
# 2. 동시예측 신경망 — γ별 walk-forward, 체크포인트
# ======================================================================
X_all = ev[feat_cols].to_numpy(np.float64)
rg = ev["rev_g"].to_numpy(np.float64); rev = ev["revenue_q"].to_numpy(np.float64)
ok = np.isfinite(rg) & (1+rg > 1e-6) & (rev > 0)
with np.errstate(all="ignore"):
    rev_l4 = np.where(ok, rev/(1+rg), np.nan)
    A = ev["assets_l1"].to_numpy(np.float64)
    y2a = (rev-rev_l4)/A; ma = np.where(rev > 0, ev["ni"].to_numpy(np.float64)/rev, np.nan)
y1a = ev["y_innov"].to_numpy(np.float64); cna = ev["ni_l4"].to_numpy(np.float64)/A; cra = rev_l4/A
years = ev["year"].to_numpy(); rcept = ev["rcept_date"].values.astype("datetime64[ns]")

def init(seed, d):
    r = np.random.default_rng(seed)
    return [r.normal(0,np.sqrt(2/d),(d,H1)), np.zeros(H1),
            r.normal(0,np.sqrt(2/H1),(H1,H2)), np.zeros(H2),
            r.normal(0,np.sqrt(2/H2),(H2,3)), np.zeros(3)]
def fwd(P, X):
    h1 = np.tanh(X@P[0]+P[1]); h2 = np.tanh(h1@P[2]+P[3]); return h1, h2, h2@P[4]+P[5]
def gradient(P, X, y1, y2, m, cn, cr, gm):
    n = len(X); h1, h2, o = fwd(P, X); r = (cn+o[:,0]) - o[:,2]*(cr+o[:,1]); dO = np.empty_like(o)
    dO[:,0] = 2*ALPHA/n*(o[:,0]-y1) + 2*gm/n*r
    dO[:,1] = 2*ALPHA/n*(o[:,1]-y2) - 2*gm/n*r*o[:,2]
    dO[:,2] = 2*BETA/n*(o[:,2]-m)   - 2*gm/n*r*(cr+o[:,1])
    gW3 = h2.T@dO + 2*L2*P[4]; gb3 = dO.sum(0)
    dz2 = (dO@P[4].T)*(1-h2**2); gW2 = h1.T@dz2 + 2*L2*P[2]; gb2 = dz2.sum(0)
    dz1 = (dz2@P[2].T)*(1-h1**2); gW1 = X.T@dz1 + 2*L2*P[0]; gb1 = dz1.sum(0)
    return [gW1, gb1, gW2, gb2, gW3, gb3]
def adam(P, args):
    ms = [np.zeros_like(x) for x in P]; vs = [np.zeros_like(x) for x in P]
    for t in range(1, ITERS+1):
        gr = gradient(P, *args)
        for j in range(6):
            ms[j] = .9*ms[j]+.1*gr[j]; vs[j] = .999*vs[j]+.001*gr[j]**2
            P[j] -= LR*(ms[j]/(1-.9**t))/(np.sqrt(vs[j]/(1-.999**t))+1e-8)
    return P
def wz(a): lo, hi = np.quantile(a, [WINSOR, 1-WINSOR]); return np.clip(a, lo, hi)

done = json.load(open("ck_gdone.json")) if os.path.exists("ck_gdone.json") else {}
for gm in GAMMAS:
    key = f"{gm}"; path = f"ck_g{gm}.npy"
    pred = np.load(path) if os.path.exists(path) else np.full(N, np.nan)
    dd = done.get(key, [])
    for Y in TEST_YEARS:
        if Y in dd: continue
        if time.time()-t0 > TIME_BUDGET:
            done[key] = dd; json.dump(done, open("ck_gdone.json","w")); np.save(path, pred)
            print(f"[중단] γ={gm} 완료폴드 {dd} — 재실행하면 이어감."); raise SystemExit
        cut = np.datetime64(f"{Y}-01-01")
        tr = (rcept < cut) & np.isfinite(y1a) & np.isfinite(y2a) & np.isfinite(ma) & np.isfinite(cna) & np.isfinite(cra)
        te = years == Y
        if tr.sum() < 1500 or te.sum() == 0: dd.append(Y); continue
        ti = np.where(tr)[0]
        if len(ti) > CAP: ti = np.random.default_rng(Y).choice(ti, CAP, replace=False)
        mu, sd = X_all[ti].mean(0), X_all[ti].std(0)+1e-9
        Xtr = np.clip((X_all[ti]-mu)/sd, -5, 5); Xte = np.clip((X_all[te]-mu)/sd, -5, 5)
        base = (Xtr, wz(y1a[ti]), wz(y2a[ti]), np.clip(ma[ti], -1, 1), wz(cna[ti]), wz(cra[ti]))
        preds = [fwd(adam(init(s, 16), base+(gm,)), Xte)[2][:, 0] for s in SEEDS]
        pred[te] = np.mean(preds, 0); dd.append(Y)
        np.save(path, pred); done[key] = dd; json.dump(done, open("ck_gdone.json","w"))
        print(f"  γ={gm} {Y}: n={len(ti):,} ({time.time()-t0:.0f}s)")

# 모든 γ 완료 확인
if not all(len(done.get(f"{gm}", [])) >= len(TEST_YEARS) for gm in GAMMAS):
    print("[미완] γ 폴드가 남았습니다. 다시 실행하세요."); raise SystemExit

ev["e_dlv"] = ev["ni_l4"] + A*np.load(f"ck_g{GAMMA_V}.npy")
ev["e_dlc"] = ev["ni_l4"] + A*np.load(f"ck_g{GAMMA_C}.npy")

# ======================================================================
# 3. 서프라이즈 + 공시 후 시장조정 수익률
# ======================================================================
for m in ["rw", "srw", "knn", "rag", "dlv", "dlc"]:
    ev[f"sue_{m}"] = (ev["ni"] - ev[f"e_{m}"]) / ev["sig"]

px = pd.read_csv(PRICE, dtype={"ticker": str}, usecols=["date", "ticker", "close"])
px["date"] = pd.to_datetime(px["date"]); px = px.dropna().sort_values(["ticker", "date"])
px["ret"] = px.groupby("ticker")["close"].pct_change()
mkt = px.groupby("date")["ret"].mean().fillna(0); midx = (1+mkt).cumprod()
md = midx.index.values.astype("datetime64[ns]"); mv = midx.values
td, tc = {}, {}
for tk, gg in px.groupby("ticker", sort=False):
    td[tk] = gg["date"].values.astype("datetime64[ns]"); tc[tk] = gg["close"].values.astype(float)
def fwd_ret(tk, entry, H):
    d = td.get(tk)
    if d is None: return np.nan, np.nan
    i = np.searchsorted(d, np.datetime64(entry))
    if i >= len(d) or d[i] != np.datetime64(entry): return np.nan, np.nan
    j = min(i+H, len(d)-1); r = tc[tk][j]/tc[tk][i]-1
    a, b = np.searchsorted(md, d[i]), min(np.searchsorted(md, d[j]), len(mv)-1)
    return r, mv[b]/mv[a]-1
for H in HOLDS:
    rr = np.array([fwd_ret(t, e, H) for t, e in zip(ev["stock_code"], ev["entry_date"])])
    ev[f"xret{H}"] = rr[:, 0] - rr[:, 1]

# err_srw (FRL_results.py에서 윈저 경계로 사용)
ev["err_srw"] = (ev["ni"] - ev["e_srw"]) / ev["assets_l1"]

ev.to_parquet(OUT, index=False)
print(f"\n[완료] {OUT} ({len(ev):,}행) 저장 — 이제 FRL_results.py 실행 가능. (총 {time.time()-t0:.0f}s)")
