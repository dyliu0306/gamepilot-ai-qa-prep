"""全庫品味分數（39A）：把 EASE 品味模型（只涵蓋 11,107 款）和「對任何遊戲都算得出」的內容／行為品味分數融合。

p1：EASE（taste_ease.npz 的 top-200 來源），只有表內款有分數。
p2：對全部 45,460 款都能算的品味分數。玩家深玩的遊戲當輪廓，依下列特徵打分後，用 logistic 轉成「被深玩的機率」：
    標籤 idf 餘弦、說明向量餘弦、玩法向量餘弦（向量只涵蓋約 12,101 款，缺的用分組模型當退路）、
    共玩圖鄰居傳播（train 玩家，top-100 鄰居）、熱門度先驗（train 深玩人數、評論數）。
融合：max／加權平均／logistic 疊加／RRF／硬切換，驗證只用 val 切分。

只讀 research.db（唯讀，test 已被 taste_cf.load 排除）。輸出：
  research/results/taste_fuse.json、data/cache/taste_fuse.npz（只含遊戲層統計，沒有任何玩家資料）。
用法（在 research 目錄）：python -m gpr.taste_fuse
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import time

import numpy as np
from scipy import sparse
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from . import config
from .taste_cf import load

ROOT = config.ROOT
CACHE = ROOT / "data" / "cache"
VEC_OLD = ROOT / "data" / "vectors"                    # 玩法 facet 一律讀舊庫（標籤型向量，不換）
VEC = ROOT / "data" / os.environ.get("GPR_VEC_DIR", "vectors_nv")   # 說明向量（40A 起預設新庫；GPR_VEC_DIR=vectors 即舊庫）
PCA_DIM = int(os.environ.get("GPR_VEC_PCA", "0"))     # >0：說明向量先 PCA 降到該維度再正規化（匯出時縮小 npz）
TAG = os.environ.get("GPR_TAG", "")                   # 非空：輸出檔加後綴，不覆蓋正式結果
N_NEG = 1000          # 校準時每個案例抽幾個負樣本
TOPK_CO = 100
TAUS = (0.1, 0.25, 0.5)
RNG = np.random.default_rng(11)
OUT = {}
PCAINFO = {}
BATCH = 96
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


def ro(p):
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


# ------------------------------------------------------------------ 資料
def setup():
    c = ro(config.DEMO_DB)
    apps = np.array(sorted(a for (a,) in c.execute("SELECT appid FROM games")), np.int64)
    aidx = {int(a): i for i, a in enumerate(apps)}
    N = len(apps)
    tags = {}
    for a, t, rk in c.execute("SELECT appid,tag,rank FROM game_tags ORDER BY appid,rank"):
        if a in aidx and len(tags.setdefault(a, [])) < 20:
            tags[a].append(t)
    rev = np.zeros(N, np.float32)
    for a, tot in c.execute("SELECT appid,total FROM review_summary"):
        if a in aidx and tot:
            rev[aidx[a]] = tot
    c.close()
    df = {}
    for ts in tags.values():
        for t in set(ts):
            df[t] = df.get(t, 0) + 1
    vocab = sorted(df, key=lambda t: -df[t])
    ti = {t: i for i, t in enumerate(vocab)}
    idf = np.array([np.log(N / (1 + df[t])) for t in vocab], np.float32)
    rr, cc, vv = [], [], []
    for a, ts in tags.items():
        for r, t in enumerate(ts):
            rr.append(aidx[a]); cc.append(ti[t]); vv.append(idf[ti[t]] / (1 + r / 5))
    T = sparse.csr_matrix((vv, (rr, cc)), shape=(N, len(vocab)), dtype=np.float32)
    nrm = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel()) + 1e-9
    Tn = sparse.diags(1 / nrm) @ T
    Tn = Tn.tocsr().astype(np.float32)
    # 向量：說明向量（VEC）與玩法 facet（VEC_OLD，列順序跟舊庫 games_appids 一致）各有自己的列對照
    vid = np.load(VEC / "games_appids.npy").astype(np.int64)
    V = np.load(VEC / "games.npy").astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    keep = np.array([int(a) in aidx for a in vid])
    vid, V = vid[keep], V[keep]
    if PCA_DIM:
        mu = V.mean(0)
        Vc = V - mu
        w, ev = np.linalg.eigh(Vc.T @ Vc)
        ev = ev[:, ::-1][:, :PCA_DIM]
        kept = float(w[::-1][:PCA_DIM].sum() / w.sum())
        V = Vc @ ev
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
        PCAINFO.update(dim=PCA_DIM, var_kept=kept)
        log(f"說明向量 PCA {PCA_DIM} 維，保留變異 {kept:.3f}")
    pid = np.load(VEC_OLD / "games_appids.npy").astype(np.int64)
    P = np.load(VEC_OLD / "facet_gameplay.npy").astype(np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9          # 全零列維持零
    kp = np.array([int(a) in aidx for a in pid])
    pid, P = pid[kp], P[kp]
    vec_u = np.array([aidx[int(a)] for a in vid], np.int64)      # 說明向量列 → 全庫索引
    play_u = np.array([aidx[int(a)] for a in pid], np.int64)     # 玩法向量列 → 全庫索引
    has_vec = np.zeros(N, bool); has_vec[vec_u] = True
    has_play = np.zeros(N, bool); has_play[play_u[np.linalg.norm(P, axis=1) > 0]] = True
    return dict(apps=apps, aidx=aidx, N=N, vocab=vocab, idf=idf, Tn=Tn, vec_u=vec_u, play_u=play_u, V=V.astype(np.float16), P=P.astype(np.float16),
                has_vec=has_vec, has_play=has_play, rev=rev)


def players(S):
    L, _ = load()
    aidx = S["aidx"]
    L = L[L.appid.isin(aidx)].copy()
    L["a"] = L.appid.map(aidx)
    tr = L[(L.split == "train") & (L.h > 0)]
    g = tr.groupby("a").h
    med, cnt = g.median(), g.size()
    N = S["N"]
    med_a = np.full(N, np.nan, np.float32); med_a[med.index.values] = med.values
    n_a = np.zeros(N, np.int32); n_a[cnt.index.values] = cnt.values
    fb = float(np.nanmedian(med_a[n_a >= 5]))
    med_eff = np.where(n_a >= 5, med_a, fb).astype(np.float32)
    L["deep"] = (L.h >= 2) & (L.h >= med_eff[L.a.values])
    log(f"玩家資料 {L.steamid.nunique()} 位、{len(L):,} 筆；med 備用值 {fb:.2f}h；n>=5 的遊戲 {(n_a >= 5).sum()}")
    S.update(med_eff=med_eff, n_med=n_a, fb=fb)
    return L


def train_matrix(L, S):
    d = L[(L.split == "train") & L.deep]
    us = {s: i for i, s in enumerate(d.steamid.unique())}
    X = sparse.csr_matrix((np.ones(len(d), np.float32), (d.steamid.map(us).values, d.a.values)), shape=(len(us), S["N"]))
    log(f"train 深玩矩陣 {X.shape}，非零 {X.nnz:,}")
    return X


def build_coplay(X, N, min_deg=3, min_co=3, shrink=3.0):
    deg = np.asarray(X.sum(0)).ravel()
    XT = X.T.tocsr()
    rows, cols, vals = [], [], []
    ids = np.where(deg >= min_deg)[0]
    for s in range(0, len(ids), 400):
        ch = ids[s:s + 400]
        C = (XT[ch] @ X).toarray()
        C[np.arange(len(ch)), ch] = 0
        sim = C / (np.sqrt(deg[ch][:, None] * deg[None, :]) + shrink)
        sim[C < min_co] = 0
        k = min(TOPK_CO, N - 1)
        top = np.argpartition(-sim, k, axis=1)[:, :k]
        v = np.take_along_axis(sim, top, 1)
        m = v > 0
        rows.append(np.repeat(ch, k).reshape(len(ch), k)[m]); cols.append(top[m]); vals.append(v[m])
    S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N), dtype=np.float32)
    log(f"共玩圖 {len(ids)} 款有鄰居列，非零 {S.nnz:,}")
    return S, deg


def load_ease(S):
    z = np.load(CACHE / "taste_ease.npz")
    items = z["items"].astype(np.int64)
    ok = np.array([int(a) in S["aidx"] for a in items])
    tab_u = np.array([S["aidx"][int(a)] if o else -1 for a, o in zip(items, ok)], np.int64)      # 表位置 → 全庫索引（-1＝不在 demo.db）
    nbr = z["nbr"].astype(np.int64)
    w = z["w"].astype(np.float32)
    n = len(items)
    # E[j, src] = w：score_j = Σ_src w[j,src]·seed[src]，只保留兩端都在全庫內的邊
    j = np.repeat(np.arange(n), nbr.shape[1])
    src = nbr.ravel()
    keep = (tab_u[j] >= 0) & (tab_u[src] >= 0)
    E = sparse.csr_matrix((w.ravel()[keep], (tab_u[j[keep]], tab_u[src[keep]])), shape=(S["N"], S["N"]), dtype=np.float32)
    in_tab = np.zeros(S["N"], bool); in_tab[tab_u[tab_u >= 0]] = True
    log(f"EASE 表 {n} 款，其中 {in_tab.sum()} 款在全庫內")
    S.update(E=E, in_tab=in_tab, ease_items=items, ease_nbr=nbr, ease_w=w, ease_tab_u=tab_u)


# ------------------------------------------------------------------ 案例
def make_cases(L, split, seed, frac=0.2, min_deep=5, cap=None):
    rng = np.random.default_rng(seed)
    d = L[L.split == split]
    cases = []
    for s, g in d.groupby("steamid", sort=True):
        deep = g.a[g.deep].values.copy()
        if len(deep) < min_deep:
            continue
        rng.shuffle(deep)
        k = max(1, int(len(deep) * frac))
        cases.append((deep[k:], deep[:k], g.a.values))
    if cap and len(cases) > cap:
        sel = rng.choice(len(cases), cap, replace=False)
        cases = [cases[i] for i in sorted(sel)]
    return cases


# ------------------------------------------------------------------ 特徵
class Feat:
    def __init__(self, S, Cg, deg):
        self.S, self.Cg = S, Cg
        self.N = S["N"]
        self.Tn = S["Tn"]
        self.TnT = S["Tn"].T.tocsr()
        self.V = S["V"].astype(np.float32)
        self.P = S["P"].astype(np.float32)
        vu = S["vec_u"]
        self.vrow = np.full(self.N, -1, np.int64); self.vrow[vu] = np.arange(len(vu))
        pu = S["play_u"]
        self.prow = np.full(self.N, -1, np.int64); self.prow[pu] = np.arange(len(pu))
        self.lp = np.log1p(deg).astype(np.float32)
        self.lr = np.log1p(S["rev"]).astype(np.float32)
        self.has_vec = S["has_vec"]

    def batch(self, hists):
        B, N = len(hists), self.N
        n = np.array([len(h) for h in hists])
        rows = np.repeat(np.arange(B), n); cols = np.concatenate(hists)
        Wh = sparse.csr_matrix((np.ones(len(cols), np.float32), (rows, cols)), shape=(B, N))
        out = {}
        Ut = (Wh @ self.Tn).toarray()
        Ut /= np.linalg.norm(Ut, axis=1, keepdims=True) + 1e-9
        out["tag"] = np.asarray((self.Tn @ Ut.T).T, np.float32)
        for key, M, rowmap, tgt in (("desc", self.V, self.vrow, self.S["vec_u"]), ("play", self.P, self.prow, self.S["play_u"])):
            Wv = np.zeros((B, len(M)), np.float32)
            vr = rowmap[cols]; m = vr >= 0
            Wv[rows[m], vr[m]] = 1
            U = Wv @ M
            U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
            sc = np.zeros((B, N), np.float32)
            sc[:, tgt] = U @ M.T
            out[key] = sc
        out["co"] = (Wh @ self.Cg).toarray() / n[:, None]
        # EASE
        tab = self.S["in_tab"][cols]
        Wt = sparse.csr_matrix((np.ones(tab.sum(), np.float32), (rows[tab], cols[tab])), shape=(B, N))
        out["s1"] = np.asarray((self.S["E"] @ Wt.T).T.todense(), np.float32)
        out["n"] = n
        return out

    def x2(self, f, b, idx):
        """p2 的特徵矩陣：第 b 位玩家、候選 idx。"""
        tag, desc, play = f["tag"][b, idx], f["desc"][b, idx], f["play"][b, idx]
        co = np.log1p(100 * f["co"][b, idx])
        lp, lr = self.lp[idx], self.lr[idx]
        return np.stack([tag, desc, play, co, lp, lr, tag * lp, desc * lp, co * lp, co * tag, lp * lr], 1)


def group_of(S, idx):
    g = np.where(S["in_tab"][idx], 0, np.where(S["has_vec"][idx], 1, 2))
    return g


class P2:
    """三組 logistic：表內／表外有向量／表外沒向量。"""

    def __init__(self):
        self.m = {}

    def fit(self, X, y, w, g):
        for k in range(3):
            s = g == k
            if s.sum() < 50 or y[s].sum() < 5:      # 該組沒有（或幾乎沒有）樣本：新向量庫涵蓋全部款時「表外無向量」會是空組
                log(f"  p2 組 {k}：樣本不足（{int(s.sum())}），沿用組 1 的係數")
                self.m[k] = self.m[1]
                continue
            mu, sd = X[s].mean(0), X[s].std(0)
            sd[sd < 1e-6] = 1
            lr = LogisticRegression(C=1.0, max_iter=400)
            lr.fit((X[s] - mu) / sd, y[s], sample_weight=w[s])
            self.m[k] = (mu, sd, lr.coef_[0].astype(np.float64), float(lr.intercept_[0]))
            log(f"  p2 組 {k}：樣本 {s.sum():,}，正例 {int(y[s].sum())}")

    def logit(self, X, g):
        z = np.zeros(len(X))
        for k, (mu, sd, c, b) in self.m.items():
            s = g == k
            if s.any():
                z[s] = ((X[s] - mu) / sd) @ c + b
        return z


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ 校準樣本
def calib_samples(F, cases, S, rng):
    Xs, ys, ws, gs, s1s, ns, ids = [], [], [], [], [], [], []
    for s in range(0, len(cases), BATCH):
        cb = cases[s:s + BATCH]
        f = F.batch([c[0] for c in cb])
        for b, (hist, hid, owned) in enumerate(cb):
            mask = np.zeros(F.N, bool); mask[owned] = True; mask[hid] = False
            cand = np.where(~mask)[0]
            neg_pool = np.setdiff1d(cand, hid)
            neg = rng.choice(neg_pool, min(N_NEG, len(neg_pool)), replace=False)
            idx = np.concatenate([hid, neg])
            y = np.concatenate([np.ones(len(hid)), np.zeros(len(neg))])
            w = np.concatenate([np.ones(len(hid)), np.full(len(neg), len(neg_pool) / len(neg))])
            Xs.append(F.x2(f, b, idx)); ys.append(y); ws.append(w); gs.append(group_of(S, idx))
            s1s.append(f["s1"][b, idx]); ns.append(np.full(len(idx), f["n"][b]))
        if (s // BATCH) % 10 == 0:
            log(f"  校準樣本 {s + len(cb)}/{len(cases)}")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws), np.concatenate(gs), np.concatenate(s1s), np.concatenate(ns)


# ------------------------------------------------------------------ 融合與評估
class Fuser:
    def __init__(self, S, p2, iso, fuse_lr, w_avg):
        self.S, self.p2, self.iso, self.fl, self.w_avg = S, p2, iso, fuse_lr, w_avg

    def parts(self, F, f, b):
        """回傳玩家 b 對全庫的（p1c, p2c, 是否表內）。"""
        N = F.N
        idx = np.arange(N)
        X = F.x2(f, b, idx)
        g = group_of(self.S, idx)
        p2 = sig(self.p2.logit(X, g))
        s1 = f["s1"][b]
        p1 = self.iso.predict(s1) + 1e-9 * s1          # 同分以原始 EASE 分數破平
        return p1, p2, self.S["in_tab"]

    def methods(self, p1, p2, tab):
        out = {}
        out["EASE（只排表內）"] = np.where(tab, p1, -np.inf)
        out["p2（全庫內容／行為）"] = p2
        out["max(p1,p2)"] = np.where(tab, np.maximum(p1, p2), p2)
        for w in self.w_avg:
            out[f"加權平均 w={w}"] = np.where(tab, w * p1 + (1 - w) * p2, p2)
        z = self.fl[0] * logit(p1) + self.fl[1] * logit(p2) + self.fl[2]
        out["logistic 疊加"] = np.where(tab, sig(z), p2)
        for tau in TAUS:
            out[f"logistic 疊加，表外×{tau}"] = np.where(tab, sig(z), tau * p2)
        n_in = int(tab.sum())
        r2 = np.argsort(np.argsort(-p2)).astype(np.float64) + 1
        r1 = np.full(len(p1), float(n_in) + 1)
        ti = np.where(tab)[0]
        r1[ti] = np.argsort(np.argsort(-p1[ti])) + 1
        out["RRF k=60"] = 1 / (60 + r1) + 1 / (60 + r2)
        out["硬切換（表內 p1、表外 p2）"] = np.where(tab, p1, p2)
        return out


def case_metrics(score, hist, hid, owned, tab, pop_rank, K=20):
    s = score.astype(np.float64).copy()
    mask = np.zeros(len(s), bool); mask[owned] = True; mask[hid] = False
    s[mask] = -np.inf
    top = np.argpartition(-s, K)[:K]
    top = top[np.argsort(-s[top])]
    res = {}
    istgt = np.zeros(len(s), bool); istgt[hid] = True
    disc = 1 / np.log2(np.arange(K) + 2)
    hit = istgt[top]
    for name, sel in (("all", np.ones(len(s), bool)), ("in", tab), ("out", ~tab)):
        t = istgt & sel
        nt = int(t.sum())
        if nt == 0:
            res[name] = (np.nan, np.nan)
            continue
        h = t[top]
        rec = h.sum() / min(K, nt)
        dcg = (h * disc).sum()
        idcg = disc[:min(K, nt)].sum()
        res[name] = (rec, dcg / idcg)
    res["top"] = top
    return res


def evaluate(F, fu, cases, S, deg, label, extra=None):
    pop_rank = np.argsort(np.argsort(-deg))
    names = None
    R = {}
    tops = {}
    t1 = time.time()
    for s in range(0, len(cases), BATCH):
        cb = cases[s:s + BATCH]
        f = F.batch([c[0] for c in cb])
        for b, (hist, hid, owned) in enumerate(cb):
            p1, p2, tab = fu.parts(F, f, b)
            ms = fu.methods(p1, p2, tab)
            ms["熱門（train 深玩人數）"] = deg.astype(np.float64)
            if label == "val":                      # 表外限定候選：只在表外款裡排，看 p2 對冷門款本身有沒有排序力
                ot = ~tab
                tg = np.zeros(F.N, bool); tg[hid] = True
                if (tg & ot).any():
                    comp = {"p2": p2, "熱門": deg.astype(np.float64), "標籤": f["tag"][b],
                            "說明向量": np.where(F.has_vec, f["desc"][b], -1.0), "玩法向量": np.where(F.has_vec, f["play"][b], -1.0),
                            "共玩圖": f["co"][b], "隨機": RNG.random(F.N)}
                    mk = np.zeros(F.N, bool); mk[owned] = True; mk[hid] = False
                    nt = int((tg & ot).sum())
                    for k, sc in comp.items():
                        s2 = np.where(ot & ~mk, sc, -np.inf).astype(np.float64)
                        top = np.argpartition(-s2, 20)[:20]
                        OUT.setdefault(k, []).append((tg & ot)[top].sum() / min(20, nt))
            for k, sc in ms.items():
                m = case_metrics(sc, hist, hid, owned, tab, pop_rank)
                R.setdefault(k, []).append([m["all"][0], m["all"][1], m["in"][0], m["in"][1], m["out"][0], m["out"][1]])
                tops.setdefault(k, []).append(m["top"])
        if (s // BATCH) % 5 == 0:
            log(f"  {label} {s + len(cb)}/{len(cases)}（{time.time() - t1:.0f}s）")
    return {k: np.array(v) for k, v in R.items()}, tops


def boot(A, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    ix = rng.integers(0, n, (B, n))
    return ix


def summarize(R, ix):
    out = {}
    for k, A in R.items():
        d = {}
        for j, nm in enumerate(["R@20_all", "NDCG@20_all", "R@20_in", "NDCG@20_in", "R@20_out", "NDCG@20_out"]):
            col = A[:, j]
            ok = ~np.isnan(col)
            v = np.where(ok, col, 0.0)
            num = v[ix].sum(1); den = ok[ix].sum(1)
            bs = num / np.maximum(den, 1)
            d[nm] = [float(v.sum() / ok.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            d["n_" + nm.split("_")[1]] = int(ok.sum())
        out[k] = d
    return out


def paired_diff(R, base, other, ix, col):
    a, b = R[base][:, col], R[other][:, col]
    ok = ~np.isnan(a)
    v = np.where(ok, b - a, 0.0)
    bs = v[ix].sum(1) / np.maximum(ok[ix].sum(1), 1)
    return [float(v.sum() / ok.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    S = setup()
    log(f"全庫 {S['N']} 款；標籤 {len(S['vocab'])}；有向量 {S['has_vec'].sum()}；有玩法向量 {S['has_play'].sum()}")
    L = players(S)
    X = train_matrix(L, S)
    Cg, deg = build_coplay(X, S["N"])
    load_ease(S)
    F = Feat(S, Cg, deg)
    cal = make_cases(L, "calib", 1, cap=3000)
    val = make_cases(L, "val", 2)
    log(f"calib 案例 {len(cal)}、val 案例 {len(val)}；表內 {int(S['in_tab'].sum())} 款，train 深玩人數 ≥30 的全庫款 {(deg >= 30).sum()}")

    rng = np.random.default_rng(7)
    Xs, ys, ws, gs, s1s, ns = calib_samples(F, cal, S, rng)
    log(f"校準樣本 {len(ys):,}，正例 {int(ys.sum())}")
    p2 = P2(); p2.fit(Xs, ys, ws, gs)
    z2 = p2.logit(Xs, gs); p2c = sig(z2)
    # p1：表內校準（isotonic，樣本加權）
    s = gs == 0
    iso = IsotonicRegression(y_min=1e-7, y_max=1 - 1e-7, out_of_bounds="clip", increasing=True)
    iso.fit(s1s[s], ys[s], sample_weight=ws[s])
    p1c = iso.predict(s1s) + 1e-9 * s1s
    # 可靠度（校準分位）
    rel = {}
    for nm, p, msk in (("p1c（表內）", p1c, s), ("p2c（表內）", p2c, s), ("p2c（表外）", p2c, ~s)):
        qs = np.quantile(p[msk], np.linspace(0, 1, 11))
        b = np.clip(np.digitize(p[msk], qs[1:-1]), 0, 9)
        rel[nm] = [[float(np.average(p[msk][b == k], weights=ws[msk][b == k])), float(np.average(ys[msk][b == k], weights=ws[msk][b == k]))]
                   for k in range(10) if (b == k).any()]
    # logistic 疊加（表內）
    Z = np.stack([logit(p1c[s]), logit(p2c[s])], 1)
    fl = LogisticRegression(C=1.0, max_iter=400).fit(Z, ys[s], sample_weight=ws[s])
    fuse_lr = (float(fl.coef_[0][0]), float(fl.coef_[0][1]), float(fl.intercept_[0]))
    log(f"logistic 疊加係數 {fuse_lr}")
    W = (0.3, 0.5, 0.7)
    fu = Fuser(S, p2, iso, fuse_lr, W)
    # 用 calib 子集選加權平均的 w（完整排名）
    Rc, _ = evaluate(F, fu, cal[:1500], S, deg, "calib 選參")
    cs = {k: float(np.nanmean(v[:, 0])) for k, v in Rc.items()}
    log("calib R@20：" + json.dumps(cs, ensure_ascii=False))

    R, tops = evaluate(F, fu, val, S, deg, "val")
    ix = boot(R["max(p1,p2)"])
    summ = summarize(R, ix)
    pop_rank = np.argsort(np.argsort(-deg))
    diag = {}
    for k, tp in tops.items():
        T = np.array(tp)
        diag[k] = {"top20_in_table_frac": float(S["in_tab"][T].mean()), "median_pop_rank": float(np.median(pop_rank[T])),
                   "coverage_items": int(len(np.unique(T))), "frac_top20_deg_lt30": float((deg[T] < 30).mean())}
    base = "EASE（只排表內）"
    diffs = {k: {nm: paired_diff(R, base, k, ix, j) for nm, j in (("R@20_all", 0), ("R@20_in", 2), ("R@20_out", 4))} for k in R if k != base}
    out = {"universe": S["N"], "in_table": int(S["in_tab"].sum()), "n_train_users": int(X.shape[0]),
           "n_calib_cases": len(cal), "n_val_cases": len(val), "calib_R20_600": cs, "val": summ, "diag": diag,
           "paired_diff_vs_EASE": diffs, "out_only_R20": {k: [float(np.mean(v)), len(v)] for k, v in OUT.items()}, "reliability_calib": rel, "fuse_lr": fuse_lr,
           "note": "校準比較表為 (機率均值, 實際正例率)；負樣本已依抽樣率加權"}
    (config.RESULTS / f"taste_fuse{TAG}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    log("表外限定候選 R@20：" + json.dumps({k: round(float(np.mean(v)), 4) for k, v in OUT.items()}, ensure_ascii=False))
    log("val 結果")
    for k, d in summ.items():
        print(f"{k:<28} all {d['R@20_all'][0]:.4f} [{d['R@20_all'][1]:.4f},{d['R@20_all'][2]:.4f}]  in {d['R@20_in'][0]:.4f}  out {d['R@20_out'][0]:.4f} [{d['R@20_out'][1]:.4f},{d['R@20_out'][2]:.4f}]  NDCG {d['NDCG@20_all'][0]:.4f}", flush=True)
    out["has_vec_groups"] = {"表內": int(S["in_tab"].sum()), "表外有向量": int((~S["in_tab"] & S["has_vec"]).sum()),
                             "表外無向量": int((~S["in_tab"] & ~S["has_vec"]).sum()), "有玩法向量": int(S["has_play"].sum()),
                             "向量目錄": str(VEC.name), "pca": PCAINFO or None}
    (config.RESULTS / f"taste_fuse{TAG}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if os.environ.get("GPR_EXPORT", "1") == "1":
        export(S, F, p2, iso, fuse_lr, deg, Cg, tau=0.25)
    return S, F, fu


def export(S, F, p2, iso, fuse_lr, deg, Cg, tau):
    """匯出助理端用的遊戲層統計（沒有任何玩家資料）。選定方法：logistic 疊加（表內 EASE×p2），表外為 τ×p2。"""
    T, E, C = S["Tn"].tocsr(), S["E"].tocsr(), Cg.tocsr()
    mu = np.stack([p2.m[k][0] for k in range(3)]); sd = np.stack([p2.m[k][1] for k in range(3)])
    cf = np.stack([p2.m[k][2] for k in range(3)]); b = np.array([p2.m[k][3] for k in range(3)])
    out = CACHE / f"taste_fuse{TAG}.npz"
    # 玩法向量對齊到說明向量的列序（沒有玩法向量的列補零），舊版 fuse.py 也能讀；補零列的分數本來就是 0，和評估時一致
    Pal = np.zeros((len(S["vec_u"]), S["P"].shape[1]), np.float16)
    vrow = {int(u): i for i, u in enumerate(S["vec_u"])}
    for i, u in enumerate(S["play_u"]):
        j = vrow.get(int(u))
        if j is not None:
            Pal[j] = S["P"][i]
    np.savez_compressed(
        out, apps=S["apps"], tag_vocab=np.array(S["vocab"]), tn_indptr=T.indptr, tn_indices=T.indices.astype(np.int32), tn_data=T.data.astype(np.float32),
        vec_u=S["vec_u"], V=S["V"], P=Pal,
        co_indptr=C.indptr, co_indices=C.indices.astype(np.int32), co_data=C.data.astype(np.float32),
        e_indptr=E.indptr, e_indices=E.indices.astype(np.int32), e_data=E.data.astype(np.float32),
        in_tab=S["in_tab"], med_eff=S["med_eff"], lp=F.lp, lr=F.lr,
        p2_mu=mu, p2_sd=sd, p2_coef=cf, p2_b=b, iso_x=iso.X_thresholds_.astype(np.float64), iso_y=iso.y_thresholds_.astype(np.float64),
        fuse_lr=np.array(fuse_lr), tau=np.float64(tau))
    log(f"匯出 {out}（{out.stat().st_size / 1e6:.0f} MB）")


if __name__ == "__main__":
    main()
