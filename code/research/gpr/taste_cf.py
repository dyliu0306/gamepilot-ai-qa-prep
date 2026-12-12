"""品味能不能從行為訓練？——留出評估（研究用，唯讀 research.db）。

訊號「深度投入」：玩家在某款的總時數 ≥ 2 小時，而且 ≥ 該款所有有玩的擁有者（只用訓練玩家算）的中位數。
任務：拿掉玩家 20% 的深度投入遊戲，用其餘的去猜被拿掉的是哪些（候選＝他沒擁有的遊戲＋被拿掉的遊戲）。
切分沿用 gpr 的玩家雜湊：train 擬合、calib 調參、val 報告，test 完全不讀。

方法：
- 熱門：深度投入人數最多的
- 標籤內容：玩家深玩遊戲的標籤（idf 加權）和候選遊戲標籤的餘弦
- ItemKNN：深度共玩的餘弦相似
- EASE（Steck 2019）：閉式解的物品對物品線性模型
另外做「同標籤內」評估：候選只限被拿掉那款的主要標籤，看行為模型能不能在同一類型裡挑對是哪一款。

用法：python -m gpr.taste_cf
"""
from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pandas as pd

from . import config
from .data import _u

GENERIC = {"Singleplayer", "Multiplayer", "Indie", "Action", "Adventure", "Casual", "Simulation", "Strategy", "RPG", "2D", "3D",
           "Free to Play", "Early Access", "Great Soundtrack", "Atmospheric", "Colorful", "Funny", "Cute", "Story Rich",
           "Co-op", "Online Co-Op", "First-Person", "Third Person", "Fantasy", "Sci-fi", "Difficult", "Family Friendly",
           "Massively Multiplayer", "PvP", "Open World", "Exploration", "Female Protagonist", "Pixel Graphics", "Realistic"}


def load():
    salt = config.DataConfig().salt
    c = sqlite3.connect(f"file:{config.RESEARCH_DB}?mode=ro", uri=True)
    L = pd.read_sql("SELECT steamid, appid, playtime_forever, COALESCE(playtime_2weeks,0) AS playtime_2weeks FROM lib_obs WHERE snap=1", c)
    tn = dict(c.execute("SELECT tagid, name FROM tag_names").fetchall())
    meta = {}
    for a, tj in c.execute("SELECT appid, tags_json FROM game_meta WHERE tags_json IS NOT NULL"):
        try:
            meta[a] = [tn.get(t["tagid"], str(t["tagid"])) for t in json.loads(tj)][:20]
        except Exception:
            pass
    c.close()
    us = L.steamid.unique()
    u = {s: _u(salt, "p" + s) for s in us}
    L["u"] = L.steamid.map(u)
    L["split"] = np.select([L.u < 0.7, L.u < 0.8, L.u < 0.9], ["train", "val", "calib"], "test")
    L = L[L.split != "test"].drop(columns="u")          # 測試集不讀
    L["h"] = L.playtime_forever / 60.0
    return L, meta


def build(L, min_deep=30):
    tr = L[(L.split == "train") & (L.h > 0)]
    med = tr.groupby("appid").h.median()
    L = L.copy()
    L["deep"] = (L.h >= 2) & (L.h >= L.appid.map(med).fillna(np.inf))
    cnt = L[(L.split == "train") & L.deep].groupby("appid").size()
    items = np.array(sorted(cnt[cnt >= min_deep].index))
    idx = {a: i for i, a in enumerate(items)}
    L = L[L.appid.isin(idx)]
    return L, items, idx


def matrix(L, split, idx, users=None):
    d = L[(L.split == split) & L.deep]
    us = sorted(d.steamid.unique()) if users is None else users
    ui = {s: i for i, s in enumerate(us)}
    X = np.zeros((len(us), len(idx)), np.float32)
    X[d.steamid.map(ui).values, d.appid.map(idx).values] = 1
    return X, us


def ease(X, lam):
    G = X.T @ X
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = P / (-np.diag(P))
    B[np.diag_indices_from(B)] = 0
    return B


def eval_cases(L, split, idx, seed=0, frac=0.2, min_deep=5):
    """每位玩家拿掉 20% 深玩遊戲。回傳 [(history_idx, hidden_idx, owned_idx)]。"""
    rng = np.random.default_rng(seed)
    d = L[L.split == split]
    cases = []
    for s, g in d.groupby("steamid"):
        deep = [idx[a] for a in g.appid[g.deep]]
        if len(deep) < min_deep:
            continue
        rng.shuffle(deep)
        k = max(1, int(len(deep) * frac))
        hid, hist = deep[:k], deep[k:]
        owned = set(idx[a] for a in g.appid)
        cases.append((np.array(hist), np.array(hid), owned))
    return cases


def metrics(scores_fn, cases, n_items, K=(10, 20), restrict=None):
    rec = {k: [] for k in K}
    ndcg = []
    for hist, hid, owned in cases:
        s = scores_fn(hist).astype(np.float64).copy()
        mask = np.zeros(n_items, bool)
        mask[list(owned - set(hid.tolist()))] = True     # 已擁有（沒被拿掉的）不能推薦
        s[mask] = -np.inf
        targets = hid
        if restrict is not None:
            ok = restrict(hid)
            if ok is None:
                continue
            allowed, targets = ok
            s[~allowed] = -np.inf
        top = np.argsort(-s)[: max(K)]
        tset = set(targets.tolist())
        for k in K:
            rec[k].append(len(tset & set(top[:k].tolist())) / min(k, len(tset)))
        dcg = sum(1 / np.log2(i + 2) for i, t in enumerate(top[:20]) if t in tset)
        idcg = sum(1 / np.log2(i + 2) for i in range(min(20, len(tset))))
        ndcg.append(dcg / idcg)
    return {**{f"R@{k}": float(np.mean(v)) for k, v in rec.items()}, "NDCG@20": float(np.mean(ndcg)), "n": len(ndcg)}


def main():
    t0 = time.time()
    L, meta = load()
    L, items, idx = build(L)
    n = len(items)
    X, _ = matrix(L, "train", idx)
    print(f"物品 {n}、訓練玩家 {X.shape[0]}、深度投入 {int(X.sum()):,} 筆（{time.time() - t0:.0f}s）")

    pop = X.sum(0)
    # 標籤向量（idf 加權、依標籤排名遞減）
    tags = sorted({t for a in items for t in meta.get(int(a), [])})
    ti = {t: i for i, t in enumerate(tags)}
    T = np.zeros((n, len(tags)), np.float32)
    for i, a in enumerate(items):
        for r, t in enumerate(meta.get(int(a), [])):
            T[i, ti[t]] = 1 / (1 + r / 5)
    df = (T > 0).sum(0)
    T *= np.log(n / (1 + df))
    Tn = T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-9)
    # ItemKNN
    nrm = np.sqrt(pop) + 1e-9
    S = (X.T @ X) / nrm[:, None] / nrm[None, :]
    np.fill_diagonal(S, 0)

    # 調 EASE 的 λ（calib）
    cal = eval_cases(L, "calib", idx, seed=1)
    best = None
    for lam in (50, 200, 500, 1000, 3000):
        B = ease(X, lam)
        m = metrics(lambda h: B[h].sum(0), cal[:1500], n)
        print(f"  calib λ={lam}: R@20 {m['R@20']:.4f}")
        if best is None or m["R@20"] > best[1]:
            best = (lam, m["R@20"], B)
    lam, _, B = best
    print(f"EASE λ={lam}")

    val = eval_cases(L, "val", idx, seed=2)
    methods = {
        "熱門（深玩人數）": lambda h: pop,
        "標籤內容": lambda h: Tn @ (Tn[h].sum(0)),
        "ItemKNN 共玩": lambda h: S[h].sum(0),
        f"EASE（λ={lam}）": lambda h: B[h].sum(0),
        "EASE＋標籤 0.1": lambda h: (lambda e, c: e / (np.abs(e).max() + 1e-9) + 0.1 * c / (c.max() + 1e-9))(B[h].sum(0), Tn @ Tn[h].sum(0)),
    }
    out = {"items": n, "train_users": int(X.shape[0]), "val_cases": len(val), "lambda": lam, "all": {}, "same_tag": {}}
    print(f"\n全部候選（val {len(val)} 位玩家）")
    for k, f in methods.items():
        m = metrics(f, val, n)
        out["all"][k] = m
        print(f"  {k:<14} R@10 {m['R@10']:.4f}  R@20 {m['R@20']:.4f}  NDCG@20 {m['NDCG@20']:.4f}")

    # 同標籤內：候選限縮在被拿掉那款的主要（非泛用）標籤
    main_tag = {}
    for i, a in enumerate(items):
        for t in meta.get(int(a), [])[:5]:
            if t not in GENERIC:
                main_tag[i] = t
                break
    has = {t: np.zeros(n, bool) for t in set(main_tag.values())}
    for i, a in enumerate(items):
        for t in meta.get(int(a), [])[:8]:
            if t in has:
                has[t][i] = True

    def restrict(hid):
        h0 = int(hid[0])
        t = main_tag.get(h0)
        if t is None or has[t].sum() < 30:
            return None
        return has[t], np.array([h for h in hid if has[t][h]])

    print("\n同標籤內（只在被拿掉那款的主要標籤裡挑）")
    for k, f in methods.items():
        m = metrics(f, val, n, K=(5, 10), restrict=restrict)
        m["R@20"] = m.get("R@10")
        out["same_tag"][k] = m
        print(f"  {k:<14} R@5 {m['R@5']:.4f}  R@10 {m['R@10']:.4f}  NDCG {m['NDCG@20']:.4f}  n={m['n']}")

    # 推薦的熱門程度（冷門覆蓋）
    rank = (-pop).argsort().argsort()
    for k, f in methods.items():
        tops = []
        for hist, hid, owned in val[:800]:
            s = f(hist).astype(np.float64).copy()
            s[list(owned)] = -np.inf
            tops += np.argsort(-s)[:20].tolist()
        out["all"][k]["median_pop_rank"] = int(np.median(rank[tops]))
        out["all"][k]["coverage"] = len(set(tops))
    print("\n推薦的熱門排名中位數（越大越冷門）與涵蓋款數：",
          {k: (v["median_pop_rank"], v["coverage"]) for k, v in out["all"].items()})

    # 例子：EASE 學到的「同標籤內」近鄰
    name = {}
    c = sqlite3.connect(f"file:{config.RESEARCH_DB}?mode=ro", uri=True)
    name.update(dict(c.execute("SELECT appid, name FROM game_meta").fetchall()))
    c.close()
    ex = {}
    for a in (646570, 1145360, 367520, 413150, 814380, 1794680):
        if a in idx:
            i = idx[a]
            t = main_tag.get(i)
            col = B[i].copy()
            col[i] = -np.inf
            same = [j for j in np.argsort(-col)[:200] if t and has[t][j]][:5]
            ex[name.get(a, a)] = {"主要標籤": t, "EASE 同標籤近鄰": [name.get(int(items[j]), int(items[j])) for j in same],
                                  "標籤內容同標籤近鄰": [name.get(int(items[j]), int(items[j])) for j in
                                                [j for j in np.argsort(-(Tn @ Tn[i]))[:200] if t and has[t][j] and j != i][:5]]}
    out["examples"] = ex
    print(json.dumps(ex, ensure_ascii=False, indent=1))
    p = config.RESULTS / "taste_cf.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"寫入 {p}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
