"""把品味模型匯出給助理用：python -m gpr.taste_export

輸出 data/cache/taste_ease.npz（不含任何玩家資料，只有遊戲層的統計與權重）：
  items       物品 appid
  nbr, w      遊戲庫 EASE：每款遊戲最能帶動它的前 200 個來源與權重（只用 train 玩家）
  med         每款訓練玩家時數中位數（判斷深玩）
  q           每款訓練玩家時數的 0、5、…、100 分位（算玩家在這款的時數百分位）
  wpop        train 玩家的願望清單次數（願望熱門）
  wnbr, ww    願望清單 EASE（train 玩家的願望清單共現，λ=200）
  cal_edges   相似遊戲持久度的分箱邊界（calib 玩家的分位數）
  cal_hook, cal_bounce, cal_n
              各箱的入坑率、踩雷率與題數（calib＋val 玩家最近兩週才開始的遊戲；定義同 rec_depth）
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .taste_cf import build, ease, load, matrix

TOP = 200


def topk(B):
    nbr = np.argsort(-B, axis=0)[:TOP].T.astype(np.int32)       # j → 前 200 個 i
    return nbr, np.take_along_axis(B.T, nbr, axis=1).astype(np.float16)


def psim_sparse(nbr, w, op_i, op_p, j):
    """相似遊戲持久度（稀疏版，跟助理端完全相同的算法）。"""
    src = nbr[j]; wt = np.maximum(w[j].astype(np.float32), 0)
    pos = {i: p for i, p in zip(op_i, op_p)}
    m = np.array([pos.get(int(i), np.nan) for i in src])
    ok = ~np.isnan(m)
    return float((np.sum(wt[ok] * m[ok]) + 0.025) / (np.sum(wt[ok]) + 0.05))


def main(lam=500):
    L, _ = load()
    tr = L[(L.split == "train") & (L.h > 0)]
    med = tr.groupby("appid").h.median()
    L2 = L.copy()
    L, items, idx = build(L)
    X, _ = matrix(L, "train", idx)
    nbr, w = topk(ease(X, lam))
    qs = np.linspace(0, 100, 21)
    q = np.full((len(items), 21), np.nan, np.float32)
    for a, g in tr[tr.appid.isin(idx)].groupby("appid"):
        q[idx[a]] = np.percentile(g.h.values, qs)

    # 願望清單
    c = sqlite3.connect(f"file:{config.RESEARCH_DB}?mode=ro", uri=True)
    W = pd.read_sql("SELECT steamid, appid FROM wishlist", c)
    c.close()
    split = L2.drop_duplicates("steamid").set_index("steamid").split
    W = W[W.appid.isin(idx) & (W.steamid.map(split) == "train")]
    us = sorted(W.steamid.unique()); ui = {s: i for i, s in enumerate(us)}
    Xw = np.zeros((len(us), len(items)), np.float32)
    Xw[W.steamid.map(ui).values, W.appid.map(idx).values] = 1
    wpop = Xw.sum(0)
    wnbr, ww = topk(ease(Xw, 200))
    print(f"願望清單：train 玩家 {len(us)} 位、{int(wpop.sum())} 筆")

    # 入坑校準表（calib 玩家）
    d = L2[L2.split.isin(["calib", "val"])].copy()          # val 已單獨驗證過校準（紀錄 16），產品用合併後的表
    d["new"] = (d.playtime_forever > 0) & (d.playtime_2weeks >= 0.9 * d.playtime_forever)
    rows = []
    for s, g in d.groupby("steamid"):
        new = g[g.new & g.appid.isin(idx)]
        old = g[~g.new & (g.h > 0) & g.appid.isin(idx)]
        if new.empty or len(old) < 3:
            continue
        op_i = np.array([idx[a] for a in old.appid])
        op_p = np.array([pct(q[idx[a]], h) for a, h in zip(old.appid, old.h)])
        for a, h in zip(new.appid, new.h):
            m = med.get(a, np.inf)
            rows.append((psim_sparse(nbr, w, op_i, op_p, idx[a]), h >= max(m, 2), h < 1))
    R = np.array(rows, np.float64)
    edges = np.quantile(R[:, 0], [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(R[:, 0], edges)
    hook = np.array([R[b == k, 1].mean() for k in range(5)]); bounce = np.array([R[b == k, 2].mean() for k in range(5)])
    n = np.array([(b == k).sum() for k in range(5)])
    print("入坑校準（calib＋val，相似遊戲持久度五等分）：")
    for k in range(5):
        print(f"  第 {k + 1} 組 n={n[k]}：入坑 {hook[k]:.0%}、踩雷 {bounce[k]:.0%}")
    out = Path(__file__).resolve().parents[2] / "data" / "cache" / "taste_ease.npz"
    np.savez_compressed(out, items=items.astype(np.int64), nbr=nbr, w=w, lam=lam,
                        med=np.array([med.get(a, np.nan) for a in items], np.float32), q=q,
                        wpop=wpop.astype(np.float32), wnbr=wnbr, ww=ww,
                        cal_edges=edges, cal_hook=hook, cal_bounce=bounce, cal_n=n)
    print(f"寫入 {out}：{len(items)} 款")


def pct(qrow, h):
    """玩家時數在這款訓練玩家分布裡的百分位（0–1），用 21 個分位點內插。"""
    if np.isnan(qrow[0]) or h <= 0:
        return 0.0
    return float(np.interp(h, qrow, np.linspace(0, 1, 21)))


if __name__ == "__main__":
    main()
