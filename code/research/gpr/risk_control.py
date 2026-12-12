"""保形式風險控制（Learn then Test，Angelopoulos 等 2021）：替「入坑機會高」的提示找門檻，
讓被標上這個提示的遊戲，踩雷率（兩週內玩不到 1 小時）有統計保證不超過 α。python -m gpr.risk_control

做法：
- 題目跟紀錄 16 的校準表一樣：玩家最近兩週才開始玩的遊戲，分數＝相似遊戲持久度（psim）。
- 在 calib 上，每位玩家只隨機取一題，讓題目彼此獨立。
- 門檻 λ 從高往低掃（固定順序檢定，不必做多重比較校正）。每個 λ 檢定「psim ≥ λ 的踩雷率 > α」，
  用 Clopper–Pearson 單尾上界；上界 ≤ α 就繼續往下，第一次失敗就停，取最後一個通過的 λ。
  保證：以至少 1 − δ 的機率，選出的 λ 在新玩家上的踩雷率 ≤ α。
- 在 val 上檢查：實際踩雷率有沒有 ≤ α，以及有多少比例的題目會被標上提示。
test 不讀。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as B

from . import config
from .taste_cf import load
from .taste_export import psim_sparse, pct

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assistant"))
from gpa import taste  # noqa: E402


def cases(L, split, m):
    idx, nbr, w, q, med = m["idx"], m["nbr"], np.maximum(m["w"], 0), m["q"], m["med"]
    d = L[L.split == split].copy()
    d["new"] = (d.playtime_forever > 0) & (d.playtime_2weeks >= 0.9 * d.playtime_forever)
    out = []
    for s, g in d.groupby("steamid"):
        new = g[g.new & g.appid.isin(idx)]
        old = g[~g.new & (g.h > 0) & g.appid.isin(idx)]
        if new.empty or len(old) < 3:
            continue
        op_i = np.array([idx[a] for a in old.appid])
        op_p = np.array([pct(q[idx[a]], h) if not np.isnan(q[idx[a]][0]) else np.nan for a, h in zip(old.appid, old.h)])
        ok = ~np.isnan(op_p)
        op_i, op_p = op_i[ok], op_p[ok]
        for a, h in zip(new.appid, new.h):
            j = idx[a]
            mm = med[j] if not np.isnan(med[j]) else np.inf
            out.append((s, psim_sparse(nbr, w, op_i, op_p, j), h >= max(mm, 2), h < 1))
    return out


def ucb(k, n, delta):
    return 1.0 if n == 0 else float(B.ppf(1 - delta, k + 1, n - k)) if k < n else 1.0


def choose(ps, bad, alpha, delta, grid):
    lam = None
    for t in grid:                                     # 由高到低
        sel = ps >= t
        n = int(sel.sum())
        if n < 100:                                    # 題數太少時上界太寬，先跳過（不算一次檢定）
            continue
        if ucb(int(bad[sel].sum()), n, delta) <= alpha:
            lam = t
        else:
            break
    return lam


def main(delta=0.1, seed=0):
    L, _ = load()
    m = taste.model()
    rng = np.random.default_rng(seed)
    C = cases(L, "calib", m)
    V = cases(L, "val", m)
    # calib：每位玩家一題
    by = {}
    for r in C:
        by.setdefault(r[0], []).append(r)
    C1 = [v[rng.integers(len(v))] for v in by.values()]
    cps = np.array([r[1] for r in C1]); cb = np.array([r[3] for r in C1], float)
    vps = np.array([r[1] for r in V]); vb = np.array([r[3] for r in V], float); vh = np.array([r[2] for r in V], float)
    vs = np.array([r[0] for r in V])
    cnt = {}
    for x in vs:
        cnt[x] = cnt.get(x, 0) + 1
    vw = np.array([1.0 / cnt[x] for x in vs])          # 每位玩家權重相同（跟 calib 每人一題對齊）
    wm = lambda v, sel: float((v[sel] * vw[sel]).sum() / vw[sel].sum())
    grid = np.quantile(cps, np.linspace(0.99, 0.0, 100))
    allv = np.ones(len(vb), bool)
    print(f"calib 每人一題 {len(C1)} 題（全體踩雷率 {cb.mean():.1%}）；val {len(cnt)} 位玩家、{len(V)} 題，每位玩家權重相同（踩雷率 {wm(vb, allv):.1%}、入坑率 {wm(vh, allv):.1%}）")
    print(f"| 目標踩雷率 α | 門檻 λ | val 被標提示的比例 | val 實際踩雷率 [玩家叢集 95% 區間] | val 入坑率 |\n|---|---|---|---|---|")
    res = []
    us = np.unique(vs); pos = {u: np.where(vs == u)[0] for u in us}
    for alpha in (0.15, 0.20, 0.25, 0.30):
        lam = choose(cps, cb, alpha, delta, grid)
        if lam is None:
            print(f"| {alpha:.0%} | 找不到 | – | – | – |")
            res.append({"alpha": alpha, "lam": None})
            continue
        sel = vps >= lam
        br = wm(vb, sel)
        bs = []
        for _ in range(300):
            ii = np.concatenate([pos[u] for u in rng.choice(us, len(us))])
            s2 = vps[ii] >= lam
            bs.append(float((vb[ii][s2] * vw[ii][s2]).sum() / vw[ii][s2].sum()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"| {alpha:.0%} | {lam:.3f} | {vw[sel].sum() / vw.sum():.1%} | {br:.1%} [{lo:.1%}, {hi:.1%}] | {wm(vh, sel):.1%} |")
        res.append({"alpha": alpha, "lam": float(lam), "cover": float(vw[sel].sum() / vw.sum()), "bounce": float(br), "ci": [float(lo), float(hi)],
                    "hook": wm(vh, sel)})
    # 跨種子：重抽 calib 的「每人一題」，看保證失敗的頻率
    fails = {a: 0 for a in (0.15, 0.20, 0.25, 0.30)}
    tries = 50
    for t in range(tries):
        r2 = np.random.default_rng(100 + t)
        D1 = [v[r2.integers(len(v))] for v in by.values()]
        p1 = np.array([r[1] for r in D1]); b1 = np.array([r[3] for r in D1], float)
        for a in fails:
            lam = choose(p1, b1, a, delta, np.quantile(p1, np.linspace(0.99, 0.0, 100)))
            if lam is not None and wm(vb, vps >= lam) > a:
                fails[a] += 1
    print(f"\n重抽 calib {tries} 次，val 實際踩雷率超過 α 的次數（容許 δ = {delta:.0%}）：" + "、".join(f"α={a:.0%}：{v} 次" for a, v in fails.items()))
    r20 = next((r for r in res if r["alpha"] == 0.20 and r.get("lam") is not None), None)
    if r20:                                            # 給助理用：踩雷率保證 ≤ 20% 的門檻
        (Path(__file__).resolve().parents[2] / "data" / "cache" / "risk_gate.json").write_text(json.dumps(
            {"alpha": 0.20, "delta": delta, "lam": r20["lam"], "val_bounce": r20["bounce"], "val_hook": r20["hook"]}), encoding="utf-8")
    (config.RESULTS / "risk_control.json").write_text(json.dumps({"delta": delta, "rows": res, "fails": {str(k): v for k, v in fails.items()},
                                                                   "tries": tries}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
