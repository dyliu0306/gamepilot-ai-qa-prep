"""全庫品味分數（研究紀錄 39A）：45,460 款都算得出來，並和 EASE 品味模型融合。

資料：data/cache/taste_fuse.npz（research/gpr/taste_fuse.py 匯出，只含遊戲層統計，沒有玩家資料）。

- p1：EASE（表內 10,604 款），先用 isotonic 校準成「被深玩的機率」。
- p2：對任何遊戲都算得出的分數。玩家深玩的遊戲當輪廓，特徵＝標籤 idf 餘弦、說明向量餘弦、玩法向量餘弦、
  共玩圖鄰居傳播、熱門度先驗（train 深玩人數、評論數）；表內／表外有向量／表外無向量三組各自一個 logistic。
- 融合：表內 = sigmoid(a·logit(p1) + b·logit(p2) + c)；表外 = τ·p2（τ = 0.25，在 calib 選的，見紀錄）。
  回傳值是校準後「被深玩的機率」，數字很小（頭部約 0.01–0.2）；只拿來排序或做相對比較，不是百分比。

用法：
    from gpa.fuse import fused_scores, explain
    s = fused_scores({appid: hours, ...}, None)          # 全庫
    s = fused_scores(owned, [a, b, c])                    # 指定候選
"""
from __future__ import annotations

import numpy as np

from .kb import DATA

_M = None
_FULL_CACHE: dict[tuple, dict[int, float]] = {}


def clear_cache() -> None:
    _FULL_CACHE.clear()


def _sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def _load():
    global _M
    if _M is not None:
        return _M
    p = DATA / "cache" / "taste_fuse.npz"
    if not p.exists():
        _M = False
        return _M
    z = np.load(p)
    from scipy import sparse
    apps = z["apps"]
    N = len(apps)
    csr = lambda k, shape: sparse.csr_matrix((z[k + "_data"], z[k + "_indices"], z[k + "_indptr"]), shape=shape)
    V, P = z["V"].astype(np.float32), z["P"].astype(np.float32)
    vec_u = z["vec_u"]
    play_u = z["play_u"] if "play_u" in z.files else vec_u      # 舊版 npz（39A）玩法向量與說明向量同列序
    _M = {
        "apps": apps, "N": N, "idx": {int(a): i for i, a in enumerate(apps)},
        "vocab": [str(t) for t in z["tag_vocab"]], "Tn": csr("tn", (N, len(z["tag_vocab"]))),
        "V": V, "P": P, "vec_u": vec_u, "play_u": play_u, "has_vec": np.isin(np.arange(N), vec_u),
        "C": csr("co", (N, N)), "E": csr("e", (N, N)),
        "in_tab": z["in_tab"], "med": z["med_eff"], "lp": z["lp"], "lr": z["lr"],
        "mu": z["p2_mu"], "sd": z["p2_sd"], "coef": z["p2_coef"], "b": z["p2_b"],
        "iso_x": z["iso_x"], "iso_y": z["iso_y"], "fl": z["fuse_lr"], "tau": float(z["tau"]),
    }
    vrow = np.full(N, -1, np.int64)
    vrow[vec_u] = np.arange(len(vec_u))
    _M["vrow"] = vrow
    prow = np.full(N, -1, np.int64)
    prow[play_u] = np.arange(len(play_u))
    _M["prow"] = prow
    _M["group"] = np.where(_M["in_tab"], 0, np.where(_M["has_vec"], 1, 2))
    return _M


def available() -> bool:
    return bool(_load())


def _hist(owned: dict) -> np.ndarray:
    """深玩的遊戲（全庫索引）：時數 ≥ 2 小時且不低於該款 train 玩家中位數；一款都沒有就取玩最久的 5 款。"""
    m = _load()
    hs = {}
    for a, v in owned.items():
        i = m["idx"].get(int(a))
        h = (v.get("hours") if isinstance(v, dict) else v) or 0
        if i is not None and h > 0:
            hs[i] = max(hs.get(i, 0), float(h))
    deep = [i for i, h in hs.items() if h >= 2 and h >= m["med"][i]]
    if not deep:
        deep = sorted(hs, key=lambda i: -hs[i])[:5]
    return np.array(sorted(deep), np.int64)


def _components(m, hist):
    N = m["N"]
    n = len(hist)
    u = np.asarray(m["Tn"][hist].sum(0)).ravel()
    u /= np.linalg.norm(u) + 1e-9
    tag = np.asarray(m["Tn"] @ u, np.float32).ravel()
    out = {"tag": tag}
    for key, M, rowmap, tgt in (("desc", m["V"], m["vrow"], m["vec_u"]), ("play", m["P"], m["prow"], m["play_u"])):
        sc = np.zeros(N, np.float32)
        r = rowmap[hist]; r = r[r >= 0]
        if len(r):
            q = M[r].sum(0)
            q /= np.linalg.norm(q) + 1e-9
            sc[tgt] = M @ q
        out[key] = sc
    C = m["C"]
    seg = [slice(C.indptr[h], C.indptr[h + 1]) for h in hist]
    ind = np.concatenate([C.indices[s] for s in seg]); dat = np.concatenate([C.data[s] for s in seg])
    out["co"] = np.bincount(ind, weights=dat, minlength=N).astype(np.float32) / n
    seed = np.zeros(N, np.float32)
    seed[hist[m["in_tab"][hist]]] = 1
    out["s1"] = np.asarray(m["E"] @ seed, np.float32).ravel()
    return out


def _x2(m, f, idx):
    tag, desc, play = f["tag"][idx], f["desc"][idx], f["play"][idx]
    co = np.log1p(100 * f["co"][idx])
    lp, lr = m["lp"][idx], m["lr"][idx]
    return np.stack([tag, desc, play, co, lp, lr, tag * lp, desc * lp, co * lp, co * tag, lp * lr], 1)


def _score(m, hist, idx):
    f = _components(m, hist)
    X = _x2(m, f, idx)
    g = m["group"][idx]
    z = np.zeros(len(idx))
    for k in range(3):
        s = g == k
        if s.any():
            z[s] = ((X[s] - m["mu"][k]) / m["sd"][k]) @ m["coef"][k] + m["b"][k]
    p2 = _sig(z)
    s1 = f["s1"][idx]
    p1 = np.interp(s1, m["iso_x"], m["iso_y"]) + 1e-9 * s1
    a, b, c = m["fl"]
    stack = _sig(a * _logit(p1) + b * _logit(p2) + c)
    fused = np.where(m["in_tab"][idx], stack, m["tau"] * p2)
    return fused, p1, p2, f


def fused_scores(owned: dict, candidates: list | None = None) -> dict:
    """owned：appid → 時數（或 {"hours": 時數}）。candidates 為 None 表示全庫。

    回傳 appid → 校準後被深玩的機率（0–1）。呼叫端自行過濾已擁有的遊戲。
    沒有可用資料（檔案不存在、玩家沒有任何玩過的遊戲）時回傳空 dict。
    """
    m = _load()
    if not m:
        return {}
    hist = _hist(owned)
    if len(hist) == 0:
        return {}
    if candidates is None:
        ckey = (id(m), tuple(int(i) for i in hist))
        cached = _FULL_CACHE.get(ckey)
        if cached is not None:
            return dict(cached)
        idx = np.arange(m["N"])
        fused = _score(m, hist, idx)[0]
        out = {int(m["apps"][i]): float(s) for i, s in zip(idx, fused)}
        if len(_FULL_CACHE) > 32:
            _FULL_CACHE.clear()
        _FULL_CACHE[ckey] = out
        return dict(out)
    idx = np.array([m["idx"][int(a)] for a in candidates if int(a) in m["idx"]], np.int64)
    fused = _score(m, hist, idx)[0]
    return {int(m["apps"][i]): float(s) for i, s in zip(idx, fused)}


def explain(owned: dict, appid: int) -> dict:
    """回傳這款遊戲的主要依據：最相近的 2 款已深玩遊戲、重疊標籤、各分數成分。"""
    m = _load()
    if not m or int(appid) not in m["idx"]:
        return {}
    hist = _hist(owned)
    if len(hist) == 0:
        return {}
    j = m["idx"][int(appid)]
    fused, p1, p2, _ = _score(m, hist, np.array([j]))
    C, E, Tn = m["C"], m["E"], m["Tn"]
    erow = dict(zip(E.indices[E.indptr[j]:E.indptr[j + 1]].tolist(), E.data[E.indptr[j]:E.indptr[j + 1]].tolist()))
    rows = m["vrow"]
    tj = Tn[j].toarray().ravel()
    det = []
    for h in hist:
        h = int(h)
        s, e = C.indptr[h], C.indptr[h + 1]
        hit = np.where(C.indices[s:e] == j)[0]
        co = float(C.data[s + hit[0]]) if len(hit) else 0.0
        ew = max(erow.get(h, 0.0), 0.0)
        d = float(m["V"][rows[h]] @ m["V"][rows[j]]) if rows[h] >= 0 and rows[j] >= 0 else 0.0
        t = float(Tn[h].toarray().ravel() @ tj)
        det.append((h, ew, co, max(d, 0.0), t))
    D = np.array([x[1:] for x in det])
    mx = np.maximum(D.max(0), 1e-9)
    comb = (D / mx) @ np.array([0.35, 0.30, 0.15, 0.20])
    top = np.argsort(-comb)[:2]
    u = np.asarray(Tn[hist].sum(0)).ravel()
    tag_contrib = u * tj
    tags = [m["vocab"][k] for k in np.argsort(-tag_contrib)[:5] if tag_contrib[k] > 0]
    return {
        "appid": int(appid), "score": float(fused[0]), "in_taste_table": bool(m["in_tab"][j]),
        "p1_ease": float(p1[0]) if m["in_tab"][j] else None, "p2_content": float(p2[0]),
        "similar_owned": [{"appid": int(m["apps"][det[k][0]]), "ease_w": float(det[k][1]), "coplay": float(det[k][2]),
                           "desc_cos": float(det[k][3]), "tag_cos": float(det[k][4])} for k in top if comb[k] > 0],
        "shared_tags": tags,
    }
