"""品味模型（EASE，Steck 2019）：用「玩家深玩了哪些遊戲」預測他還會深玩哪些。

模型由 research/gpr/taste_export.py 用訓練玩家算好，這裡只讀 data/cache/taste_ease.npz。
每款遊戲存「最能帶動它的前 200 款來源」與權重，所以推薦時可以說出理由：
「因為你深玩了 X、Y」＝對這款分數貢獻最大的兩款。
"""
from __future__ import annotations

import json

import numpy as np

from .kb import DATA

_M = None


def model():
    global _M
    if _M is None:
        p = DATA / "cache" / "taste_ease.npz"
        if not p.exists():
            _M = False
            return _M
        z = np.load(p)
        items = z["items"]
        _M = {"items": items, "idx": {int(a): i for i, a in enumerate(items)}, "nbr": z["nbr"],
              "w": z["w"].astype(np.float32), "med": z["med"]}
        for k in ("q", "wpop", "wnbr", "ww", "cal_edges", "cal_hook", "cal_bounce", "cal_n"):
            if k in z.files:
                _M[k] = z[k].astype(np.float32) if k == "ww" else z[k]
    return _M


def deep_games(owned: dict) -> dict:
    """玩家深玩的遊戲 → 權重。深玩＝時數 ≥ 2 小時，且不低於該款訓練玩家的中位數（跟研究同一個定義）。"""
    m = model()
    if not m:
        return {}
    out = {}
    for a, v in owned.items():
        i = m["idx"].get(int(a))
        h = (v.get("hours") if isinstance(v, dict) else v) or 0
        if i is None or h < 2:
            continue
        md = m["med"][i]
        if np.isnan(md) or h >= md:
            out[i] = 1.0
    return out


MIN_PERSONAL_GAMES = 3
MIN_PERSONAL_HOURS = 2.0


def is_personal_ready(owned: dict | None) -> bool:
    """統一的個人化啟用門檻：至少 3 款遊玩滿 2 小時的遊戲。"""
    if not owned:
        return False
    return sum(1 for v in owned.values() if _h(v) >= MIN_PERSONAL_HOURS) >= MIN_PERSONAL_GAMES


MID_W = 0.5   # 研究紀錄 42C：玩過 2 小時以上、沒到中位數、但不在最低四分之一的遊戲當弱種子；calib R@10 +0.014，val +0.010 [−0.000, +0.020]


def seed_weights(owned: dict) -> dict:
    """推薦用的種子：深玩 1.0；玩過 2 小時以上、低於該款中位數、但不低於第 25 百分位的給 MID_W。"""
    m = model()
    if not m:
        return {}
    out = {}
    for a, v in owned.items():
        i = m["idx"].get(int(a))
        h = (v.get("hours") if isinstance(v, dict) else v) or 0
        if i is None or h < 2:
            continue
        md = m["med"][i]
        if np.isnan(md) or h >= md:
            out[i] = 1.0
        elif "q" not in m or np.isnan(m["q"][i][0]) or np.interp(h, m["q"][i], np.linspace(0, 1, 21)) >= 0.25:
            out[i] = MID_W                  # 淺嘗（同款玩家最低四分之一）不算：calib 選這個版本
    return out


def scores(seed: dict) -> tuple[np.ndarray, callable] | None:
    """seed：物品索引 → 權重。回傳（每款分數, why(j) → 貢獻最大的來源 appid 清單）。"""
    m = model()
    if not m or not seed:
        return None
    n = len(m["items"])
    s = np.zeros(n, np.float32)
    src = np.zeros(n, np.float32)
    for i, v in seed.items():
        src[i] = v
    wt = m["w"] * src[m["nbr"]]                        # n × 200：鄰居是種子時乘上種子權重
    s = wt.sum(1)

    def why(j: int, k: int = 2):
        r = m["idx"].get(int(j))
        if r is None:
            return []
        o = np.argsort(-wt[r])[:k]
        return [int(m["items"][m["nbr"][r, x]]) for x in o if wt[r, x] > 0]
    return s, why


def recommend(owned: dict, k: int = 8, ok=None, anchors=None, mute=(), boost=(), drop_seed=False, power=1.0) -> list[tuple[int, float, list[int]]]:
    """依整個遊戲庫（或指定的 anchors）推薦還沒有的遊戲。ok(appid) 回傳 False 的不收。

    mute／boost：玩家在「我的口味」拿掉或加強的品味維度。
    """
    m = model()
    if not m:
        return []
    base = owned
    if mute and drop_seed and not anchors:
        base = seed_without(owned, mute) or owned
    seed = {m["idx"][a]: 1.0 for a in anchors if a in m["idx"]} if anchors else seed_weights(base)
    if not any(v >= 1 for v in seed.values()) and owned and not anchors:   # 沒有任何一款達到深玩門檻：改用玩最久的 5 款
        h = lambda a: ((owned[a].get("hours") if isinstance(owned[a], dict) else owned[a]) or 0)
        top = [a for a in sorted(owned, key=lambda a: -h(a)) if h(a) > 0 and int(a) in m["idx"]][:5]
        seed = {m["idx"][int(a)]: 1.0 for a in top}
    r = scores(seed)
    if r is None:
        return []
    s, why = r
    f = edit_weights(mute, boost, power)
    if f is not None:
        s = s * f
    out = []
    for j in np.argsort(-s):
        if s[j] <= 0 or len(out) >= k:
            break
        a = int(m["items"][j])
        if a in owned or (anchors and a in anchors) or (ok and not ok(a)):
            continue
        out.append((a, float(s[j]), why(a)))
    return out


def recommend_ranked(
    owned: dict, k: int = 8, ok=None, anchors=None, mute=(), boost=(), drop_seed=False, power=1.0,
    catalog_total: int | None = None,
) -> list[tuple[int, float, list[int], float]]:
    """同 recommend（保留 42C 弱種子與品味編輯），額外回傳每款在全庫未擁有遊戲中的前百分比 top_frac（0–1）。"""
    m = model()
    if not m:
        return []
    base = owned
    if mute and drop_seed and not anchors:
        base = seed_without(owned, mute) or owned
    seed = {m["idx"][a]: 1.0 for a in anchors if a in m["idx"]} if anchors else seed_weights(base)
    if not any(v >= 1 for v in seed.values()) and owned and not anchors:
        h = lambda a: ((owned[a].get("hours") if isinstance(owned[a], dict) else owned[a]) or 0)
        top = [a for a in sorted(owned, key=lambda a: -h(a)) if h(a) > 0 and int(a) in m["idx"]][:5]
        seed = {m["idx"][int(a)]: 1.0 for a in top}
    r = scores(seed)
    if r is None:
        return []
    s, why = r
    f = edit_weights(mute, boost, power)
    if f is not None:
        s = s * f
    excl = {int(a) for a in (owned or ())} | ({int(a) for a in anchors} if anchors else set())
    unowned_scores = np.sort(np.array([s[j] for j, a in enumerate(m["items"]) if int(a) not in excl], dtype=np.float32))
    denom = max(int(catalog_total or 0), len(unowned_scores), 1)
    n_un = len(unowned_scores)
    out = []
    for j in np.argsort(-s):
        if s[j] <= 0 or len(out) >= k:
            break
        a = int(m["items"][j])
        if a in excl or (ok and not ok(a)):
            continue
        above = n_un - int(np.searchsorted(unowned_scores, s[j], side="right"))
        out.append((a, float(s[j]), why(a), float(above / denom)))
    return out


def _h(v):
    return ((v.get("hours") if isinstance(v, dict) else v) or 0)


def played_pct(owned: dict) -> tuple[np.ndarray, np.ndarray]:
    """玩家玩過的遊戲（物品索引）與他在各款的時數百分位（跟同款訓練玩家比）。"""
    m = model()
    ii, pp = [], []
    if not m or "q" not in m:
        return np.array(ii, int), np.array(pp, np.float32)
    grid = np.linspace(0, 1, 21)
    for a, v in owned.items():
        i = m["idx"].get(int(a)); h = _h(v)
        if i is None or h <= 0 or np.isnan(m["q"][i][0]):
            continue
        p = float(np.interp(h, m["q"][i], grid))
        d = v.get("days") if isinstance(v, dict) else None
        if d is not None and d <= 14 and p < 0.5:
            continue                    # 兩週內還在玩、時數還低：還沒玩完（右設限），不能當成「很快就停」
        ii.append(i); pp.append(p)
    return np.array(ii, int), np.array(pp, np.float32)


_G = None


def gate():
    """research/gpr/risk_control.py 算出的提示門檻：psim ≥ lam 的推薦，踩雷率有統計保證 ≤ alpha。"""
    global _G
    if _G is None:
        import json
        p = DATA / "cache" / "risk_gate.json"
        _G = json.loads(p.read_text(encoding="utf-8")) if p.exists() else False
    return _G


_B = None


def blend():
    """research/gpr/risk_blend.py 的 logistic 係數、遊戲踩雷率表與 α=25% 門檻；沒有檔案就回傳 False。"""
    global _B
    if _B is None:
        import json
        p, q = DATA / "cache" / "risk_blend.json", DATA / "cache" / "risk_blend_game_rates.json"
        if p.exists() and q.exists():
            _B = json.loads(p.read_text(encoding="utf-8"))
            _B["rates"] = {int(k): v["bounce"] for k, v in json.loads(q.read_text(encoding="utf-8"))["games"].items()}
        else:
            _B = False
    return _B


def blend_safe(bl: dict, ps: float, appid: int) -> float:
    """預測「不踩雷」機率；表裡沒有的遊戲用全體踩雷率。"""
    gr = min(max(bl["rates"].get(int(appid), bl["prior"]), 1e-4), 1 - 1e-4)
    x = np.array([ps, np.log(gr / (1 - gr))])
    z = (x - np.array(bl["mean"])) / np.array(bl["sd"])
    p = 1 / (1 + np.exp(-(float(np.dot(bl["coef"], z)) + bl["intercept"])))
    return 1 - p


def risk(owned: dict, appid: int, pos: dict | None = None) -> dict | None:
    """相似遊戲持久度 → 校準過的入坑率與踩雷率（研究端 calib 玩家算出的五等分表）。

    入坑＝兩週內就玩到該款玩家的時數中位數（且 ≥ 2 小時）；踩雷＝兩週內不到 1 小時。
    """
    m = model()
    j = m["idx"].get(int(appid)) if m else None
    if j is None or "cal_edges" not in m:
        return None
    if not is_personal_ready(owned):
        return None
    if pos is None:                     # 一次推薦多款時，呼叫端先算好 dict(zip(*played_pct(owned))) 傳進來
        pos = dict(zip(*played_pct(owned)))
    if len(pos) < 3:
        return None
    src = m["nbr"][j]; wt = np.maximum(m["w"][j], 0)
    mm = np.array([pos.get(int(i), np.nan) for i in src])
    ok = ~np.isnan(mm)
    if wt[ok].sum() < 1e-3:
        return None                     # 他沒玩過任何相似的遊戲，不下判斷
    ps = float((np.sum(wt[ok] * mm[ok]) + 0.025) / (np.sum(wt[ok]) + 0.05))
    b = int(np.digitize(ps, m["cal_edges"]))
    hook, bounce = float(m["cal_hook"][b]), float(m["cal_bounce"][b])
    g = gate()
    bl = blend()
    if bl:                              # 研究紀錄 28A：psim＋遊戲本身踩雷率，α=25% 的清單版保證
        safe = blend_safe(bl, ps, appid)
        if safe >= bl["lam"]:
            b, bounce = 4, bl["val_bounce"]
        elif b == 4:
            b = 3
        if b == 0 and g and "low_bounce" in g:
            bounce = g["low_bounce"]
        return {"psim": ps, "safe": safe, "bin": b, "hook": hook, "bounce": bounce, "guarantee": b == 4,
                "basis": [int(m["items"][src[x]]) for x in np.argsort(-(wt * ok))[:2] if ok[x] and wt[x] > 0]}
    if g:                               # 研究紀錄 20：高的一端改用有保證的門檻（踩雷率以 90% 信心 ≤ 20%）
        if ps >= g["lam"]:
            b, hook, bounce = 4, g["val_hook"], g["val_bounce"]
        elif b == 4:
            b = 3
        if b == 0 and "low_bounce" in g:   # 低的一端改用每位玩家等權的踩雷率（研究紀錄 21A）
            bounce = g["low_bounce"]
    return {"psim": ps, "bin": b, "hook": hook, "bounce": bounce, "guarantee": bool(g and b == 4),
            "basis": [int(m["items"][src[x]]) for x in np.argsort(-(wt * ok))[:2] if ok[x] and wt[x] > 0]}


def want(owned: dict, k: int = 4, ok=None, wish: list | None = None, exclude=(), mute=(), boost=()) -> list[int]:
    """「你可能也想要的」：品味分數、願望熱門、（有的話）你的願望清單共現，三者排名平均。

    研究紀錄 15：這個組合預測「接下來會許願的遊戲」比只看遊戲庫高約 40%；
    但它會拉低「會深玩」的預測（0.121 → 0.103），所以只放在另一區，不跟深玩推薦混排。
    """
    m = model()
    if not m or "wpop" not in m:
        return []
    r = scores(deep_games(owned))
    if r is None:
        return []
    rk = lambda v: np.argsort(np.argsort(-v)).astype(np.float64)
    f = edit_weights(mute, boost)
    tot = rk(r[0] * f if f is not None else r[0]) + rk(m["wpop"] * f if f is not None else m["wpop"])
    if wish:
        seed = np.zeros(len(m["items"]), bool)
        for a in wish:
            if int(a) in m["idx"]:
                seed[m["idx"][int(a)]] = True
        if seed.any():
            tot += rk(np.where(seed[m["wnbr"]], m["ww"], 0).sum(1))
    out = []
    for j in np.argsort(tot):
        a = int(m["items"][j])
        if a in owned or a in exclude or (wish and a in wish) or (ok and not ok(a)):
            continue
        out.append(a)
        if len(out) >= k:
            break
    return out


# ---------- 品味畫像（NMF 維度，research/gpr/taste_dims.py；名稱由 bench/dims_name.py 用 LLM 命名並做入侵測試） ----------
_D = None


def dims():
    """H：維度 × 物品；S：每款遊戲在各維度的占比；e2d：品味模型物品索引 → 維度矩陣的欄。"""
    global _D
    if _D is None:
        import json
        p, pn = DATA / "cache" / "taste_dims.npz", DATA / "cache" / "taste_dims_names.json"
        m = model()
        if not (m and p.exists() and pn.exists()):
            _D = False
            return _D
        z = np.load(p)
        H = z["H"].astype(np.float64)
        di = {int(a): i for i, a in enumerate(z["items"])}
        e2d = np.array([di.get(int(a), -1) for a in m["items"]])
        _D = {"H": H, "S": H / (H.sum(0, keepdims=True) + 1e-12), "pop": z["pop"].astype(np.float64), "idx": di,
              "items": z["items"], "e2d": e2d, "names": json.load(open(pn, encoding="utf-8"))}
    return _D


def _seed_appids(owned: dict) -> list[int]:
    m = model()
    seed = deep_games(owned)
    if seed:
        return [int(m["items"][i]) for i in seed]
    top = [a for a in sorted(owned, key=lambda a: -_h(owned[a])) if _h(owned[a]) > 0 and int(a) in m["idx"]][:5]
    return [int(a) for a in top]


def profile(owned: dict) -> dict | None:
    """玩家的品味組成：把深玩的遊戲當成一列，用非負最小平方解出各維度的權重（跟 NMF 訓練時同一個正規化）。

    回傳 {dims: [{dim, name, desc, share, games}], other: 名稱不可靠的維度加總占比, n: 用了幾款}。
    """
    D = dims()
    if not D:
        return None
    from scipy.optimize import nnls
    ap = [a for a in _seed_appids(owned) if a in D["idx"]]
    if len(ap) < 3:
        return None
    J = np.array([D["idx"][a] for a in ap])
    x = np.zeros(D["H"].shape[1])
    x[J] = 1 / np.sqrt(D["pop"][J])
    w, _ = nnls(D["H"].T, x)
    C = w[:, None] * D["H"][:, J]                      # 維度 × 他的遊戲：每款遊戲由各維度解釋了多少
    tot = C.sum()
    if tot <= 0:
        return None
    share = C.sum(1) / tot
    out, other = [], 0.0
    for d in np.argsort(-share):
        nm = D["names"][d]
        if share[d] < 0.03:
            break
        if not nm["ok"]:
            other += share[d]
            continue
        # 代表作：這款遊戲至少 35% 由這個口味解釋；一款都沒有的口味證據不足，歸進零散口味
        g = [ap[k] for k in np.argsort(-C[d]) if C[d, k] >= 0.35 * C[:, k].sum() and C[d, k] > 0]
        if not g:
            other += share[d]
            continue
        out.append({"dim": int(d), "name": nm["name"], "desc": nm["desc"], "share": float(share[d]), "games": g[:3], "games_all": g})
    return {"dims": out, "other": float(other), "n": len(ap), "deep": bool(deep_games(owned)),
            "main": {ap[k]: int(np.argmax(C[:, k])) for k in range(len(ap))}}


def edit_weights(mute=(), boost=(), power=1.0) -> np.ndarray | None:
    """編輯口味後，品味模型每款遊戲的分數倍率：拿掉的維度乘上（1 − 占比），加強的乘上（1 ＋ 占比）。"""
    D = dims()
    if not D or not (mute or boost):
        return None
    f = np.ones(len(D["e2d"]))
    ok = D["e2d"] >= 0
    for d in mute:                                    # mute 可以是 {維度: 次方}：「少推」1 次方、「不要」3 次方
        pw = mute[d] if isinstance(mute, dict) else power
        f[ok] *= (1 - D["S"][d, D["e2d"][ok]]) ** pw
    for d in boost:
        f[ok] *= 1 + D["S"][d, D["e2d"][ok]]
    return f


def seed_without(owned: dict, mute=()) -> dict | None:
    """拿掉某個口味時，主要由那個維度解釋的深玩遊戲不再當推薦的種子。"""
    if not mute:
        return None
    p = profile(owned)
    if not p:
        return None
    keep = {a: owned[a] for a in owned if p["main"].get(int(a)) not in set(mute)}
    return keep


def typical_hours(appid: int) -> float | None:
    """同款遊戲的訓練玩家（遊戲庫玩家，時數 > 0）時數中位數；給個人化時數預估當對照。"""
    m = model()
    i = m["idx"].get(int(appid)) if m and "q" in m else None
    if i is None or np.isnan(m["q"][i][10]):
        return None
    return float(m["q"][i][10])


def score_owned(owned: dict, pool: list) -> list[tuple[int, float, list[int]]]:
    """替遊戲庫裡還沒玩的遊戲打品味分數（同 recommend 的 EASE 分數），給待玩清單排序用。"""
    m = model()
    if not m or not pool:
        return []
    seed = deep_games(owned)
    if not seed:
        top = [a for a in sorted(owned, key=lambda a: -_h(owned[a])) if _h(owned[a]) > 0 and int(a) in m["idx"]][:5]
        seed = {m["idx"][int(a)]: 1.0 for a in top}
    r = scores(seed)
    if r is None:
        return []
    s, why = r
    out = [(int(a), float(s[m["idx"][int(a)]]), why(int(a))) for a in pool if int(a) in m["idx"]]
    return sorted(out, key=lambda x: -x[1])


_PH = None
_PH_RULE = {"low_med_h": 3.0, "low_nl": 80, "mid_med_h": 6.0}     # 與 research/gpr/surv_mondrian_final.py 的 RULE 相同


def _ph_params():
    global _PH
    if _PH is None:
        p = DATA / "cache" / "personal_hours_c_params.json"
        _PH = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _PH


def personal_hours(owned: dict, appids: list) -> dict:
    """研究紀錄 35A：個人時數預估 = 同款遊戲中位數 Y × 玩家在相似遊戲上的相對投入。

    殘差 = 候選遊戲 EASE 前 200 個來源中，玩家玩過（時數 > 0、不含候選本身）的遊戲 log(時數 / 該款 Y) 的 w 加權平均，
    再乘 n/(n+10) 縮減（n＝命中來源款數），來源少時自動靠回 Y。
    純 val：遊戲內 C 0.610（時數模型 0.562），log 誤差中位 1.03（模型 1.25）；區間依投入層級 × n 的保形分位數，
    lo／med 涵蓋 0.80／0.50，上下限中位差 15.7 倍（模型 24 倍）。不在品味模型內的遊戲查不到 Y，回傳裡沒有它，呼叫端改用時數模型。
    回傳 {appid: {"lo", "med", "hi", "n"}}。
    """
    m, P = model(), _ph_params()
    if not m or "q" not in m or not P:
        return {}
    if not is_personal_ready(owned):
        return {}
    lib = {int(a): float(_h(v)) for a, v in owned.items() if _h(v) > 0}
    Y = m["q"][:, 10]
    hv = np.array(list(lib.values()))
    med_h, nl = float(np.median(hv)), len(hv)
    r = _PH_RULE
    tier = 0 if (med_h < r["low_med_h"] or nl < r["low_nl"]) else (1 if med_h < r["mid_med_h"] else 2)
    lres = {}
    for a, h in lib.items():
        i = m["idx"].get(a)
        if i is not None and not np.isnan(Y[i]) and Y[i] > 0:
            lres[i] = np.log(h) - np.log(Y[i])
    ns, ks, shift = int(P["n_sources"]), float(P["shrink_k"]), float(P["log_shift"])
    out = {}
    for a in appids:
        i = m["idx"].get(int(a))
        if i is None or np.isnan(Y[i]) or Y[i] <= 0:
            continue
        src, wt = m["nbr"][i][:ns], m["w"][i][:ns]
        num = den = 0.0
        n = 0
        for q, w_ in zip(src, wt):
            q = int(q)
            if w_ > 0 and q in lres and q != i:
                num += w_ * lres[q]; den += w_; n += 1
        res = num / den if den else 0.0
        pc = float(Y[i] * np.exp(res * n / (n + ks)) * np.exp(shift))
        nb = "n<10" if n <= 9 else ("n10-29" if n <= 29 else "n>=30")
        Q = P["quantiles"].get(f"t{tier}_{nb}") or P["quantiles"]["_all"]
        out[int(a)] = {"lo": pc * float(np.exp(Q["q20"])), "med": pc * float(np.exp(Q["q50"])),
                       "hi": pc * float(np.exp(Q["q80"])), "n": n, "tier": tier, "src": "c",
                       "r": float(res * n / (n + ks) + shift)}
    return out


_PP = None


def prob_over(appid: int, t: float, r: float) -> float | None:
    """研究紀錄 36A：你玩超過 t 小時的機率＝同款遊戲 train 玩家的時數分布，依你的相對投入 r 平移（λ=1.25）。

    純 val：t=0.5–100 小時各門檻 ECE 0.011–0.018，對不平移的經驗比例 Brier skill +0.055～+0.073，不需再校準。
    只在 0.5–100 小時驗證過；超出範圍或不在分位數表內回傳 None。
    """
    global _PP
    if _PP is None:
        q, pp = DATA / "cache" / "personal_prob_quantiles.npz", DATA / "cache" / "personal_prob_params.json"
        if not (q.exists() and pp.exists()):
            _PP = {}
        else:
            z, P = np.load(q), json.loads(pp.read_text(encoding="utf-8"))
            _PP = {"idx": {int(a): i for i, a in enumerate(z["appids"])}, "q": z["q"].astype(float), "n": z["n"],
                   "glob": z["glob"].astype(float), "lev": np.asarray(z["levels"], float),
                   "lam": float(P["lambda"]), "ks": float(P["KS"])}
    if not _PP or not (0.5 <= t <= 100):
        return None
    i = _PP["idx"].get(int(appid))
    if i is None:
        return None
    lev = _PP["lev"] / 100 if _PP["lev"].max() > 1 else _PP["lev"]
    x = t / np.exp(_PP["lam"] * r)
    sg = 1 - np.interp(x, _PP["q"][i], lev, left=0.0, right=1.0)
    sa = 1 - np.interp(x, _PP["glob"], lev, left=0.0, right=1.0)
    w = _PP["n"][i] / (_PP["n"][i] + _PP["ks"])
    return float(w * sg + (1 - w) * sa)
