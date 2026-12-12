"""查詢工具：全部在記憶體裡算，不呼叫模型。

- search(plan)：硬條件過濾＋排序
- similar(anchors, plan)：共玩圖＋標籤＋說明向量＋玩法向量的加權相似度，再套硬條件
- facts(appid, fields)：單款遊戲的資料（附來源欄位）
"""
from __future__ import annotations

import math
import time

import numpy as np

FILTER_KEYS = {"price_max", "price_min", "orig_min", "orig_max", "free", "discount_min", "on_sale", "pct_min", "reviews_min",
               "reviews_max", "zh", "zh_audio", "deck", "controller", "players_min", "online_coop", "local_coop", "coop", "pvp",
               "single", "mmo", "split_screen", "hltb_max", "hltb_min", "year_min", "year_max", "date_min", "date_max",
               "near_low_pct", "mac", "linux", "vr", "exclude_early_access"}


def normalize_plan(p: dict, kb) -> dict:
    """修正 LLM 常見的格式問題：條件放錯層、標籤大小寫、數字字串。"""
    p = dict(p)
    for k in ("exclude", "games", "anchor", "tags_all", "tags_any", "tags_boost", "tags_none"):   # 這些都應該是清單，模型偶爾給成單一字串
        if isinstance(p.get(k), str):
            p[k] = [p[k]]
    f = dict(p.get("filters") or {})
    for k in list(p):
        if k in FILTER_KEYS:
            f[k] = p.pop(k)
    for k, v in list(f.items()):
        if isinstance(v, str) and v.replace(".", "", 1).isdigit():
            f[k] = float(v)
    p["filters"] = f
    for key in ("tags_all", "tags_any", "tags_boost", "tags_none"):
        out = []
        for t in p.get(key) or []:
            tt = kb.tag_lc.get(str(t).lower())
            if tt and tt not in out:
                out.append(tt)
        p[key] = out
    return p


def hardness(g) -> float:
    """難度（0–1）：Difficult 標籤在玩家投票的排名越前越難；評論提到難度時以負評為主再加一點。"""
    h = 0.0
    if "Difficult" in g.tags:
        p = g.tags.index("Difficult")
        h = 1.0 if p < 5 else 0.7 if p < 10 else 0.4 if p < 20 else 0.2
    m, _, n = g.aspects.get("difficulty", (0, 0, 0))
    if m >= 10 and n / m > 0.5:
        h += 0.2
    return min(h, 1.0)


def hours(g, prefer="hltb"):
    """通關時數：IGDB 主線優先，沒有時用評論者總時數中位數。回傳 (小時, 來源)。"""
    if g.hltb_main and g.pt_p75 and (g.pt_n or 0) >= 50 and g.hltb_main > 3 * g.pt_p75:   # IGDB 回報偏離評論者時數太多，不採用
        return (g.pt_med, "評論者時數中位數") if g.pt_med else (None, None)
    if g.hltb_main and g.hltb_main <= 300:
        return g.hltb_main, "IGDB 主線"
    if g.hltb_normal and g.hltb_normal <= 300:
        return g.hltb_normal, "IGDB 一般"
    if g.pt_med:
        return g.pt_med, "評論者時數中位數"
    return None, None


# Steam 類型裡屬於軟體的（資料庫存中文名稱）：桌布、建模、剪輯這類不是遊戲
SOFTWARE = {"工具", "動畫和建模", "設計和繪圖", "影片製作", "遊戲開發", "網頁出版", "圖像編輯", "軟體訓練", "音訊製作",
            "Utilities", "Design & Illustration", "Animation & Modeling", "Photo Editing", "Video Production", "Audio Production",
            "Software Training", "Web Publishing", "Game Development"}


COOP_TAGS = {"Co-op", "Online Co-Op", "Local Co-Op", "Co-op Campaign"}
VERSUS_TAGS = {"PvP", "Competitive", "eSports", "Battle Royale", "Arena Shooter", "Hero Shooter", "MOBA", "Social Deduction"}


def coop_primary(g) -> bool:
    """合作是不是這款的主要玩法：Steam 玩家標籤依票數排序，合作類標籤要出現在前 20 個、
    而且排在 PvP／競技類標籤前面（Siege、THE FINALS 有附屬合作模式但主體是對戰）。沒有標籤的遊戲不排除。"""
    tags = list(g.tags[:20])
    if not tags:
        return True
    ci = next((i for i, t in enumerate(tags) if t in COOP_TAGS), None)
    if ci is None:
        return False
    vi = next((i for i, t in enumerate(tags) if t in VERSUS_TAGS), None)
    # 對戰或社交推理類標籤進到前 4 名，代表主體玩法是互相對抗（鵝鴨殺、Among Us 的「線上合作」票數雖高也一樣）
    return vi is None or (ci < vi and vi >= 4)


def passes(g, f: dict, today_s: str | None = None) -> bool:
    if g.type != "game" or not g.visible or g.coming_soon or (SOFTWARE & set(g.genres)):
        return False
    p = g.price
    if f.get("free") is True and not g.is_free:
        return False
    if f.get("free") is False and (g.is_free or (p is not None and p == 0)):
        return False
    if "price_max" in f and (p is None or p > f["price_max"]):
        return False
    if "price_min" in f and (p is None or p < f["price_min"]):
        return False
    orig = g.price_initial or p
    if "orig_min" in f and (orig is None or orig < f["orig_min"]):
        return False
    if "orig_max" in f and (orig is None or orig > f["orig_max"]):
        return False
    if "discount_min" in f and g.discount < f["discount_min"]:
        return False
    if f.get("on_sale") and g.discount <= 0:
        return False
    if "pct_min" in f and (g.pct is None or g.pct < f["pct_min"]):
        return False
    if "reviews_min" in f and g.reviews < f["reviews_min"]:
        return False
    if "reviews_max" in f and g.reviews > f["reviews_max"]:
        return False
    if f.get("zh") and not g.zh_ui:
        return False
    if f.get("zh_audio") and not g.zh_audio:
        return False
    d = f.get("deck")
    if d == "verified" and g.deck != "verified":
        return False
    if d == "playable" and g.deck not in ("verified", "playable"):
        return False
    if f.get("controller") and g.controller not in ("full", "partial"):
        return False
    m = g.modes
    if f.get("online_coop") and "online_coop" not in m:
        return False
    if f.get("local_coop") and not ({"local_coop", "split_screen"} & m):
        return False
    if f.get("coop") and not ({"coop", "online_coop", "local_coop", "lan_coop"} & m):
        return False
    if (f.get("coop") or f.get("online_coop") or f.get("local_coop")) and not f.get("pvp") and not coop_primary(g):
        return False
    if f.get("pvp") and not ({"pvp", "online_pvp", "local_pvp"} & m):
        return False
    if f.get("single") and "single" not in m:
        return False
    if f.get("single") is False and "single" in m and not ({"multiplayer", "coop", "online_coop", "pvp"} & m):
        return False
    if f.get("mmo") and "mmo" not in m:
        return False
    if f.get("split_screen") and "split_screen" not in m:
        return False
    if "players_min" in f and f["players_min"] and f["players_min"] > 1:
        if g.coop_max is not None:
            if g.coop_max < f["players_min"]:
                return False
        elif not ({"coop", "online_coop", "local_coop", "multiplayer", "mmo"} & m):
            return False
    if "hltb_max" in f or "hltb_min" in f:
        h, _ = hours(g)
        if h is None:
            return False
        if "hltb_max" in f and h > f["hltb_max"]:
            return False
        if "hltb_min" in f and h < f["hltb_min"]:
            return False
    if "year_min" in f and (not g.year or g.year < f["year_min"]):
        return False
    if "year_max" in f and (not g.year or g.year > f["year_max"]):
        return False
    if "date_min" in f or "date_max" in f:
        rd = str(g.release_date or "")
        if len(rd) != 10 or not rd[:4].isdigit() or rd[4] != "-" or rd[7] != "-":
            return False
        if today_s is None:
            from .nlu import today_tw
            today_s = today_tw().isoformat()
        if rd > today_s:
            return False
        if "date_min" in f and rd < str(f["date_min"]):
            return False
        if "date_max" in f and rd > str(f["date_max"]):
            return False
    if "near_low_pct" in f:
        if g.low is None or p is None or g.low <= 0 or p > g.low * (1 + f["near_low_pct"] / 100):
            return False
    if f.get("mac") and not g.mac:
        return False
    if f.get("linux") and not g.linux:
        return False
    if f.get("vr") and not g.vr:
        return False
    if f.get("exclude_early_access") and g.early_access:
        return False
    if f.get("gpu_max"):
        mn = (g.req_min or {}).get("gpu_score")
        if not mn or mn > f["gpu_max"]:
            return False
    return True


def quality(g) -> float:
    """貝氏平均好評率（先驗 80%、強度 50 則）。"""
    if g.pct is None:
        return 0.6
    n = g.reviews
    return (g.pct / 100 * n + 0.8 * 50) / (n + 50)


def tag_score(g, kb, tags_all, tags_any, tags_none) -> float | None:
    """標籤相關度：命中的標籤依 idf 與在該遊戲中的排名加權；必要標籤缺一個就不通過。"""
    gt = g.tags
    pos = {t: i for i, t in enumerate(gt)}
    for t in tags_all:
        if t not in pos:
            return None
    for t in tags_none:
        if t in pos and pos[t] < 12:
            return None
    s = 0.0
    want = list(tags_all) + list(tags_any)
    if not want:
        return 0.0
    for t in want:
        if t in pos:
            s += kb.idf.get(t, 1.0) / (1 + pos[t] / 5)
    if tags_any and not any(t in pos for t in tags_any):
        return None
    mx = sum(kb.idf.get(t, 1.0) for t in want)
    return s / mx if mx else 0.0


def acclaim(g) -> float:
    """口碑：強先驗的貝氏好評率（先驗 75%、強度 2000 則）加上評論數，避免評論很少的 100% 小品排第一。"""
    if g.pct is None:
        return 0.0
    n = g.reviews
    return (g.pct / 100 * n + 0.75 * 2000) / (n + 2000) + 0.03 * math.log10(1 + n)


SORTS = {
    "best": lambda g: -acclaim(g),
    "reviews": lambda g: -g.reviews,
    "pct": lambda g: -quality(g),
    "price": lambda g: (g.price if g.price is not None else 1e9),
    "discount": lambda g: -g.discount,
    "newest": lambda g: -(time.mktime(time.strptime(g.release_date, "%Y-%m-%d")) if g.release_date and len(g.release_date) == 10 else 0),
    "hltb": lambda g: (hours(g)[0] or 1e9),
    "players": lambda g: -(g.players or 0),
    "low_gap": lambda g: ((g.price or 1e9) / g.low if g.low else 1e9),
}


def search(kb, plan: dict, pool=None, k: int | None = None, exclude=(), auto_quality: bool = True) -> dict:
    f = plan.get("filters") or {}
    ta, tn, tb, tx = plan.get("tags_all") or [], plan.get("tags_any") or [], plan.get("tags_boost") or [], plan.get("tags_none") or []
    tb_mx = sum(kb.idf.get(t, 1.0) for t in tb) if tb else 0.0
    games = kb.games
    ids = pool if pool is not None else games.keys()
    today_s = None
    if "date_min" in f or "date_max" in f:
        from .nlu import today_tw
        today_s = today_tw().isoformat()
    scored = []
    relaxed = []
    for a in ids:
        g = games.get(a)
        if g is None or a in exclude or not passes(g, f, today_s=today_s):
            continue
        ts = tag_score(g, kb, ta, tn, tx)
        if ts is None:
            if tn and tag_score(g, kb, ta, [], tx) is not None:
                relaxed.append(a)
            continue
        rel = ts + 0.35 * quality(g) + 0.08 * math.log10(1 + g.reviews)
        if tb_mx:
            pos = {t: i for i, t in enumerate(g.tags)}
            bs = sum(kb.idf.get(t, 1.0) / (1 + pos[t] / 5) for t in tb if t in pos)
            rel += 0.65 * (bs / tb_mx)
        if plan.get("easier"):
            rel -= 0.6 * hardness(g)
        scored.append((rel, a, ts))
    k = k or plan.get("k") or 10
    # 標籤相關度太低的不算（只命中一個很普通的同義標籤）
    if (ta or tn) and scored:
        mx = max(x[2] for x in scored)
        scored = [x for x in scored if x[2] >= 0.35 * mx]
    # 預設品質門檻：沒指定好評率時，先排除好評率低於 70% 的；不夠 k 款才放寬
    auto = False
    if auto_quality and "pct_min" not in f:
        good = [x for x in scored if (games[x[1]].pct or 0) >= 70 and games[x[1]].reviews >= 10]
        if len(good) >= min(3, len(scored)) and len(good) < len(scored):
            scored, auto = good, True
    scored = [(r, a) for r, a, _ in scored]
    sort = plan.get("sort") or "relevance"
    if plan.get("easier") and sort in SORTS:          # 依價格、口碑排序時降權沒有作用，改成排除很難的
        scored = [x for x in scored if hardness(games[x[1]]) < 0.7]
    if sort in SORTS:
        if tb:
            tb_set = set(tb)
            scored.sort(key=lambda x: (-sum(1 for t in games[x[1]].tags if t in tb_set), SORTS[sort](games[x[1]]), -x[0]))
        else:
            scored.sort(key=lambda x: (SORTS[sort](games[x[1]]), -x[0]))
    else:
        scored.sort(key=lambda x: -x[0])
    return {"total": len(scored), "ids": [a for _, a in scored[:k]], "all": [a for _, a in scored], "auto_pct": auto,
            "score": {a: round(r, 3) for r, a in scored[:k]}, "rel": {a: r for r, a in scored}}


W_CO, W_LIFT, W_TAG, W_VEC, W_PLAY, W_TASTE = 0.35, 0.10, 0.30, 0.15, 0.15, 0.15
W_SUM = W_CO + W_LIFT + W_TAG + W_VEC + W_PLAY + W_TASTE
# 依遊戲庫推薦的拆解長條權重：個人口味為主（0.60），其餘 0.40 為種子遊戲佐證（共玩／標籤／玩法說明）
W_LIB = (0.14, 0.04, 0.12, 0.05, 0.05, 0.60)
SIM_EXP_K = 3.0          # 相似遊戲絕對相似度映射係數：嚴格遞增、不靠單批 min-max，且不因截斷造成同分
ALL_BONUS = 0.5          # 多基準：同時像所有基準的加分，等於「最不像的那一款」的正規化相似度乘上這個權重


def sim_fit_score(abs_sim: float, active_w: float = W_SUM) -> float:
    """將相似遊戲的絕對相似度分數映射至統一的 [0, 1) 尺度（搭配 60 + 38 * u）。"""
    denom = max(float(active_w), 1e-6)
    return 1.0 - math.exp(-SIM_EXP_K * max(float(abs_sim), 0.0) / denom)


def _mats(kb):
    """玩法向量（float32，131 維很小）與其長度；說明向量維持 float16，不整份轉 float32（新庫 45k×4096 轉了要多 700 MB）。"""
    m = getattr(kb, "_f32", None)
    if m is None:
        P = kb.vec_play.astype(np.float32)
        m = (kb.vec, P, np.linalg.norm(P, axis=1))
        kb._f32 = m
    return m


def _vdot(V, q, chunk: int = 4096):
    """float16 的說明向量矩陣乘上 float32 查詢向量：逐塊轉 float32 再相乘，暫存只多一塊。"""
    out = np.empty(len(V), np.float32)
    for s in range(0, len(V), chunk):
        out[s:s + chunk] = V[s:s + chunk].astype(np.float32) @ q
    return out


def _tvec(kb, g) -> dict:
    return {t: kb.idf.get(t, 1.0) / (1 + i / 5) for i, t in enumerate(g.tags[:20])}


class _Anchor:
    """單一基準遊戲對所有候選的各分量：共玩、lift、標籤、說明向量、玩法向量、品味模型（EASE）。"""

    def __init__(self, kb, a: int, tm, with_taste: bool = True, full: bool = True):
        """full=False：只替少數候選拆解理由（explain），說明向量改成用到哪列才算，不整庫相乘（45k×4096 每個種子要 0.6 秒）。"""
        self.a = a
        self.V, self.q = None, None
        V, P, pn = _mats(kb)
        g = kb.games[a]
        r = kb.row.get(a)
        self.dv = self.dp = None
        if r is not None:
            q = kb.vec[r].astype(np.float32)
            q = q / (np.linalg.norm(q) + 1e-9)
            if full:
                self.dv = _vdot(V, q)
            else:
                self.V, self.q = V, q
            qp = kb.vec_play[r].astype(np.float32)
            self.dp = (P @ qp) / (pn * (np.linalg.norm(qp) + 1e-9) + 1e-9)
        self.qa = _tvec(kb, g)
        self.qn = math.sqrt(sum(w * w for w in self.qa.values())) or 1
        self.co, self.lift = {}, {}
        for b, npmi, n, lf, typ, cnt in kb.coplay.get(a, []):
            self.co[b] = npmi
            if cnt >= 8:
                self.lift[b] = (lf, typ, a)
        self.ez = None
        self.tm = tm
        if with_taste and tm and a in tm["idx"]:
            from . import taste
            res = taste.scores({tm["idx"][a]: 1.0})
            if res is not None:
                s0 = np.maximum(res[0], 0)
                self.ez = s0 / (s0.max() + 1e-9)

    def comps(self, kb, b: int, tv: dict, tn_: float, shrink: float) -> dict:
        dot = sum(w * self.qa.get(t, 0) for t, w in tv.items())
        tsim_raw = dot / (self.qn * tn_)
        r = kb.row.get(b)
        if r is None:
            vs = 0.0
        elif self.dv is not None:
            vs = float(self.dv[r])
        elif self.q is not None:
            vs = float(self.V[r].astype(np.float32) @ self.q)
        else:
            vs = 0.0
        ps = float(self.dp[r]) if self.dp is not None and r is not None else 0.0
        es = float(self.ez[self.tm["idx"][b]]) if self.ez is not None and b in self.tm["idx"] else 0.0
        lf = self.lift.get(b)
        ls = min(max(math.log2(lf[0]), 0.0), 2.0) / 2 if lf else 0.0   # 玩過 A 的人在 B 也玩很久：抬升 1 倍→0、4 倍以上→1
        return {"co": max(0.0, self.co.get(b, 0.0)), "lift": ls, "tag": tsim_raw * shrink, "tag_raw": tsim_raw,
                "vec": max(0.0, vs), "play": max(0.0, ps), "taste": es, "lf": lf}


def _score(c: dict) -> float:
    return W_CO * c["co"] + W_LIFT * c["lift"] + W_TAG * c["tag"] + W_VEC * c["vec"] + W_PLAY * c["play"] + W_TASTE * c["taste"]


def _parts(cs: list[dict], bonus: float = 0.0, taste_mode: bool = False) -> dict | None:
    """各分量的貢獻占比（加起來是 1）：共玩（含 lift）、標籤（含玩家指定標籤的加分）、說明與玩法向量、品味模型。多基準時取各基準的平均。
    taste_mode=True 用於依遊戲庫推薦（分數以品味模型為主），讓拆解長條與實際分數組成一致。"""
    n = len(cs)
    if not n:
        return None
    w_co, w_lift, w_tag, w_vec, w_play, w_taste = W_LIB if taste_mode else (W_CO, W_LIFT, W_TAG, W_VEC, W_PLAY, W_TASTE)
    co = sum(w_co * c["co"] + w_lift * c["lift"] for c in cs) / n
    tg = sum(w_tag * c["tag"] for c in cs) / n + bonus
    tx = sum(w_vec * c["vec"] + w_play * c["play"] for c in cs) / n
    ts = sum(w_taste * c["taste"] for c in cs) / n
    tot = co + tg + tx + ts
    if tot <= 1e-9:
        return None
    return {"coplay": round(co / tot, 3), "tags": round(tg / tot, 3), "text": round(tx / tot, 3), "taste": round(ts / tot, 3)}


def explain(kb, b: int, seeds: list[int], taste_norm: float | None = None, cache: dict | None = None) -> dict | None:
    """替一款已選出的遊戲拆解「為什麼像這些種子」：回傳 {parts, tags（英文原名）, anchor, basis}。
    taste_norm：給了就以它（0–1）取代各種子單獨的品味模型分數，用在「依遊戲庫」推薦（排序分數本身就是品味模型）。
    cache：一輪推薦共用的 {appid: _Anchor}，一次查很多款時不必重算每個種子。"""
    seeds = [a for a in dict.fromkeys(seeds) if a in kb.games][:8]
    g = kb.games.get(b)
    if not seeds or g is None:
        return None
    tm = None
    if taste_norm is None:
        from . import taste
        tm = taste.model()
    cache = {} if cache is None else cache
    tv = _tvec(kb, g)
    tn_ = math.sqrt(sum(w * w for w in tv.values())) or 1
    shrink = g.reviews / (g.reviews + 150)
    cs = []
    for a in seeds:
        key = (a, taste_norm is None)
        if key not in cache:
            cache[key] = _Anchor(kb, a, tm, with_taste=taste_norm is None, full=False)
        c = cache[key].comps(kb, b, tv, tn_, shrink)
        if taste_norm is not None:
            c["taste"] = taste_norm
        cs.append(c)
    sc = [_score(c) for c in cs]
    order = sorted(range(len(seeds)), key=lambda i: -sc[i])
    basis = [seeds[order[0]]]
    if len(order) > 1 and sc[order[1]] >= 0.5 * sc[order[0]]:
        basis.append(seeds[order[1]])
    tags = []
    for a in basis:
        for t in common_tags(kb, a, b, 6):
            if t not in tags:
                tags.append(t)
    return {"parts": _parts(cs, taste_mode=(taste_norm is not None)), "tags": tags[:3], "anchor": seeds[order[0]], "basis": basis}


def similar(kb, anchors: list[int], plan: dict, k: int | None = None, exclude=(), personal: dict | None = None) -> dict:
    """相似度：每個基準各自算（0.35 共玩＋0.10 lift＋0.30 標籤＋0.15 說明向量＋0.15 玩法向量＋0.15 品味模型），
    多個基準時各自除以候選中的最高分正規化後，取「平均＋0.5×最不像的那一款」（同時像所有基準的加分）；
    再乘上品質，硬條件照樣過濾。單一基準時與舊算法相同。回傳的 meta 記錄每款主要像哪一個基準。"""
    games = kb.games
    anchors = [a for a in dict.fromkeys(anchors) if a in games][:6]
    from . import taste
    tm = taste.model()
    AN = [_Anchor(kb, a, tm) for a in anchors]
    f = plan.get("filters") or {}
    ta, tn, tb, tx = plan.get("tags_all") or [], plan.get("tags_any") or [], plan.get("tags_boost") or [], plan.get("tags_none") or []
    anchor_series = {games[a].series for a in anchors if games[a].series}
    today_s = None
    if "date_min" in f or "date_max" in f:
        from .nlu import today_tw
        today_s = today_tw().isoformat()
    cand = []
    for b, g in games.items():
        if b in anchors or b in exclude or not passes(g, f, today_s=today_s):
            continue
        if "pct_min" not in f and (g.pct is None or g.pct < 70 or g.reviews < 10):
            continue
        if ta or tx:
            if tag_score(g, kb, ta, [], tx) is None:
                continue
        tv = _tvec(kb, g)
        tn_ = math.sqrt(sum(w * w for w in tv.values())) or 1
        shrink = g.reviews / (g.reviews + 150)        # 評論少的遊戲，標籤是少數人投的，相似度打折
        cs = [A.comps(kb, b, tv, tn_, shrink) for A in AN]
        bonus = (0.10 * sum(1 for t in tn if t in tv) / len(tn) if tn else 0.0) + (0.12 * sum(1 for t in tb if t in tv) / len(tb) if tb else 0.0)
        cand.append((b, g, cs, bonus))
    if tn:                                            # 玩家有指定類型時，符合的夠多就只留符合的
        hit = [x for x in cand if x[3] > 0]
        if len(hit) >= 5:
            cand = hit
    if personal:                                      # 融合分數在候選內的百分位（0–1）取代各基準的 EASE 分量；總分權重不變
        vs = sorted(personal.get(x[0], 0.0) for x in cand)
        L = max(len(vs) - 1, 1)
        import bisect
        for b, g, cs, bonus in cand:
            p = bisect.bisect_left(vs, personal.get(b, 0.0)) / L
            for c in cs:
                c["taste"] = min(p, 1.0)
    n = len(AN)
    total = len(cand)
    mx = [max((_score(x[2][i]) for x in cand), default=0) or 1.0 for i in range(n)] if n > 1 else [1.0]
    out = []
    for b, g, cs, bonus in cand:
        raw = [_score(c) for c in cs]
        if n > 1:
            per = [raw[i] / mx[i] for i in range(n)]
            s = (sum(per) / n + ALL_BONUS * min(per)) / (1 + ALL_BONUS)
        else:
            per, s = [1.0], raw[0]
        s += bonus
        s *= 0.55 + 0.45 * quality(g)
        if plan.get("easier"):
            s *= 1 - 0.6 * hardness(g)
        if g.reviews < 30:
            s *= 0.8
        if g.series and g.series in anchor_series:
            s *= 0.9
        out.append((s, b, cs, bonus, per))
    out.sort(key=lambda x: -x[0])
    from rapidfuzz import fuzz
    base = [_base(games[a].name_en) for a in anchors]
    keep, ser = [], {}
    for x in out:
        g = games[x[1]]
        if any(fuzz.ratio(_base(g.name_en), b) >= 90 for b in base):
            continue
        if g.series and g.series in anchor_series:
            ser[g.series] = ser.get(g.series, 0) + 1
            if ser[g.series] > 2:
                continue
        keep.append(x)
    out = keep
    sort = plan.get("sort")
    k = k or plan.get("k") or 8
    top = out[: max(k * 3, 30)]
    if sort in SORTS and sort != "relevance":
        top = sorted(top[: max(k * 2, 16)], key=lambda x: SORTS[sort](games[x[1]]))
    top = top[:k]
    why, meta = {}, {}
    for s, b, cs, bonus, per in top:
        lf = max((c["lf"] for c in cs if c["lf"]), key=lambda v: v[0], default=None)
        why[b] = {"coplay": round(max(c["co"] for c in cs), 2), "tags": round(sum(c["tag_raw"] for c in cs) / len(cs), 2), "lift": lf}
        order = sorted(range(n), key=lambda i: -per[i])
        basis = [anchors[order[0]]]
        if n > 1 and per[order[1]] >= 0.6 * per[order[0]]:
            basis.append(anchors[order[1]])
        tags = []
        for a in basis + [x for x in anchors if x not in basis]:
            for t in common_tags(kb, a, b, 6):
                if t not in tags:
                    tags.append(t)
        meta[b] = {"anchor": anchors[order[0]], "basis": basis, "tags": tags[:3], "parts": _parts(cs, bonus),
                   "near": {anchors[i]: round(per[i], 3) for i in range(n)}}
    active_w = sum(W_SUM if (A.ez is not None or personal) else (W_SUM - W_TASTE) for A in AN) / max(n, 1)
    scale_mult = (sum(mx) / n) if n > 1 else 1.0
    fit_scores = {x[1]: round(sim_fit_score(x[0] * scale_mult, active_w), 6) for x in top}
    return {"total": total, "ids": [x[1] for x in top], "score": fit_scores, "why": why, "meta": meta}


def _base(n: str) -> str:
    import re
    n = (n or "").lower()
    n = re.sub(r"\(.*?\)|（.*?）|™|®", "", n)
    n = re.sub(r"\b(enhanced|legacy|remastered|definitive|complete|goty|game of the year|deluxe|ultimate|anniversary|edition|director'?s cut|hd|vr)\b", "", n)
    return re.sub(r"[^a-z0-9]+", "", n)


def common_tags(kb, a: int, b: int, n: int = 3) -> list[str]:
    ga, gb = kb.games[a], kb.games[b]
    sb = set(gb.tags[:15])
    return [t for t in ga.tags[:15] if t in sb and t not in ("Singleplayer", "Action", "Indie", "Adventure", "2D", "3D")][:n]
