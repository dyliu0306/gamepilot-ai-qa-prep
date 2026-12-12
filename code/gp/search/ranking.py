"""T3 的過濾與排序（定稿 6.3；指南 9.2）。

計算順序：
1. 硬條件過濾，得到候選集合。評論面向條件與在線人數、更新日期這類衍生條件，遇到沒有資料的遊戲不排除，
   標為「未確認」，排在符合條件的遊戲之後（定稿 6.3 第 1 步）。
2. 相關度 R = 0.35 標籤 + 0.35 語意 + 0.15 關鍵字 + 0.15 參照。某一項沒有輸入（例如沒有參照遊戲），
   其餘幾項按比例放大，也就是權重總和重新正規化成 1。
   - 標籤：Σ 概念權重 × 1 / (1 + 排名)，除以理論最大值 Σ 概念權重。排除的標籤（polarity -1）以同樣方式扣分，
     最後限制在 0–1。
   - 語意：問句向量與遊戲向量的餘弦相似度，限制在 0–1。
   - 關鍵字：BM25，在候選集合內做最小最大正規化。FTS5 的 trigram 分詞查不了兩個字的中文詞，所以直接在
     名稱、簡介與標籤文字上算 BM25（k1 = 1.2、b = 0.75），詞頻用子字串次數。
   - 參照：候選與參照遊戲向量的最大餘弦相似度。
3. 品質 Q = (好評數 + m × p0) / (評論數 + m)，m = 50，p0 是同一官方主分類的平均好評率。
4. 軟偏好 P = 符合的軟偏好強度總和 ÷ 全部軟偏好強度總和。
5. 個人契合 U 由 D22 提供，這裡只接收每款候選的 U 值。
6. 總分 = 0.45 R + 0.25 Q + 0.15 P + 0.15 U − 資料不足懲罰。缺項時其他項按比例放大。評論少於 50 篇扣 0.05。
7. 多樣性：前 10 名用最大邊際相關法重排，λ = 0.7；同系列或同開發商的兩款遊戲相似度加 0.2。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from gp.search import facets, gems, posterior
from gp.search.index import LOW, PRICE_STATES, GameIndex

M_PRIOR = 50
LOW_REVIEW_COUNT = 50
LOW_REVIEW_PENALTY = 0.05
W_TOTAL = {"R": 0.45, "Q": 0.25, "P": 0.15, "U": 0.15}
W_R = {"tag": 0.35, "semantic": 0.35, "keyword": 0.15, "reference": 0.15}
# 有參考作品（「像 X 的」「和 X 相似的」）時改用這組權重：相關度看參考作品的遊戲向量和標籤重疊度。
# 整句話的語意分數不算，因為問句裡含有 X 的名稱，會讓名字像 X 的遊戲排到前面。
W_R_REF = {"tag": 0.15, "semantic": 0.0, "keyword": 0.05, "reference": 0.45, "ref_tags": 0.35}
# 相關度乘上熱門程度：R × (1 - 0.5 + 0.5 × 熱門度)。熱門度是評論數取 log 後除以全庫最大值。
# 用乘的而不是加的，熱門遊戲才不會因為評論多就擠進不相關的推薦；探索問句草稿的 NDCG@10 從 0.19 升到 0.32
POP_BOOST = 0.5
REF_TAGS_TOP = 15   # 參考作品取前 15 個標籤；標籤越前面權重越高
REF_TAG_NEAR = 10   # 候選遊戲的同一個標籤排在前 10 個，算完整重疊，排在後面算一半
MMR_LAMBDA = 0.7
MMR_TOP = 10
MMR_POOL = 30
SAME_GROUP_BONUS = 0.2
BM25_K1, BM25_B = 1.2, 0.75

Field_ = Literal["price_twd", "is_free", "language_zh_tw", "language_zh", "platforms", "deck_status", "mode", "tags_include",
                 "tags_exclude", "review_pct_min", "review_count_min", "release_year", "early_access",
                 "playtime_main", "has_iap", "controller", "required_age_max", "exclude_owned",
                 "players_30d_avg", "last_update_days", "type", "discount_pct", "price_state", "gpu_score_max",
                 "release_days", "hidden_gem", "coop_max", "recent_gap", "owned_only"]
Op = Literal["=", "<=", ">=", "<", ">", "in", "has", "has_any", "has_all", "not_in"]
UNCONFIRMABLE = {"players_30d_avg", "last_update_days"}
ANY_OPS = ("in", "has_any")
Missing = Literal["unconfirmed", "exclude", "not_applicable"]


class Condition(BaseModel):
    field: Field_
    op: Op = "="
    value: Any = None
    label: str = ""
    scope: Optional[dict[str, Any]] = None   # {"early_access": true}：只對搶先體驗的遊戲生效，其他遊戲不受影響
    missing: Missing = "unconfirmed"
    ref: Optional[str] = None      # 帳本條件的 id，診斷結果用它對回帳本
    origin: str = "user"
    fixed: bool = False            # 類型、預設價格狀態這類玩家不能拿掉的條件，診斷時不列入方案


class AspectCondition(BaseModel):
    aspect: Literal["performance", "bugs", "grind", "story", "difficulty", "monetization", "translation",
                    "content", "online"]
    op: Literal["posterior_le", "posterior_ge", "mentions_ge"]
    value: float
    label: str = ""
    scope: Optional[dict[str, Any]] = None
    missing: Missing = "unconfirmed"
    ref: Optional[str] = None      # 帳本條件的 id，診斷結果用它對回帳本
    origin: str = "user"
    fixed: bool = False            # 類型、預設價格狀態這類玩家不能拿掉的條件，診斷時不列入方案


class FacetRef(BaseModel):
    """「玩法像 A」：候選與 A 在指定面向上的相似度（定稿 6.5）。floor 是相對調整時的底分，低於底分的遊戲排除。"""
    appid: int
    facet: Literal["gameplay", "theme", "mood", "art", "view", "pace", "social"]
    weight: float = 1.0
    floor: Optional[float] = None


class TagWeight(BaseModel):
    tag: str
    weight: float = Field(1.0, gt=0, le=1)
    polarity: Literal[1, -1] = 1


class SoftPref(BaseModel):
    label: str
    strength: float = Field(1.0, gt=0, le=1)
    condition: Optional[Condition] = None
    aspect: Optional[AspectCondition] = None
    tag: Optional[str] = None


def _cmp(arr: np.ndarray, op: str, v: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return {"=": arr == v, "<=": arr <= v, ">=": arr >= v, "<": arr < v, ">": arr > v}[op]


def _as_list(v: Any) -> list:
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def scope_mask(ix: GameIndex, scope: dict[str, Any]) -> np.ndarray:
    m = np.ones(ix.size, dtype=bool)
    for f, v in scope.items():
        m &= condition_mask(ix, Condition(field=f, op="has_any" if isinstance(v, list) else "=", value=v))[0]
    return m


def condition_mask(ix: GameIndex, c: Condition, owned: Optional[set[int]] = None) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (符合, 無法確認)。無法確認的遊戲不算符合，但也不排除。
    條件有 scope 時，範圍外的遊戲一律算符合。"""
    m, unknown = _field_mask(ix, c, owned)
    if c.scope:
        inside = scope_mask(ix, c.scope)
        return m | ~inside, unknown & inside
    return m, unknown


def release_days(ix: GameIndex, today: Optional[float] = None) -> np.ndarray:
    """每款遊戲上市到今天的天數，日期不明是 NaN。"""
    import datetime as dt
    base = dt.date.fromtimestamp(today) if today else dt.date.today()
    out = np.full(ix.size, np.nan)
    for i, d in enumerate(ix.release_date):
        try:
            out[i] = (base - dt.date.fromisoformat(str(d)[:10])).days
        except ValueError:
            continue
    return out


def _field_mask(ix: GameIndex, c: Condition, owned: Optional[set[int]] = None) -> tuple[np.ndarray, np.ndarray]:
    n = ix.size
    unknown = np.zeros(n, dtype=bool)
    f, op, v = c.field, c.op, c.value
    if f == "price_twd":
        m = _cmp(ix.price, op, float(v)) & ~np.isnan(ix.price)
    elif f == "is_free":
        m = ix.is_free == bool(v)
    elif f == "discount_pct":  # 折扣百分比，例如 >= 50 代表打五折以上
        m = _cmp(np.nan_to_num(ix.discount), ">=" if op == "=" else op, float(v))
    elif f == "language_zh_tw":
        have = {"interface": ix.zh_interface, "subtitles": ix.zh_subtitles, "audio": ix.zh_audio}
        m = _combine([have[k] for k in _as_list(v)], op, n)
    elif f == "language_zh":   # 介面有中文：值是 tchinese、schinese 的清單，has_any 代表任一即可
        sc = ix.sc_interface if ix.sc_interface is not None else np.zeros(n, dtype=bool)
        have = {"tchinese": ix.zh_interface, "schinese": sc}
        m = _combine([have[k] for k in _as_list(v)], op, n)
    elif f == "platforms":
        have = {"windows": ix.windows, "mac": ix.mac, "linux": ix.linux}
        m = _combine([have[p] for p in _as_list(v)], op, n)
    elif f == "price_state":
        m = price_state_mask(ix, _as_list(v))
        if op == "not_in":
            m = ~m
    elif f == "deck_status":
        m = np.isin(ix.deck, _as_list(v))
    elif f == "controller":
        m = np.isin(ix.controller, _as_list(v))
    elif f == "type":
        m = np.isin(ix.type, _as_list(v))
    elif f == "mode":
        have = [ix.modes.get(mode, np.zeros(n, dtype=bool)) for mode in _as_list(v)]
        m = _combine(have, "has_all" if op == "has_all" else "has_any", n)
        if op == "not_in":
            m = ~m
    elif f in ("tags_include", "tags_exclude"):
        any_of = f == "tags_include" and op in ANY_OPS   # 「任一個標籤」；預設是全部都要有
        m = np.zeros(n, dtype=bool) if any_of else np.ones(n, dtype=bool)
        for t in _as_list(v):
            has = ix.tag_rank[t] >= 0 if t in ix.tag_rank else np.zeros(n, dtype=bool)
            if any_of:
                m |= has
            else:
                m &= has if f == "tags_include" else ~has
    elif f == "review_pct_min":
        m = _cmp(ix.pct, ">=" if op == "=" else op, float(v)) & ~np.isnan(ix.pct)
    elif f == "review_count_min":
        m = _cmp(ix.total, ">=" if op == "=" else op, float(v))
    elif f == "release_year":
        m = _cmp(ix.year, op, int(v)) & (ix.year >= 0)
    elif f == "release_days":   # 上市距今天數（AGENT-10 新上市）；還沒上市的是負數，不算符合
        days = release_days(ix)
        unknown = np.isnan(days)
        m = _cmp(np.nan_to_num(days, nan=-1), op, float(v)) & (days >= 0)
    elif f == "early_access":
        m = ix.early_access == bool(v)
    elif f == "has_iap":
        m = ix.has_iap == bool(v)
    elif f == "required_age_max":
        m = ix.required_age <= int(v)
    elif f == "playtime_main":
        arr = getattr(ix, "playtime_main", None)
        if arr is None:   # 還沒有時長估計：全部標為無法確認，不把遊戲都排除
            m, unknown = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
        else:
            unknown = np.isnan(arr)
            m = _cmp(arr, op, float(v)) & ~unknown
    elif f == "coop_max":   # DATA-5：有合作模式但沒有人數資料的標為無法確認；沒有合作模式的不符合
        arr = getattr(ix, "coop_max", None)
        arr = np.full(n, np.nan) if arr is None else arr
        coop = np.zeros(n, dtype=bool)
        for mode in ("coop", "online_coop", "local_coop"):
            coop |= ix.modes.get(mode, np.zeros(n, dtype=bool))
        unknown = coop & np.isnan(arr)
        m = coop & ~np.isnan(arr) & _cmp(np.nan_to_num(arr), op, float(v))
    elif f == "recent_gap":   # LIBA-15：近期評論少於 10 篇的標為無法確認
        arr = getattr(ix, "recent_gap", None)
        arr = np.full(n, np.nan) if arr is None else arr
        unknown = np.isnan(arr)
        m = ~unknown & _cmp(np.nan_to_num(arr), op, float(v))
    elif f == "hidden_gem":   # MATCH-8：品質下限、類型內冷門、不是軟體，見 gp/search/gems.py
        m = gems.gems(ix).eligible.copy()
        if not v:
            m = ~m
    elif f == "exclude_owned":
        m = np.ones(n, dtype=bool)
        if v and owned:
            m = ~np.isin(ix.appids, np.fromiter(owned, dtype=np.int64))
    elif f == "owned_only":   # 只在玩家的收藏裡找；Query.owned 由 search_games 依 value（all、unplayed）讀好
        m = np.isin(ix.appids, np.fromiter(owned or (), dtype=np.int64))
    elif f == "gpu_score_max":   # 使用者顯示卡的分數：最低配備不高於它的遊戲；最低配備不明的標為無法確認
        arr = ix.gpu_min if ix.gpu_min.size == n else np.full(n, np.nan)
        unknown = np.isnan(arr)
        m = (arr <= float(v)) & ~unknown
    elif f in UNCONFIRMABLE:
        arr = ix.players_30d if f == "players_30d_avg" else ix.last_update_days
        unknown = np.isnan(arr)
        m = _cmp(arr, op, float(v)) & ~unknown
    else:  # pragma: no cover - pydantic 已經擋掉
        raise ValueError(f)
    return m, unknown


def _combine(masks: list[np.ndarray], op: str, n: int) -> np.ndarray:
    """多個值的比對：has_any 符合任一個，其餘全部都要符合。"""
    if op in ANY_OPS:
        out = np.zeros(n, dtype=bool)
        for m in masks:
            out |= m
        return out
    out = np.ones(n, dtype=bool)
    for m in masks:
        out &= m
    return out


def price_state_mask(ix: GameIndex, states: list[str]) -> np.ndarray:
    """價格狀態是聯集：選了打折就包含史低的打折；只選史低時，只留現在是史低的遊戲。"""
    bits = 0
    for st in states:
        bits |= PRICE_STATES.get(st, 0)
    m = (ix.price_bits & (bits & ~LOW)) != 0
    if bits & LOW:
        m |= (ix.price_bits & LOW) != 0
    return m


def price_state_counts(ix: GameIndex, idx: np.ndarray) -> dict[str, int]:
    b = ix.price_bits[idx]
    return {k: int(((b & v) != 0).sum()) for k, v in PRICE_STATES.items()}


@dataclass
class AspectTable:
    """appid → 面向 → {mentions, pos, neg, sample_n}。D10 的 review_aspects 載入後傳進來。"""
    data: dict[int, dict[str, dict[str, float]]] = field(default_factory=dict)
    priors: Optional[posterior.Priors] = None

    def prior(self, aspect: str, side: str) -> tuple[float, float]:
        if self.priors is None:
            self.priors = posterior.Priors((a, r.get("pos", 0), r.get("neg", 0), r.get("sample_n", 0))
                                           for rows in self.data.values() for a, r in rows.items())
        return self.priors.get(aspect, side)

    def check(self, appid: int, a: AspectCondition) -> Optional[bool]:
        """符合、不符合，或 None（未確認）。判定方式見 gp/search/posterior.py。"""
        row = (self.data.get(appid) or {}).get(a.aspect)
        if not row or not row.get("sample_n"):
            return None
        n = row["sample_n"]
        if a.op == "mentions_ge":
            return row.get("mentions", 0) / n >= a.value
        side = "neg" if a.op == "posterior_le" else "pos"
        status = posterior.status_of(side, a.value, row.get(side, 0), n, self.prior(a.aspect, side))
        return None if status == "unconfirmed" else status == "pass"

    def probability(self, appid: int, a: AspectCondition) -> float:
        """軟偏好的符合程度：後驗機率（定稿 6.4 第 4 點）。沒有資料時是 0。"""
        row = (self.data.get(appid) or {}).get(a.aspect)
        if not row or not row.get("sample_n"):
            return 0.0
        if a.op == "mentions_ge":
            return float(row.get("mentions", 0) / row["sample_n"] >= a.value)
        side = "neg" if a.op == "posterior_le" else "pos"
        return posterior.prob_of(side, a.value, row.get(side, 0), row["sample_n"], self.prior(a.aspect, side))


def aspect_mask(ix: GameIndex, a: AspectCondition, table: AspectTable, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.zeros(idx.shape[0], dtype=bool)
    unknown = np.zeros(idx.shape[0], dtype=bool)
    inside = scope_mask(ix, a.scope)[idx] if a.scope else None
    for k, i in enumerate(idx):
        if inside is not None and not inside[k]:
            ok[k] = True
            continue
        r = table.check(int(ix.appids[i]), a)
        if r is None:
            unknown[k] = True
        else:
            ok[k] = r
    return ok, unknown


@dataclass
class Query:
    hard: list[Condition] = field(default_factory=list)
    aspects_hard: list[AspectCondition] = field(default_factory=list)
    soft: list[SoftPref] = field(default_factory=list)
    tags: list[TagWeight] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    query_vector: Optional[np.ndarray] = None
    reference_appids: list[int] = field(default_factory=list)
    facet_refs: list[FacetRef] = field(default_factory=list)
    exclude_appids: list[int] = field(default_factory=list)
    u: Optional[dict[int, float] | np.ndarray] = None   # 陣列時依遊戲索引的順序排列
    owned: Optional[set[int]] = None
    pin_appids: list[int] = field(default_factory=list)
    owned_rank_last: Optional[set[int]] = None   # 依契合分排序時，這些（已擁有的）排在最後   # 理解 Agent 點名的遊戲：通過硬條件時排在最前面


@dataclass
class Scored:
    appid: int
    score: float
    breakdown: dict[str, Any]
    matched: list[str]
    unconfirmed: list[str]


def filter_candidates(ix: GameIndex, q: Query, aspects: Optional[AspectTable] = None
                      ) -> tuple[np.ndarray, dict[int, list[str]], dict[str, int]]:
    """回傳 (候選索引, 每款候選的未確認條件, 每個條件單獨套用時的款數)。"""
    # Steam 已經不賣的遊戲預設不列；在玩家自己的收藏裡找時照樣列出，因為玩家買過就還能玩
    keep = np.ones(ix.size, dtype=bool) if any(c.field == "owned_only" for c in q.hard) else ~ix.delisted
    unknown_any: list[tuple[str, np.ndarray]] = []
    per_condition: dict[str, int] = {}
    for c in q.hard:
        m, unk = condition_mask(ix, c, q.owned)
        label = c.label or f"{c.field}{c.op}{c.value}"
        if c.missing == "exclude":   # 玩家要「一定確定有」：沒有資料視為不符合
            unk = np.zeros_like(unk)
        per_condition[label] = int((m | unk).sum())
        keep &= m | unk
        if unk.any() and c.missing != "not_applicable":
            unknown_any.append((label, unk))
    for r in q.facet_refs:
        if r.floor is not None and r.appid in ix.pos_of:
            sims = facets.similarity(ix, r.facet, ix.pos_of[r.appid], np.arange(ix.size))
            if sims is not None:
                keep &= sims >= r.floor
    excluded = list(q.exclude_appids) + list(q.reference_appids)   # 「像 X 的」不推薦 X 本身
    if excluded:
        keep &= ~np.isin(ix.appids, np.asarray(excluded, dtype=np.int64))
    idx = np.nonzero(keep)[0]
    unconfirmed: dict[int, list[str]] = {}
    for label, unk in unknown_any:
        for i in idx[unk[idx]]:
            unconfirmed.setdefault(int(i), []).append(label)
    if q.aspects_hard:
        table = aspects or AspectTable()
        sel = np.ones(idx.shape[0], dtype=bool)
        for a in q.aspects_hard:
            ok, unk = aspect_mask(ix, a, table, idx)
            label = a.label or f"{a.aspect}{a.op}{a.value}"
            if a.missing == "exclude":
                unk = np.zeros_like(unk)
            per_condition[label] = int((ok | unk).sum())
            sel &= ok | unk
            if a.missing != "not_applicable":
                for k in np.nonzero(unk)[0]:
                    unconfirmed.setdefault(int(idx[k]), []).append(label)
        idx = idx[sel]
    return idx, unconfirmed, per_condition


def with_compounds(ix: GameIndex, tags: list[TagWeight]) -> list[TagWeight]:
    """MATCH-7：玩家同時說 A 與 B，而且標籤庫有「A B」或「B A」（Action + Roguelike → Action Roguelike），
    就加上這個複合標籤，只吻合通用標籤 Action 的遊戲（Counter-Strike）因此排到後面。
    任務表原本的做法是標籤乘上 IDF，實測探索題 NDCG 從 0.331 降到 0.16–0.26，所以不用（docs/checks/MATCH.md）。"""
    pos = [t for t in tags if t.polarity == 1]
    have = {t.tag for t in tags}
    out = list(tags)
    for i, a in enumerate(pos):
        for b in pos[i + 1:]:
            for name in (f"{a.tag} {b.tag}", f"{b.tag} {a.tag}"):
                if name in ix.tag_rank and name not in have:
                    out.append(TagWeight(tag=name, weight=max(a.weight, b.weight), polarity=1))
                    have.add(name)
    return out


def tag_score(ix: GameIndex, tags: list[TagWeight], idx: np.ndarray) -> Optional[np.ndarray]:
    tags = with_compounds(ix, tags)
    pos = [t for t in tags if t.polarity == 1]
    neg = [t for t in tags if t.polarity == -1]
    if not pos and not neg:
        return None
    gain = np.zeros(idx.shape[0])
    loss = np.zeros(idx.shape[0])
    for group, acc in ((pos, gain), (neg, loss)):
        for t in group:
            ranks = ix.tag_rank.get(t.tag)
            if ranks is None:
                continue
            r = ranks[idx].astype(np.float64)
            acc += np.where(r >= 0, t.weight / (1 + np.maximum(r, 0)), 0.0)
    if pos:
        total = sum(t.weight for t in pos)
        return np.clip(gain / max(total, 1e-9) - loss / max(total, 1e-9), 0, 1)
    return np.clip(1 - loss / max(sum(t.weight for t in neg), 1e-9), 0, 1)


def bm25(ix: GameIndex, keywords: list[str], idx: np.ndarray) -> Optional[np.ndarray]:
    words = [w.lower().strip() for w in keywords if w and w.strip()]
    if not words or idx.size == 0:
        return None
    texts = ix.texts_np[idx]
    lengths = ix.text_len[idx]
    avg = float(ix.text_len.mean()) or 1.0
    n_docs = ix.size
    score = np.zeros(idx.shape[0])
    for w in words:
        df = ix.df_cache.get(w)
        if df is None:
            df = ix.df_cache[w] = int((np.char.find(ix.texts_np, w) >= 0).sum())
        if df == 0:
            continue
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        tf = np.char.count(texts, w).astype(np.float64)
        score += idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * lengths / avg))
    lo, hi = float(score.min()), float(score.max())
    return (score - lo) / (hi - lo) if hi > lo else np.zeros_like(score)


def quality(ix: GameIndex, idx: np.ndarray) -> np.ndarray:
    return (ix.pos[idx] + M_PRIOR * ix.p0_of[idx]) / (ix.total[idx] + M_PRIOR)


def soft_satisfied(ix: GameIndex, s: SoftPref, idx: np.ndarray, q: Query, aspects: Optional[AspectTable]) -> np.ndarray:
    if s.condition is not None:
        m, _ = condition_mask(ix, s.condition, q.owned)
        return m[idx]
    if s.aspect is not None:
        table = aspects or AspectTable()
        return np.array([table.probability(int(ix.appids[i]), s.aspect) for i in idx], dtype=float)
    if s.tag is not None:
        ranks = ix.tag_rank.get(s.tag)
        return ranks[idx] >= 0 if ranks is not None else np.zeros(idx.shape[0], dtype=bool)
    return np.zeros(idx.shape[0], dtype=bool)


def ref_tag_score(ix: GameIndex, ref_pos: list[int], idx: np.ndarray) -> Optional[np.ndarray]:
    """候選和參考作品的標籤重疊度：參考作品第 r 個標籤的權重是 1/(1+r)，取多款參考作品裡最高的分數。"""
    out = None
    for p in ref_pos:
        tags = sorted(((int(arr[p]), t) for t, arr in ix.tag_rank.items() if 0 <= arr[p] < REF_TAGS_TOP))
        if not tags:
            continue
        hit = np.zeros(idx.shape[0])
        for r, t in tags:
            c = ix.tag_rank[t][idx]
            hit += np.where(c < 0, 0.0, np.where(c < REF_TAG_NEAR, 1.0, 0.5)) / (1 + r)
        s = hit / sum(1 / (1 + r) for r, _ in tags)
        out = s if out is None else np.maximum(out, s)
    return out


def facet_ref_score(ix: GameIndex, refs: list[FacetRef], idx: np.ndarray) -> Optional[np.ndarray]:
    """s(c) = Σ w_f · s_f(c, 參照)，權重正規化。面向向量不存在時回傳 None，退回整體向量。"""
    total, weight = None, 0.0
    for r in refs:
        p = ix.pos_of.get(r.appid)
        sims = None if p is None else facets.similarity(ix, r.facet, p, idx)
        if sims is not None:
            total = r.weight * sims if total is None else total + r.weight * sims
            weight += r.weight
    return total / weight if total is not None else None


def ref_vector_score(sims: np.ndarray) -> np.ndarray:
    """參考作品向量的餘弦相似度大多擠在 0.5～0.8 之間，直接加權會被好評率蓋過。
    改成相對位置：中位數以下算 0，最相似的候選算 1。"""
    finite = sims[np.isfinite(sims)]
    if finite.size == 0:
        return np.zeros_like(sims)
    mid, top = float(np.median(finite)), float(finite.max())
    if top <= mid:
        return np.clip(np.nan_to_num(sims, nan=0.0), 0, 1)
    return np.clip((np.nan_to_num(sims, nan=mid) - mid) / (top - mid), 0, 1)


def _mix(parts: dict[str, Optional[np.ndarray]], weights: dict[str, float], n: int) -> tuple[np.ndarray, dict[str, float]]:
    used = {k: w for k, w in weights.items() if parts.get(k) is not None}
    if not used:
        return np.zeros(n), {}
    s = sum(used.values())
    eff = {k: w / s for k, w in used.items()}
    return sum(eff[k] * np.nan_to_num(parts[k], nan=0.0) for k in eff), eff


def score(ix: GameIndex, q: Query, idx: np.ndarray, aspects: Optional[AspectTable] = None
          ) -> tuple[np.ndarray, dict[str, Optional[np.ndarray]], dict[str, dict[str, float]]]:
    n = idx.shape[0]
    sem = ref = ref_tags = None
    if q.query_vector is not None:
        sem = np.clip(ix.cos_to(np.asarray(q.query_vector, dtype=np.float32), idx), 0, 1)
    if q.reference_appids:
        ref_pos = [ix.pos_of[a] for a in q.reference_appids if a in ix.pos_of]
        sims = [ix.cos_to(v, idx) for v in (ix.vector(p) for p in ref_pos) if v is not None]
        if sims:
            ref = ref_vector_score(np.nanmax(np.vstack(sims), axis=0))
        mixed = facet_ref_score(ix, q.facet_refs, idx)
        if mixed is not None:
            ref = ref_vector_score(mixed)
        ref_tags = ref_tag_score(ix, ref_pos, idx)
    r_parts = {"tag": tag_score(ix, q.tags, idx), "semantic": sem, "keyword": bm25(ix, q.keywords, idx),
               "reference": ref, "ref_tags": ref_tags}
    R, r_w = _mix(r_parts, W_R_REF if ref is not None or ref_tags is not None else W_R, n)
    Qv = quality(ix, idx)
    P = None
    sats = [soft_satisfied(ix, s, idx, q, aspects) for s in q.soft]
    if q.soft:
        total = sum(s.strength for s in q.soft)
        P = sum(s.strength * hit for s, hit in zip(q.soft, sats)) / total
    U = None
    if isinstance(q.u, np.ndarray):
        U = np.nan_to_num(q.u[idx], nan=0.0)
    elif q.u:
        U = np.array([q.u.get(int(ix.appids[i]), np.nan) for i in idx])
        U = np.where(np.isnan(U), 0.0, U)
    top = float(np.log1p(ix.total.max())) if ix.size else 0.0
    pop = np.log1p(ix.total[idx].astype(float)) / top if top > 0 else np.zeros(n)
    if r_w:
        R = R * (1 - POP_BOOST + POP_BOOST * pop)
        r_parts = {**r_parts, "popularity": pop}
    elif P is None and U is None:
        # 沒有任何條件以外的偏好（例如剛打開遊戲庫）：用評論數代表熱門程度，和品質各占一半。
        # 只看品質時，兩千篇評論、99% 好評的冷門小遊戲會排在艾爾登法環前面
        R, r_w = pop, {"popularity": 1.0}
        r_parts = {**r_parts, "popularity": R}
    parts = {"R": R if r_w else None, "Q": Qv, "P": P, "U": U}
    total, t_w = _mix(parts, W_TOTAL, n)
    penalty = np.where(ix.total[idx] < LOW_REVIEW_COUNT, LOW_REVIEW_PENALTY, 0.0)
    return total - penalty, {**r_parts, **parts, "penalty": penalty}, {"R": r_w, "total": t_w}, sats


def _pair_sim(ix: GameIndex, i: int, j: int) -> float:
    a, b = ix.vector(i), ix.vector(j)
    s = float(a @ b) if a is not None and b is not None else 0.0
    if (ix.series[i] and ix.series[i] == ix.series[j]) or (ix.developer[i] and ix.developer[i] == ix.developer[j]):
        s += SAME_GROUP_BONUS
    return s


def mmr(ix: GameIndex, order: list[int], scores: dict[int, float], top: int = MMR_TOP, pool: int = MMR_POOL,
        lam: float = MMR_LAMBDA) -> list[int]:
    """order 是依分數排好的索引。重排前 top 名（從前 pool 名挑），其餘照原順序接在後面。"""
    cand = order[:pool]
    chosen: list[int] = []
    while cand and len(chosen) < top:
        best, best_v = None, -1e9
        for i in cand:
            red = max((_pair_sim(ix, i, j) for j in chosen), default=0.0)
            v = lam * scores[i] - (1 - lam) * red
            if v > best_v:
                best, best_v = i, v
        chosen.append(best)
        cand.remove(best)
    taken = set(chosen)
    return chosen + [i for i in order if i not in taken]


SORTS = ("relevance", "bayes", "price", "release_date", "discount", "players", "gem", "reviews", "taste")


# 每種排序的預設方向：好評率、日期、折扣、在線人數、評論數由高到低，價格由低到高
SORT_DEFAULT_DESC = {"relevance": True, "bayes": True, "price": False, "release_date": True, "discount": True,
                     "players": True, "gem": True, "reviews": True, "taste": True}


def rank(ix: GameIndex, q: Query, *, sort: str = "relevance", use_mmr: bool = True,
         aspects: Optional[AspectTable] = None, limit: int = 20, offset: int = 0,
         desc: Optional[bool] = None, seed: Optional[int] = None) -> dict[str, Any]:
    """seed 不是 None 時改成隨機抽選（MATCH-8）：在通過條件的遊戲中依相關度與冷門佳作殘差加權抽 limit 款。"""
    idx, unconfirmed, per_condition = filter_candidates(ix, q, aspects)
    if idx.size == 0:
        return {"count": 0, "unconfirmed_count": 0, "results": [], "per_condition": per_condition, "weights": {},
                "unconfirmed_by": {}}
    by_label: dict[str, int] = {}
    for labels_ in unconfirmed.values():
        for label in labels_:
            by_label[label] = by_label.get(label, 0) + 1
    total, parts, weights, sats = score(ix, q, idx, aspects)
    pending = np.array([int(i) in unconfirmed for i in idx], dtype=bool) if unconfirmed \
        else np.zeros(idx.shape[0], dtype=bool)
    # key 都是「越大越前面」的值，沒有資料的遊戲不論方向都排在最後
    if sort == "bayes":
        val = parts["Q"].astype(np.float64)
    elif sort == "price":
        val = ix.price[idx].astype(np.float64)
    elif sort == "release_date":
        val = np.array([int((d or "0").replace("-", "")[:8].ljust(8, "0")) for d in ix.release_date[idx]],
                       dtype=np.float64)
        val[val == 0] = np.nan
    elif sort == "discount":
        val = ix.discount[idx].astype(np.float64)
    elif sort == "players":
        val = ix.players_30d[idx].astype(np.float64)
    elif sort == "gem":
        val = gems.gems(ix).resid[idx].astype(np.float64)
    elif sort == "reviews":   # 評論總數：「最熱門」「最多人買」。很多遊戲沒有在線人數，評論數幾乎都有
        val = ix.total[idx].astype(np.float64)
    elif sort == "taste" and parts.get("U") is not None:
        # 契合分：依玩家玩過的遊戲，估計會深玩這款的機率。條件只決定誰入選，排序看契合分；
        # 有偏好條件（soft）時先依符合程度分組，同組再看契合分；已擁有的排在沒擁有的後面
        val = parts["U"].astype(np.float64)
        if parts.get("P") is not None:
            val = val + 10.0 * np.round(parts["P"].astype(np.float64), 1)
        if q.owned_rank_last:
            val = val - 100.0 * np.isin(ix.appids[idx], np.fromiter(q.owned_rank_last, np.int64))
    else:
        val = total.astype(np.float64)
    is_desc = SORT_DEFAULT_DESC.get(sort, True) if desc is None else desc
    key = np.where(np.isnan(val), np.inf, -val if is_desc else val)
    # 先依「是否未確認」，再依排序鍵，最後依 appid 讓結果可重現
    order_k = np.lexsort((ix.appids[idx], key, pending))
    need = offset + limit
    if sort == "relevance" and use_mmr and is_desc:
        n_conf = int((~pending).sum())
        head_k = order_k[:min(n_conf, max(need, MMR_POOL))]
        k_of = {int(idx[k]): int(k) for k in head_k}
        sc = {i: float(total[k]) for i, k in k_of.items()}
        head = mmr(ix, [int(idx[k]) for k in head_k], sc)
        order_k = np.concatenate([np.array([k_of[i] for i in head], dtype=np.int64), order_k[len(head_k):]])
    if seed is not None:
        # 未確認的遊戲不抽，先過濾再抽，抽到的一定符合條件
        conf = np.where(~pending)[0]
        picked = gems.draw(ix, idx[conf], total[conf], need, seed)
        order_k = conf[picked]
    elif q.pin_appids and sort == "relevance":
        k_at = {int(ix.appids[idx[k]]): int(k) for k in order_k}
        pins = [k_at[a] for a in dict.fromkeys(q.pin_appids) if a in k_at and not pending[k_at[a]]]
        if pins:
            rest = [int(k) for k in order_k if int(k) not in set(pins)]
            order_k = np.array(pins + rest, dtype=np.int64)
    results = []
    for k in order_k[offset:need]:
        k = int(k)
        i = int(idx[k])
        bd = {name: (None if arr is None else round(float(np.nan_to_num(arr[k])), 4))
              for name, arr in parts.items()}
        matched = [s.label for s, hit in zip(q.soft, sats) if float(hit[k]) >= 0.5]
        results.append(Scored(int(ix.appids[i]), round(float(total[k]), 4), bd, matched, unconfirmed.get(i, [])))
    pending = [0] * int(pending.sum())
    return {"count": int(idx.size), "unconfirmed_count": len(pending), "unconfirmed_by": by_label, "results": results,
            "per_condition": per_condition, "weights": weights}


def count_without(ix: GameIndex, q: Query, aspects: Optional[AspectTable] = None) -> dict[str, int]:
    """結果為零時，每個硬條件各拿掉一次後的款數（指南 10.4）。"""
    out = {}
    for k, c in enumerate(q.hard):
        sub = Query(**{**q.__dict__, "hard": q.hard[:k] + q.hard[k + 1:]})
        out[c.label or f"{c.field}{c.op}{c.value}"] = int(filter_candidates(ix, sub, aspects)[0].size)
    return out


def labels(items: Iterable[Any]) -> list[str]:
    return [getattr(i, "label", "") for i in items]


def load_aspects(conn_reviews) -> "AspectTable":
    """讀 reviews.db 的 review_aspects 建成 AspectTable；資料庫或資料表不存在時回傳空表。"""
    table = AspectTable()
    if conn_reviews is None:
        return table
    from gp.data import db
    if not db.table_exists(conn_reviews, "review_aspects"):
        return table
    for appid, aspect, mentions, pos, neg, sample_n in conn_reviews.execute(
            "SELECT appid, aspect, mentions, pos, neg, sample_n FROM review_aspects"):
        table.data.setdefault(appid, {})[aspect] = {"mentions": mentions, "pos": pos, "neg": neg, "sample_n": sample_n}
    return table
