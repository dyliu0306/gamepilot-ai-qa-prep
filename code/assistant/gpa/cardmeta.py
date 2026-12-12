"""卡片附加欄位（8010 的 card 事件 data.block）：owned、kind、anchor、match、engagement、note，以及推薦理由。

推薦理由只寫觀點，不寫時數、好評率這類已經放進欄位的數字。句型依情境分成四組輪替：
相似補完（similar）、熱門品味與驚喜推薦（taste）、依遊戲庫（library）、搜尋（search）、願望清單（wish）。
同一輪相鄰的卡片不使用同一句型；語氣不替玩家決定買不買。
"""
from __future__ import annotations

import math

import numpy as np

from . import respond as R, taste

# ---------- 投入程度 ----------
# 切點依「該款全部玩家的時數分布」的百分位：
#   淺嘗   < 25%   低於四分位數，比四分之三的玩家都短
#   一般   25–75%  四分位距之內，也就是中間一半的玩家
#   投入   75–90%  進入前四分之一
#   重度   >= 90%  前十分之一，相當於該款的重度玩家
# 25／75 是四分位數的慣例，不必另外解釋；90 取前十分之一，讓「重度」是少數人，不會每款遊戲都有一大群人達到。
CUTS = ((25, "淺嘗"), (75, "一般"), (90, "投入"))
HEAVY = "重度"
_GRID = np.linspace(0, 100, 21)


def level_of(pct: float) -> str:
    for cut, name in CUTS:
        if pct < cut:
            return name
    return HEAVY


def dist_pct(kb, appid: int, hours: float) -> float | None:
    """時數在該款全部玩家時數分布的百分位（0–100）。

    1. 優先用品味模型表 taste_ease.npz 的 q（訓練玩家時數 > 0 的 21 個分位）。
    2. 表外的遊戲改用評論者時數的四分位（pt_p25／pt_med／pt_p75，至少 30 位）配一個對數常態分布；
       評論者是願意寫評論的人，時數會比一般玩家偏高，所以這個百分位偏保守。
    兩者都沒有就回傳 None，呼叫端不放 engagement。
    """
    if not hours or hours <= 0:
        return None
    m = taste.model()
    i = m["idx"].get(int(appid)) if m and "q" in m else None
    if i is not None and not np.isnan(m["q"][i][0]):
        return float(np.clip(np.interp(hours, m["q"][i], _GRID), 0, 100))
    g = kb.games.get(int(appid))
    if g and (g.pt_n or 0) >= 30 and g.pt_p25 and g.pt_med and g.pt_p75 and 0 < g.pt_p25 < g.pt_p75:
        mu = math.log(g.pt_med)
        sg = (math.log(g.pt_p75) - math.log(g.pt_p25)) / 1.349     # 常態分布的四分位距是 1.349 個標準差
        if sg > 0:
            z = (math.log(hours) - mu) / sg
            return 100 * 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return None


def engagement(kb, appid: int, hours: float | None) -> dict | None:
    if not hours or hours <= 0:
        return None
    pct = dist_pct(kb, appid, float(hours))
    if pct is None:
        return None
    return {"hours": round(float(hours), 1), "pct": int(round(pct)), "level": level_of(pct)}


# ---------- 推薦理由 ----------
def short(g) -> str:
    zh, en = R.clean(g.name_zh), R.clean(g.name_en)
    if zh and R.has_simp(zh) and en and not R.has_simp(en):
        zh = ""
    return (zh or en).strip("《》")


def _gen(kb, appids, limit=2) -> str:
    names = [f"《{short(kb.games[a])}》" for a in appids[:limit] if a in kb.games]
    return "與".join(names)


# 每套句型：(需要的欄位, 句型)。欄位 A＝依據的遊戲、T＝標籤、B＝第二款依據。
_SIM = [
    ("AT", "核心玩法與{A}相近，同樣圍繞在{T}。"),
    ("AT", "主打{T}的體驗，與{A}屬於同一路線。"),
    ("AC", "常玩{A}的玩家裡，有不少人也在這款遊戲投入大量時間。"),
    ("A", "整體機制與節奏接近{A}，可當作同路線的延伸選擇。"),
    ("T", "核心機制圍繞在{T}，與指定遊戲屬於同一脈絡。"),
    ("AB", "同時帶有{A}與{B}的特色，能接續兩邊的遊玩手感。"),
    ("", "玩法結構與主要標籤都貼近指定的遊戲。"),
    ("", "整體機制與風格和指定遊戲接近，屬於同一遊玩路線。"),
    ("C", "玩家受眾與指定遊戲明顯重疊，整體類型也相近。"),
]
_TASTE = [
    ("A", "與{A}的玩家社群高度重疊，這兩款作品常出現在同一批玩家的遊玩清單中。"),
    ("A", "在{A}的長期玩家之中，有相當高的比例也投入了這款作品。"),
    ("AT", "玩法同樣聚焦在{T}，而且核心玩家群與{A}重疊。"),
    ("AT", "核心特色在於{T}，能夠延續{A}的遊玩節奏與體驗。"),
    ("T", "主打{T}機制，與個人遊戲庫裡常玩的類型方向一致。"),
    ("", "喜歡個人遊戲庫這類作品的玩家，普遍也對這款有高度興趣。"),
    ("", "核心玩家群的偏好，與個人遊戲庫的遊玩紀錄明顯重疊。"),
]
_SURPRISE = [
    ("A", "雖然類型與平常偏好的作品不同，但不少{A}玩家在破關後會接著嘗試這款。"),
    ("AT", "{T}屬於較少接觸的方向，不過玩家受眾與{A}有明顯交集。"),
    ("A", "題材與個人遊戲庫常見的作品不同，但在{A}的玩家社群中口碑相當不錯。"),
    ("", "題材跳脫了個人遊戲庫的常見範圍，但依然吸引到同一批玩家社群。"),
    ("", "屬於平時較少涉獵的類型，不過在遊玩時數分布上與個人遊戲庫的偏好相近。"),
]
_LIB = [
    ("AT", "個人遊戲庫已收錄這款作品，而且與{A}同樣主打{T}。"),
    ("A", "這款已在個人遊戲庫中，玩法結構與{A}非常接近。"),
    ("A", "根據個人遊戲庫的紀錄，這款與{A}在玩家受眾上的重疊度相當高。"),
    ("T", "個人遊戲庫裡尚未深入體驗的作品，主打的{T}與平常遊玩習慣吻合。"),
    ("", "個人遊戲庫已經擁有這款作品，整體類型也符合平常的遊玩紀錄。"),
    ("", "這款已經在個人遊戲庫中但尚未深入遊玩，風格方向與常玩類型一致。"),
]
_SEARCH = [
    ("T", "核心機制圍繞在{T}，完全符合這次設定的搜尋條件。"),
    ("T", "主打{T}的玩法取向，同時符合這次設定的各項條件。"),
    ("T", "在{T}類型的候選作品中，同時滿足指定的篩選門檻。"),
    ("", "同時符合所有設定的篩選條件，玩家整體評價也相當穩定。"),
    ("", "滿足全部搜尋條件，在同批候選作品中玩家口碑較為突出。"),
    ("", "符合所有指定的篩選條件，整體評價在同類結果中名列前茅。"),
]
_WISH = [
    ("A", "近期願望清單收藏熱度高，玩法取向也與{A}接近。"),
    ("A", "在玩家的願望清單中能見度很高，整體風格也與{A}相符。"),
    ("", "近期加入願望清單的玩家眾多，類型也與個人遊戲庫的偏好方向一致。"),
    ("", "在社群願望清單中相當熱門，整體風格貼近個人遊戲庫常玩的類型。"),
]
POOLS = {"similar": _SIM, "taste": _TASTE, "surprise": _SURPRISE, "library": _LIB, "search": _SEARCH, "wish": _WISH}


class Reasoner:
    """一輪對話一個實例：記住前一張卡用了哪個句型，並盡量讓整輪句型平均使用。"""

    def __init__(self, seed: int = 0):
        self.prev = None
        self.used: dict = {}
        self.n = seed

    def pick(self, pool: str, a: str = "", b: str = "", t: str = "", co: bool = False) -> str:
        """co：這款和依據遊戲確實有共玩關係（相似度的共玩分量夠高）時才能用「玩家群重疊」這類句型。"""
        P = POOLS[pool]
        have = ("A" if a else "") + ("B" if b else "") + ("T" if t else "") + ("C" if co else "")
        ok = [i for i, (need, _) in enumerate(P) if all(c in have for c in need)]
        # 相鄰不重複：除非整組只剩一個可用句型
        cand = [i for i in ok if (pool, i) != self.prev] or ok
        i = min(cand, key=lambda x: (self.used.get((pool, x), 0), (x - self.n) % len(P)))
        self.used[(pool, i)] = self.used.get((pool, i), 0) + 1
        self.prev = (pool, i)
        self.n += 1
        return P[i][1].format(A=a, B=b, T=t)


def tags_zh(tags) -> list[str]:
    return [R.tz(t) for t in tags]


def tj(tags) -> str:
    """標籤放進句子：「動作 Roguelike」「Roguelite」，用引號隔開，英文標籤才不會黏在中文後面。"""
    return "、".join(f"「{R.tz(t)}」" for t in tags)


def overlap_tags(kb, b: int, refs, n: int = 3) -> list[str]:
    """候選遊戲的標籤中，和參考遊戲的前 15 個標籤重疊的（排除太泛的），回傳英文原名，順序照候選遊戲的標籤排名。"""
    from .more import GENERIC
    g = kb.games[b]
    ref = set()
    for a in refs:
        if a in kb.games:
            ref |= set(kb.games[a].tags[:15])
    return [t for t in g.tags[:15] if t in ref and t not in GENERIC][:n]


def own_tags(kb, b: int, n: int = 2) -> list[str]:
    from .more import GENERIC
    return [t for t in kb.games[b].tags[:10] if t not in GENERIC][:n]
