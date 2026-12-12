"""玩家顧慮 → 證據包。

真實玩家問的是購買焦慮與體感（「我手殘撐得住嗎」「後期農不農」「翻譯是不是機翻」「3060 跑得動嗎」），
不是欄位名稱。這裡做三件事：
1. detect(text)：從一句話抓出顧慮（難度、時段、效能、錯誤、翻譯、刷、連線、劇情、內容量、付費、恐怖、壓力、操作、新手）
   以及修飾（只看負評、只看近期）。
2. traits(text)：玩家自述的條件（手殘、零碎時間、怕恐怖、英文不好、只有 Mac、顯卡型號），存在對話狀態裡，之後每一輪都會用到。
3. bundle(kb, appid, concerns)：每個顧慮給一份有實質內容的證據：面向統計、相關標籤的投票名次、相關數字、
   以及「提到這件事的評論原文」各截一段（好評與負評都取，依讚數與新舊排序）。只在回答當下讀評論，不逐篇標註、不寫回資料庫。
"""
from __future__ import annotations

import re
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"

# key：中文名、玩家問法、對應面向（review_aspects）、評論關鍵字（繁簡英）、相關 Steam 標籤
CONCERNS: dict[str, dict] = {
    "difficulty": dict(zh="難度", ask=r"難|虐|勸退|手殘|反應(不|沒)|卡關|打不過|死很多|受苦|硬核|吃操作|吃反應",
                       aspect="difficulty",
                       kw=r"難|难|虐|卡關|卡关|打不過|打不过|死了|受苦|boss|手殘|手残|反應|反应|difficult|hard|die[ds]?\b|challeng",
                       tags=["Difficult", "Souls-like", "Precision Platformer", "Bullet Hell"]),
    "newbie": dict(zh="新手友善", ask=r"新手|入門|入门|沒玩過|第一次玩|上手|友善|勸退",
                   aspect="difficulty", kw=r"新手|入門|入门|上手|第一次|first (souls|time)|beginner|newcomer|easy to pick",
                   tags=["Difficult", "Souls-like", "Casual", "Family Friendly"]),
    "session": dict(zh="單次遊玩時間", ask=r"零碎|一局|短時間|很少連玩|連玩|通勤|下班|半小時|隨時存|存檔點|一次玩多久|沒時間",
                    aspect=None, kw=r"一局|一把|存檔|存档|存檔點|半小時|半小时|碎片|session|save point|run\b|runs\b|short",
                    tags=["Roguelite", "Roguelike", "Arcade", "Short", "Open World", "Story Rich", "MMORPG"]),
    "performance": dict(zh="效能", ask=r"效能|優化|优化|跑得動|跑不動|掉幀|卡頓|幀數|fps|顯卡|配備|筆電|內顯|Deck",
                        aspect="performance",
                        kw=r"優化|优化|掉幀|掉帧|幀|帧|卡頓|卡顿|fps|stutter|optimi[sz]|performance|frame|lag|顯卡|显卡|gpu",
                        tags=[]),
    "bugs": dict(zh="錯誤與閃退", ask=r"bug|閃退|崩潰|壞檔|穩了|穩定|錯誤", aspect="bugs",
                 kw=r"bug|閃退|闪退|崩潰|崩溃|壞檔|坏档|crash|glitch|broken|存檔損|存档损", tags=[]),
    "translation": dict(zh="中文翻譯", ask=r"翻譯|翻译|機翻|機翻|中文化|漢化|在地化|繁中.{0,4}(如何|怎樣|好不好)|英文不好",
                        aspect="translation", kw=r"翻譯|翻译|機翻|机翻|漢化|汉化|中文|繁中|簡中|简中|translat|locali",
                        tags=[]),
    "grind": dict(zh="重複刷取", ask=r"農|刷|肝|重複|重复|後期|耐玩.{0,3}還是|grind", aspect="grind",
                  kw=r"肝|農|刷|重複|重复|farm|grind|repetit|tedious", tags=["Grinding", "Loot", "Looter Shooter"]),
    "online": dict(zh="連線", ask=r"連線|联机|伺服器|斷線|延遲|開黑|線上|lag|server|外掛|外挂", aspect="online",
                   kw=r"連線|联机|聯機|伺服器|服务器|斷線|断线|延遲|延迟|外掛|外挂|server|disconnect|desync|online|cheater",
                   tags=["Online Co-Op", "PvP", "Massively Multiplayer"]),
    "story": dict(zh="劇情", ask=r"劇情|剧情|故事|結局|角色|敘事|世界觀", aspect="story",
                  kw=r"劇情|剧情|故事|結局|结局|角色|敘事|叙事|世界觀|世界观|story|plot|ending|character|lore|writing",
                  tags=["Story Rich", "Great Soundtrack", "Choices Matter"]),
    "content": dict(zh="內容量與耐玩度", ask=r"耐玩|內容量|內容|玩多久|幾小時|重玩|重複玩|多周目|多週目|值回", aspect="content",
                    kw=r"內容|内容|耐玩|小時|小时|周目|週目|重玩|hours|content|replay|short|length",
                    tags=["Replay Value", "Open World", "Short"]),
    "monetization": dict(zh="付費設計與 DLC", ask=r"DLC|內購|内购|課金|氪|抽卡|季票|年度版|完整版|本體", aspect="monetization",
                         kw=r"DLC|dlc|內購|内购|課金|氪|抽卡|季票|microtrans|season pass|paywall|pay to win",
                         tags=["Free to Play", "In-App Purchases"]),
    "horror": dict(zh="恐怖程度", ask=r"恐怖|嚇|吓|驚嚇|jump ?scare|不敢|膽小|怕鬼", aspect=None,
                   kw=r"恐怖|嚇|吓|驚嚇|惊吓|jump ?scare|scary|horror|creepy|不敢",
                   tags=["Horror", "Psychological Horror", "Survival Horror", "Jump Scare", "Gore"]),
    "stress": dict(zh="壓力與步調", ask=r"壓力|放鬆|放空|輕鬆|紓壓|療癒|步調|節奏|腦死|不用動腦|崩盤|查攻略|慢慢玩",
                   aspect=None, kw=r"壓力|压力|放鬆|放松|輕鬆|轻松|療癒|治愈|紓壓|解压|攻略|崩盤|relax|chill|cozy|stress|wiki|guide",
                   tags=["Relaxing", "Cozy", "Casual", "Difficult", "Competitive", "Survival", "Management"]),
    "controls": dict(zh="手感與操作", ask=r"手感|操作|打擊感|手把|手柄|搖桿|鍵鼠|爽快|流暢", aspect=None,
                     kw=r"手感|操作|打擊感|打击感|手把|手柄|搖桿|摇杆|controller|combat feel|responsive|smooth|clunky",
                     tags=["Great Soundtrack", "Fast-Paced", "Controller"]),
}

NEG = re.compile(r"負評(都|主要|在|裡)|差評|罵|抱怨|踩雷|雷點|缺點|不推的|爛在|勸退")
RECENT = re.compile(r"現在|最近|目前|更新後|改版|穩了|修好|近期|還是一樣")
REVIEWS_Q = re.compile(r"評論(如何|怎樣|怎麼樣|說|裡|都在)|評價(如何|怎樣|怎麼樣)|口碑|風評|大家(怎麼|覺得|說|在罵)|玩家(怎麼|覺得|說)|負評(都|主要|在)|面向|各方面")


def detect(text: str) -> dict:
    """回傳 {"concerns": [...], "neg": bool, "recent": bool, "reviews": bool}。"""
    t = text or ""
    cs = [k for k, c in CONCERNS.items() if re.search(c["ask"], t, re.I)]
    return {"concerns": cs, "neg": bool(NEG.search(t)), "recent": bool(RECENT.search(t)), "reviews": bool(REVIEWS_Q.search(t))}


TRAITS = [
    ("手殘、反應不快", r"手殘|手残|反應(沒有|不)(很)?快|反应(不|没)|不太會打|操作不好|技術(很)?爛"),
    ("只有零碎時間、很少連續玩很久", r"零碎|很少連玩|很少連續|不能連玩|一局玩完就休息|沒(什麼|甚麼)時間|只有.{0,4}(小時|分鐘)"),
    ("沒玩過類魂", r"沒玩過魂|没玩过魂|第一次玩魂|魂系新手|沒碰過魂"),
    ("怕恐怖", r"怕恐怖|不敢玩恐怖|膽小|怕鬼|不要(太)?恐怖"),
    ("英文不好、需要中文", r"英文不好|看不懂英文|一定要(有)?(繁體)?中文"),
    ("不喜歡射擊", r"不太會射擊|不喜歡射擊|不擅長射擊|射擊苦手"),
    ("容易 3D 暈", r"3D ?暈|會暈|暈車|動暈"),
    ("偏好劇情", r"重視劇情|喜歡劇情|劇情向|看劇情"),
    ("想輕鬆、不想有壓力", r"很累|放空|腦死|不想動腦|輕鬆|不要壓力|紓壓"),
]


def traits(text: str) -> list[str]:
    return [lab for lab, rx in TRAITS if re.search(rx, text or "")]


def _clip(text: str, kw: str | None, n: int = 200) -> str:
    t = re.sub(r"\[/?[a-z0-9*=]+[^\]]*\]", " ", text or "", flags=re.I)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) <= n:
        return t
    m = re.search(kw, t, re.I) if kw else None
    s = max(0, (m.start() - n // 3) if m else 0)
    return ("…" if s else "") + t[s:s + n].strip() + "…"


@lru_cache(maxsize=256)
def _reviews(appid: int) -> tuple:
    """這款的所有評論（reviews.db 每款最多約一千篇），快取起來給各個顧慮篩。"""
    try:
        c = sqlite3.connect(f"file:{DATA / 'reviews.db'}?mode=ro", uri=True)
        rows = c.execute("SELECT review_id,voted_up,votes_up,playtime_at_review,created_at,text,lang FROM reviews "
                         "WHERE appid=? AND length(text)>=25", (appid,)).fetchall()
        c.close()
        return tuple(rows)
    except Exception:  # noqa: BLE001
        return ()


def quotes(appid: int, kw: str | None, n_pos: int = 2, n_neg: int = 2, recent: bool = False, used: set | None = None, sink: list[dict] | None = None) -> list[dict]:
    """提到關鍵字的評論，好評與負評各取幾篇；依讚數（recent 時依時間）排序，太短或玩笑的盡量避開。"""
    rows = _reviews(appid)
    used = used if used is not None else set()
    now = time.time()
    hit = [r for r in rows if r[0] not in used and (kw is None or re.search(kw, r[5], re.I))]
    if kw is None:
        hit = [r for r in hit if len(r[5]) >= 80]
    key = (lambda r: -(r[4] or 0)) if recent else (lambda r: -((r[2] or 0) + min(len(r[5]), 600) / 60))
    out = []
    for up, k in ((1, n_pos), (0, n_neg)):
        for r in sorted((r for r in hit if (r[1] or 0) == up), key=key)[:k]:
            used.add(r[0])
            age = (now - r[4]) / 86400 if r[4] else None
            age_label = (f"{int(age)} 天前" if age is not None and age < 60 else f"約 {age / 30:.0f} 個月前") if age is not None else "不明"
            clipped = _clip(r[5], kw)
            out.append({"立場": "推薦" if up else "不推薦",
                        "評論時已玩": f"{r[3]:g} 小時" if r[3] else "不明",
                        "寫於": age_label,
                        "讚數": r[2] or 0, "原文": clipped})
            if sink is not None:
                full_text = re.sub(r"\[/?[a-z0-9*=]+[^\]]*\]", "", r[5] or "", flags=re.I).strip()
                sink.append({
                    "kind": "review",
                    "appid": int(appid),
                    "review_id": str(r[0]),
                    "voted_up": bool(up),
                    "votes_up": int(r[2] or 0),
                    "playtime_hours": round(float(r[3]), 1) if r[3] else None,
                    "created_at": float(r[4]) if r[4] else None,
                    "age_label": age_label,
                    "lang": str(r[6] or ""),
                    "text": full_text,
                    "clipped": clipped,
                })
    return out


def tag_rank(g, tags: list[str]) -> dict:
    """相關標籤在玩家投票裡的名次（越前面越代表這款）。沒有的標籤不列。"""
    return {t: g.tags.index(t) + 1 for t in tags if t in g.tags[:20]}


def bundle(kb, appid: int, concerns: list[str], neg: bool = False, recent: bool = False, general: bool = False,
           per: int = 2, sink: list[dict] | None = None) -> dict:
    """一款遊戲在這些顧慮上的證據。general=True 時另外附上最多人按讚的好評與負評。"""
    from . import respond as R, tools
    g = kb.games.get(appid)
    if g is None:
        return {}
    used: set = set()
    out: dict = {}
    for k in concerns:
        c = CONCERNS.get(k)
        if not c:
            continue
        d: dict = {}
        if c["aspect"] and c["aspect"] in g.aspects:
            m, p, n = g.aspects[c["aspect"]]
            d["評論面向統計"] = f"抽樣評論中 {m} 篇談到，{p} 篇正面、{n} 篇負面"
        tr = tag_rank(g, c["tags"])
        if tr:
            d["相關標籤名次（只供判斷相對強弱，回覆裡不可寫名次）"] = "、".join(f"{R.tz(t)} 第 {i} 名" for t, i in tr.items())
        if k in ("difficulty", "newbie"):
            d["難度參考值（0–1，只供比較高低，回覆裡不可寫分數）"] = round(tools.hardness(g), 2)
        if k in ("session", "content"):
            if g.pt_med:
                d["評論者總時數"] = f"一半的人超過 {g.pt_med:g} 小時（25%–75%：{g.pt_p25:g}–{g.pt_p75:g}）"
            if g.hltb_main:
                d["主線通關"] = f"約 {g.hltb_main:g} 小時（玩家回報）"
        q = quotes(appid, c["kw"], n_pos=0 if neg else per, n_neg=per + (1 if neg else 0), recent=recent, used=used, sink=sink)
        if q:
            d["提到這件事的評論"] = q
        if d:
            out[c["zh"]] = d
    if (recent or general) and g.recent_pct is not None and g.recent_total:
        out["近 30 天評價"] = f"近 30 天好評 {g.recent_pct:g}%（{g.recent_total} 篇），整體好評 {g.pct:g}%" if g.pct is not None else f"近 30 天好評 {g.recent_pct:g}%（{g.recent_total} 篇）"
    if general or not out:
        q = quotes(appid, None, n_pos=0 if neg else 3, n_neg=3, recent=recent, used=used, sink=sink)
        if q:
            out["最多人按讚的評論"] = q
        top = sorted(g.aspects.items(), key=lambda x: -x[1][0])[:6]
        if top:
            out["各面向統計（只用來判斷多寡，不要照抄數字格式）"] = {R.ASPECT.get(a, a): f"好評裡 {p} 篇、負評裡 {n} 篇提到" for a, (m, p, n) in top}
    return out


EVIDENCE_RULES = (
    "資料裡有「證據」時：每一點都要轉述評論裡的具體內容（例如特定頭目、章節、系統機制、遊玩幾小時後放棄、哪個版本已修復），"
    "將簡體中文或英文評論消化後寫成自然台灣繁體中文，不直接貼原文，也不補寫摘錄沒提到的細節；純搞笑或離題（如求打折）的摘錄略過。\n"
    "評論引用方式要自然多變，不要每點都重複「有位玩了 X 小時的玩家說……」的固定開頭：\n"
    "- 反例：難度被玩家抱怨。負評說很硬核。\n"
    "- 正例：部分遊玩超過 50 小時的玩家提到，後期資源掉落過低導致重複刷關感嚴重；相對地，也有正面評論認為初期教學引導清楚，前 10 小時體驗順暢。\n"
    "好評與負評意見相反時，兩邊的具體說法都要交代。標註「寫於」很久以前的評論，須提醒這是早期版本評價，現況可能已調整。\n"
    "「玩家自述」裡的顧慮（手殘、零碎時間、怕恐怖等）必須逐一回應，說明這些證據對該條件代表什麼影響。"
)
