"""理解：把一句話（含前文狀態）轉成查詢計畫 plan。

兩條路同時跑：
- rules(...)：本機規則，10 毫秒內，負責遊戲名稱、價格數字、常見條件與單一事實題；夠確定時直接用，不等 LLM。
- llm_plan(...)：LLM 一次輸出完整 JSON 計畫（依序嘗試候選模型，前一個失敗或逾時才換下一個）。
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone

_TW_TZ = timezone(timedelta(hours=8))


def today_tw() -> date:
    return datetime.now(_TW_TZ).date()

from . import llm

INTENTS = ["search", "similar", "facts", "compare", "advice", "list_q", "library", "count", "news", "chat", "general", "oos", "unknown_game"]
FIELDS = ["price", "low", "sales", "timing", "hw", "hltb", "deck", "langs", "coop", "modes", "sysreq", "reviews", "aspects", "players",
          "news", "release", "dev", "desc", "tags", "platform", "dlc"]

SYSTEM = """你是 Steam 遊戲助理的「查詢計畫器」。把使用者這一句（參考前文狀態）轉成 JSON 計畫，只輸出 JSON，不要說明。

欄位（沒有就省略）：
intent：search（依條件找遊戲）｜similar（像某款的遊戲）｜facts（問某幾款的資料）｜compare（比較兩款以上）｜advice（該先玩哪款、適不適合我、好不好玩、懶人包，需要文字建議）｜list_q（問上一份清單裡的事：哪款最便宜、哪些在打折、第 2 款怎樣）｜library（問我的遊戲庫）｜count（問總共有幾款）｜news（更新、新聞）｜chat（閒聊、打招呼、道謝、問你會做什麼）｜general（遊戲類型、術語的一般知識，例如「什麼是類魂」「roguelike 是什麼意思」；同時把該類型的標籤放 tags_any）｜oos（明確與遊戲無關或做不到的事，例如幫我下單、退款、查天氣；若只是簡短名詞或可能是遊戲簡稱／題材關鍵字，不要判成 oos，優先判成 facts 或 search）
games：句中提到的遊戲名稱，照原文寫，可以有多個
anchor：similar 時當參考的遊戲名稱（可多個）
refine：true 代表在上一輪條件上追加或修改（例如「只要線上合作的」「把免費的拿掉」「再便宜一點」）；false 代表新問題
filters：
  price_max, price_min：台灣區現價（元）｜orig_min, orig_max：原價（元）｜free：true/false｜discount_min：折扣百分比下限（打 7 折＝30）｜on_sale：true
  pct_min：好評率下限（0–100）｜reviews_min, reviews_max：評論數｜zh：true 要繁體中文介面｜zh_audio：true 要中文語音
  deck：verified 或 playable（playable 包含 verified）｜controller：true
  players_min：至少幾人一起玩｜online_coop, local_coop, coop, pvp, single, mmo, split_screen：true
  hltb_max, hltb_min：主線通關時數（小時）｜year_min, year_max：發行年份｜date_min, date_max：發行日期（YYYY-MM-DD）｜near_low_pct：距離史低幾 % 以內
  mac, linux, vr：true｜exclude_early_access：true
tags_all：必須都有的 Steam 標籤；tags_any：有其中之一就好（同義詞放這裡）；tags_boost：玩家說「最好有」「偏向」「偏好」「提升權重」「加權」的標籤（不篩掉遊戲，只排前面）；tags_none：要排除的標籤（不要／不含）
  標籤只能用下面清單裡的英文寫法：
  {TAGS}
exclude：要排除的遊戲名稱
sort：relevance（預設）｜best（最好玩、神作、必玩、經典、口碑最好）｜reviews（評論數多、最熱門）｜pct（好評率最高）｜price（便宜）｜discount（折扣大）｜newest｜hltb（通關短）｜players（在線多）｜low_gap（離史低近）
k：要幾款（沒說就省略）
fields：使用者想看的資料，從 {FIELDS} 選
ref：list_q 時指向上一份清單：all 或第幾款（1 起算，例如 [2]）
lib：library 時的子類：backlog（我買了沒玩的、積灰的）｜stats（我玩最久的、總時數）｜recommend（依我的遊戲庫推薦沒買的）｜check（我有沒有某款）｜taste（我的口味、我喜歡哪類遊戲）
taste：使用者描述的口味或玩法，用中文短句（例如「彈反為核心」「節奏輕鬆」），供說明用

規則：
- 「像 X 的遊戲」「類似 X」「我玩過／喜歡 X，推薦同樣／同類的」→ similar，anchor=[X]（可多個）；只有在玩家明確附加額外條件時才填 filters／tags。若玩家只問「推薦幾款像 X 的遊戲」而沒有附加任何類型、玩法或篩選條件，filters、tags_all、tags_any、tags_none、taste 一律省略，不要替基準遊戲自行補填標籤。
- 「繁中」「中文」→ zh:true。「Deck 認證」→ deck:verified。「4 人合作」→ players_min:4 且 coop:true；「線上合作」→ online_coop:true。
- 台灣說法「打 7 折」＝付 70%＝折扣 30%：discount_min:30；「5 折」→ 50；「-70%」或「折扣 70%」→ 70。使用者兩種說法並列時以「折扣 X%」為準。
- 追問只講新增的條件時 refine:true，filters 只放這次新增或修改的條件。
- 問「該買還是等」「什麼時候會打折」→ fields 含 timing；問「我的 XX 顯卡跑得動嗎」→ fields 含 hw。
- 「我的遊戲庫」「我買過的」「我玩過的遊戲裡」→ library。
- 「大作」「3A」→ reviews_min:20000 且 sort:best。「冷門」「小眾」→ reviews_max:3000。
- 找不到對應標籤的玩法（例如「彈反」），挑最接近的標籤放 tags_any，並把原話寫進 taste。
"""

FEWSHOT = [
    ("（無前文）推薦幾款像空洞騎士的遊戲",
     {"intent": "similar", "anchor": ["空洞騎士"], "games": ["空洞騎士"]}),
    ("（無前文）推薦 8 款像隻狼那樣以彈反為核心的動作遊戲，500 元以下、有繁中",
     {"intent": "similar", "anchor": ["隻狼"], "games": ["隻狼"], "filters": {"price_max": 500, "zh": True},
      "tags_any": ["Souls-like", "Difficult", "Hack and Slash", "Swordplay", "Character Action Game"], "k": 8, "fields": ["price"], "taste": "彈反為核心的近戰動作"}),
    ("前文：上一輪 search，清單 10 款。使用者：只要支援線上合作的",
     {"intent": "search", "refine": True, "filters": {"online_coop": True}}),
    ("前文：上一輪 similar，清單 6 款。使用者：這幾款裡面哪一款通關時間最短？",
     {"intent": "list_q", "ref": "all", "sort": "hltb", "k": 1, "fields": ["hltb"]}),
    ("（無前文）老頭環在台灣的史低是多少？",
     {"intent": "facts", "games": ["老頭環"], "fields": ["low", "price"]}),
]


def system_prompt(kb) -> str:
    return SYSTEM.replace("{TAGS}", ", ".join(t for t in kb.tag_vocab if t.isascii())).replace("{FIELDS}", "、".join(FIELDS))


def messages(kb, text: str, state_desc: str) -> list:
    msgs = [{"role": "system", "content": system_prompt(kb)}]
    for q, a in FEWSHOT:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": json.dumps(a, ensure_ascii=False)})
    msgs.append({"role": "user", "content": f"（今天是 {today_tw().isoformat()}）{state_desc}使用者：{text}"})
    return msgs


def _valid(txt: str):
    d = llm.parse_json(txt)
    if not isinstance(d, dict) or d.get("intent") not in INTENTS:
        return None
    return d


async def llm_plan(kb, text: str, state_desc: str) -> tuple[dict, str, float]:
    """NVIDIA nemotron 主力 → 快模型 → 強模型（嚴格依序退位、不重複送同一型號）→ 本機備援計畫，永遠不把錯誤丟給使用者。"""
    msgs = messages(kb, text, state_desc)
    combos = list(llm.INTENT) + list(llm.FAST) + list(llm.STRONG)
    try:
        return await llm.race(msgs, combos=combos, validate=_valid, max_tokens=400, timeout=10, per_model=3.5)
    except Exception:
        return fallback_plan(text), "本機備援", 0.0


_TAGZH = None


def fallback_plan(text: str) -> dict:
    """模型都失敗時的計畫：中文或英文標籤名稱直接比對，其餘條件由 quick_filters 補。"""
    global _TAGZH
    if _TAGZH is None:
        from .respond import _TZ
        _TAGZH = sorted(((zh, en) for en, zh in _TZ.items() if len(zh) >= 2), key=lambda x: -len(x[0]))
    t = text.lower()
    tags = []
    for zh, en in _TAGZH:
        if (zh in text or (len(en) > 3 and en.lower() in t)) and en not in tags:
            tags.append(en)
    intent = "similar" if SIMILAR.search(text) else "search"
    return {"intent": intent, "tags_any": tags[:5], "filters": {}, "_fallback": True}


# ---------------- 本機規則 ----------------
_NUM = r"(\d+(?:\.\d+)?)"
FACT_WORDS = [
    (r"史低|歷史最低|最低價|最便宜(的)?時候", ["low", "price", "sales"]),
    (r"打折幾次|折扣紀錄|特價紀錄|多久打一次折|過去.*折", ["sales", "low"]),
    (r"多少錢|價格|售價|現價|幾塊|現在.*(特價|打折)", ["price", "low"]),
    (r"要玩多久|玩多久|通關|破關|幾個?小時|遊戲時長|時數", ["hltb"]),
    (r"配備|顯卡|規格|系統需求|跑得動|需求|電腦", ["sysreq"]),
    (r"中文|語言|配音", ["langs"]),
    (r"(steam\s*)?deck|掌機", ["deck"]),
    (r"幾個?人|合作|多人|連線|本機|分割畫面|co-?op", ["coop", "modes"]),
    (r"多少人在玩|在線|人數|還有人玩", ["players"]),
    (r"好評|評價|評論|口碑|負評|缺點|抱怨", ["reviews", "aspects"]),
    (r"更新|新聞|最近.*(消息|活動)", ["news"]),
    (r"什麼時候(出|發售|上市)|發售日|上市|出了(嗎|沒)|發售了(嗎|沒)|上市了(嗎|沒)", ["release"]),
    (r"開發商|發行商|誰做的", ["dev"]),
    (r"mac|linux|蘋果電腦", ["platform"]),
    (r"dlc|擴充", ["dlc"]),
    (r"該買還是等|要不要等|等特賣|什麼時候(會)?(打折|特價)|會不會(打折|特價)|現在買|划算", ["timing", "price", "low"]),
    (r"跑得動|跑不跑得動|帶得動|(rtx|gtx|rx)\s*\d", ["hw", "sysreq"]),
]
COUNT = re.compile(r"總共有?幾款|一共有?幾款|有多少款|幾款符合|總共多少款")
ADVICE = re.compile(r"值不值得|值得買|值得玩|該買|先買哪|先玩哪|推不推|好玩嗎|適合我|懶人包|介紹一下|是什麼遊戲|怎麼樣|比較(?!好|便宜|多|少|高|低|短|長|新|適合|輕鬆|簡單|難)|差在哪|哪個好|哪款好|還是")
SIMILAR = re.compile(r"像|類似|同類|相似|like")
SEARCHY = re.compile(r"推薦|列出|找|有沒有|有哪些|幾款|給我")


REFINE = re.compile(r"只要|要有|不要|只留|拿掉|去掉|排除|再便宜|一點|以下|以內|再多|換成|改成|也要|還要|有沒有更|更(多|少|便宜|短|長|新|熱門)")


def quick_filters(text: str) -> dict:
    """本機抽出最常見、最不會誤判的條件，補在 LLM 計畫漏掉的地方。"""
    t = text.lower()
    f = {}
    if re.search(r"打折|特價|折扣|在優惠", t) and not re.search(r"史低|幾次|紀錄|多久", t):
        f["on_sale"] = True
    if re.search(r"繁中|繁體|中文", t) and not re.search(r"中文(語音|配音)", t) and not re.search(r"不(用|要|需要)(有)?中文", t):
        f["zh"] = True
    if re.search(r"線上合作|連線合作|online co-?op", t):
        f["online_coop"] = True
    if re.search(r"deck\s*(已)?認證|deck verified", t):
        f["deck"] = "verified"
    if re.search(r"單人", t) and not re.search(r"不要單人|非單人", t):
        f["single"] = True
    m = re.search(r"(?:nt\$\s*)?(\d{2,5})\s*(?:元|塊)?\s*(?:以下|以內|內)", t)
    if m and not re.search(r"小時|分鐘|則|款|人", t[m.end(1):m.end(1) + 3]):
        f["price_max"] = float(m.group(1))
    m = re.search(r"(\d{2})\s*%\s*以上", t)
    if m and re.search(r"好評", t):
        f["pct_min"] = float(m.group(1))
    f.update(date_filters(text))
    if re.search(r"(拿掉|不要|排除|去掉)(免費|free)", t):
        f["free"] = False
    f.update(scene_filters(text))
    return f


_CNUM = {"一": 1, "兩": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
# 內顯沒有在 3DMark 對照表裡：Time Spy 顯示分數的大約值（Intel UHD ≈ 500、Iris Xe ≈ 1,500、Radeon 680M ≈ 2,400、780M ≈ 2,900）
IGPU = [(r"iris\s*xe|irisxe", "Intel Iris Xe", 1500), (r"\buhd\b|intel\s*hd|英特爾內顯", "Intel UHD", 500),
        (r"780m", "Radeon 780M", 2900), (r"680m", "Radeon 680M", 2400), (r"vega\s*\d+|radeon\s*graphics", "Radeon Vega 內顯", 1100),
        (r"內顯|內建顯示|文書筆電|文書機|集顯|核顯", "一般內顯", 1300)]
FORCE_KEYS = ("players_min", "gpu_max", "hltb_min", "hltb_max", "reviews_max", "date_min", "date_max", "year_min", "year_max")


def igpu(text: str):
    t = (text or "").lower()
    for rx, name, sc in IGPU:
        if re.search(rx, t):
            return name, sc
    return None


def scene_filters(text: str) -> dict:
    """生活情境的說法 → 篩選條件；這些值比模型猜的準，呼叫端直接覆蓋（FORCE_KEYS）。"""
    t = (text or "").lower()
    f: dict = {}
    neg_pvp = re.search(r"(不要|別|不想|排除)[^，。；]{0,10}(對戰|pvp|競技|射擊)", t)
    m = re.search(r"(?:跟|和|找|約)\s*([一兩二三四五六七八九\d])\s*個?\s*(?:朋友|好友|室友|同學|兄弟|姊妹|人)", t)
    n = None
    if m:
        n = (int(m.group(1)) if m.group(1).isdigit() else _CNUM[m.group(1)]) + (0 if "人" in m.group(0)[-1:] and "個人" not in m.group(0) else 1)
    m2 = re.search(r"([一兩二三四五六七八九\d])\s*個?\s*人\s*(?:以上)?\s*(?:一起|合作|連線|同樂|開黑|玩)", t)
    if m2:
        n = int(m2.group(1)) if m2.group(1).isdigit() else _CNUM[m2.group(1)]
    if re.search(r"雙人|兩人|兩個人|情侶|跟(女|男)(朋)?友|另一半|老婆|老公|伴侶", t) and re.search(r"一起|合作|玩|同樂", t):
        n = n or 2
        f["coop"] = True
    if n and n >= 2:
        f["players_min"] = n
        if re.search(r"連線|線上|開黑|遠端|網路", t) and not re.search(r"(不要|不想|不用)[^，。]{0,4}(連線|連網|線上)", t):
            if neg_pvp or re.search(r"合作|一起|同樂", t):
                f["online_coop"] = True
        elif re.search(r"合作|一起|同樂", t) and not neg_pvp:
            f["coop"] = True
        elif neg_pvp:
            f["coop"] = True
    if re.search(r"冷門|小眾|沒什麼人知道|挖寶", t) and not re.search(r"(不要|別)[^，。]{0,4}冷門", t):
        f["reviews_max"] = 3000
    if re.search(r"(不要|不想|別)[^，。]{0,6}(上百|幾百|一百|100)\s*(個)?\s*小時", t):
        f["hltb_max"] = 60
    g = igpu(text)
    if g:
        f["gpu_max"] = g[1]
    if re.search(r"(一個|這個|週末|周末).{0,6}(破完|玩完|通關|破關)|(破完|玩完|通關).{0,4}(週末|周末)", t):
        f["hltb_min"], f["hltb_max"] = 3, 12
    m = re.search(r"(\d{1,3}|[一二兩三四五六七八九]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*(?:個)?\s*(?:小時|鐘頭)\s*(?:以內|內|以下)\s*(?:就|可以|能)?\s*(?:破完|玩完|通關|破關|結束)?", t)
    if m and re.search(r"破|通關|玩完|劇情|流程|主線", t):
        n = cnum(m.group(1))
        if n:
            f["hltb_max"] = float(n)          # 明講「十小時以內」：比「週末破完」的 12 小時更準
            f["hltb_min"] = min(f.get("hltb_min") or 99, max(1.0, n / 4))
    if session_only(t):                       # 「下班只有一小時」「一次十幾分鐘」講的是每次能玩多久，不是整款多長
        for k in ("hltb_min", "hltb_max"):
            f.pop(k, None)
    return f


def _shift_months(d: date, months: int) -> date:
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    mdays = [31, 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return date(y, m, min(d.day, mdays[m - 1]))


def date_filters(text: str, today: date | None = None) -> dict:
    """以台灣時間當日為基準，用規則將相對日期、季節與節日換算為 date_min / date_max（YYYY-MM-DD）。"""
    today = today or today_tw()
    t = (text or "").lower()
    f: dict = {}
    if re.search(r"(今天|今日)(上架|推出|發售|上市|出)", t):
        f["date_min"] = f["date_max"] = today.isoformat()
        return f
    if re.search(r"(昨天|昨日)(上架|推出|發售|上市|出)", t):
        d = (today - timedelta(days=1)).isoformat()
        f["date_min"] = f["date_max"] = d
        return f
    m_d = re.search(r"(?:最近|近|這)?\s*(\d{1,3}|[一二兩三四五六七八九]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*天\s*(?:內|以內|以來|裡|之間)?", t)
    if m_d and not re.search(r"通關|遊玩|破關|破完|玩|小時|退費|退款", t[max(0, m_d.start() - 4):m_d.end() + 4]) \
            and not re.search(r"(?:近|最近)?\s*30\s*天(?:內|的)?(?:評價|評論)", t[max(0, m_d.start() - 2):m_d.end() + 4]):
        n = cnum(m_d.group(1))
        if n and 1 <= n <= 365:
            f["date_min"] = (today - timedelta(days=n)).isoformat()
            f["date_max"] = today.isoformat()
            return f
    if re.search(r"半個月\s*(?:內|以內|以來)?", t):
        f["date_min"] = (today - timedelta(days=15)).isoformat()
        f["date_max"] = today.isoformat()
        return f
    m_w = re.search(r"(?:最近|近|這)?\s*(\d{1,2}|[一二兩三四五六七八九])\s*(?:個)?\s*(?:週|周|禮拜|星期)\s*(?:內|以內|以來|裡)?", t)
    if m_w and not re.search(r"上\s*(?:一\s*)?(?:週|周|禮拜|星期)", t):
        n = cnum(m_w.group(1))
        if n and 1 <= n <= 52:
            f["date_min"] = (today - timedelta(days=7 * n)).isoformat()
            f["date_max"] = today.isoformat()
            return f
    if re.search(r"上\s*(?:一\s*)?(?:週|周|禮拜|星期)", t):
        this_mon = today - timedelta(days=today.weekday())
        f["date_min"] = (this_mon - timedelta(days=7)).isoformat()
        f["date_max"] = (this_mon - timedelta(days=1)).isoformat()
        return f
    if re.search(r"(?:這|本)\s*(?:週|周|禮拜|星期)末|(?:這|本)?\s*(?:週末|周末)", t):
        if re.search(r"上架|推出|發售|上市|出|新", t) and not re.search(r"破完|玩完|通關|破關|玩多久", t):
            this_mon = today - timedelta(days=today.weekday())
            f["date_min"] = (this_mon + timedelta(days=4)).isoformat()
            f["date_max"] = (this_mon + timedelta(days=6)).isoformat()
            return f
    if re.search(r"(?:這|本)\s*(?:週|周|禮拜|星期)(?!末)", t):
        this_mon = today - timedelta(days=today.weekday())
        f["date_min"] = this_mon.isoformat()
        f["date_max"] = today.isoformat()
        return f
    if re.search(r"(?:最近|近)?\s*半年\s*(?:內|以內|以來)?", t):
        f["date_min"] = _shift_months(today, -6).isoformat()
        f["date_max"] = today.isoformat()
        return f
    m_m = re.search(r"(?:最近|近|這)?\s*(\d{1,2}|[一二兩三四五六七八九]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*個月\s*(?:內|以內|以來|裡)?", t)
    if m_m and not re.search(r"上\s*(?:一\s*)?個月", t) \
            and not re.search(r"通關|遊玩|破關|破完|玩", t[max(0, m_m.start() - 4):m_m.end() + 4]):
        n = cnum(m_m.group(1))
        if n and 1 <= n <= 36:
            f["date_min"] = _shift_months(today, -n).isoformat()
            f["date_max"] = today.isoformat()
            return f
    if re.search(r"上\s*(?:一\s*)?個月|上月", t):
        first_this = date(today.year, today.month, 1)
        last_prev = first_this - timedelta(days=1)
        f["date_min"] = date(last_prev.year, last_prev.month, 1).isoformat()
        f["date_max"] = last_prev.isoformat()
        return f
    if re.search(r"這個月|本月", t):
        f["date_min"] = date(today.year, today.month, 1).isoformat()
        f["date_max"] = today.isoformat()
        return f
    holidays = [
        (r"雙\s*11|光棍節", 11, 11),
        (r"雙\s*12", 12, 12),
        (r"聖誕節|耶誕節", 12, 25),
        (r"萬聖節", 10, 31),
        (r"情人節", 2, 14),
        (r"元旦", 1, 1),
    ]
    for pat, hm, hd in holidays:
        mh = re.search(pat, t)
        if mh:
            hy = today.year
            if re.search(r"去年", t):
                hy = today.year - 1
            elif date(hy, hm, hd) > today:
                hy -= 1
            hdate = date(hy, hm, hd)
            tail = t[mh.end():mh.end() + 8]
            if re.search(r"之前|以前|前", tail):
                f["date_max"] = hdate.isoformat()
            else:
                f["date_min"] = hdate.isoformat()
                f["date_max"] = today.isoformat()
            return f
    ms = re.search(r"(今年|去年|前年|\d{4}\s*年)?\s*(春|夏|秋|冬)(?:天|季)?", t)
    if ms and (ms.group(1) or re.search(r"推出|上架|發售|上市|出|新", t)):
        sy = today.year
        if ms.group(1):
            if "去年" in ms.group(1):
                sy = today.year - 1
            elif "前年" in ms.group(1):
                sy = today.year - 2
            elif re.search(r"\d{4}", ms.group(1)):
                sy = int(re.search(r"\d{4}", ms.group(1)).group(0))
        seas = ms.group(2)
        if seas == "春":
            s0, s1 = date(sy, 3, 1), date(sy, 5, 31)
        elif seas == "夏":
            s0, s1 = date(sy, 6, 1), date(sy, 8, 31)
        elif seas == "秋":
            s0, s1 = date(sy, 9, 1), date(sy, 11, 30)
        else:
            if not ms.group(1) and today.month < 3:
                sy -= 1
            feb_end = date(sy + 1, 3, 1) - timedelta(days=1)
            s0, s1 = date(sy, 12, 1), feb_end
        if s0 > today and not ms.group(1):
            s0 = date(s0.year - 1, s0.month, s0.day)
            s1 = date(s1.year - 1, s1.month, s1.day)
        f["date_min"] = s0.isoformat()
        f["date_max"] = min(s1, today).isoformat()
        return f
    mym = re.search(r"(?:(今年|去年|前年|\d{4})\s*年?)?\s*(1[0-2]|[1-9])\s*月", t)
    if mym and (mym.group(1) or re.search(r"出|推出|上架|發售|上市|新|之後|以後|後|以來|之前|以前|前", t)):
        yy = today.year
        if mym.group(1):
            if "去年" in mym.group(1):
                yy = today.year - 1
            elif "前年" in mym.group(1):
                yy = today.year - 2
            elif mym.group(1).isdigit():
                yy = int(mym.group(1))
        mm = int(mym.group(2))
        if not mym.group(1) and date(yy, mm, 1) > today:
            yy -= 1
        tail = t[mym.end():mym.end() + 8]
        first_m = date(yy, mm, 1)
        last_m = _shift_months(first_m, 1) - timedelta(days=1)
        if re.search(r"之後|以後|後|以來", tail):
            f["date_min"] = first_m.isoformat()
            f["date_max"] = today.isoformat()
        elif re.search(r"之前|以前|前", tail):
            f["date_max"] = last_m.isoformat()
        else:
            f["date_min"] = first_m.isoformat()
            f["date_max"] = min(last_m, today).isoformat()
        return f
    if re.search(r"(最近|近)\s*(一|1)\s*年", t):
        f["date_min"] = (today - timedelta(days=365)).isoformat()
        f["date_max"] = today.isoformat()
        return f
    if re.search(r"(最近|近)\s*(兩|2)\s*年", t):
        f["date_min"] = (today - timedelta(days=730)).isoformat()
        f["date_max"] = today.isoformat()
        return f
    if re.search(r"今年(?:上架|出|發行|推出|發售|上市|的新)", t) or (
            re.search(r"今年", t) and not re.search(r"去年|前年|明年|特賣|打折|特價|史低|紀錄", t)):
        f["date_min"] = date(today.year, 1, 1).isoformat()
        f["date_max"] = today.isoformat()
        return f
    return f


def cnum(x: str) -> int | None:
    """阿拉伯數字或「十」「十二」「二十」「三」轉成整數。"""
    if x.isdigit():
        return int(x)
    if "十" in x:
        a, _, b = x.partition("十")
        return (_CNUM.get(a, 1) if a else 1) * 10 + (_CNUM.get(b, 0) if b else 0)
    return _CNUM.get(x)


SESSION = re.compile(r"一次(只)?(能|可以)?(玩)?.{0,4}(分鐘|小時)|下班(後)?(只有|大概|剩)?.{0,4}(小時|分鐘)|零碎時間|每次(只)?(能|有|玩)?.{0,4}(分鐘|小時)|十幾分鐘|半小時|通勤")


def session_only(t: str) -> bool:
    """講單次遊玩時間、沒講整款要破完：不該用通關時數篩或由短排到長。"""
    return bool(SESSION.search(t or "")) and not re.search(r"破完|破關|通關|全破|玩完一輪", t or "")


LIST_SORT = [(r"通關|破關|玩多久|時間最短|最短", "hltb"), (r"最便宜|價格最低|最低價", "price"), (r"好評率最高|評價最好|最好評", "pct"),
             (r"折扣最(多|大)|打最多折", "discount"), (r"最多人|人數最多|最熱門", "players"), (r"評論最多", "reviews"), (r"最新", "newest")]


def list_hint(text: str) -> dict:
    """「這幾款裡面哪一款最 X」→ sort 與 k=1。"""
    out = {}
    for pat, so in LIST_SORT:
        if re.search(pat, text):
            out["sort"] = so
            break
    if out and re.search(r"哪一款|哪款|哪個|哪一個", text):
        out["k"] = 1
    return out


def followup_rule(text: str, focus: list) -> dict | None:
    """沒有提到遊戲名稱的短追問（「要玩多久」「有中文嗎」），直接套用在剛剛談的遊戲上。"""
    if not focus or SEARCHY.search(text) or SIMILAR.search(text):
        return None
    t = text.lower()
    fields = []
    for pat, fs in FACT_WORDS:
        if re.search(pat, t):
            fields += [f for f in fs if f not in fields]
    # 問特賣時機是事實題（只陳述價格紀錄與特賣日期），句子長一點、帶「該買」也照樣直接查
    timing = "timing" in fields and len(text) <= 40
    if not timing and (len(text) > 16 or ADVICE.search(text) or REFINE.search(text)):
        return None
    if not fields:
        return None
    return {"intent": "facts", "games": [], "fields": fields, "_rule": True, "_focus": True}


_SIM_FILLER = re.compile(
    r"請問|幫我|麻煩|可以|能不能|想找|想玩|推薦|推|給我|列出|找|有沒有|有哪些|幾款|一些|一點|其他|別的|"
    r"類似|相似|同類|像|跟|和|與|一樣|那樣|這種|那種|這類|那類|風格|的|遊戲|作品|嗎|呢|呀|啊|吧|like"
)
_SIM_COUNT = re.compile(r"(\d{1,2}|[一二兩三四五六七八九]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*(?:款|個|部)")


def rules(text: str, hits: list) -> dict | None:
    """只處理很確定的情況：純相似問句，或一款（或兩款以上）已辨識的遊戲＋事實關鍵字，而且沒有搜尋或建議的語氣。"""
    t = text.lower()
    if not hits or REFINE.search(text):
        return None
    from .link import norm
    rest = norm(text)
    for h in hits:
        rest = rest.replace(h["alias"], "", 1)
    # 無附加條件的純相似問句：直接產出乾淨的 similar 計畫，不走模型，也不受舊快取的標籤影響
    if SIMILAR.search(text) and not ADVICE.search(text) and not quick_filters(text) and not neg_tags(text):
        rem, k = rest, None
        mc = _SIM_COUNT.search(rem)
        if mc:
            num = int(mc.group(1)) if mc.group(1).isdigit() else cnum(mc.group(1))
            if num and 1 <= num <= 20:
                k = num
            rem = rem[:mc.start()] + rem[mc.end():]
        if not _SIM_FILLER.sub("", rem).strip(" ?？!！。，,"):
            aliases = [h["alias"] for h in hits]
            out = {"intent": "similar", "anchor": aliases, "games": aliases, "filters": {}, "_rule": True}
            if k is not None:
                out["k"] = k
            return out
    if SIMILAR.search(text) or SEARCHY.search(text):
        return None
    # 只打一個遊戲名稱（「鬼泣5」「《只狼》？」）：直接給這款的基本資料，不必問模型（模型在這裡判斷不穩）
    if len(hits) == 1 and len(re.sub(r"[嗎呢呀啊吧?？!！]", "", rest)) == 0:
        return {"intent": "facts", "games": [hits[0]["alias"]], "fields": ["price", "reviews", "hltb", "langs", "deck", "tags", "desc"], "_rule": True}
    fields = []
    for pat, fs in FACT_WORDS:
        if re.search(pat, t):
            fields += [f for f in fs if f not in fields]
    if ADVICE.search(text) and not ("timing" in fields and len(hits) == 1):
        return {"intent": "compare" if len(hits) > 1 else "advice", "games": [h["alias"] for h in hits],
                "fields": fields or ["price", "low", "hltb", "reviews", "aspects", "tags", "desc"], "_rule": True}
    if not fields:
        return None
    return {"intent": "facts" if len(hits) == 1 else "compare", "games": [h["alias"] for h in hits], "fields": fields, "_rule": True}


# ---------- 「我的口味」：查看與編輯（品味維度，gpa/taste.py） ----------
TASTE_ASK = re.compile(r"(我的|我)(遊戲)?(口味|品味)|我(比較)?(喜歡|偏好|愛玩)(什麼|哪)(一)?(類|種|型)|分析我的(遊戲庫|收藏|口味)")
TASTE_RESET = re.compile(r"(重設|恢復|清除|還原)(我的)?(口味|品味|設定)")
T_HARD = re.compile(r"不要|別再?推|拿掉|移除|去掉|不想要|排除|不喜歡")
T_SOFT = re.compile(r"少推|少一點|少一些|少點|降低")
T_BOOST = re.compile(r"多推|多一點|多一些|多點|加強|更多")
_CN = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5}
_STOP = {"遊戲", "玩家", "愛好", "好者", "硬核", "獨立"}


POS_REQ = re.compile(r"(?<!不)(?<!不想)要[^推再]{0,8}(的|一點|一些)|想玩|想找|找[^到]{0,8}的")
_ORD = re.compile(r"第\s*(\d{1,2}|[二三]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*(個|項|種|類|款)?")
_CN.update({"六": 6, "七": 7, "八": 8, "九": 9})


def _ords(text: str) -> list[int]:
    out: list[int] = []
    for x, _ in _ORD.findall(text):
        n = cnum(x)
        if n and n > 0:
            out.append(n)
    return out


def _name_ref(text: str, labels: dict | None) -> tuple[int | None, str | None]:
    """用名稱點名口味：先比玩家看到的標籤（整個標籤出現在句子裡），再比維度的全域名稱（至少兩個雙字相同）。"""
    best, bt, bs = None, None, 0
    for d, lab in (labels or {}).items():
        for t in str(lab).split("、"):
            if len(t) >= 2 and t in text and len(t) > bs:
                best, bt, bs = d, t, len(t)
    if best is not None:
        return best, bt
    from . import taste
    D = taste.dims()
    if not D:
        return None, None
    for x in D["names"]:
        if not x["ok"] or not x["name"]:
            continue
        nm = x["name"]
        sc = sum(b in text for b in {nm[i:i + 2] for i in range(len(nm) - 1)} - _STOP)
        if sc >= 2 and sc > bs:
            best, bs = x["dim"], sc
    return best, None


def taste_rule(text: str, shown: list, last_plan: dict | None, labels: dict | None = None) -> dict | None:
    """「我的口味是什麼」→ 列出口味；「不要再推第 2 個」「多推類魂」「重設口味」→ 編輯。

    - 剛列出口味（或剛編輯過）時，「第 N 個」指口味；剛列出遊戲庫推薦時，「不要再推第 N 個」指清單第 N 款。
    - 編號超出範圍、或對不到是哪一類，回傳 range／unknown，由回覆說清楚，不默默改走別的功能。
    - 句子同時提出新條件（「不要高難度的，要輕鬆一點的」）是找遊戲，不是編輯口味。
    """
    base = {"intent": "library", "lib": "taste", "_rule": True}
    if TASTE_RESET.search(text):
        return {**base, "taste_edit": {"op": "reset"}}
    lp = last_plan or {}
    on_taste = lp.get("lib") == "taste"
    after_rec = lp.get("intent") == "library" and lp.get("lib") == "recommend"
    op = "mute" if T_HARD.search(text) else "soft" if T_SOFT.search(text) else "boost" if T_BOOST.search(text) else None
    words = re.search(r"口味|品味|這類|那類|這種|那種", text)
    if op and POS_REQ.search(text) and not _ords(text):
        return None
    if op and (on_taste or after_rec or words):
        ns = _ords(text)
        item = re.search(r"第\s*[\d一二兩三四五六七八九十]+\s*款|清單|這一款|那一款", text) and not re.search(r"口味|品味", text)
        if ns and (item or (after_rec and not on_taste and not words)):
            if op == "boost":            # 「多推第 3 個」＝找像清單第 3 款的，交給原本的相似推薦
                return None
            return {**base, "taste_edit": {"op": "block", "n": ns}}
        if ns:
            if not shown or max(ns) > len(shown):
                return {**base, "taste_edit": {"op": "range", "n": ns, "have": len(shown)}}
            return {**base, "taste_edit": {"op": op, "dims": [shown[n - 1] for n in ns]}}
        d, tag = _name_ref(text, labels)
        if d is not None:
            return {**base, "taste_edit": {"op": op, "dims": [d], "tag": tag}}
        if on_taste or words:
            return {**base, "taste_edit": {"op": "unknown"}}
    if TASTE_ASK.search(text) and not op:
        return base
    return None


# 「不要像素風」「不要網遊」「別推恐怖的」：否定詞後面接的風格、類型 → 要排除的 Steam 標籤
NEG_STYLE = [
    (r"像素", ["Pixel Graphics"]), (r"恐怖|嚇人|驚悚", ["Horror", "Psychological Horror", "Survival Horror", "Jump Scare"]),
    (r"網遊|MMO|大型多人", ["Massively Multiplayer", "MMORPG"]), (r"PvP|對戰|競技|吃雞|大逃殺", ["PvP", "Competitive", "Battle Royale"]),
    (r"射擊|FPS|槍戰", ["FPS", "Shooter"]), (r"動漫|二次元|日系畫風", ["Anime"]), (r"開放世界", ["Open World"]),
    (r"生存", ["Survival"]), (r"刷子|刷寶|刷裝", ["Looter Shooter", "Loot", "Grinding"]), (r"卡牌", ["Card Game", "Deckbuilding"]),
    (r"肉鴿|roguelike|roguelite", ["Roguelike", "Roguelite"]), (r"血腥|獵奇", ["Gore"]), (r"色情|成人|紳士", ["Sexual Content", "NSFW", "Nudity"]),
    (r"免費|F2P|課金|抽卡", ["Free to Play", "Gacha"]), (r"類魂|魂系|魂類", ["Souls-like"]), (r"高難度|太難|很難", ["Difficult"]),
    (r"3D", ["3D"]), (r"2D", ["2D"]), (r"文字|視覺小說", ["Visual Novel"]), (r"VR", ["VR"]),
]
_NEG = re.compile(r"(不要|別再?|排除|不想要|不想玩|拿掉|去掉|不喜歡|討厭|不能有|不含)([^，。；,;！!？?]{0,14})")


def neg_tags(text: str) -> list[str]:
    out: list[str] = []
    for m in _NEG.finditer(text or ""):
        seg = m.group(2)
        for rx, tags in NEG_STYLE:
            if re.search(rx, seg, re.I):
                out += tags
    return list(dict.fromkeys(out))


_BOOST_EXTRA = [
    (r"線上合作|連線合作", ["Online Co-Op", "Co-op"]),
    (r"合作|一起玩|同樂", ["Co-op"]),
    (r"劇情|故事", ["Story Rich"]),
    (r"單人", ["Singleplayer"]),
    (r"多人", ["Multiplayer"]),
    (r"沙盒|建造|蓋房", ["Sandbox", "Building"]),
    (r"策略|戰略", ["Strategy"]),
    (r"解謎|益智", ["Puzzle"]),
    (r"休閒|輕鬆|治癒|療癒", ["Casual", "Relaxing"]),
    (r"動作", ["Action"]),
    (r"角色扮演|RPG", ["RPG"]),
]
_BOOST = re.compile(r"(最好有?|偏向|偏好|提升權重|加權|優先|希望有?|盡量有?)([^，。；,;！!？?]{0,14})")


def boost_tags(text: str) -> list[str]:
    """「最好有合作」「偏向像素風」→ 提升權重的 Steam 標籤（不當硬條件排除）。"""
    out: list[str] = []
    for m in _BOOST.finditer(text or ""):
        seg = m.group(2)
        if re.search(r"^(?:不要|別|不含|沒有|不想要)", seg):
            continue
        for rx, tags in NEG_STYLE + _BOOST_EXTRA:
            if re.search(rx, seg, re.I):
                out += tags
    return list(dict.fromkeys(out))
