"""回答：資料型的題目用範本直接組字，不呼叫模型；需要建議的題目才請 LLM 依資料寫一段話。"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

_TZ = json.loads((Path(__file__).with_name("tag_zh.json")).read_text(encoding="utf-8"))
_TZ.update({"Anime": "動漫風格", "Roguelike": "Roguelike", "Roguelite": "Roguelite", "Souls-like": "類魂", "Metroidvania": "銀河惡魔城",
            "Co-op": "合作", "Online Co-Op": "線上合作", "Local Co-Op": "本機合作", "Puzzle": "解謎", "Platformer": "平台跳躍",
            "Farming Sim": "農場模擬", "Hack and Slash": "砍殺", "Character Action Game": "角色動作"})
DECK = {"verified": "Deck 認證", "playable": "Deck 可玩", "unsupported": "Deck 不支援", "unknown": "Deck 未測"}
ASPECT = {"bugs": "錯誤", "content": "內容量", "difficulty": "難度", "grind": "重複刷", "monetization": "付費設計", "online": "連線",
          "performance": "效能", "story": "劇情", "translation": "翻譯"}


def tz(t: str) -> str:
    return _TZ.get(t, t)


_ED = re.compile(r"\s*[-–—:：]?\s*(The\s+)?(GOTY|Game of the Year|Definitive|Complete|Deluxe|Ultimate|Enhanced|Anniversary|Director'?s Cut)\s*(Edition)?\s*$", re.I)


# 常見簡體專用字（繁體不使用），用於偵測遊戲名稱是否為簡體中文
_SIMP_ONLY = re.compile(
    r"[们这个为说来对时会过还发现么让该给问题戏剧体验难点觉开头运气实际应经结吗"
    r"传记录战争龙剑风云国无尽异侦终极双陆岛门间关东车马鸟鱼兽灵圣恶师团"
    r"队号线路机器电脑书画图声乐歌语言词诗爱恋边缘纪历岁节万亿两与专业严"
    r"临丽举义乌乔习乡买乱亏亚产亲仅从仓仪价众优伟伪伤侠侧债储儿兑党兰兴"
    r"养写军农冻净凤凭凯击划刘则刚创删剂劝办务动励劳势勋区医华协单卖卫厂"
    r"厅厉压厌厨县参变叶叹吓吨听启员响哑嘱园围圆场坏块坚坛报执扩扫扬护拟"
    r"拥择挡挤挥损换据摄摆摊敌数断旧旷显晓暂术杀杂权条杨杰构枪标树样档桥"
    r"检楼欢欧残毕汇汉汤沟泽洁浅测济浑浓涂涛涡润涨渐渔渗湾湿溃灭灯灾灿炉"
    r"炼烂热烧营爷尔墙状犹独狭狮狱猎猫献玛环电畅疯症痴监盖盘瞩矿码砖确碍"
    r"礼视禅祸离种积称稳穷窃竞笔筑简范荡荣药获萧萨蓝虚虫虽虾蚀蚁蛮补装袭"
    r"见观规览触计订认讨议讲许论设访证评识诉译试详误请诸读课谁调谈谋谜谢"
    r"谨贝负财责贤败货质贪贫购贯贱贴贵费贺贼资赋赏赔赖赚赛赞赠赢赶跃践踪"
    r"轨轩转轮软轰轻载较辅辆辈辉辑输辞辩达违连迟迹选逊递逻遗遥邮邻酿释钟"
    r"钢钱钻铁铃铜铭银铸铺链销锁锋错锦键镇镜长闪闭闯闲闷闹闻阁阅阳阴阵阶"
    r"陈陨险随隐隶雾韩韵页顶项顺须顽顾顿颁颂预领颇颈频颗颜额颠颤飘飞饥饭"
    r"饮饰饱饼饿馆驭驯驰驱驳驴驶驻驼驾骂骄骆骇骑骗骚骤郁鲸鸡鸣鸦鸭鸿鹅鹏"
    r"鹤鹰麦黄齐齿龄龟]"
)


def has_simp(s: str) -> bool:
    return bool(s and _SIMP_ONLY.search(s))


def clean(s: str) -> str:
    s = (s or "").replace("™", "").replace("®", "").replace("©", "").strip()
    return _ED.sub("", s).strip()


def name(g) -> str:
    zh, en = clean(g.name_zh), clean(g.name_en)
    if zh and has_simp(zh) and en and not has_simp(en):
        zh = ""
    if zh and en and zh.lower() != en.lower() and en.lower() not in zh.lower():
        return f"{zh}（{en}）"
    return zh or en


def money(x) -> str:
    return "—" if x is None else ("免費" if x == 0 else f"NT${x:,.0f}")


def price_s(g) -> str:
    if g.is_free:
        return "免費"
    if g.price is None:
        return "價格未知"
    s = "現價 " + money(g.price)
    if g.discount > 0:
        s += f"（-{g.discount}%，原價 {money(g.price_initial)}）"
    return s


def num(n) -> str:
    return f"{n / 10000:.1f} 萬" if n >= 10000 else f"{n:,}"


def reviews_s(g) -> str:
    if g.pct is None or not g.reviews:
        return "評論不足"
    return f"好評 {g.pct:.0f}%（{num(g.reviews)} 則）"


def hours_s(g) -> str:
    from .tools import hours
    h, src = hours(g)
    if h is None:
        return ""
    return f"{'主線' if src.startswith('IGDB') else '評論者中位數'}約 {h:g} 小時"


def coop_s(g) -> str:
    m = g.modes
    parts = []
    if "online_coop" in m:
        parts.append("線上合作")
    if {"local_coop", "split_screen"} & m:
        parts.append("本機合作")
    if not parts and ({"coop", "lan_coop"} & m):
        parts.append("合作")
    if {"pvp", "online_pvp"} & m:
        parts.append("對戰")
    s = "、".join(parts) or ("單人" if "single" in m else "")
    if g.coop_max:
        s += f"（最多 {g.coop_max} 人）"
    return s


def lang_s(g) -> str:
    if g.zh_ui:
        return "繁中" + ("、中文語音" if g.zh_audio else "")
    if g.sc_ui:
        return "僅支援簡體中文"
    return "無中文"


def low_s(g) -> str:
    if g.low is None:
        return "沒有史低紀錄"
    when = time.strftime("%Y-%m-%d", time.localtime(g.low_at)) if g.low_at else "日期不明"
    gap = ""
    if g.price and g.low and g.price > g.low:
        gap = f"，現價高出 {g.price / g.low * 100 - 100:.0f}%"
    elif g.price and g.low and g.price <= g.low:
        gap = "，現在就是史低"
    return f"史低 {money(g.low)}（最近一次 {when}{'，-' + str(g.low_cut) + '%' if g.low_cut else ''}{gap}）"


FIELD_FN = {
    "price": price_s, "low": low_s, "reviews": reviews_s, "hltb": hours_s, "deck": lambda g: DECK.get(g.deck, g.deck),
    "langs": lang_s, "coop": coop_s, "modes": coop_s,
    "players": lambda g: f"最近同時在線 {g.players:,} 人" if g.players else "",
    "release": lambda g: (f"尚未發行（預計 {g.release_date}）" if g.coming_soon else f"已發行（{g.release_date}）") if g.release_date else ("尚未發行" if g.coming_soon else ""),
    "dev": lambda g: f"開發 {g.developer}／發行 {g.publisher}",
    "tags": lambda g: "標籤：" + "、".join(tz(t) for t in g.tags[:6]),
    "platform": lambda g: "平台：" + "、".join(p for p, ok in (("Windows", g.win), ("Mac", g.mac), ("Linux", g.linux)) if ok),
}
LIST_FIELDS = ["price", "reviews", "hltb", "langs", "deck"]


def card(g, fields=None) -> dict:
    """給前端的卡片資料（數字一律來自資料庫）。"""
    from .tools import hours
    h, src = hours(g)
    return {"appid": g.appid, "name": name(g), "price": g.price, "price_initial": g.price_initial, "discount": g.discount,
            "free": g.is_free, "pct": g.pct, "reviews": g.reviews, "hours": h, "hours_src": src, "deck": g.deck,
            "zh": g.zh_ui, "low": g.low, "coop": coop_s(g), "tags": [tz(t) for t in g.tags[:5]],
            "image": f"https://cdn.cloudflare.steamstatic.com/steam/apps/{g.appid}/header.jpg",
            "url": f"https://store.steampowered.com/app/{g.appid}/"}


def line(i, g, fields) -> str:
    fs = [f for f in (fields or LIST_FIELDS) if f in FIELD_FN]
    for f in LIST_FIELDS[:2]:
        if f not in fs:
            fs.insert(0, f)
    seen, parts = set(), []
    for f in fs:
        fn = FIELD_FN[f]
        if fn in seen:
            continue
        seen.add(fn)
        s = fn(g)
        if s:
            parts.append(s)
    return f"{i}. **{name(g)}**｜" + "｜".join(parts)


def date_range_s(f: dict) -> str:
    d0, d1 = f.get("date_min"), f.get("date_max")
    if not d0 and not d1:
        return ""
    def _fmt(s: str, show_year: bool) -> str:
        parts = str(s).split("-")
        if len(parts) != 3:
            return str(s)
        return f"{parts[0]}/{parts[1]}/{parts[2]}" if show_year else f"{parts[1]}/{parts[2]}"
    if d0 and d1:
        from .nlu import today_tw
        cur_y = str(today_tw().year)
        show_y = str(d0)[:4] != str(d1)[:4] or str(d0)[:4] != cur_y
        return _fmt(d0, show_y) if d0 == d1 else f"{_fmt(d0, show_y)}～{_fmt(d1, show_y)}"
    if d0:
        return f"{_fmt(d0, True)} 之後"
    return f"{_fmt(d1, True)} 之前"


def _filter_items(f: dict, plan: dict, *, group_neg: bool = False, include_scope: bool = False) -> list[str]:
    c: list[str] = []
    if include_scope:
        if plan.get("_only_wish"):
            c.append("個人願望清單")
        elif plan.get("_only_owned"):
            c.append("個人遊戲庫")
    if "price_max" in f:
        c.append(f"現價 {money(f['price_max'])} 以下")
    if "price_min" in f:
        c.append(f"現價 {money(f['price_min'])} 以上")
    if "orig_min" in f:
        c.append(f"原價 {money(f['orig_min'])} 以上")
    if "orig_max" in f:
        c.append(f"原價 {money(f['orig_max'])} 以下")
    if f.get("free") is True:
        c.append("免費")
    if f.get("free") is False:
        c.append("不含免費")
    if "discount_min" in f:
        c.append(f"折扣 {f['discount_min']:g}% 以上")
    if f.get("on_sale"):
        c.append("正在打折")
    if "pct_min" in f:
        c.append(f"好評 {f['pct_min']:g}% 以上")
    if "reviews_min" in f:
        c.append(f"評論 {f['reviews_min']:,.0f} 則以上")
    if "reviews_max" in f:
        c.append(f"評論 {f['reviews_max']:,.0f} 則以下")
    if f.get("zh"):
        c.append("繁中介面")
    if f.get("zh_audio"):
        c.append("中文語音")
    if f.get("deck"):
        if f["deck"] in ("verified", "playable"):
            c.append("支援 Steam Deck")
        else:
            c.append(DECK.get(f["deck"], f["deck"]))
    if f.get("controller"):
        c.append("支援手把")
    if f.get("players_min", 0) and f["players_min"] > 1:
        c.append(f"{f['players_min']:g} 人以上")
    for k, s in (("online_coop", "線上合作"), ("local_coop", "本機合作"), ("coop", "合作"), ("pvp", "對戰"), ("single", "單人"),
                 ("mmo", "MMO"), ("split_screen", "分割畫面"), ("mac", "Mac"), ("linux", "Linux"), ("vr", "VR")):
        if f.get(k):
            c.append(s)
    if "hltb_max" in f:
        c.append(f"通關 {f['hltb_max']:g} 小時內")
    if "hltb_min" in f:
        c.append(f"通關 {f['hltb_min']:g} 小時以上")
    if "date_min" in f or "date_max" in f:
        c.append(f"{date_range_s(f)} 上架")
    elif "year_min" in f or "year_max" in f:
        c.append(f"{f.get('year_min', '')}–{f.get('year_max', '')} 年發行".replace("–", "") if f.get("year_min") == f.get("year_max") else f"{f.get('year_min', '')}–{f.get('year_max', '')} 年")
    if "near_low_pct" in f:
        c.append(f"距史低 {f['near_low_pct']:g}% 內")
    if f.get("gpu_max"):
        c.append(f"最低配備顯卡 {f['gpu_max']:,.0f} 分以下")
    if f.get("exclude_early_access"):
        c.append("不含搶先體驗" if group_neg else "排除搶先體驗")
    for t in plan.get("tags_all") or []:
        c.append(tz(t))
    if plan.get("tags_any"):
        c.append("／".join(tz(t) for t in plan["tags_any"][:4]))
    neg_tags = list(dict.fromkeys(tz(t) for t in (plan.get("tags_none") or [])))
    if neg_tags:
        if group_neg:
            c.append(f"不含{'、'.join(neg_tags)}標籤")
        else:
            for nt in neg_tags:
                c.append("排除" + nt)
    if include_scope and plan.get("easier") and "Difficult" not in (plan.get("tags_none") or []):
        c.append("較好上手")
    return c


def chips(f: dict, plan: dict) -> list[str]:
    return _filter_items(f or {}, plan or {}, group_neg=False, include_scope=False)


def filter_labels(f: dict, plan: dict, *, extra: list[str] | None = None) -> list[str]:
    items = [x for x in (extra or []) if x] + _filter_items(f or {}, plan or {}, group_neg=True, include_scope=True)
    return list(dict.fromkeys(items))


def search_lead(total: int, f: dict | None = None, plan: dict | None = None, *, extra: list[str] | None = None) -> str:
    """統一的清單導語格式：列出已套用的篩選條件與符合條件的總款數；無條件時省略前綴。"""
    labels = filter_labels(f or {}, plan or {}, extra=extra)
    if labels:
        return f"已套用篩選條件：{'、'.join(labels)}；符合條件的共 {total:,} 款。"
    return f"符合條件的共 {total:,} 款。"


SORT_ZH = {"best": "口碑", "reviews": "評論數", "pct": "好評率", "price": "價格由低到高", "discount": "折扣", "newest": "發行日期", "hltb": "通關時數由短到長",
           "players": "在線人數", "low_gap": "離史低遠近", "relevance": "相關度"}

HELP = ("本系統提供以下查詢與推薦功能：\n"
        "- **找遊戲**：例如「500 元以內、繁中、4 人線上合作的恐怖遊戲」\n"
        "- **找相似的**：例如「像隻狼的動作遊戲，要有中文」\n"
        "- **查資料**：價格、史低、折扣紀錄、預估通關時數、中文支援、Steam Deck、系統需求、同時在線人數、玩家評價\n"
        "- **比較與建議**：例如「Hades 跟 Hollow Knight 先玩哪款」\n"
        "- **追問**：例如「只要線上合作的」「這幾款哪款最短」")
OOS = "此項目超出系統服務範圍，無法協助操作。系統可提供遊戲資料查詢、遊戲推薦與作品比較。"
OOS_REFUND = "依 Steam 官方退款政策，購買後 14 天內且遊玩時數未滿 2 小時，可至 help.steampowered.com 申請退款。"
