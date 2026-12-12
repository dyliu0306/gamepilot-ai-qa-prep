"""遊戲詳細頁、首頁貨架與遊戲卡補充欄位（2026-11-09 前端改版）。

這裡的值都是畫面要直接顯示的中文標籤或數字，前端不再自己對照內部代碼：
- 標籤用 Steam 官方的繁中名稱（gp/data/tag_zh.json，取自 IStoreService/GetTagList?language=tchinese）。
- 評價等級依 Steam 的分界從好評率與評論數算出，不讀 review_summary.label（英文和中文混存）。
- 商店說明的 HTML 在這裡消毒：只留排版標籤，圖片和影片只接受 Steam 的網域。
"""
from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np

from gp.data import appdetails
from gp.search import index as gindex

_TAG_FILE = Path(__file__).resolve().parents[1] / "data" / "tag_zh.json"
TAG_ZH: dict[str, str] = {**json.loads(_TAG_FILE.read_text(encoding="utf-8")), "Dystopian": "反烏托邦", "Parody": "惡搞"}
# 標籤的別名（舊譯名、英文縮寫、玩家俗稱），篩選面板的標籤搜尋會一起比對
TAG_ALIAS: dict[str, list[str]] = json.loads((_TAG_FILE.parent / "tag_alias.json").read_text(encoding="utf-8"))

# 卡片只放三個標籤，所以跳過幾乎每款遊戲都有、看了也分不出差別的標籤
GENERIC_TAGS = {"Singleplayer", "Multiplayer", "Indie", "2D", "3D", "Great Soundtrack", "Atmospheric", "Colorful",
                "Funny", "Family Friendly", "Early Access", "Free to Play", "Controller", "Cute", "Beautiful",
                "Classic", "Masterpiece", "Addictive", "Replay Value", "Fantasy", "Action", "Adventure", "Casual"}

LANG_ZH = {"tchinese": "繁體中文", "schinese": "簡體中文", "english": "英文", "japanese": "日文", "koreana": "韓文",
           "french": "法文", "german": "德文", "spanish": "西班牙文（西班牙）", "latam": "西班牙文（拉丁美洲）",
           "italian": "義大利文", "russian": "俄文", "portuguese": "葡萄牙文（葡萄牙）", "brazilian": "葡萄牙文（巴西）",
           "polish": "波蘭文", "turkish": "土耳其文", "thai": "泰文", "vietnamese": "越南文", "ukrainian": "烏克蘭文",
           "czech": "捷克文", "dutch": "荷蘭文", "swedish": "瑞典文", "danish": "丹麥文", "finnish": "芬蘭文",
           "norwegian": "挪威文", "hungarian": "匈牙利文", "romanian": "羅馬尼亞文", "greek": "希臘文",
           "bulgarian": "保加利亞文", "arabic": "阿拉伯文", "indonesian": "印尼文"}
LANG_ORDER = ["tchinese", "schinese", "english", "japanese", "koreana"]

MODE_ZH = {"single": "單人", "multiplayer": "多人", "coop": "合作", "pvp": "玩家對戰", "online_coop": "線上合作",
           "online_pvp": "線上對戰", "local_coop": "本機合作", "local_pvp": "本機對戰", "split_screen": "分割畫面",
           "lan_coop": "區域網路合作", "lan_pvp": "區域網路對戰", "mmo": "大型多人線上", "cross_platform": "跨平台連線",
           "remote_play_together": "遠端同樂"}
DECK_ZH = {"verified": "Steam Deck 已驗證", "playable": "Steam Deck 可遊玩", "unsupported": "Steam Deck 不支援",
           "unknown": "Steam Deck 尚未測試"}
CONTROLLER_ZH = {"full": "完整手把支援", "partial": "部分手把支援"}
DESCRIPTOR_ZH = {1: "部分裸露或性內容", 2: "頻繁暴力或血腥", 3: "成人性內容", 4: "頻繁裸露或性內容", 5: "一般成人內容"}
ASPECT_ZH = {"performance": "效能", "bugs": "Bug", "grind": "重複刷關", "story": "劇情", "difficulty": "難度",
             "monetization": "付費設計", "translation": "翻譯", "content": "內容量", "online": "連線"}
REQ_KEYS = {"作業系統": "os", "處理器": "cpu", "記憶體": "ram", "顯示卡": "gpu", "儲存空間": "storage",
            "DirectX": "directx", "音效卡": "sound", "備註": "note", "網路": "network", "VR 支援": "vr"}

STEAM_HOSTS = {"shared.akamai.steamstatic.com", "shared.fastly.steamstatic.com", "cdn.akamai.steamstatic.com",
               "cdn.fastly.steamstatic.com", "video.akamai.steamstatic.com", "video.fastly.steamstatic.com",
               "store.akamai.steamstatic.com", "steamcdn-a.akamaihd.net", "clan.akamai.steamstatic.com",
               "cdn.cloudflare.steamstatic.com"}
LINK_HOSTS = {"store.steampowered.com", "steamcommunity.com"}


def tag_zh(tag: str) -> str:
    return TAG_ZH.get(tag, tag)


def review_label(pct: Optional[float], total: Optional[int]) -> Optional[dict[str, str]]:
    """評價等級，門檻 94、88、70、50、30（不是 Steam 原本的 95、80、70、40、20）。評論不到 10 篇時不給等級。tone 是 pos、mixed、neg。"""
    if pct is None or pct != pct or not total or total < 10:
        return None
    if pct >= 94 and total >= 500:
        return {"label": "壓倒性好評", "tone": "pos"}
    if pct >= 88:
        return {"label": "極度好評" if total >= 50 else "好評", "tone": "pos"}
    if pct >= 70:
        return {"label": "大多好評", "tone": "pos"}
    if pct >= 50:
        return {"label": "褒貶不一", "tone": "mixed"}
    if pct >= 30:
        return {"label": "大多負評", "tone": "neg"}
    if total >= 500:
        return {"label": "壓倒性負評", "tone": "neg"}
    return {"label": "極度負評" if total >= 50 else "負評", "tone": "neg"}


def art(appid: int) -> dict[str, str]:
    """Steam 新圖庫的固定路徑。冷門或很新的遊戲改用雜湊路徑，這些網址會 404，前端要退回 header。"""
    base = f"https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{appid}"
    return {"hero": f"{base}/library_hero.jpg", "portrait": f"{base}/library_600x900.jpg",
            "capsule": f"{base}/capsule_616x353.jpg", "logo": f"{base}/logo.png"}


# ---------------------------------------------------------------- HTML 消毒

ALLOWED = {"p", "br", "strong", "b", "i", "u", "em", "h1", "h2", "h3", "ul", "ol", "li", "img", "video", "source",
           "blockquote", "a", "table", "tr", "th", "td", "tbody", "thead", "span", "div"}
VOID = {"br", "img", "source"}
ATTRS = {"img": {"src", "alt"}, "video": {"poster", "autoplay", "muted", "loop", "playsinline"},
         "source": {"src", "type"}, "a": {"href"}}


def _ok_url(u: str, hosts: set[str]) -> bool:
    try:
        p = urlparse(u.strip())
    except ValueError:
        return False
    if p.scheme != "https":
        return False
    return p.hostname in hosts


class _Clean(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[str] = []
        self.skip = 0   # script、style 裡的文字整段丟掉

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag in ("script", "style", "iframe", "object"):
            self.skip += 1
            return
        if tag not in ALLOWED:
            return
        kept: list[str] = []
        for k, v in attrs:
            if k not in ATTRS.get(tag, set()):
                continue
            if k in ("src", "poster"):
                if not v or not _ok_url(v, STEAM_HOSTS):
                    if tag in ("img", "source"):
                        return
                    continue
            if k == "href":
                if not v or not (_ok_url(v, LINK_HOSTS) or _ok_url(v, STEAM_HOSTS)):
                    continue
            kept.append(k if v is None else f'{k}="{html.escape(v, quote=True)}"')
        if tag == "a" and any(x.startswith("href=") for x in kept):
            kept += ['target="_blank"', 'rel="noopener noreferrer"']
        if tag == "img":
            kept.append('loading="lazy"')
        if tag == "video":
            kept += ["muted", "loop", "playsinline", "autoplay"]
            kept = list(dict.fromkeys(kept))
        self.out.append(f"<{tag}{' ' if kept else ''}{' '.join(kept)}>")
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "iframe", "object"):
            self.skip = max(0, self.skip - 1)
            return
        if tag in ALLOWED and tag not in VOID and tag in self.stack:
            while self.stack:
                t = self.stack.pop()
                self.out.append(f"</{t}>")
                if t == tag:
                    break

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.out.append(html.escape(data, quote=False))


def sanitize(raw: str) -> str:
    c = _Clean()
    c.feed(raw or "")
    c.close()
    return "".join(c.out) + "".join(f"</{t}>" for t in reversed(c.stack))


_CJK = re.compile(r"[一-鿿]")
_LAT = re.compile(r"[A-Za-z]")


def text_lang(h: str) -> str:
    txt = re.sub(r"<[^>]+>", "", h or "")
    return "zh" if len(_CJK.findall(txt)) * 2 >= len(_LAT.findall(txt)) / 2.5 else "en"


def requirements(h: str) -> list[dict[str, str]]:
    """商店頁配備需求的 <li><strong>標題:</strong> 內容</li> 拆成一列一列。"""
    rows: list[dict[str, str]] = []
    for li in re.findall(r"<li>(.*?)</li>", h or "", flags=re.S):
        m = re.match(r"\s*<strong>(.*?)</strong>\s*(.*)", li, flags=re.S)
        if not m:
            continue
        label = re.sub(r"<[^>]+>", "", m.group(1)).strip().rstrip(":：").strip()
        value = html.unescape(re.sub(r"<[^>]+>", " ", m.group(2))).strip()
        if label and value:
            rows.append({"key": REQ_KEYS.get(label, "other"), "label": label, "value": re.sub(r"\s+", " ", value)})
    return rows


# ---------------------------------------------------------------- 卡片補充欄位

def _in(ids: list[int]) -> str:
    return ",".join("?" * len(ids))


def players_of(conn, ids: list[int]) -> dict[int, dict[str, Any]]:
    """目前在線（player_history 最新一筆，只有約 800 款有）與 ITAD 的 24 小時高峰、歷史最高。"""
    out: dict[int, dict[str, Any]] = {a: {} for a in ids}
    if not ids:
        return out
    for r in conn.execute(
            f"SELECT p.appid, p.players, p.observed_at FROM player_history p JOIN (SELECT appid, MAX(observed_at) at "
            f"FROM player_history WHERE appid IN ({_in(ids)}) GROUP BY appid) l ON l.appid=p.appid AND l.at=p.observed_at",
            ids):
        out[r["appid"]].update(now=int(r["players"]), now_at=r["observed_at"])
    for r in conn.execute(f"SELECT m.appid, i.players_json FROM itad_map m JOIN itad_info i ON i.uuid=m.uuid "
                          f"WHERE m.appid IN ({_in(ids)})", ids):
        try:
            p = json.loads(r["players_json"] or "{}")
        except ValueError:
            continue
        for k_src, k in (("day", "peak_day"), ("week", "peak_week"), ("peak", "peak_all")):
            if p.get(k_src):
                out[r["appid"]][k] = int(p[k_src])
    return out


def top_tags(conn, ids: list[int], n: int = 3) -> dict[int, list[dict[str, str]]]:
    out: dict[int, list[dict[str, str]]] = {a: [] for a in ids}
    if not ids:
        return out
    for r in conn.execute(f"SELECT appid, tag FROM game_tags WHERE appid IN ({_in(ids)}) AND rank < 15 "
                          f"ORDER BY appid, rank", ids):
        lst = out[r["appid"]]
        if len(lst) < n and r["tag"] not in GENERIC_TAGS:
            lst.append({"tag": r["tag"], "label": tag_zh(r["tag"])})
    return out


def card_extras(conn, ix, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """遊戲卡要顯示、索引裡沒有的欄位：開發商、簡介、前三個中文標籤、Steam 評價等級、在線人數、主線時數。"""
    if not results:
        return results
    ids = [r["appid"] for r in results]
    rows = {r["appid"]: r for r in conn.execute(
        f"SELECT appid, developer, short_desc, release_date FROM games WHERE appid IN ({_in(ids)})", ids)}
    revs = {r["appid"]: r for r in conn.execute(
        f"SELECT appid, pct, total, recent_pct, recent_total FROM review_summary WHERE appid IN ({_in(ids)})", ids)}
    tags = top_tags(conn, ids)
    players = players_of(conn, ids)
    for r in results:
        a = r["appid"]
        row = rows.get(a)
        if row is not None:
            r["developer"] = (row["developer"] or "").split(",")[0].strip() or None
            r["short_desc"] = row["short_desc"]
            r["release_date"] = row["release_date"]
        rv = revs.get(a)
        if rv is not None and rv["pct"] is not None:
            r["review_pct"] = round(float(rv["pct"]), 1)
            r["review_total"] = int(rv["total"] or r.get("review_total") or 0)
        r["review_label"] = review_label(r.get("review_pct"), r.get("review_total"))
        if rv is not None and rv["recent_pct"] is not None and (rv["recent_total"] or 0) >= 10:
            r["review_recent_pct"] = round(float(rv["recent_pct"]), 1)
            r["review_recent_total"] = int(rv["recent_total"])
        r["tags"] = tags.get(a, [])
        r["players"] = players.get(a) or None
        i = ix.pos_of.get(a)
        if i is not None and ix.playtime_main is not None and ix.playtime_main[i] == ix.playtime_main[i]:
            r["playtime_main_h"] = round(float(ix.playtime_main[i]), 1)
        if i is not None:
            r["deck"] = str(ix.deck[i] or "")
            r["zh_interface"] = bool(ix.zh_interface[i])
        r["art"] = art(a)
    return results


def basic_card(ix, appid: int) -> dict[str, Any]:
    """不經過排序結果、直接從索引組出遊戲卡（首頁貨架、相似遊戲、系列作用）。欄位和遊戲庫的卡片相同。"""
    i = ix.pos_of[appid]
    price = None if ix.price[i] != ix.price[i] else float(ix.price[i])
    return {"appid": appid, "name": ix.name[i], "type": str(ix.type[i]), "price_twd": price,
            "is_free": bool(ix.is_free[i]), "discount_pct": int(ix.discount[i] or 0),
            "review_pct": None if ix.pct[i] != ix.pct[i] else round(float(ix.pct[i]), 1),
            "review_total": int(ix.total[i]), "year": int(ix.year[i]) if ix.year[i] >= 0 else None,
            "price_state": [k for k, b in gindex.PRICE_STATES.items() if int(ix.price_bits[i]) & b],
            "low_twd": None if ix.low_twd[i] != ix.low_twd[i] else float(ix.low_twd[i]),
            "header_image": f"https://cdn.akamai.steamstatic.com/steam/apps/{appid}/header.jpg"}


def cards(conn, ix, appids: list[int]) -> list[dict[str, Any]]:
    from gp.api import library as lib
    items = [basic_card(ix, a) for a in appids if a in ix.pos_of]
    return lib.enrich(conn, items)   # enrich 會呼叫 card_extras


# ---------------------------------------------------------------- 首頁貨架

def _quality(ix) -> np.ndarray:
    from gp.search import ranking
    return ranking.quality(ix, np.arange(len(ix.appids)))


_home_cache: dict[str, Any] = {}


def home(conn) -> dict[str, Any]:
    """首頁的貨架五分鐘重算一次；價格每小時才更新，所以不需要每次重算。"""
    import time
    from gp.data import odd_games
    key = "hide" if odd_games.hide_enabled() else "show"
    hit = _home_cache.get(key)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    out = _home(conn)
    _home_cache[key] = (time.time(), out)
    return out


def _home(conn) -> dict[str, Any]:
    """首頁：焦點輪播、今天的特價、正在史低、最多人在玩、今年的好評新作、Steam Deck 已驗證、免費好評、依類型逛。"""
    ix = gindex.get_index(conn)
    q = _quality(ix)
    base = (ix.type == "game") & ~ix.delisted & (ix.required_age < 18)
    priced = ix.price == ix.price
    low = (ix.price_bits & gindex.PRICE_STATES["low"]) > 0

    def pick(mask: np.ndarray, key: np.ndarray, n: int) -> list[int]:
        idx = np.nonzero(mask)[0]
        idx = idx[np.argsort(-key[idx], kind="stable")][:n]
        return [int(ix.appids[i]) for i in idx]

    deals = pick(base & priced & (ix.discount > 0) & (ix.total >= 1000) & (q >= 0.85), ix.total.astype(float), 16)
    lows = pick(base & priced & low & (ix.discount > 0) & (ix.total >= 500) & (q >= 0.8), ix.total.astype(float), 16)
    # 最多人在玩：player_history 最新一筆
    now = {r["appid"]: r["players"] for r in conn.execute(
        "SELECT p.appid, p.players FROM player_history p JOIN (SELECT appid, MAX(observed_at) at FROM player_history "
        "GROUP BY appid) l ON l.appid=p.appid AND l.at=p.observed_at")}
    hot_key = np.array([float(now.get(int(a), -1)) for a in ix.appids])
    hot = pick(base & (hot_key > 0), hot_key, 16)
    year = int(np.max(ix.year))
    fresh = pick(base & (ix.year >= year - 1) & (ix.total >= 300), q, 16)
    deck = pick(base & (ix.deck == "verified") & (ix.total >= 3000), q, 16)
    free = pick(base & ix.is_free & (ix.total >= 3000), q, 16)
    zh = pick(base & ix.zh_interface & ix.zh_audio & (ix.total >= 2000), q, 16)
    spotlight = [a for a in deals if a in set(lows)][:2] + [a for a in deals][:6]
    spotlight = list(dict.fromkeys(spotlight))[:5]

    # 依類型逛：款數最多、而且有中文名稱的標籤
    genre_tags = ["Roguelike", "Souls-like", "Open World", "Survival", "Co-op", "Metroidvania", "Puzzle",
                  "Simulation", "Strategy", "Horror", "Visual Novel", "Racing", "Cozy", "Deckbuilding",
                  "City Builder", "JRPG"]
    genres = []
    for t in genre_tags:
        arr = ix.tag_rank.get(t)
        if arr is None:
            continue
        m = (arr >= 0) & (arr < 10) & base
        best = pick(m & (ix.total >= 2000), q, 1)
        genres.append({"tag": t, "label": tag_zh(t), "count": int(m.sum()), "cover": best[0] if best else None})

    all_ids = list(dict.fromkeys(spotlight + deals + lows + hot + fresh + deck + free + zh))
    by_id = {c["appid"]: c for c in cards(conn, ix, all_ids)}
    for c in by_id.values():
        if c["appid"] in now:
            (c.setdefault("players", {}) or {}).setdefault("now", int(now[c["appid"]]))
    get = lambda ids: [by_id[a] for a in ids if a in by_id]
    for g in genres:
        g["art"] = art(g["cover"]) if g["cover"] else None
    stats = conn.execute("SELECT MAX(price_fetched_at) price_at FROM games").fetchone()
    return {
        "spotlight": [{**by_id[a], "screens": screenshots(conn, a, 4)} for a in spotlight if a in by_id],
        "shelves": [
            {"key": "deals", "items": get(deals)},
            {"key": "lows", "items": get(lows)},
            {"key": "hot", "items": get(hot)},
            {"key": "fresh", "items": get(fresh)},
            {"key": "zh", "items": get(zh)},
            {"key": "deck", "items": get(deck)},
            {"key": "free", "items": get(free)},
        ],
        "genres": genres,
        "stats": {"games": int(base.sum()), "on_sale": int((base & (ix.discount > 0)).sum()),
                  "at_low": int((base & low).sum()), "price_at": stats["price_at"] if stats else None},
    }


def screenshots(conn, appid: int, n: int = 30) -> list[dict[str, str]]:
    d = raw(conn, appid)
    return [{"thumb": s["path_thumbnail"], "full": s["path_full"]} for s in (d.get("screenshots") or [])[:n]
            if s.get("path_full")]


# ---------------------------------------------------------------- 詳細頁

def raw(conn, appid: int) -> dict[str, Any]:
    text, _ = appdetails.lookup(conn, appid)
    try:
        return json.loads(text) if text else {}
    except ValueError:
        return {}


def _price_history(conn, appid: int) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT at, price_minor, regular_minor, cut FROM price_history_itad WHERE appid=? AND cc='TW' "
                        "ORDER BY at", (appid,)).fetchall()
    pts = [{"t": r["at"], "twd": r["price_minor"] / 100, "cut": r["cut"] or 0} for r in rows]
    if not pts:
        pts = [{"t": r["observed_at"], "twd": r["price_minor"] / 100, "cut": r["discount_pct"] or 0}
               for r in conn.execute("SELECT observed_at, price_minor, discount_pct FROM price_history WHERE appid=? "
                                     "ORDER BY observed_at", (appid,))]
    out: list[dict[str, Any]] = []
    for p in pts:   # 連續相同的價格只留第一筆，前端畫階梯線
        if not out or out[-1]["twd"] != p["twd"]:
            out.append(p)
    return out


from gp.api.review_insights import BAD_QUOTE as _BAD_QUOTE, clean_review_text as _clean_review_text

_LANG_RANK = {"tchinese": 0, "schinese": 1, "english": 2}


def _quotes(rconn, ids: list[str], *, prefer_up: bool | None = None, used_ids: set[str] | None = None, limit: int = 2) -> list[dict[str, Any]]:
    if not ids:
        return []
    rows = rconn.execute(
        f"SELECT review_id, lang, voted_up, text, playtime_at_review, votes_up FROM reviews "
        f"WHERE review_id IN ({_in(ids)})",
        ids,
    ).fetchall()
    cands = []
    for r in rows:
        rid = str(r["review_id"])
        if used_ids is not None and rid in used_ids:
            continue
        txt = _clean_review_text(r["text"] or "")
        if len(txt) < 12 or _BAD_QUOTE.search(txt):
            continue
        up = bool(r["voted_up"])
        lang_score = _LANG_RANK.get(r["lang"] or "", 3)
        stance_pen = 0 if (prefer_up is None or up == prefer_up) else 1
        cands.append((stance_pen, lang_score, -(r["votes_up"] or 0), rid, r, txt))
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    out = []
    for _, _, _, rid, r, txt in cands[:limit]:
        if used_ids is not None:
            used_ids.add(rid)
        out.append({
            "id": rid,
            "text": txt[:200] + ("…" if len(txt) > 200 else ""),
            "full": txt[:650] + ("…" if len(txt) > 650 else ""),
            "lang": r["lang"],
            "up": bool(r["voted_up"]),
            "hours": round(float(r["playtime_at_review"] or 0)),
            "votes": int(r["votes_up"] or 0),
        })
    return out


def _verdict(a: dict[str, Any]) -> tuple[str, str]:
    pos = int(a.get("pos") or 0)
    neg = int(a.get("neg") or 0)
    tot = pos + neg
    if tot >= 5:
        ratio = pos / tot
        if ratio >= 0.78:
            return "pos", "多半稱讚"
        if ratio <= 0.35:
            return "neg", "常被抱怨"
        if ratio >= 0.62:
            return "ok", "好評居多"
        return "unknown", "正反各半"
    st = ((a.get("neg_posterior") or {}).get("status") or {})
    ps = ((a.get("pos_posterior") or {}).get("status") or {})
    if st.get("0.1") == "fail":
        return "neg", "常被抱怨"
    if st.get("0.05") == "pass" and ps.get("0.1") == "pass":
        return "pos", "多半稱讚"
    if st.get("0.05") == "pass":
        return "ok", "好評居多"
    return "unknown", "正反各半"


PAGE_PARTS = ("core", "history", "aspects", "related")


async def page_parts(conn, appid: int):
    """詳細頁分段算：每算完一段就 yield (段名, 該段的欄位)，串流端點照順序送給前端。
    core 只讀資料庫，最快，放最前面讓頁面先有內容；history 是價格與在線走勢；aspects 要跑評論工具與讀評論庫；
    related 要算相似遊戲。每段的欄位互不重疊，只有 reviews 是 core 給摘要、aspects 補 by_playtime。
    找不到這款遊戲時一段都不 yield。"""
    from gp.data import db
    from gp.runtime import executor
    ix = gindex.get_index(conn)
    if appid not in ix.pos_of:
        return
    i = ix.pos_of[appid]
    g = conn.execute("SELECT * FROM games WHERE appid=?", (appid,)).fetchone()
    d = raw(conn, appid)
    feat = conn.execute("SELECT * FROM game_features WHERE appid=?", (appid,)).fetchone()
    card = cards(conn, ix, [appid])[0]
    rv = conn.execute("SELECT pct, total, recent_pct, recent_total FROM review_summary WHERE appid=?", (appid,)).fetchone()

    langs = []
    for r in conn.execute("SELECT lang, interface, audio, subtitles FROM game_langs WHERE appid=?", (appid,)):
        langs.append({"lang": r["lang"], "label": LANG_ZH.get(r["lang"], r["lang"]), "interface": bool(r["interface"]),
                      "audio": bool(r["audio"]), "subtitles": bool(r["subtitles"])})
    langs.sort(key=lambda x: (LANG_ORDER.index(x["lang"]) if x["lang"] in LANG_ORDER else 99, x["label"]))

    modes = [{"key": r["mode"], "label": MODE_ZH.get(r["mode"], r["mode"])}
             for r in conn.execute("SELECT mode FROM game_modes WHERE appid=?", (appid,))]
    features = []
    if feat is not None:
        if feat["controller"] in CONTROLLER_ZH:
            features.append({"key": "controller", "label": CONTROLLER_ZH[feat["controller"]]})
        for k, label in (("cloud_save", "Steam 雲端存檔"), ("workshop", "Steam 工作坊"), ("vr", "支援 VR")):
            if feat[k]:
                features.append({"key": k, "label": label})
        if feat["achievements"]:
            n = (d.get("achievements") or {}).get("total")
            features.append({"key": "achievements", "label": f"Steam 成就 {n} 個" if n else "Steam 成就"})
        if feat["has_iap"]:
            features.append({"key": "has_iap", "label": "遊戲內購買"})
        if feat["coop_max"]:
            features.append({"key": "coop_max", "label": f"最多 {int(feat['coop_max'])} 人合作"})

    tags = [{"tag": r["tag"], "label": tag_zh(r["tag"]), "votes": r["votes"]}
            for r in conn.execute("SELECT tag, votes FROM game_tags WHERE appid=? ORDER BY rank LIMIT 20", (appid,))]
    news = [{"title": r["title"], "url": r["url"], "date": r["date"], "update": bool(r["is_update"])}
            for r in conn.execute("SELECT title, url, date, is_update FROM news_items WHERE appid=? AND "
                                  "feedname='steam_community_announcements' ORDER BY date DESC LIMIT 6", (appid,))]

    about_raw = d.get("about_the_game") or d.get("detailed_description") or ""
    about = sanitize(about_raw)
    pcr = d.get("pc_requirements") if isinstance(d.get("pc_requirements"), dict) else {}
    desc_ids = ((d.get("content_descriptors") or {}).get("ids") or [])
    pt = None
    if ix.playtime_main is not None and ix.playtime_main[i] == ix.playtime_main[i]:
        p = conn.execute("SELECT hastily_s, normally_s, completely_s, count FROM playtime_est WHERE appid=? AND status='ok'",
                         (appid,)).fetchone()
        if p:
            h = lambda s: round(s / 3600, 1) if s else None
            pt = {"main_h": h(p["hastily_s"]), "extra_h": h(p["normally_s"]), "complete_h": h(p["completely_s"]),
                  "count": p["count"]}
    meta = d.get("metacritic") or None
    yield "core", {
        **card,
        "name_en": g["name_en"] if g else None,
        "developers": d.get("developers") or ([g["developer"]] if g and g["developer"] else []),
        "publishers": d.get("publishers") or ([g["publisher"]] if g and g["publisher"] else []),
        "release_date": g["release_date"] if g else None,
        "coming_soon": bool(g["coming_soon"]) if g else False,
        "early_access": bool(g["early_access"]) if g else False,
        "genres": [x.get("description") for x in d.get("genres") or [] if x.get("description")],
        "background": d.get("background_raw") or d.get("background"),
        "website": d.get("website") if d.get("website") and str(d.get("website")).startswith("https://") else None,
        "store_url": f"https://store.steampowered.com/app/{appid}/",
        "metacritic": {"score": meta.get("score"), "url": meta.get("url")} if meta else None,
        "platforms": [k for k in ("windows", "mac", "linux") if g and g[k]],
        "deck_label": DECK_ZH.get(card.get("deck") or ""),
        "zh": {"interface": bool(ix.zh_interface[i]), "audio": bool(ix.zh_audio[i]), "subtitles": bool(ix.zh_subtitles[i])},
        "required_age": int(g["required_age"] or 0) if g else 0,
        "content_descriptors": [DESCRIPTOR_ZH[x] for x in desc_ids if x in DESCRIPTOR_ZH],
        "discount_end_at": g["discount_end_at"] if g else None,
        "reviews": {"pct": rv["pct"] if rv else None, "total": rv["total"] if rv else 0,
                    "label": review_label(rv["pct"], rv["total"]) if rv else None,
                    "recent_pct": rv["recent_pct"] if rv else None, "recent_total": rv["recent_total"] if rv else 0,
                    "recent_label": review_label(rv["recent_pct"], rv["recent_total"]) if rv else None,
                    "by_playtime": []},
        "playtime": pt,
        "screenshots": [{"thumb": s["path_thumbnail"], "full": s["path_full"]} for s in d.get("screenshots") or []
                        if s.get("path_full")],
        "movies": [{"name": m.get("name"), "thumb": m.get("thumbnail"), "hls": m.get("hls_h264")}
                   for m in d.get("movies") or [] if m.get("hls_h264")],
        "about": {"html": about, "lang": text_lang(about)},
        "requirements": {"min": requirements(pcr.get("minimum", "")), "rec": requirements(pcr.get("recommended", ""))},
        "languages": langs,
        "modes": modes,
        "features": features,
        "all_tags": tags,
        "news": news,
    }

    hist = _price_history(conn, appid)
    steam_low = min((p["twd"] for p in hist), default=None)
    low = conn.execute("SELECT amount_twd, shop, cut, recorded_at, itad_url FROM itad_low WHERE appid=?", (appid,)).fetchone()
    series = [{"t": r["observed_at"], "n": r["players"]} for r in conn.execute(
        "SELECT observed_at, players FROM player_history WHERE appid=? ORDER BY observed_at", (appid,))]
    yield "history", {
        "price_history": hist,
        "steam_low_twd": steam_low if steam_low else None,
        "low_any": {"twd": low["amount_twd"], "shop": low["shop"], "cut": low["cut"], "date": low["recorded_at"],
                    "url": low["itad_url"]} if low and low["amount_twd"] else None,
        "players_series": series,
    }

    rconn = db.reviews_db()
    ctx = executor.ToolContext(conn=conn, extra={"reviews_conn": rconn, "index": ix})
    ev: dict[str, Any] = {}
    try:
        for name in ("review_stats", "review_aspects"):
            for e in (await executor.invoke_tool(name, {"appids": [appid]}, ctx)).evidence:
                if e.kind != "notice":
                    ev[e.field] = e.value
        aspects = []
        raw_aspects = [
            (k.removeprefix("aspect_"), v)
            for k, v in ev.items()
            if k.startswith("aspect_") and isinstance(v, dict) and (v.get("mentions") or 0) >= 5
        ]
        raw_aspects.sort(key=lambda x: -(x[1].get("mentions") or 0))
        used_quote_ids: set[str] = set()
        for key, v in raw_aspects:
            tone, verdict = _verdict(v)
            neg_ids = [str(x) for x in (v.get("neg_quote_ids") or [])]
            all_ids = [str(x) for x in (v.get("quote_ids") or [])]
            qids = list(dict.fromkeys((neg_ids + all_ids) if tone == "neg" else (all_ids + neg_ids)))
            prefer_up = False if tone == "neg" else (True if tone in ("pos", "ok") else None)
            qs = _quotes(rconn, qids[:8], prefer_up=prefer_up, used_ids=used_quote_ids, limit=2)
            aspects.append({
                "key": key,
                "label": ASPECT_ZH.get(key, key),
                "mentions": v.get("mentions"),
                "pos": v.get("pos"),
                "neg": v.get("neg"),
                "sample": v.get("sample_n"),
                "tone": tone,
                "verdict": verdict,
                "quotes": qs,
            })
    finally:
        rconn.close()
    by_play = [x for x in (ev.get("review_by_playtime") or []) if isinstance(x, dict)]
    yield "aspects", {"reviews": {"by_playtime": by_play}, "aspects": aspects}

    # 相似遊戲經過工具執行器呼叫 similar_games，和主聊天用同一套相似度（只有執行器可以直接匯入工具）
    sim_ctx = executor.ToolContext(conn=conn, extra={"index": ix})
    sim = [e for e in (await executor.invoke_tool("similar_games", {"appid": appid, "limit": 12}, sim_ctx)).evidence
           if e.field == "similar_game" and e.appid is not None]
    sim.sort(key=lambda e: (e.value or {}).get("rank", 99))
    dlc_of = {r[0] for r in conn.execute("SELECT appid FROM games WHERE parent_appid=?", (appid,))}
    similar_ids = [e.appid for e in sim if e.appid not in dlc_of][:10]
    rel = conn.execute("SELECT s2.appid, s2.relation FROM series s1 JOIN series s2 ON s2.series_key=s1.series_key "
                       "AND s2.appid!=s1.appid WHERE s1.appid=? ORDER BY s2.order_hint", (appid,)).fetchall()
    rel_ids = [r["appid"] for r in rel if r["appid"] in ix.pos_of][:12]
    rel_kind = {r["appid"]: r["relation"] for r in rel}
    dlc_ids = [r[0] for r in conn.execute("SELECT appid FROM games WHERE parent_appid=? AND visible=1 "
                                          "ORDER BY release_date DESC LIMIT 12", (appid,)) if r[0] in ix.pos_of]
    pool = cards(conn, ix, list(dict.fromkeys(similar_ids + rel_ids + dlc_ids)))
    by_id = {c["appid"]: c for c in pool}
    yield "related", {
        "similar": [by_id[a] for a in similar_ids if a in by_id],
        "series": [{**by_id[a], "relation": rel_kind.get(a)} for a in rel_ids if a in by_id],
        "dlc": [by_id[a] for a in dlc_ids if a in by_id],
    }


def merge_part(out: dict[str, Any], part: dict[str, Any]) -> None:
    """把一段的欄位併進完整資料；reviews 是兩段各補一部分，其他欄位直接覆蓋。"""
    for k, v in part.items():
        out[k] = {**out[k], **v} if k == "reviews" and isinstance(out.get(k), dict) else v


async def page(conn, appid: int) -> Optional[dict[str, Any]]:
    """完整的詳細頁資料（一次回傳）；串流端點用 page_parts 分段送。"""
    out: dict[str, Any] = {}
    async for _, part in page_parts(conn, appid):
        merge_part(out, part)
    return out or None
