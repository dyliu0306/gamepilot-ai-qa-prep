"""把新助理（assistant/gpa）接到 8010 的聊天事件格式。

資料先出：Agent.turn（defer 模式）的文字與卡片，馬上送 text／card／followups。
LLM 隨後補：Agent.supplement 的解讀或建議，再送 text 與 followups。
新助理出錯而且還沒送出任何內容時，退回舊流程 pipeline.run_turn。
"""
from __future__ import annotations

import asyncio
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

from gp.runtime import pipeline, sse, writer
from gp.search import index as gindex

log = logging.getLogger("gp.gpa_bridge")

ASSISTANT_DIR = Path(__file__).resolve().parents[2] / "assistant"
SESSION_TTL_S = 3600
MAX_SESSIONS = 500

_agent: Any = None
_lock: Optional[asyncio.Lock] = None
_states: dict[str, tuple[Any, float]] = {}


def _sync_load() -> Any:
    if str(ASSISTANT_DIR) not in sys.path:
        sys.path.append(str(ASSISTANT_DIR))   # 放最後面，避免蓋過 gp 的模組
    from gpa import survsvc
    from gpa.agent import Agent
    ag = Agent()
    try:
        log.info("時數服務：%s", survsvc.ensure_server())
    except Exception as exc:  # noqa: BLE001
        log.warning("時數服務啟動失敗：%s", exc)
    return ag


async def get_agent() -> Any:
    """程序內單例；第一次用到時載入（載入是同步重活，丟到執行緒）。"""
    global _agent, _lock
    if _agent is not None:
        return _agent
    if _lock is None:
        _lock = asyncio.Lock()
    async with _lock:
        if _agent is None:
            _agent = await asyncio.to_thread(_sync_load)
            try:
                from gpa import llm
                await llm.warm()
            except Exception as exc:  # noqa: BLE001
                log.warning("llm.warm 失敗：%s", exc)
    return _agent


def _owned(conn, account_id: Optional[int], permissions: set[str]) -> dict[int, dict[str, Any]]:
    if account_id is None or "steam_library" not in permissions:
        return {}
    from gp.data import odd_games
    hidden = odd_games.hidden_appids(conn)
    try:
        rows = conn.execute("SELECT appid, playtime_min FROM owned_games WHERE account_id=?", (account_id,)).fetchall()
    except Exception:  # noqa: BLE001
        return {}
    return {int(r["appid"]): {"hours": round((r["playtime_min"] or 0) / 60, 1)} for r in rows if int(r["appid"]) not in hidden}


def _wish(conn, account_id: Optional[int], permissions: set[str]) -> list[int]:
    if account_id is None or "steam_library" not in permissions:
        return []
    from gp.data import odd_games
    hidden = odd_games.hidden_appids(conn)
    try:
        return [int(r[0]) for r in conn.execute("SELECT appid FROM wishlist WHERE account_id=? ORDER BY added_at DESC", (account_id,)) if int(r[0]) not in hidden]
    except Exception:  # noqa: BLE001
        return []


def _state(thread_id: str, owner: str, owned: dict[int, dict[str, Any]], wish: Optional[list[int]] = None) -> Any:
    from gpa.agent import State
    now = time.time()
    for k in [k for k, (_, t) in _states.items() if now - t > SESSION_TTL_S]:
        _states.pop(k, None)
    if len(_states) > MAX_SESSIONS:
        for k, _ in sorted(_states.items(), key=lambda kv: kv[1][1])[:len(_states) - MAX_SESSIONS]:
            _states.pop(k, None)
    st = _states.get(thread_id, (None, 0))[0] or State()
    st.owned = dict(owned)
    st.wish = list(wish or [])
    _states[thread_id] = (st, now)
    return st


def _reason_for(card: dict[str, Any], text: str) -> str:
    """卡片理由：只取助理清單那一行裡的個人化片段（「因為你…」、入坑提示、個人時數預估）。

    價格、好評率、時數這些卡片本身就有，不重複放進理由。"""
    name = str(card.get("name") or "")
    keep = ("因為", "依據", "預估", "群體紀錄", "入坑", "相近玩家", "每週", "約第")
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if name and name in line:
            segs = [x.strip() for x in line.replace("**", "").split("｜")]
            parts = [x for x in segs if any(k in x for k in keep)]
            # 底下縮排的那一行（相似題的「深度玩家重疊高；同樣是…」）也是理由
            for nxt in lines[i + 1:]:
                if not _is_cont(nxt):
                    break
                parts.append(nxt.strip(" 　").replace("**", ""))
            return "｜".join(p for p in parts if p)[:200]
    return ""


def _is_cont(line: str) -> bool:
    """清單項目底下的縮排續行：開頭有空白或全形空白，而且本身不是新的清單項目。"""
    return bool(line.strip()) and line[:1] in (" ", "　", "\t") and not _BULLET.match(line)


def _strip_card_lines(text: str, names: list[str]) -> str:
    """有卡片時，拿掉清單裡重複卡片內容的那幾行，只留開頭說明與結尾提示；保留口味畫像分析行。"""
    if len(names) <= 1:          # 單款查詢的資料條列（近期新聞、史低、配備）不能刪
        return text
    out = []
    dropping = False
    for line in text.splitlines():
        body = line.strip()
        is_taste_dim = "約占" in body or "代表作" in body
        if not is_taste_dim and re.match(r"^(?:[-•]|\d+[.)、])\s*", body) and any(n and n in body for n in names):
            dropping = True
            continue
        if dropping and _is_cont(line):   # 這款底下的縮排續行一起拿掉（已經放進卡片理由）
            continue
        dropping = False
        out.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _build_games_batch(conn: Any, ix: Any, appids: list[int]) -> dict[int, dict[str, Any]]:
    """批次組出多張遊戲卡的資料（300 款只查一次 SQL，避免逐筆 N+1）。"""
    from gp.api import gamepage
    from gp.search import index as gindex, ranking
    import numpy as np
    valid = [a for a in appids if a in ix.pos_of]
    if not valid:
        return {}
    if conn is None or not hasattr(ix, "name"):
        return {a: g for a in valid if (g := pipeline.game_card(conn, ix, a))}
    nan = lambda x: x != x  # noqa: E731
    ph = ",".join("?" for _ in valid)
    rows = {r["appid"]: r for r in conn.execute(
        f"SELECT appid, price_fetched_at, price_initial_twd, header_image FROM games WHERE appid IN ({ph})", valid)}
    idxs = np.array([ix.pos_of[a] for a in valid], dtype=np.int64)
    bayes_arr = ranking.quality(ix, idxs)
    out_list: list[dict[str, Any]] = []
    for pos_i, a in enumerate(valid):
        i = ix.pos_of[a]
        g = {
            "appid": a, "name": ix.name[i], "price_twd": None if nan(ix.price[i]) else float(ix.price[i]),
            "is_free": bool(ix.is_free[i]), "discount_pct": 0 if nan(ix.discount[i]) else int(ix.discount[i] or 0),
            "review_pct": None if nan(ix.pct[i]) else round(float(ix.pct[i]), 1), "review_total": int(ix.total[i]),
            "zh_interface": bool(ix.zh_interface[i]), "zh_audio": bool(ix.zh_audio[i]), "deck": str(ix.deck[i] or ""),
            "controller": str(ix.controller[i] or ""), "type": str(ix.type[i]),
            "price_state": [k for k, b in gindex.PRICE_STATES.items() if int(ix.price_bits[i]) & b],
            "low_twd": None if nan(ix.low_twd[i]) else float(ix.low_twd[i]),
            "review_bayes": round(float(bayes_arr[pos_i]) * 100, 1) if ix.total[i] else None,
            "header_image": f"https://cdn.akamai.steamstatic.com/steam/apps/{a}/header.jpg",
            "store_url": f"https://store.steampowered.com/app/{a}/",
        }
        row = rows.get(a)
        if row is not None:
            g["price_fetched_at"] = row["price_fetched_at"]
            g["price_initial_twd"] = row["price_initial_twd"]
            if row["header_image"]:
                g["header_image"] = row["header_image"]
        out_list.append(g)
    try:
        gamepage.card_extras(conn, ix, out_list)
        tags_by = gamepage.top_tags(conn, valid, n=8)
        for g in out_list:
            if tags_by.get(g["appid"]):
                g["tags"] = tags_by[g["appid"]]
    except Exception:  # noqa: BLE001
        pass
    return {g["appid"]: g for g in out_list}


def _odd_hours(ag: Any, appid: int, game: dict[str, Any]) -> None:
    """IGDB 主線遠高於評論者時數（多半是沒有結局的多人遊戲或回報錯誤）時，卡片不顯示主線時數；判斷同 assistant 的 hours_text。"""
    h = game.get("playtime_main_h")
    if not h:
        return
    g = getattr(getattr(ag, "kb", None), "games", {}).get(appid)
    p75, n = (getattr(g, "pt_p75", None), getattr(g, "pt_n", 0) or 0) if g is not None else (None, 0)
    if h > 300 or (p75 and n >= 50 and h > 3 * p75):
        game.pop("playtime_main_h", None)


_BULLET = re.compile(r"^\s*(?:[-•・]|\d+[.)、])\s+")
_PREFIX_KEYS = (
    ("口味契合度：", "口味契合度"),
    ("個人預估時數：", "個人預估時數"),
    ("通關時數：", "通關時數"),
    ("口碑重點：", "口碑重點"),
    ("入坑風險：", "入坑風險"),
)
_KEYS = [("史低", "史低"), ("現價", "價格"), ("NT$", "價格"), ("免費", "價格"),
         ("好評", "評價"), ("褒貶", "評價"), ("負評", "評價"),
         ("IGDB", "通關與玩家時數"), ("評論者總遊玩時數", "通關與玩家時數"), ("評論者總時數", "通關與玩家時數"),
         ("主線", "通關與玩家時數"), ("時數", "通關與玩家時數"),
         ("中文", "中文"), ("簡中", "中文"), ("繁中", "中文"),
         ("Deck", "Steam Deck"), ("單人", "人數"), ("多人", "人數"), ("合作", "人數"), ("線上", "人數")]


def _key(b: str) -> tuple[str, str]:
    """把助理的一條資料對到比較表的列名，優先辨識行為模型獨立列與明確冒號前綴（如「標籤：」），避免誤判。"""
    for pref, name in _PREFIX_KEYS:
        if b.startswith(pref):
            return name, b[len(pref):].strip()
    for pref, name in (("標籤：", "主要標籤"), ("平台：", "支援平台"), ("開發 ", "開發／發行")):
        if b.startswith(pref):
            return name, b[len(pref):].strip()
    for k, name in _KEYS:
        if k in b:
            v = re.sub(r"^(現價|史低)\s*", "", b) if name in ("價格", "史低") else b
            return name, v
    if "：" in b:
        k, v = b.split("：", 1)
        return k.strip()[:8], v.strip()
    return "其他", b


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """切成（標題行, 底下的條列）；沒有條列的一般句子是（句子, []）。"""
    out: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if _BULLET.match(s) and out:
            out[-1][1].append(_BULLET.sub("", s))
        else:
            out.append((_BULLET.sub("", s), []))
    return out


def _norm_cit_text(s: str) -> str:
    return re.sub(r"[\s，,。．.！!？?；;：:（）()「」『』《》\"'\[\]]+", "", s or "").lower()


def _char_4grams(s: str) -> set[str]:
    return {s[i:i + 4] for i in range(len(s) - 3)} if len(s) >= 4 else set()


def _strip_bullet_prefix(line: str) -> str:
    s = re.sub(r"^(?:[-*•])\s+", "", line.strip())
    return re.sub(r"^\*\*[^*]{1,20}\*\*[：:]\s*", "", s)


def _extract_tokens(text: str) -> list[str]:
    if not text:
        return []
    no_comma = re.sub(r"(?<=\d),(?=\d)", "", text)
    toks = re.findall(r"NT\$\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2}|-?\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*(?:萬則|萬|篇|次|小時)", no_comma)
    return [re.sub(r"\s+", "", t) for t in toks]


def _match_review_source(sent: str, block_text: str, reviews: list[dict[str, Any]]) -> dict[str, Any] | None:
    sent_plain = sent.replace("**", "")
    sent_no_comma = re.sub(r"(?<=\d),(?=\d)", "", sent_plain)
    mentions_neg = bool(re.search(r"負評|不推薦|差評|抱怨|批評|勸退", sent_plain))
    mentions_pos = bool(re.search(r"好評|推薦|稱讚|正面", sent_plain))
    # 投入時數推估不是任何一則評論的內容，不能因為時數剛好相同就掛上評論
    if re.search(r"相近玩家|相近的玩家|預估|推估|中位數|中間值|個人投入|你的", sent_plain):
        return None
    quotes = re.findall(r"「([^」]{4,})」", sent_plain)
    if not quotes and not re.search(r"玩家|評論|好評|負評|寫|表示|提到|認為|指出", sent_plain):
        return None
    best_rv: dict[str, Any] | None = None
    best_score = 0
    for rv in reviews:
        if mentions_neg and not mentions_pos and rv.get("voted_up"):
            continue
        if mentions_pos and not mentions_neg and not rv.get("voted_up"):
            continue
        score = 0
        hrs = rv.get("playtime_hours")
        if hrs:
            h_str = f"{hrs:g}"
            h_int = str(int(round(hrs)))
            if re.search(rf"(?<!\d)(?:{re.escape(h_str)}|{re.escape(h_int)})\s*小時", sent_no_comma):
                score += 3
        age = str(rv.get("age_label") or "")
        if age and age != "不明":
            if age in sent_no_comma or age.replace(" ", "") in sent_no_comma.replace(" ", ""):
                score += 3
        votes = int(rv.get("votes_up") or 0)
        if votes >= 5 and re.search(rf"(?<!\d){votes}\s*(?:個)?(?:讚|推|票)", sent_no_comma):
            score += 3
        rv_norm = _norm_cit_text(str(rv.get("text") or ""))
        if quotes and rv_norm:
            for q in quotes:
                qn = _norm_cit_text(q)
                if len(qn) >= 5 and qn in rv_norm:
                    score += 5
                    break
                if len(qn) >= 6:
                    g1 = _char_4grams(qn)
                    g2 = _char_4grams(rv_norm)
                    if g1 and g2:
                        ov = len(g1 & g2)
                        if ov >= 2 or (ov / len(g1)) >= 0.4:
                            score += 4
                            break
        if score >= 3:
            gname = str(rv.get("game_name") or "")
            if gname and (gname in sent_plain or gname in block_text):
                score += 1
            if score > best_score:
                best_score = score
                best_rv = rv
    if best_rv is None:
        return None
    aid = int(best_rv["appid"])
    gname = str(best_rv.get("game_name") or f"App {aid}")
    return {
        "kind": "review",
        "appid": aid,
        "game_name": gname,
        "title": f"{gname} — Steam 玩家評論",
        "url": f"https://store.steampowered.com/app/{aid}/#app_reviews_hash",
        "review_id": str(best_rv.get("review_id") or ""),
        "voted_up": bool(best_rv.get("voted_up")),
        "votes_up": int(best_rv.get("votes_up") or 0),
        "playtime_hours": best_rv.get("playtime_hours"),
        "age_label": str(best_rv.get("age_label") or ""),
        "created_at": best_rv.get("created_at"),
        "lang": str(best_rv.get("lang") or ""),
        "text": str(best_rv.get("text") or ""),
    }


def _match_price_source(sent: str, block_text: str, prices: list[dict[str, Any]]) -> dict[str, Any] | None:
    sent_plain = sent.replace("**", "")
    if not re.search(r"NT\$|史低|原價|打折|特價|折扣|特賣|免費", sent_plain):
        return None
    sent_toks = set(_extract_tokens(sent_plain))
    best: dict[str, Any] | None = None
    best_score = 0
    for p in prices:
        ref = " ".join(str(p.get(k) or "") for k in ("price_str", "low_str", "sales_text", "timing_text"))
        ref_toks = set(_extract_tokens(ref))
        score = len(sent_toks & ref_toks) * 2
        if "史低" in sent_plain and "史低" in str(p.get("low_str") or ""):
            score += 1
        if score < 2:
            continue
        gname = str(p.get("game_name") or "")
        if gname and (gname in sent_plain or gname in block_text):
            score += 1
        if score > best_score:
            best_score = score
            best = p
    if best is None:
        return None
    facts = []
    if best.get("price_str"):
        facts.append({"label": "目前價格", "value": str(best["price_str"])})
    if best.get("low_str"):
        facts.append({"label": "歷史低價", "value": str(best["low_str"])})
    if best.get("timing_text"):
        facts.append({"label": "特賣節奏", "value": str(best["timing_text"])})
    return {
        "kind": "price",
        "appid": int(best["appid"]),
        "game_name": str(best.get("game_name") or ""),
        "title": str(best.get("title") or "價格與折扣紀錄"),
        "url": str(best.get("url") or f"https://store.steampowered.com/app/{best['appid']}/"),
        "facts": facts,
        "excerpt": str(best.get("sales_text") or ""),
    }


def _match_game_source(sent: str, block_text: str, games: list[dict[str, Any]]) -> dict[str, Any] | None:
    sent_plain = sent.replace("**", "")
    sent_toks = set(_extract_tokens(sent_plain))
    has_concrete_kw = bool(re.search(r"Steam\s*Deck|繁體中文|簡體中文|好評率|近\s*30\s*天|主線", sent_plain))
    if not sent_toks and not has_concrete_kw:
        return None
    best: dict[str, Any] | None = None
    best_score = 0
    for g in games:
        ref = " ".join(str(g.get(k) or "") for k in ("reviews_str", "recent_str", "hours_str", "lang_str", "coop_str", "deck_str"))
        ref_toks = set(_extract_tokens(ref))
        score = len(sent_toks & ref_toks) * 2
        if "Steam Deck" in sent_plain and g.get("deck_str"):
            score += 2
        if ("繁體中文" in sent_plain or "簡體中文" in sent_plain) and g.get("lang_str"):
            score += 2
        if score < 2:
            continue
        gname = str(g.get("game_name") or "")
        if gname and (gname in sent_plain or gname in block_text):
            score += 1
        if score > best_score:
            best_score = score
            best = g
    if best is None:
        return None
    facts = []
    for key, lab in (("reviews_str", "整體評價"), ("recent_str", "近期評價"), ("hours_str", "遊玩時數"),
                     ("lang_str", "語言支援"), ("coop_str", "連線模式"), ("deck_str", "Steam Deck")):
        if best.get(key):
            facts.append({"label": lab, "value": str(best[key])})
    if best.get("developer") or best.get("release_date"):
        facts.append({"label": "開發／發行", "value": " · ".join(x for x in (best.get("developer"), best.get("release_date")) if x)})
    return {
        "kind": "game",
        "appid": int(best["appid"]),
        "game_name": str(best.get("game_name") or ""),
        "title": str(best.get("title") or "Steam 商店與評價資料"),
        "url": str(best.get("url") or f"https://store.steampowered.com/app/{best['appid']}/"),
        "facts": facts,
        "excerpt": str(best.get("desc") or ""),
    }


def _match_citations(block_text: str, sources: list[dict[str, Any]],
                     state: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """state 記住目前在哪一款的小節裡（清單解讀會切成好幾塊），句子只能引用那一款的資料。"""
    state = {} if state is None else state
    if not block_text or not sources:
        return []
    game_names = {int(s["appid"]): str(s["game_name"]) for s in sources if s.get("appid") and s.get("game_name")}
    reviews = [{**s, "game_name": s.get("game_name") or game_names.get(int(s.get("appid") or 0), "")} for s in sources if s.get("kind") == "review"]
    prices = [s for s in sources if s.get("kind") == "price"]
    games = [s for s in sources if s.get("kind") == "game"]
    citations: list[dict[str, Any]] = []
    seen_matches: set[str] = set()
    for raw_line in block_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^#{1,6}\s+", line):
            m = re.search(r"\[appid:(\d+)\]", line)
            if m:
                state["appid"] = int(m.group(1))
            elif "挑" in line:
                state.pop("appid", None)
            continue
        body = _strip_bullet_prefix(line)
        for sent in re.split(r"(?<=[。！？；])", body):
            s = sent.strip()
            if len(s) < 8 or s in seen_matches or re.search(r"相近(?:的)?玩家|預估|推估|中間值|個人投入", s):
                continue
            aid = state.get("appid")
            named = {a for a, n in game_names.items() if n and n in s}

            def mine(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
                if aid:
                    return [x for x in items if int(x.get("appid") or 0) == aid]
                if len(game_names) > 1:  # 不在某一款的小節裡：句子要點名是哪一款
                    return [x for x in items if int(x.get("appid") or 0) in named]
                return items

            hit = (_match_review_source(s, block_text, mine(reviews))
                   or _match_price_source(s, block_text, mine(prices))
                   or _match_game_source(s, block_text, mine(games)))
            if hit:
                seen_matches.add(s)
                hit["id"] = f"cit_{len(citations)}"
                hit["match"] = s
                citations.append(hit)
    return citations


def _ai_blocks(text: str) -> list[dict[str, Any]]:
    """AI 解讀專用：保留受控 Markdown（### 小標、- 條列、**粗體**），以空行切段且不強行拆併條列。"""
    cleaned = writer.clean_format(text or "", allow_heading=True).strip()
    if not cleaned:
        return []
    out: list[dict[str, Any]] = []
    for chunk in re.split(r"\n{2,}", cleaned):
        chunk = chunk.strip()
        if not chunk:
            continue
        if len(chunk) <= 600:
            out.append({"type": "paragraph", "text": chunk})
            continue
        # 超過 600 字時優先依行切分，避免把條列或小標切斷
        buf = ""
        for line in chunk.splitlines():
            cand = f"{buf}\n{line}".strip() if buf else line.strip()
            if len(cand) <= 600:
                buf = cand
            else:
                if buf:
                    out.append({"type": "paragraph", "text": buf})
                if len(line.strip()) > 600:
                    out.extend({"type": "paragraph", "text": x} for x in _split600(line.strip()))
                    buf = ""
                else:
                    buf = line.strip()
        if buf:
            out.append({"type": "paragraph", "text": buf})
    return out


def _blocks(text: str, drop_titles: set[str] | None = None, *, preserve_md: bool = False) -> list[dict[str, Any]]:
    """助理的文字 → 8010 的區塊。
    - preserve_md=True（AI 解讀軌）：保留受控 Markdown，交由前端呈現。
    - preserve_md=False（資料軌）：兩款以上「遊戲名＋條列資料」轉成比較表；其餘條列依長度轉段落。
    """
    if preserve_md:
        return _ai_blocks(text)
    text = writer.clean_format(text or "").replace("**", "").strip()
    secs = _sections(text)
    listed = [s for s in secs if len(s[1]) >= 2]
    out: list[dict[str, Any]] = []
    table_done = False
    skip_heads = {
        writer.clean_format(x).replace("**", "").strip().lower()
        for x in (drop_titles or set())
        if x and x.strip()
    }
    for head, items in secs:
        if len(listed) >= 2 and len(items) >= 2:
            if not table_done:
                rows: dict[str, dict[str, list[str]]] = {}
                for h, its in listed:
                    for b in its:
                        k, v = _key(b)
                        rows.setdefault(k, {}).setdefault(h, []).append(v)
                cols = [h for h, _ in listed]
                out.append({"type": "table", "columns": ["項目", *cols],
                            "rows": [[k, *["；".join(r.get(c, [])) or "—" for c in cols]] for k, r in rows.items()]})
                table_done = True
            continue
        head = head.lstrip("｜ ").strip()
        head_is_dup = head.lower() in skip_heads
        if items and (len(items) >= 3 or any(len(x) > 40 for x in items) or head_is_dup):
            # 條列多、較長，或標題已在單款橫條卡顯示：每點各自一段，不再重複輸出遊戲名稱
            if head and not head_is_dup:
                out.extend({"type": "paragraph", "text": x} for x in _split600(head))
            for it in items:
                out.extend({"type": "paragraph", "text": x} for x in _split600("・" + it))
            continue
        if head_is_dup and not items:
            continue
        if items:
            clean_head = head.rstrip("：:").strip()
            p = (clean_head + "：" if clean_head else "") + "；".join(items)
        else:
            p = head
        if p:
            out.extend({"type": "paragraph", "text": x} for x in _split600(p))
    return out


def _disp_scores(score: Optional[dict], ids: list[int], score_kind: Optional[str] = None) -> dict[int, int]:
    """助理的原始分數 → 顯示用契合度（60–98）。契合百分位直接換算，不對單批重新拉伸。"""
    if not score:
        return {}
    v = {a: float(score[a]) for a in ids if a in score}
    if score_kind == "taste_pct":
        return {a: round(60 + 38 * max(0.0, min(1.0, x))) for a, x in v.items()}
    if len(v) < 2:
        return {}
    lo, hi = min(v.values()), max(v.values())
    return {a: round(60 + 38 * ((x - lo) / (hi - lo) if hi > lo else 1.0)) for a, x in v.items()}


CARD_META_KEYS = ("owned", "kind", "anchor", "match", "engagement", "note")


def _note_text(notes: list[str]) -> str:
    """附註區塊：這一輪的統計定義、免責、提示合成一段（每輪最多一個 note），最多三句，重複的拿掉。"""
    out: list[str] = []
    for n in notes or []:
        n = str(n).strip()
        if n and n not in out:
            out.append(n if n[-1] in "。！？" else n + "。")
    return "".join(out[:3])


def _split600(p: str) -> list[str]:
    out = []
    while len(p) > 600:   # Paragraph 上限 600 字：在句號處切
        cut = p.rfind("。", 0, 600) + 1
        cut = cut if cut > 200 else 600
        out.append(p[:cut].strip())
        p = p[cut:].strip()
    if p:
        out.append(p)
    return out


async def run_turn_gpa(turn: sse.Turn, conn, opts: pipeline.TurnOptions) -> None:
    t0 = time.time()
    sent: list[dict[str, Any]] = []
    info: dict[str, Any] = {"engine": "gpa"}
    status = "done"

    async def send(event: str, data: dict[str, Any]) -> None:
        sent.append({"event": event, "data": data})
        await turn.emit(event, data)

# 延續上一輪送出
    async def send_text(t: str, source: str = "data", drop_titles: set[str] | None = None,
                        sources: list[dict[str, Any]] | None = None) -> None:
        """source：data＝程式從資料庫組出的內容；ai＝語言模型寫的解讀。前端只把 ai 放進「AI 解讀」區。"""
        cit_state: dict[str, Any] = {}
        for b in _blocks(t, drop_titles=drop_titles, preserve_md=(source == "ai")):
            if b["type"] == "table":
                await send("table", {"block": b, "evidence": {}})
            else:
                b["source"] = source
                if source == "ai" and sources:
                    cits = _match_citations(b["text"], sources, cit_state)
                    if cits:
                        b["citations"] = cits
                await send("text", {"block": b, "evidence": {}})

    async def progress(key: str) -> None:
        # 解讀生成的實際階段（整理依據 → 對照遊戲庫 → 撰寫 → 查核），前端依序點亮
        await turn.emit("status", {"phase": "interpreting", "step": key})

    async def send_chips(chips: list[Any]) -> None:
        items = [str(c).strip() for c in chips if str(c).strip()][:3]
        if items:
            await send("followups", {"items": items})

    pipeline.start_trace(conn, turn, opts.account_id)
    turn_models: list[str] = []
    log_tok = None
    _llm_mod = None
    dg_task = None
    try:
        await turn.emit("status", {"stage": "writing", "text": "正在查詢資料…"})
        ag = await get_agent()
        from gpa import llm as _llm_mod
        turn_models, log_tok = _llm_mod.begin_turn_log()
        st = _state(turn.thread_id, turn.owner, _owned(conn, opts.account_id, opts.permissions),
                    _wish(conn, opts.account_id, opts.permissions))
        ix = gindex.get_index(conn)
        pinned: list[int] = []
        visible: list[int] = []
        if isinstance(opts.handoff, dict):
            for raw in (opts.handoff.get("attached_appids") or opts.handoff.get("appids") or []):
                try:
                    aid = int(raw)
                    if aid > 0 and aid in ix.pos_of and aid not in pinned:
                        pinned.append(aid)
                except (TypeError, ValueError):
                    pass
            for raw in (opts.handoff.get("visible_appids") or []):
                try:
                    aid = int(raw)
                    if aid > 0 and aid in ix.pos_of and aid not in visible:
                        visible.append(aid)
                except (TypeError, ValueError):
                    pass
        if visible:
            st.last_ids = visible[:30]
        st.defer = True
        st.structured = True     # 前端有卡片欄位與附註區塊：警語走 notes、卡片欄位走 meta，不塞進主文
        st.pinned_appids = pinned
        try:
            r = await ag.turn(turn.message, st)
        finally:
            st.defer = False
            st.structured = False
            st.pinned_appids = []
        info.update(intent=r.get("intent"), who=r.get("who"), data_ms=round((time.time() - t0) * 1000))
        text = r.get("text", "")
        meta = {int(k): v for k, v in (r.get("meta") or {}).items()}
        raw_cards = r.get("cards") or []
        is_wish = lambda c: (meta.get(int(c["appid"])) or {}).get("kind") == "wish"
        seen_in: set[int] = set()
        main_cards = []
        wish_cards = []
        for c in raw_cards:
            aid = int(c["appid"])
            if aid in seen_in or aid not in ix.pos_of:
                continue
            seen_in.add(aid)
            if is_wish(c):
                if len(wish_cards) < 3:
                    wish_cards.append(c)
            elif len(main_cards) < 300:
                main_cards.append(c)
        raw_score = r.get("score") or {}
        disp = _disp_scores(raw_score, [int(c["appid"]) for c in main_cards], r.get("score_kind"))
        if disp and r.get("intent") != "compare":   # 比較題維持玩家提問與比較表的左右順序，其餘清單依原始浮點分數排序
            main_cards.sort(key=lambda c: -float(raw_score.get(int(c["appid"]), -1.0)))
        if main_cards:
            r["ids"] = [int(c["appid"]) for c in main_cards]
            r["_ordered"] = True
            if len(main_cards) > 1 and r.get("intent") in ("search", "similar", "count", "library"):
                st.last_ids = r["ids"][:30]
        cards = main_cards + wish_cards
        drop_titles = {str(main_cards[0].get("name") or "")} if len(main_cards) == 1 and not wish_cards else None
        # 單款問評論但還沒有口碑整理快取（遊戲頁沒開過）：跟解讀同時在背景產生，好了再補送面板，
        # 舊的「評論最常抱怨：連線（8 則）」統計行不再顯示
        dg_rx = re.compile(r"評論最常抱怨|最常稱讚")
        if len(main_cards) == 1 and not r.get("digest") and dg_rx.search(text) and hasattr(ag, "digest_raw"):
            from gp.api import review_insights as RI
            dg_appid = int(main_cards[0]["appid"])
            # 讀評論是同步的大量 I/O，放到獨立執行緒跑，資料區才不會被卡住
            dg_task = asyncio.create_task(asyncio.to_thread(asyncio.run, RI.build_digest(dg_appid)))
            text = chr(10).join(ln for ln in text.splitlines() if not dg_rx.search(ln))
        # 一般知識題（do_general）的文字本身就是模型寫的
        await send_text(_strip_card_lines(text, [str(c.get("name") or "") for c in cards]) if cards else text,
                        "ai" if r.get("intent") == "general" else "data",
                        drop_titles=drop_titles)
        for ch in r.get("chart") or []:
            await send("chart", ch)
        for est in r.get("engage") or []:
            await send("engage", {"block": {"type": "engage", **est}})
        for dg in r.get("digest") or []:
            await send("digest", {"block": {"type": "digest", **dg}})
        if len(main_cards) > 1 or r.get("sort"):
            pool_ev: dict[str, Any] = {"total": min(30, len(main_cards)), "page_size": 6}
            if r.get("sort"):
                pool_ev["sort"] = r["sort"]
            pool_kind = r.get("kind") or (r.get("intent") if r.get("intent") in ("search", "similar") else None)
            if pool_kind:
                pool_ev["kind"] = pool_kind
            await send("pool", pool_ev)
        from gpa import cardmeta as C, respond as R
        seen: set[int] = set()
        ordered_cards = []
        for c in cards:
            appid = int(c["appid"])
            if appid in seen or appid not in ix.pos_of:
                continue
            seen.add(appid)
            ordered_cards.append(c)
        games_map = _build_games_batch(conn, ix, [int(c["appid"]) for c in ordered_cards])
        kb_games = getattr(getattr(ag, "kb", None), "games", {})
        built_items: list[dict[str, Any]] = []
        for idx, c in enumerate(ordered_cards):
            appid = int(c["appid"])
            game = games_map.get(appid) or {"appid": appid}
            g_kb = kb_games.get(appid)
            if g_kb is not None and R.has_simp(str(game.get("name") or "")) and g_kb.name_en and not R.has_simp(g_kb.name_en):
                game["name"] = R.clean(g_kb.name_en)
            _odd_hours(ag, appid, game)
            if idx >= 30 and not is_wish(c):
                game.pop("short_desc", None)
            m = meta.get(appid) or {}
            blk = {"type": "card", "appid": appid, "reason": m.get("reason") or _reason_for(c, text)}
            for key in CARD_META_KEYS:
                if key in m and m[key] not in (None, "", {}):
                    blk[key] = m[key]
            # 補上參考遊戲名稱，讓快速檢視抽屜在縮圖 404 時仍能顯示名稱
            basis_ids = (blk.get("match") or {}).get("basis") or []
            if basis_ids:
                bnames = {int(bid): C.short(kb_games[int(bid)]) for bid in basis_ids if int(bid) in kb_games}
                if bnames:
                    blk["match"] = {**blk["match"], "basis_names": bnames}
            if appid in disp:
                blk["score"] = disp[appid]
            built_items.append({"block": blk, "game": game, "actions": pipeline.card_actions(game), "evidence": {}})
        if len(built_items) > 1:
            await send("cards", {"items": built_items})
        elif built_items:
            await send("card", built_items[0])
        note = _note_text(r.get("notes") or [])
        if note:
            await send("text", {"block": {"type": "note", "text": note}, "evidence": {}})
        will_sup = bool(opts.use_llm and ag.will_supplement(r) and not turn.cancel.is_set())
        if turn.cancel.is_set():
            status = "cancelled"
        if not will_sup and not turn.cancel.is_set():          # 延伸問題只送一次，避免畫面出現兩組
            await send_chips(r.get("chips") or [])
        if will_sup:
            # 資料軌送完，語言模型軌還要接著寫：通知前端進入「解讀生成中」
            await turn.emit("status", {"phase": "interpreting", "stage": "writing", "text": "資料已就緒，正在產生 AI 解讀…"})
            st.progress = progress
            try:
                s = await ag.supplement(r, turn.message, st)
            finally:
                st.progress = None
            if turn.cancel.is_set():
                status = "cancelled"
            elif s:
                info["supplement"] = {"kind": s.get("kind"), "ms": s.get("ms"), "who": s.get("who")}
                body = (s.get("text") or "").strip()
                if body:
                    await send_text(body, "data" if s.get("who") == "保底" else "ai", sources=s.get("sources"))
            if not turn.cancel.is_set():
                await send_chips(r.get("chips") or (s or {}).get("chips") or [])
        if dg_task is not None and not turn.cancel.is_set():
            try:
                await asyncio.wait_for(dg_task, 60)
                dg = ag.digest_raw(dg_appid)
                if dg:
                    await send("digest", {"block": {"type": "digest", "appid": dg_appid, **dg}})
                    info["digest_built"] = True
            except Exception as exc:  # noqa: BLE001
                log.warning("口碑整理產生失敗 appid=%s：%s", dg_appid, exc)
    except Exception as exc:  # noqa: BLE001
        log.exception("gpa 失敗：%s", exc)
        if not any(e["event"] in ("text", "card", "cards") for e in sent):
            info["gpa_error"] = f"{type(exc).__name__}: {exc}"
            await pipeline.run_turn(turn, conn, opts)   # 還沒送出內容：退回舊流程（它自己存檔與送 done）
            return
        status = "error"
        info["exception"] = f"{type(exc).__name__}: {exc}"
    finally:
        if dg_task is not None and not dg_task.done():
            dg_task.cancel()
        if log_tok is not None and _llm_mod is not None:
            _llm_mod.end_turn_log(log_tok)
    used_model = turn_models[-1] if turn_models else None
    if used_model:
        info["model"] = used_model
    now = time.time()
    latency = round((now - t0) * 1000)
    def _trim_cards(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        main = [c for c in items if (c.get("block") or {}).get("kind") != "wish"][:30]
        wish = [c for c in items if (c.get("block") or {}).get("kind") == "wish"][:3]
        return main + wish

    stored_blocks = [
        {"event": "cards", "data": {"items": _trim_cards(e["data"]["items"])}} if e["event"] == "cards" else e
        for e in sent
    ]
    if opts.persist and sent:
        pipeline.save_messages(conn, turn, sent, now, resume=opts.resume)   # 聊天紀錄存完整候選池，舊串調權重才有得挑
    pipeline.finish_trace(conn, turn, status=status, primary_intent=str(info.get("intent") or ""), recipe="gpa",
                          planned_by="gpa", route_json=info, blocks_json=stored_blocks, latency_ms=latency,
                          first_event_ms=turn.first_event_ms, first_text_ms=turn.first_text_ms)
    done_payload: dict[str, Any] = {
        "turn_id": turn.id, "thread_id": turn.thread_id,
        "status": "cancelled" if status == "cancelled" else "done", "recipe": "gpa",
        "writer": "gpa", "library": False, "candidate_total": None, "personal_sources": [],
        "latency_ms": latency, "cited": [],
    }
    if used_model:
        done_payload["model"] = used_model
    await turn.emit("done", done_payload)
