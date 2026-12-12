"""主聊天的一輪（定稿第 5–9 章；指南 8.2–8.9）。

S1 前處理與 S2 路由（router.route）→ S3 任務圖（planner.plan：固定配方，必要時由規劃 Agent 規劃）→ S4 執行（Executor）
→ S5 撰寫（writer）→ S6 查核（verifier）→ S7 收尾（語境、記憶候選、標題、追蹤紀錄、證據快照）。

整個過程透過 sse.Turn 送出事件。設計重點是大模型很慢時 Demo 仍然要快：
- 第一個事件（status）在任何計算之前送出。
- 路由的模型呼叫有時間上限（ROUTE_LLM_TIMEOUT），逾時改用第一段規則的結果。
- 撰寫 Agent 第一個區塊等太久、模型失敗或超過大模型預算時，改用 writer.template_blocks() 組出回答。
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from gp.runtime import guard, context as ctxmod
from gp import config
from gp.agents import rerank_agent
from gp.runtime import entity, executor, ledger as ledgermod, loop, planner, recipes, resolver, router, sse, timeline, verifier, writer
from gp.runtime.budget import Budget
from gp.runtime.evidence import Evidence
from gp.search import index as gindex
from gp.search import ranking

WRITER_FIRST_S = 30.0     # 撰寫 Agent 第一個區塊的等待上限（推論模型先思考再輸出，帶前文的推薦常超過 15 秒）
WRITER_IDLE_S = 20.0      # 之後每個區塊的等待上限
REWRITE_S = 15.0
EMBED_S = 3.0
EARLY_CARD_RECIPES = ("R1", "R2", "R6", "R7")
EARLY_CARDS = 2
TITLE_S = 8.0
TITLE_MAX = 24
GUEST_MAX = 500
CLARIFY_MAX = 2

# 訪客的聊天串不寫資料庫，語境狀態放在記憶體（指南 12.1）
GUEST_CONTEXT: dict[str, tuple[str, ctxmod.ContextState, float]] = {}

TEXT = {
    "lead": "照你的條件先挑出這幾款，理由馬上補上。",
    "routing": "理解問題中",
    "planning": "安排要查的資料",
    "executing": "查詢資料中",
    "relax_options": "符合這些條件的遊戲太少，要放寬哪一項由你決定：",
    "writing": "整理回答中",
    "cancelled": "已停止",
    "permission_library": "要讀取你的 Steam 收藏，需要先授權。",
    "permission_alerts": "要建立降價提醒，需要先開啟「提醒」權限。",
    "login_required": "登入之後才能使用收藏和使用者檔案。",
    "writer_cut": "回答寫到一半中斷了，上面是已經查核過的部分。",
    "error": "回答時發生錯誤，請再試一次。",
    "result_count": "符合條件的遊戲共有 {{{{{ev}}}}}。",
    "taste_note": ("推薦理由優先用 taste_reason 證據：寫成「你在 X 玩了 {{evN}}，這款和它相似」，"
                   "X 是 taste_reason 的常玩遊戲，時數一定要引用 user_library 的 owned_playtime 證據，不能自己寫數字。"),
}


@dataclass
class TurnOptions:
    account_id: Optional[int] = None
    persist: bool = False                 # 登入的帳號才保存聊天串
    permissions: set[str] = field(default_factory=set)
    handoff: Optional[dict[str, Any]] = None
    use_llm: bool = True
    route_llm: Optional[bool] = None      # 路由是否呼叫模型；None 時跟 use_llm 相同
    own_host: str = ""
    resume: bool = False                  # 接續上一輪（授權、重試、重新查詢、改條件），不再存一筆玩家訊息
    denied: set[str] = field(default_factory=set)      # 玩家這次拒絕的權限
    approval: bool = False                # 這一輪是回覆授權卡片後接續的（工具呼叫型 Agent 可以接手，其他接續仍走原流程）
    ledger_ui: bool = False               # 玩家在條件列改條件：不走路由判斷條件（定稿 14.8）
    clarify_answers: Optional[dict[str, Any]] = None   # 題目編號 → 選項 value；None 代表這一輪不是回答反問


# ---------- 語境 ----------

def load_state(conn, turn: sse.Turn, persist: bool) -> ctxmod.ContextState:
    if persist:
        return ctxmod.load(conn, turn.thread_id)
    hit = GUEST_CONTEXT.get(turn.thread_id)
    return hit[1].model_copy(deep=True) if hit and hit[0] == turn.owner else ctxmod.ContextState()


def save_state(conn, turn: sse.Turn, persist: bool, state: ctxmod.ContextState) -> None:
    if persist:
        ctxmod.save(conn, turn.thread_id, state)
        return
    GUEST_CONTEXT[turn.thread_id] = (turn.owner, state, time.time())
    if len(GUEST_CONTEXT) > GUEST_MAX:
        for k, _ in sorted(GUEST_CONTEXT.items(), key=lambda kv: kv[1][2])[:len(GUEST_CONTEXT) - GUEST_MAX]:
            GUEST_CONTEXT.pop(k, None)


def guest_owns(thread_id: str, owner: str) -> bool:
    hit = GUEST_CONTEXT.get(thread_id)
    return hit is None or hit[0] == owner


def read_profile(conn, account_id: Optional[int]) -> dict[str, Any]:
    if account_id is None:
        return {}
    return {r["key"]: json.loads(r["value_json"]) for r in conn.execute(
        "SELECT key, value_json FROM profile_items WHERE account_id=?", (account_id,))}


def profile_lines(profile: dict[str, Any]) -> list[str]:
    out = []
    for k, v in profile.items():
        if k == "hardware" and isinstance(v, dict):
            v = "、".join(str(x) for x in (v.get("gpu") or v.get("model"), v.get("cpu"),
                                           f"{v['ram_gb']} GB 記憶體" if v.get("ram_gb") else None) if x)
        out.append(f"{k}：{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}")
    return out


# ANS-10：回答用到哪些玩家自己的資料，依實際成功的工具判斷
PERSONAL_LABELS = {"hardware_profile": "你儲存的配備", "hardware_message": "你這次說的配備",
                   "steam_library": "你的 Steam 收藏", "wishlist": "你的願望清單", "profile": "你的個人資料",
                   "alerts": "你的降價提醒"}
PERSONAL_TOOLS = {"user_library": "steam_library", "user_profile": "profile", "alerts": "alerts"}


def personal_sources(nodes: list, hardware_from: Optional[str], permissions: set[str]) -> list[dict[str, str]]:
    ok = [n for n in nodes if n.status == "ok"]
    keys: list[str] = []
    if hardware_from and any(n.tool == "hardware_fit" for n in ok):
        keys.append(f"hardware_{hardware_from}")
    keys += [PERSONAL_TOOLS[n.tool] for n in ok if n.tool in PERSONAL_TOOLS]
    if "wishlist" in permissions and any(n.tool == "budget_plan" and not n.params.get("appids") for n in ok):
        keys.append("wishlist")
    keys = list(dict.fromkeys(keys))
    return [{"source": k.split("_")[0] if k.startswith("hardware_") else k, "label": PERSONAL_LABELS[k]} for k in keys]


# ---------- 任務圖 ----------

HANDOFF_MAX = 6   # 遊戲庫交來前 10 款；主聊天比較前 6 款，撰寫 Agent 的輸入才不會太長


def handoff_graph(appids: list[int]) -> recipes.TaskGraph:
    """遊戲庫交給主聊天的問題：比較這幾款（指南 10.3 的 handoff）。欄位解析器之後再依問句補上需要的面向。"""
    ids = appids[:HANDOFF_MAX]
    nodes = [
        recipes.TaskNode(id="h1", tool="game_facts", params={"appids": ids, "fields": ["basic", "modes", "content"]},
                         label="查詢基本資料"),
        recipes.TaskNode(id="h2", tool="review_stats", params={"appids": ids}, label="查詢評價"),
        recipes.TaskNode(id="h3", tool="review_aspects", params={"appids": ids}, label="查詢評論面向"),
    ]
    available = executor.available_tools()
    g = recipes.TaskGraph(recipes=["RH"], nodes=[n for n in nodes if n.tool in available])
    g.missing = [f"{recipes.TOOL_CODES.get(n.tool)} {n.tool}" for n in nodes if n.tool not in available]
    return g


def recipe_ctx(conn, qs: router.QueryStructure, profile: dict[str, Any], permissions: set[str], *,
               account_id: Optional[int] = None, pre=None) -> dict[str, Any]:
    ctx: dict[str, Any] = {"permissions": permissions, "account_id": account_id}
    gpu = qs.user_context.get("gpu")
    if gpu:
        ctx["hardware"] = {"gpu": gpu.get("model") if isinstance(gpu, dict) else gpu,
                           "laptop": bool(gpu.get("laptop")) if isinstance(gpu, dict) else False}
        ctx["hardware_from"] = "message"
    elif isinstance(profile.get("hardware"), dict):
        ctx["hardware"] = profile["hardware"]
        ctx["hardware_from"] = "profile"
    if pre is not None:
        ctx["memory"] = memory_candidates(pre, qs)
    appids = recipes.resolved_appids(qs)
    if appids:
        marks = ",".join("?" * len(appids))
        rows = conn.execute(f"SELECT appid, parent_appid FROM games WHERE appid IN ({marks}) AND parent_appid IS NOT NULL",
                            appids).fetchall()
        if rows:
            ctx["is_dlc"] = True
            ctx["dlc_parents"] = [r["parent_appid"] for r in rows]
    return ctx


PERMISSION_TEXT = {"alerts": "permission_alerts"}
APPROVAL_TTL_S = 600
# 範圍 → (要做的事, 拒絕後的說明)（定稿 14.8）
APPROVAL = {
    "steam_library": ("讀取你的 Steam 收藏，用來排除已經有的遊戲，並依你玩過的遊戲回答。", "沒有讀取你的收藏，所以結果可能包含你已經有的遊戲。"),
    "wishlist": ("讀取你的願望清單，從裡面挑出預算內的遊戲。", "沒有讀取你的願望清單，你可以直接告訴我想買哪幾款。"),
    "hardware": ("使用你儲存的配備，判斷跑不跑得動。", "沒有使用你的配備，所以只有一般的配備分級說明。"),
    "alerts": ("建立降價提醒，遊戲降到你指定的價格時通知你。", "沒有建立提醒。"),
    "profile_write": ("記住這項偏好，下次不用再講一次。", "沒有記住這項偏好。"),
}

# 這些配方要有一款遊戲才有意義
NEEDS_GAME = ("R1", "R2", "R6", "R7", "R9")
# 沒寫遊戲名稱、但問的是單款遊戲的事情時，指的是上一輪聊到的那款
SINGLE_ASPECT = re.compile(r"多少錢|價格|打折|特價|史低|繁中|中文|字幕|配音|評論|評價|負評|缺點|優點|好玩嗎|值得|值不值|"
                           r"配備|跑得動|跑不跑|顯卡|時數|多久|幾小時|通關|手把|deck|mac|多人|連線|幾個人|內購|課金|難不難|劇情",
                           re.I)
PERSONAL_WORDS = re.compile(r"收藏|我玩過|我的(?:遊玩|口味|喜好|遊戲庫)|遊玩紀錄|依我|根據我|適合我的")
RECOMMEND_WORDS = re.compile(r"推薦|有沒有.{0,12}(?:的|遊戲)|有什麼|有哪些|還有(?:沒有)?別的|其他的|再來|換成|找一款|想玩")


def adapt_recipe(qs: router.QueryStructure, recipe: str, state: ctxmod.ContextState, message: str,
                 stage: str) -> str:
    """配方需要遊戲、這句話卻沒有指到任何一款時的處理：
    1. 規則路由（理解 Agent 沒有跑）時，問的是單款遊戲的面向就沿用焦點遊戲。
    2. 其他情況表示玩家是在找遊戲（「有沒有特價的 RPG」「四個人能玩的」），改成搜尋推薦。"""
    if qs.refine and state.turns and not qs.games:   # 修改上一輪的條件：上一輪的遊戲仍符合就留著
        qs.keep = [a for a in state.turns[-1].get("shown") or [] if a not in qs.exclude][:6]
    has_game = bool(recipes.resolved_appids(qs))
    if recipe == "R3" and len(recipes.resolved_appids(qs)) == 1:
        return "R2"
    if recipe == "R3" and not has_game:
        recipe = "R2"
    if recipe not in NEEDS_GAME or has_game:
        return recipe
    if qs.not_found or qs.not_on_steam:
        return "R0"   # 問的遊戲查不到或不在 Steam：直接說明，不拿別的遊戲硬湊
    if stage != "understand" and state.focus and SINGLE_ASPECT.search(message) and not RECOMMEND_WORDS.search(message):
        qs.games.append(router.GameRef(mention="（上一輪的遊戲）", appid=state.focus[0], conf=0.6,
                                       status="reference_word"))
        return recipe
    if recipe == "R6" and recipes.BUDGET_TALK.search(message):
        return recipe   # 「預算 1,500 怎麼買最划算」沒指定遊戲時，T23 讀願望清單
    if recipe == "R6" and not any(h.field in ("price_state", "discount_pct") for h in qs.hard):
        qs.hard.append(router.Hard(field="price_state", op="in", value=["sale"], label="打折中", source="default"))
    if recipe == "R9" and not any(h.field == "mode" for h in qs.hard):
        qs.hard.append(router.Hard(field="mode", op="in", value=["multiplayer", "coop"], label="多人或合作",
                                   source="default"))
    # 次要意圖裡需要遊戲的配方也一併拿掉，否則會多跑一個「沒有可查的遊戲」的查詢
    qs.intents = [router.IntentW(type="I4", w=1.0)] + [
        i for i in qs.intents if i.type != "I4" and router.INTENT_RECIPE[i.type] not in NEEDS_GAME + ("R3",)]
    return "R4"


# ---------- 輸出 ----------

def evidence_payload(ev: Evidence) -> dict[str, Any]:
    return {"id": ev.id, "display": ev.display, "source": ev.source, "fetched_at": ev.fetched_at, "kind": ev.kind,
            "basis": ev.basis, "appid": ev.appid, "field": ev.field, "tool": ev.tool}


def game_card(conn, ix, appid: int) -> dict[str, Any]:
    """遊戲卡需要的欄位（指南 11.3）。數字直接來自資料庫，不經過模型。"""
    if appid not in ix.pos_of:
        return {"appid": appid}
    i = ix.pos_of[appid]
    nan = lambda x: x != x  # noqa: E731
    out = {"appid": appid, "name": ix.name[i], "price_twd": None if nan(ix.price[i]) else float(ix.price[i]),
           "is_free": bool(ix.is_free[i]), "discount_pct": int(ix.discount[i] or 0),
           "review_pct": None if nan(ix.pct[i]) else round(float(ix.pct[i]), 1), "review_total": int(ix.total[i]),
           "zh_interface": bool(ix.zh_interface[i]), "zh_audio": bool(ix.zh_audio[i]), "deck": str(ix.deck[i] or ""),
           "controller": str(ix.controller[i] or ""), "type": str(ix.type[i]),
           "price_state": [k for k, b in gindex.PRICE_STATES.items() if int(ix.price_bits[i]) & b],
           "low_twd": None if nan(ix.low_twd[i]) else float(ix.low_twd[i]),
           "review_bayes": round(float(ranking.quality(ix, np.array([i]))[0]) * 100, 1) if ix.total[i] else None,
           "header_image": f"https://cdn.akamai.steamstatic.com/steam/apps/{appid}/header.jpg",
           "store_url": f"https://store.steampowered.com/app/{appid}/"}
    row = conn.execute("SELECT price_fetched_at, price_initial_twd, header_image FROM games WHERE appid=?",
                       (appid,)).fetchone()
    if row is not None:
        out["price_fetched_at"] = row["price_fetched_at"]
        out["price_initial_twd"] = row["price_initial_twd"]
        if row["header_image"]:
            out["header_image"] = row["header_image"]
    try:   # 卡片也顯示中文標籤、Steam 評價等級、在線人數和美術圖，和網站其他地方的遊戲卡一樣
        from gp.api import gamepage
        gamepage.card_extras(conn, ix, [out])
    except Exception:   # noqa: BLE001 — 補充欄位失敗時卡片照樣送出
        pass
    return out


def use_loop(qs: router.QueryStructure, opts) -> bool:
    """I14 開放分析交給受控代理迴圈；關掉模型時沒有規劃 Agent，照舊用配方。"""
    return bool(opts.use_llm) and qs.primary == "I14"


def coverage_gaps(graph: recipes.TaskGraph, store: dict[str, Evidence], cited: set[str],
                  card_appids: list[int]) -> list[tuple[str, list[Evidence]]]:
    """ANS-9：多意圖的問題，回答有沒有用到每個意圖的資料。回傳沒用到的 (配方, 該配方的證據)。
    只有提示、沒有資料的配方不算缺漏；同一個工具被兩個配方共用時，引用一次就兩邊都算回答到。"""
    if len(graph.recipes) < 2:
        return []
    shown = set(card_appids)
    out = []
    for r in graph.recipes:
        tools = {n.tool for n in graph.nodes if n.recipe == r}
        part = [e for e in store.values() if e.tool in tools and e.kind != "notice"]
        if not part:
            continue
        if any(e.id in cited or (e.field == "search_result" and e.appid in shown) for e in part):
            continue
        out.append((r, part))
    return out


def card_actions(game: dict[str, Any]) -> list[dict[str, Any]]:
    """PRICE-6：卡片上可以按的動作。按下後前端把 message 當成玩家的話送出，
    走 R11 與授權流程（AGENT-6）：沒有「提醒」權限時先出 approval，同意後才寫入 alerts。"""
    if game.get("is_free") or game.get("price_twd") is None or game.get("type") != "game":
        return []
    return [{"type": "price_alert", "label": "降價時通知我", "appid": game["appid"],
             "message": f"「{game['name']}」降價時提醒我"}]


COMPARE_ROWS = [("price_current", "現價"), ("discount_pct", "折扣"), ("price_low", "史低"), ("review_overall", "總評價"),
                ("language_zh_tw", "繁中"), ("deck_status", "Steam Deck"), ("playtime", "主線時長")]
# CHATA-7：哪些列可以標最佳值。min 越小越好，max 越大越好；其他列（繁中、Deck、時長）沒有好壞
BEST_RULE = {"price_current": min, "price_low": min, "discount_pct": max, "review_overall": max}
# 撰寫 Agent 不需要看到的內部標記
INTERNAL_NOTES = ("permission_required", "uncovered:", "clarify:", "compare_table", "notice:")


def best_column(fld: str, evs: list[Optional[Evidence]]) -> Optional[int]:
    """最佳值的欄位索引（加 1 跳過「項目」）。單位不同、少於兩款有值或平手時回傳 None。"""
    rule = BEST_RULE.get(fld)
    if rule is None:
        return None
    vals = {}
    for i, e in enumerate(evs):
        v = e.value.get("pct") if e is not None and isinstance(e.value, dict) else e.value if e is not None else None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            vals[i] = (float(v), e.unit)
    if len(vals) < 2 or len({u for _, u in vals.values()}) > 1:
        return None
    top = rule(v for v, _ in vals.values())
    hits = [i for i, (v, _) in vals.items() if v == top]
    return hits[0] + 1 if len(hits) == 1 else None


def compare_table(evs: list[Evidence], appids: list[int], names: dict[int, str]) -> Optional[writer.Table]:
    """R3 的比較表由程式組出，儲存格一律是證據佔位符（指南 8.5 R3 的「比較表生成器」）。"""
    apps = [a for a in appids if a in names][:recipes.COMPARE_MAX]
    if len(apps) < 2:
        return None
    first: dict[tuple[int, str], Evidence] = {}
    for e in evs:
        if e.appid and e.kind != "notice":
            first.setdefault((e.appid, e.field), e)
    rows, best = [], []
    for fld, label in COMPARE_ROWS:
        cells = [f"{{{{{first[(a, fld)].id}}}}}" if (a, fld) in first else "—" for a in apps]
        if any(c != "—" for c in cells):
            rows.append([label] + cells)
            best.append(best_column(fld, [first.get((a, fld)) for a in apps]))
    return writer.Table(columns=["項目"] + [names[a] for a in apps], rows=rows, best=best) if rows else None


async def rerank_results(conn, message: str, store, evs: list[Evidence]) -> tuple[list[Evidence], dict[str, Any]]:
    """R4：候選重排子 Agent 從 T3 前 20 名挑 8 款並寫理由。失敗時保留 T3 的原始排序（D20 驗收 7）。"""
    results = [e for e in evs if e.field == "search_result" and e.appid]
    if len(results) < 2:
        return evs, {"status": "skipped"}
    order = [e.appid for e in results][:rerank_agent.MAX_CANDIDATES]
    aspects: dict[int, list[str]] = {}
    for e in evs:
        if e.field.startswith("aspect_") and e.appid and e.kind != "notice":
            aspects.setdefault(e.appid, []).append(e.display)
    picks, why = await rerank_agent.rerank(message, rerank_agent.candidates(conn, order, aspects))
    if not picks:
        return evs, {"status": why}
    pos = {p.appid: i for i, p in enumerate(picks)}
    ranked = sorted(results, key=lambda e: (pos.get(e.appid, len(pos)), order.index(e.appid) if e.appid in order else 99))
    reasons = [store.add(Evidence(tool="rerank_agent", appid=p.appid, field="pick_reason", value=p.reason,
                                  display=p.reason, source="GamePilot", kind="estimate",
                                  basis="候選重排子 Agent 依標籤、評論面向摘要與簡介判斷")) for p in picks]
    # 撰寫 Agent 只看挑中的遊戲：沒挑中的 20 多款候選的面向統計會讓提示變得很長，撰寫常常因此逾時
    cand = set(order)
    others = [e for e in evs if e.field != "search_result" and not (e.appid in cand and e.appid not in pos)]
    ranked = [e for e in ranked if e.appid in pos]
    return others + ranked + reasons, {"status": "ok", "picks": [p.appid for p in picks]}


def keep_top(evs: list[Evidence], n: int) -> list[Evidence]:
    """不重排時（Demo 預設）保留 T3 前 n 款，其餘候選的證據不送給撰寫 Agent，理由同 rerank_results。"""
    order = list(dict.fromkeys(e.appid for e in evs if e.field == "search_result" and e.appid))
    drop = set(order[n:])
    return [e for e in evs if e.appid not in drop]


def next_ev_id(store: dict) -> str:
    nums = [int(k[2:]) for k in store if k[:2] == "ev" and k[2:].isdigit()]
    return f"ev{max(nums, default=0) + 1}"


def fallback_reason(conn, ix, appid: int, ev_id: str = "") -> Optional[Evidence]:
    """沒有理由的卡片用標籤與好評率補一句（ANS-7）。ev_id 要用 evN 格式，前端與查核器只認得這種佔位符。"""
    if appid not in ix.pos_of:
        return None
    i = ix.pos_of[appid]
    from gp.api import gamepage
    rows = [r[0] for r in conn.execute("SELECT tag FROM game_tags WHERE appid=? ORDER BY rank LIMIT 12", (appid,))]
    tags = [gamepage.tag_zh(t) for t in rows if t not in gamepage.GENERIC_TAGS][:3]
    parts = []
    if tags:
        parts.append("、".join(tags))
    if ix.total[i] and ix.pct[i] == ix.pct[i]:
        parts.append(f"好評率 {round(float(ix.pct[i]))}%")
    if not parts:
        return None
    return Evidence(id=ev_id, tool="search_games", appid=appid, field="pick_reason", value={"code": "matches_hard"},
                    display="，".join(parts), source="GamePilot 遊戲庫", kind="aggregate", basis="由遊戲的標籤與好評率產生")


class Emitter:
    """把查核過的區塊轉成 SSE 事件，並記下引用的證據與送出的內容。"""

    def __init__(self, turn: sse.Turn, conn, ix, store: dict[str, Evidence]):
        self.turn, self.conn, self.ix, self.store = turn, conn, ix, store
        self.sent: list[dict[str, Any]] = []
        self.cited: set[str] = set()
        self.card_appids: list[int] = []
        self.reasons: dict[int, str] = {}   # appid → 候選重排子 Agent 寫的推薦理由證據 id
        self.max_cards: Optional[int] = None  # 推薦清單最多幾張卡（ANS-6）

    async def block(self, block: writer.Block) -> None:
        refs = writer.placeholders(block)
        self.cited |= {r for r in refs if r in self.store}
        evidence = {r: evidence_payload(self.store[r]) for r in refs if r in self.store}
        if isinstance(block, writer.Paragraph):
            await self.send("text", {"block": block.model_dump(), "evidence": evidence})
        elif isinstance(block, writer.Card):
            if block.appid in self.card_appids:
                return   # 撰寫前已經先送出這款的卡片
            if self.max_cards is not None and len(self.card_appids) >= self.max_cards:
                return
            self.card_appids.append(block.appid)
            if not block.reason.strip() and self.reasons.get(block.appid) in self.store:
                # 撰寫 Agent 沒寫理由時，用候選重排子 Agent 的理由
                ev_id = self.reasons[block.appid]
                block = block.model_copy(update={"reason": "{{" + ev_id + "}}"})
                self.cited.add(ev_id)
                evidence[ev_id] = evidence_payload(self.store[ev_id])
            if not block.reason.strip():
                ev = fallback_reason(self.conn, self.ix, block.appid, next_ev_id(self.store))
                if ev is not None:   # 兩邊都沒有理由時，用標籤與好評率（ANS-7）
                    self.store[ev.id] = ev
                    block = block.model_copy(update={"reason": "{{" + ev.id + "}}"})
                    self.cited.add(ev.id)
                    evidence[ev.id] = evidence_payload(ev)
            game = game_card(self.conn, self.ix, block.appid)
            await self.send("card", {"block": block.model_dump(), "game": game, "actions": card_actions(game),
                                     "evidence": evidence})
        elif isinstance(block, writer.Table):
            await self.send("table", {"block": block.model_dump(), "evidence": evidence})
        elif isinstance(block, writer.Notice):
            await self.send("notice", {"kind": block.kind, "text": block.text, "data": block.data, "evidence": evidence})
        elif isinstance(block, writer.Followups):
            await self.send("followups", {"items": block.items})

    async def send(self, event: str, data: dict[str, Any]) -> None:
        self.sent.append({"event": event, "data": data})
        await self.turn.emit(event, data)


# ---------- 撰寫 ----------

async def _producer(messages, queue: asyncio.Queue, state: dict[str, Any]) -> None:
    try:
        async for block in writer.stream_blocks(messages, state=state):
            await queue.put(block)
    except Exception as exc:  # 串流中途失敗：已送出的區塊保留，其餘交給範本
        state["ok"], state["reason"] = False, f"exception:{type(exc).__name__}"
    finally:
        await queue.put(None)


async def write_answer(turn: sse.Turn, out: Emitter, vf: verifier.Verifier, budget: Budget, *, messages,
                       evs: list[Evidence], recipe: str, names: dict[int, str], missing: list[str],
                       use_llm: bool, lead_sent: bool = False, count: int = 5) -> dict[str, Any]:
    info: dict[str, Any] = {"writer": "template", "reason": "", "rewrites": 0, "blocks": 0}
    if use_llm and budget.use_llm("撰寫回答"):
        queue: asyncio.Queue = asyncio.Queue()
        state: dict[str, Any] = {}
        task = asyncio.create_task(_producer(messages, queue, state))
        emitted = 0
        try:
            while True:
                if turn.cancel.is_set():
                    break
                wait = WRITER_FIRST_S if emitted == 0 else WRITER_IDLE_S
                getter = asyncio.create_task(queue.get())
                stopper = asyncio.create_task(turn.cancel.wait())
                done, _ = await asyncio.wait({getter, stopper}, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
                stopper.cancel()
                if getter not in done:
                    getter.cancel()
                    info["reason"] = "cancelled" if turn.cancel.is_set() else "timeout"
                    break
                block = getter.result()
                if block is None:
                    info["reason"] = state.get("reason", "") if not state.get("ok") else ""
                    break
                if await _emit_checked(out, vf, budget, block, evs, info):
                    emitted += 1
        finally:
            if not task.done():
                task.cancel()
        info["blocks"] = emitted
        info["bad_lines"] = state.get("bad_lines", 0)
        if emitted:
            info["writer"] = "llm"
            if info["reason"] and not turn.cancel.is_set():
                await out.send("notice", {"kind": "info", "text": TEXT["writer_cut"], "data": {}})
            return info
        if turn.cancel.is_set():
            return info
    else:
        info["reason"] = info["reason"] or ("llm_budget" if use_llm else "llm_off")
    for block in writer.template_blocks(recipe, evs, names, missing, lead_sent=lead_sent, count=count):
        await _emit_checked(out, vf, budget, block, evs, info, allow_rewrite=False)
        info["blocks"] += 1
    return info


async def _emit_checked(out: Emitter, vf: verifier.Verifier, budget: Budget, block: writer.Block,
                        evs: list[Evidence], info: dict[str, Any], allow_rewrite: bool = True) -> bool:
    checked = vf.check(block)
    final = checked.block
    if checked.needs_rewrite and allow_rewrite and budget.use_llm("重寫段落"):
        info["rewrites"] += 1
        try:
            new = await asyncio.wait_for(writer.rewrite_paragraph(checked.original, checked.kept,
                                                                  [v.detail or v.check for v in checked.violations],
                                                                  evs), timeout=REWRITE_S)
        except asyncio.TimeoutError:
            new = None
        if new is not None:
            again = vf.check(new)
            final = again.block if again.block is not None else final
    if final is None:
        return False
    await out.block(final)
    return True


# ---------- 收尾 ----------

def update_context(state: ctxmod.ContextState, qs: router.QueryStructure, card_appids: list[int],
                   result_appids: list[int], *, message: str = "", answer: str = "") -> ctxmod.ContextState:
    games = [g.appid for g in qs.games if g.appid and g.status in ("resolved", "reference_word")]
    # 問單款遊戲時焦點是那一款；推薦清單時焦點是第一張卡
    state.push_focus(games if games else card_appids[:1])
    if card_appids or result_appids:
        state.last_results = (card_appids or result_appids)[:20]
    if not games or not ledgermod.active(state.ledger):
        # 問單款遊戲的事實（「第二款多少錢」）不改變推薦條件，下一句說「再便宜一點」時才接得回推薦清單
        state.ledger = list(qs.ledger) or router.conditions_of(qs.hard, qs.soft)
        state.references = [g.appid for g in qs.references if g.appid]
    state.exclude = list(dict.fromkeys(state.exclude + list(qs.exclude)))[:30]
    state.user_context.update({k: v for k, v in qs.user_context.items() if v})
    state.turn_no += 1
    state.pending_clarify = None
    if message:
        state.push_turn(message, answer, card_appids)
    return state


def answer_text(sent: list[dict[str, Any]]) -> str:
    """這一輪回答的純文字（佔位符換成證據的 display），存進語境給下一輪理解與撰寫參考。"""
    out = []
    for item in sent:
        d = item["data"]
        if item["event"] == "text":
            t = d["block"]["text"]
            for k, ev in (d.get("evidence") or {}).items():
                t = t.replace("{{" + k + "}}", str(ev.get("display", "")))
            out.append(t)
        elif item["event"] in ("card", "cards"):
            items = d.get("items", [])[:6] if item["event"] == "cards" else [d]
            out.extend(f"[卡片] {x.get('game', {}).get('name', '')}" for x in items)
    return " ".join(out)


def history_lines(state: ctxmod.ContextState, ix) -> list[str]:
    """撰寫 Agent 看的前幾輪對話：玩家問了什麼、系統依序顯示了哪些遊戲。"""
    out = []
    for t in state.turns[-3:]:
        shown = [ix.name[ix.pos_of[a]] for a in t.get("shown") or [] if a in ix.pos_of]
        line = f"玩家：{t.get('user', '')}｜系統回答：{t.get('answer', '')[:200]}"
        if shown:
            line += "｜顯示的遊戲依序是：" + "、".join(f"{i}. {n}" for i, n in enumerate(shown, 1))
        out.append(line)
    return out


def rerank_request(message: str, qs: router.QueryStructure, ix=None) -> str:
    """給候選重排子 Agent 的需求：理解 Agent 合併前文後的問題、這一輪生效的條件，
    理解 Agent 點名的遊戲與上一輪的遊戲已經由 T3 放在候選最前面（pin_appids），這裡不列名稱，免得重排子 Agent 把挑選過程抄進理由。"""
    parts = [qs.question or message]
    if qs.search_text and qs.search_text not in parts[0]:
        parts.append(f"玩家要找的內容：{qs.search_text}")
    conds = [h.label for h in qs.hard if h.label] + [s.label for s in qs.soft if s.label]
    if conds:
        parts.append("條件：" + "、".join(conds))
    return "\n".join(parts)


def gpu_name(gpu: dict[str, Any]) -> str:
    """「3060」補上品牌成「RTX 3060」：16 系列以前是 GTX，20 系列以後是 RTX。"""
    model = str(gpu.get("model") or "").strip()
    num = gpu.get("number")
    if gpu.get("vendor") == "nvidia" and model.isdigit() and num:
        return f"{'GTX' if num < 2000 else 'RTX'} {model}"
    return model


def memory_candidate(pre, profile: dict[str, Any]) -> Optional[tuple[str, Any, str]]:
    """訊息裡出現可以記住的配備，而且檔案裡還沒有時，產生確認按鈕（指南 8.9 第 2 點）。"""
    if pre.gpu and pre.gpu.get("model") and "hardware" not in profile:
        name = gpu_name(pre.gpu)
        laptop = bool(pre.gpu.get("laptop"))
        value = {"gpu": f"{name}{' Laptop' if laptop else ''}"}
        return "hardware", value, f"要記住你的顯示卡是{'筆電版的 ' if laptop else ' '}{name} 嗎？"
    return None


NEG_PREFIX = re.compile(r"^(?:不要|不想|別|排除)")
ZH_NEED = {"interface": "繁體中文介面", "subtitles": "繁體中文字幕", "audio": "繁體中文語音"}


def memory_candidates(pre, qs: Optional[router.QueryStructure] = None) -> list[tuple[str, Any, str]]:
    """R11「記住……」：使用者這句話裡可以記住的項目。使用者明確要求，所以檔案裡已經有也重新確認。"""
    out = []
    if qs is not None:
        zh = next((ZH_NEED.get(str(h.value), "繁體中文") for h in qs.hard if h.field == "language_zh_tw"), None)
        if zh:
            out.append(("language_requirement", zh, f"要記住你需要{zh}嗎？"))
        # 否定概念的名稱是「不要恐怖遊戲」，記住時只留題材本身，硬條件與軟偏好重複的只記一次
        avoid = list(dict.fromkeys(NEG_PREFIX.sub("", x) for x in
                                   [h.label for h in qs.hard if h.field == "tags_exclude" and h.label]
                                   + [s.label for s in qs.soft if s.tags_down and not s.tags_up]))
        like = list(dict.fromkeys(s.label for s in qs.soft if s.tags_up))
        if avoid:
            out.append(("excluded_genres", avoid, f"要記住你不玩{'、'.join(avoid)}嗎？"))
        if like:
            out.append(("preferred_genres", like, f"要記住你喜歡{'、'.join(like)}嗎？"))
    if pre.gpu and pre.gpu.get("model"):
        name = gpu_name(pre.gpu)
        laptop = bool(pre.gpu.get("laptop"))
        out.append(("hardware", {"gpu": f"{name}{' Laptop' if laptop else ''}"},
                    f"要記住你的顯示卡是{'筆電版的 ' if laptop else ' '}{name} 嗎？"))
    if pre.price_max is not None:
        out.append(("budget", f"{pre.price_max:g} 元以內", f"要記住你的預算習慣是 {pre.price_max:g} 元以內嗎？"))
    return out


def memory_notice(ev: Evidence) -> Optional[dict[str, Any]]:
    if ev.tool != "user_profile" or ev.field != "memory_confirm":
        return None
    return {"kind": "memory", "text": ev.display, "data": json.loads(ev.basis)}


async def propose_memory(turn: sse.Turn, conn, opts: TurnOptions, cand: tuple[str, Any, str]) -> Optional[dict]:
    key, value, question = cand
    res = await executor.invoke_tool("user_profile", {"action": "propose", "key": key, "value": value,
                                                      "question": question},
                                     executor.ToolContext(conn=conn, account_id=opts.account_id))
    if not res.ok or not res.evidence:
        return None
    ev = res.evidence[0]
    data = json.loads(ev.basis)
    payload = {"kind": "memory", "text": ev.display, "data": data}
    return payload


def fallback_title(message: str) -> str:
    text = " ".join(message.split())
    return text[:80]  # 過長由前端漸隱呈現，不加省略號


async def llm_title(message: str) -> Optional[str]:
    from gp.models import gateway
    msgs = [{"role": "system", "content": "替這段遊戲相關的提問取一個簡短清晰的聊天串標題，使用台灣繁體中文，12 個字以內。"
                                          "用名詞短語或精簡陳述概括主題即可，不要用疑問句、驚嘆語氣、對仗句或空泛形容詞（如「神作」「必玩」）。"
                                          "例如「魂系入門遊戲比較」「雙人合作生存推薦」，不要寫「究竟哪款神作適合你」。"
                                          "不加標點、不加引號，只輸出標題本身。"},
            {"role": "user", "content": message[:300]}]
    try:
        res = await asyncio.wait_for(gateway.chat("small", msgs, max_tokens=40, temperature=0.2, purpose="title"),
                                     timeout=TITLE_S)
    except asyncio.TimeoutError:
        return None
    if not res.ok:
        return None
    title = writer._strip_think(res.text).strip().strip("「」\"'。")
    return title[:TITLE_MAX] if title else None


async def set_title(conn, thread_id: str, message: str, use_llm: bool) -> str:
    message = re.sub(r"@\[([^\]]+)\]\(\d+\)", r"《\1》", message)   # 指定遊戲的標記只留遊戲名，標題才讀得懂
    title = fallback_title(message)
    conn.execute("UPDATE threads SET title=? WHERE id=? AND title=''", (title, thread_id))
    if use_llm:
        better = await llm_title(message)
        if better:
            conn.execute("UPDATE threads SET title=? WHERE id=?", (better, thread_id))
            title = better
    return title


def save_messages(conn, turn: sse.Turn, blocks: list[dict[str, Any]], now: float, resume: bool = False) -> None:
    if not resume:
        conn.execute("INSERT INTO messages(thread_id, turn_id, role, text, blocks_json, created_at) VALUES(?,?,?,?,?,?)",
                     (turn.thread_id, turn.id, "user", turn.message, "[]", turn.created_at))
    text = "\n".join(b["data"]["block"]["text"] for b in blocks if b["event"] == "text")
    conn.execute("INSERT INTO messages(thread_id, turn_id, role, text, blocks_json, created_at) VALUES(?,?,?,?,?,?)",
                 (turn.thread_id, turn.id, "assistant", text, json.dumps(blocks, ensure_ascii=False, default=str), now))
    conn.execute("UPDATE threads SET updated_at=? WHERE id=?", (now, turn.thread_id))


def save_snapshots(conn, turn: sse.Turn, store: dict[str, Evidence], cited: set[str], now: float) -> int:
    n = 0
    for ev_id in sorted(cited):
        ev = store.get(ev_id)
        if ev is None:
            continue
        conn.execute("INSERT OR REPLACE INTO evidence_snapshots(thread_id, turn_id, ev_id, evidence_json, created_at) "
                     "VALUES(?,?,?,?,?)", (turn.thread_id, turn.id, ev_id, ev.model_dump_json(), now))
        n += 1
    return n


def start_trace(conn, turn: sse.Turn, account_id: Optional[int]) -> None:
    conn.execute("INSERT OR IGNORE INTO traces(turn_id, thread_id, account_id, message, created_at) VALUES(?,?,?,?,?)",
                 (turn.id, turn.thread_id, account_id, turn.message, turn.created_at))


def finish_trace(conn, turn: sse.Turn, **cols: Any) -> None:
    sets = ", ".join(f"{k}=?" for k in cols)
    vals = [json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (dict, list)) else v for v in cols.values()]
    conn.execute(f"UPDATE traces SET {sets} WHERE turn_id=?", (*vals, turn.id))


async def ask_approval(turn: sse.Turn, out: Emitter, scope: str) -> None:
    """回合暫停，等玩家同意（AGENT-6；定稿 14.8）。同意或拒絕後由 approval 端點開新的一輪接續。"""
    preview, on_deny = APPROVAL[scope]
    payload = {"approval_id": "ap_" + turn.id, "scope": scope, "action_preview": preview, "on_deny": on_deny,
               "degrade_preview": on_deny, "expires_at": time.time() + APPROVAL_TTL_S,
               "idempotency_key": f"{turn.id}:{scope}"}
    turn.approval = payload
    await out.send("approval", payload)


async def send_guard(out: Emitter, g: guard.GuardResult) -> None:
    await out.send("text", {"block": writer.Paragraph(text=g.reply).model_dump(), "evidence": {}})
    if g.followups:
        await out.send("followups", {"items": g.followups})


async def send_clarify(out: Emitter, questions: list[router.Clarify], state: ctxmod.ContextState, message: str,
                       save) -> None:
    """送出反問（每輪最多兩題），並記住原本的問題：玩家回答或跳過時，用原本的問題繼續這一輪。"""
    questions = questions[:CLARIFY_MAX]
    state.pending_clarify = {"message": message, "questions": [q.model_dump() for q in questions]}
    save(state)
    await out.send("clarify", {"questions": [
        {"id": q.id, "reason": q.reason, "question": q.question, "default": q.default,
         "options": [{"label": o.label, "value": o.value} for o in q.options]} for q in questions]})


async def emit_plan(turn: sse.Turn, graph: recipes.TaskGraph, recipe: str) -> None:
    await turn.emit("plan", {"recipe": recipe, "show": len(graph.nodes) >= 4,
                             "missing": writer.readable_missing(graph.missing),
                             "nodes": [{"id": n.id, "tool": n.tool, "code": recipes.TOOL_CODES.get(n.tool, ""),
                                        "label": n.label or n.tool, "deps": n.deps} for n in graph.nodes]})


def names_for(ix, appids: list[int]) -> dict[int, str]:
    return {a: ix.name[ix.pos_of[a]] for a in appids if a in ix.pos_of}


# ---------- 主流程 ----------

async def query_vector(text: str) -> Optional[np.ndarray]:
    from gp.models import gateway
    try:
        res = await asyncio.wait_for(gateway.embed_game([text], kind="query", purpose="query"), timeout=EMBED_S)
    except asyncio.TimeoutError:
        return None
    if not res.ok or not res.data:
        return None
    return np.asarray(res.data[0], dtype=np.float32)


async def game_query_vector(text: str, model: str = "") -> Optional[np.ndarray]:
    """遊戲向量與名稱向量的查詢向量。和 query_vector 是兩個不同的向量空間：
    這裡是 nemotron（input_type=query），對應 data/vectors_nv 的文件端；query_vector 也是 nemotron（input_type=query），給意圖分類器用。"""
    from gp.models import gateway
    try:
        res = await asyncio.wait_for(gateway.embed_game([text], model=model, kind="query", purpose="query_game"),
                                     timeout=EMBED_S)
    except asyncio.TimeoutError:
        return None
    if not res.ok or not res.data:
        return None
    return np.asarray(res.data[0], dtype=np.float32)


def reviews_conn():
    """評論庫（T3 的面向條件、T4、T5 使用）。檔案不存在時回傳 None，工具會回報資料不足。"""
    from gp import config
    from gp.data import db
    if not config.reviews_db_path().exists():
        return None
    return db.reviews_db(any_thread=True)


def _classifier():
    try:
        from gp.runtime import classifier
        return classifier.get()
    except Exception:  # 模型檔不存在或嵌入模型不一致：只用規則
        return None


def s0_summary(pre) -> dict[str, Any]:
    """追蹤面板的 S0：正規化後的文字與抽出來的欄位，空的欄位不記。"""
    keys = ("command", "mentions", "price_max", "price_min", "is_free", "review_pct_min", "discount_min", "percents",
            "year", "gpu", "platforms", "assumptions", "direct_recipe")
    out = {"text": pre.text, "latency_ms": round(pre.latency_ms, 1)}
    out.update({k: getattr(pre, k) for k in keys if getattr(pre, k, None) not in (None, [], False, "")})
    out["spans"] = [{"kind": sp.kind, "text": pre.text[sp.start:sp.end]} for sp in pre.spans]
    return out


def entity_summary(link) -> dict[str, Any]:
    """追蹤面板的實體連結：每個提及的狀態與前 5 名候選的分數明細。"""
    return {"latency_ms": round(link.latency_ms, 1), "mentions": [
        {"text": m.text, "status": m.status, "appid": m.appid, "reason": m.reason,
         "candidates": [{"appid": c.appid, "name": c.name, "score": round(c.score, 3), "name_sim": round(c.name_sim, 3),
                         "prior": round(c.prior, 3), "context": round(c.context, 3), "dlc": round(c.dlc, 3)}
                        for c in m.candidates[:5]]} for m in link.mentions]}


async def run_turn(turn: sse.Turn, conn, opts: TurnOptions) -> None:
    """一般聊天先交給工具呼叫型 Agent（gp/runtime/agent.py）；Agent 不適用，或還沒送出內容就失敗時，走原流程。"""
    from gp.runtime import agent
    from gp.auth import library_sync
    # 登入時 Steam 資料還沒公開、之後才公開：這輪開始前重讀一次，收藏與遊玩時數才拿得到
    await library_sync.refresh_unreadable(conn, opts.account_id, set(opts.permissions))
    fallback = None
    if agent.enabled(opts):
        fallback = await agent.run(turn, conn, opts)
        if fallback is None:
            return
    await run_pipeline_turn(turn, conn, opts, agent_fallback=fallback)


async def run_pipeline_turn(turn: sse.Turn, conn, opts: TurnOptions,
                            agent_fallback: Optional[dict[str, Any]] = None) -> None:
    from gp.models import gateway
    t0 = time.time()
    route_info: dict[str, Any] = {}
    graph: Optional[recipes.TaskGraph] = None
    exec_res: Optional[executor.ExecResult] = None
    out: Optional[Emitter] = None
    vf: Optional[verifier.Verifier] = None
    budget = Budget()
    status, write_info = "done", {}
    rconn = None
    start_trace(conn, turn, opts.account_id)
    with gateway.collect() as calls:
        try:
            await turn.emit("status", {"stage": "routing", "text": TEXT["routing"]})
            state = load_state(conn, turn, opts.persist)
            profile = read_profile(conn, opts.account_id)
            names = entity.get(conn)
            ix = gindex.get_index(conn)
            message = turn.message
            answers = opts.clarify_answers
            if answers is None and not opts.handoff and not opts.resume:
                g = guard.check(message, state.strikes)
                state.strikes = g.strikes
                if g.blocked:
                    route_info = {"stage": "guard", "recipe": "R13" if g.kind == "policy" else "R0", "primary": g.intent,
                                  "guard": g.kind, "topic": g.topic, "started_at": t0, "marks": {}}
                    out = Emitter(turn, conn, ix, {})
                    await send_guard(out, g)
                    save_state(conn, turn, opts.persist, state)
                    return
            pending = state.pending_clarify if answers is not None else None
            if pending:   # 回答反問：turn.message 只是玩家點的選項，真正要處理的是原本的問題
                message = pending["message"]
            if opts.handoff and opts.handoff.get("ledger"):   # 遊戲庫交接：帳本直接沿用
                state.ledger = [ledgermod.Condition.model_validate(c) for c in opts.handoff["ledger"]]
            # 遊戲庫交接的問題已經知道是哪幾款遊戲，不必等問句向量與模型路由
            handoff = bool(opts.handoff and opts.handoff.get("appids"))
            if opts.use_llm and not handoff:   # qv：意圖分類器；gv：遊戲／名稱向量庫的查詢（兩者都是 nemotron）
                qv, gv = await asyncio.gather(query_vector(message), game_query_vector(message, ix.vector_model))
            else:
                qv = gv = None
            clf = _classifier() if qv is not None else None
            rr = await router.route(conn, message, state=state, names=names, classifier=clf,
                                    use_llm=False if handoff else opts.use_llm if opts.route_llm is None else opts.route_llm,
                                    profile_hardware=profile.get("hardware"),
                                    hardware_permission="hardware" in opts.permissions, trace_id=turn.id,
                                    query_vector=qv, game_vector=gv)
            for c in calls:
                if c.purpose == "route_small":
                    budget.use_small()
                elif c.purpose.startswith(("route", "understand")) and not c.fallback:
                    budget.use_llm(c.purpose)
            asked = writer.requested_count(message)
            if asked:
                rr.qs.output.count = asked
            if opts.ledger_ui:
                rr.qs.clarify, rr.qs.clarify_extra = None, []
            qs, recipe = rr.qs, rr.recipe
            route_info = {"stage": rr.stage, "recipe": recipe, "primary": qs.primary, "latency_ms": round(rr.latency_ms),
                          "qs": qs.model_dump(), "events": rr.events, "started_at": t0,
                          "llm_cache": gateway.cache_enabled(),
                          "s0": s0_summary(rr.pre), "entities": entity_summary(rr.link),
                          "prediction": [[k, round(p, 3)] for k, p in rr.prediction or []],
                          "marks": {"routed": time.time()}}
            out = Emitter(turn, conn, ix, {})
            if qs.primary == "I12" and not recipes.resolved_appids(qs) and not qs.not_found and not qs.not_on_steam \
                    and not opts.handoff and not opts.resume and answers is None \
                    and (rr.stage != "rules" or qs.intents[0].w >= 0.6):
                g = guard.out_of_scope(state.strikes)   # 定稿 12.6：範圍外只回一句，不呼叫大模型
                state.strikes = g.strikes
                route_info["guard"] = g.kind
                await send_guard(out, g)
                save_state(conn, turn, opts.persist, state)
                return
            state.strikes = 0
            if recipe in ("R4", "R5"):
                out.max_cards = qs.output.count
            keep_state = lambda s: save_state(conn, turn, opts.persist, s)  # noqa: E731
            if pending:
                router.apply_answers(qs, pending["questions"], answers, state.turn_no + 1)
            elif not opts.handoff and not qs.clarify and not recipes.resolved_appids(qs):
                vague = router.vague_clarify(message) if not profile and not state.turns else []
                ask = router.interpretation_clarify(message) if qs.primary in ("I4", "I5") else None
                if vague or ask:
                    qs.clarify, qs.clarify_extra = (vague[0], vague[1:]) if vague else (ask, [])
            if qs.clarify and not opts.handoff:
                await send_clarify(out, [qs.clarify] + qs.clarify_extra, state, message, keep_state)
                status = "clarify"
                return
            if not opts.handoff:
                recipe = adapt_recipe(qs, recipe, state, message, rr.stage)
                route_info["recipe"] = recipe
            answered = list(qs.ledger)   # 回答反問時帶著假設說明的條件
            if opts.ledger_ui:
                qs.ledger, qs.confirm = list(state.ledger), ledgermod.confirm_sentence(state.ledger, state.turn_no + 1)
                qs.hard, qs.soft = router.hard_view(state.ledger), router.soft_view(state.ledger)
                qs.refine = True
            else:
                router.sync_ledger(qs, state, recipes.R4_DEFAULTS if recipe == "R4" else None)
            if answered:
                notes_by_key = {ledgermod.key_of(c): c for c in answered if c.explain}
                qs.ledger = [c.model_copy(update={"origin": "default", "explain": notes_by_key[ledgermod.key_of(c)].explain})
                             if ledgermod.key_of(c) in notes_by_key else c for c in qs.ledger]
                qs.confirm = ledgermod.confirm_sentence(qs.ledger, state.turn_no + 1)
            route_info["qs"] = qs.model_dump()
            if qs.ledger:
                await out.send("ledger", {"conditions": ledgermod.out(qs.ledger), "confirm": qs.confirm})
            if qs.confirm:
                await out.send("notice", {"kind": "assumption", "text": qs.confirm, "data": {}})
            await turn.emit("status", {"stage": "planning", "text": TEXT["planning"]})
            available = executor.available_tools()
            rctx = recipe_ctx(conn, qs, profile, opts.permissions, account_id=opts.account_id, pre=rr.pre)
            route_info["hardware_from"] = rctx.get("hardware_from")
            pr: Optional[planner.PlanResult] = None
            if opts.handoff and opts.handoff.get("appids"):
                ids = [int(a) for a in opts.handoff["appids"]][:HANDOFF_MAX]
                graph, recipe = handoff_graph(ids), "RH"
                route_info["recipe"] = recipe
                # 交接的遊戲當作這一輪問到的遊戲，欄位解析器才會依問句補上面向（例如「耐玩」補內容量）
                qs.games = [router.GameRef(mention=str(a), appid=a, conf=1.0) for a in ids]
                graph = resolver.resolve(graph, qs, message, available, rctx).graph
            elif use_loop(qs, opts):
                # AGENT-7：規劃與執行一起在迴圈裡做，這裡只先放一張空的任務圖
                pr = planner.PlanResult(graph=recipes.TaskGraph(recipes=["LOOP"]), recipe="LOOP", planned_by="loop")
                graph = pr.graph
                route_info["planner"] = {"planned_by": "loop", "recipe": "LOOP", "plans": 0, "attempts": []}
                route_info["recipe"] = "LOOP"
            else:
                pr = await planner.plan(qs, message, recipe, available, rctx, permissions=set(opts.permissions),
                                        budget=budget, names=names_for(ix, recipes.resolved_appids(qs)),
                                        use_llm=opts.use_llm)
                graph = pr.graph
                route_info["planner"] = {"planned_by": pr.planned_by, "recipe": pr.recipe, "plans": pr.plans,
                                         "attempts": pr.attempts}
                if pr.planned_by == "fallback":
                    recipe = pr.recipe
                route_info["recipe"] = pr.recipe
            if "clarify:hardware" in graph.notes and not opts.handoff and not pending:
                await send_clarify(out, [router.hardware_clarify()], state, message, keep_state)
                status = "clarify"
                return
            budget.set_recipes(graph.recipes or [recipe], len(graph.nodes))
            if pr is not None and pr.planned_by == "llm":
                budget.set_recipes(["LLM"], len(graph.nodes))
            for note in graph.notes:
                if note.startswith("permission_required:") and opts.account_id is not None:
                    scope = note.split(":", 1)[1]
                    if scope in APPROVAL and scope not in opts.denied:
                        await ask_approval(turn, out, scope)
                        status = "awaiting_input"
                        return
            if not (pr is not None and pr.planned_by == "loop"):
                await emit_plan(turn, graph, route_info.get("recipe", recipe))
            for note in graph.notes:
                if note.startswith("notice:"):
                    await out.send("notice", {"kind": "info", "text": note.split(":", 1)[1], "data": {}})
                if note.startswith("permission_required:"):
                    scope = note.split(":", 1)[1]
                    login = opts.account_id is None
                    if scope in opts.denied and scope in APPROVAL:
                        await out.send("notice", {"kind": "info", "text": APPROVAL[scope][1], "data": {"scope": scope}})
                        continue
                    await out.send("notice", {"kind": "permission", "text": TEXT["login_required" if login else
                                                                                  PERMISSION_TEXT.get(scope, "permission_library")],
                                              "data": {"scope": scope, "login": login}})
            route_info["marks"]["planned"] = time.time()
            await turn.emit("status", {"stage": "executing", "text": TEXT["executing"]})
            extra: dict[str, Any] = {"message": message}
            search_text = qs.search_text or (qs.question if qs.question != message else "")
            if search_text and opts.use_llm and any(n.tool == "search_games" for n in graph.nodes):
                # 接續前文的句子（「再便宜一點」）本身沒有內容，語意搜尋改用理解 Agent 合併前文後的描述
                sv = await game_query_vector(search_text, ix.vector_model)
                if sv is not None:
                    gv = sv
            if gv is not None:
                extra["query_vector"] = gv   # T1、T3 用：遊戲／名稱向量空間
            if qv is not None:
                extra["text_query_vector"] = qv   # T19 知識庫用：qwen3
            rconn = reviews_conn()
            if rconn is not None:
                extra["reviews_conn"] = rconn
            tctx = executor.ToolContext(conn=conn, account_id=opts.account_id, permissions=set(opts.permissions),
                                        extra=extra)

            async def forward(kind: str, payload: dict[str, Any]) -> None:
                if kind in ("step", "tool"):
                    await turn.emit(kind, payload)
            if pr is not None and pr.planned_by == "loop":
                lr = await loop.run_loop(qs, message, available, rctx, permissions=set(opts.permissions), budget=budget,
                                         names=names_for(ix, recipes.resolved_appids(qs)), tctx=tctx, emit=forward,
                                         cancel=turn.cancel)
                route_info["loop"] = {"steps": lr.steps, "finished": lr.finished, "stop": lr.stop_reason}
                graph, exec_res = lr.graph, lr.exec
                if not lr.graph.nodes and not turn.cancel.is_set():
                    # 第一步就失敗：改用一次排好任務圖的規劃 Agent，再不行用最接近的配方
                    pr = await planner.plan(qs, message, recipe, available, rctx, permissions=set(opts.permissions),
                                            budget=budget, names=names_for(ix, recipes.resolved_appids(qs)),
                                            use_llm=opts.use_llm)
                    graph = pr.graph
                    route_info["planner"].update(fallback_from_loop=pr.planned_by)
                    await emit_plan(turn, graph, pr.recipe)
                    exec_res = await executor.Executor(tctx, budget=budget, on_event=forward, cancel=turn.cancel).run(graph)
            else:
                exe = executor.Executor(tctx, budget=budget, on_event=forward, cancel=turn.cancel)
                exec_res = await exe.run(graph)
            if exec_res.cancelled or turn.cancel.is_set():
                status = "cancelled"
                return
            # LLM 規劃的任務圖有節點沒有取得資料時，重新規劃一次（每輪最多規劃兩次）
            if pr is not None and pr.planned_by == "llm":
                again = await planner.replan(pr, qs, message, available, rctx, exec_res,
                                             permissions=set(opts.permissions), budget=budget,
                                             names=names_for(ix, recipes.resolved_appids(qs)))
                route_info["planner"].update(plans=pr.plans, attempts=pr.attempts)
                if again is not None:
                    graph = again
                    route_info["planner"]["replanned"] = True
                    await emit_plan(turn, graph, "LLM")
                    exec_res = await executor.Executor(tctx, budget=budget, on_event=forward,
                                                       cancel=turn.cancel).run(graph)
                    if exec_res.cancelled or turn.cancel.is_set():
                        status = "cancelled"
                        return
            evs_all = exec_res.store.all()
            route_info["marks"]["executed"] = time.time()
            if ("R4" in graph.recipes or "R5" in graph.recipes) and opts.use_llm and config.get_settings().rerank_enabled:
                evs_all, route_info["rerank"] = await rerank_results(conn, rerank_request(message, qs, ix), exec_res.store,
                                                                     evs_all)
            elif "R4" in graph.recipes or "R5" in graph.recipes:
                evs_all = keep_top(evs_all, qs.output.count)
                route_info["rerank"] = {"status": "disabled"}
            store = {e.id: e for e in evs_all}
            out.store = store
            evs = list(store.values())
            app_ids = list(dict.fromkeys(e.appid for e in evs if e.appid))
            name_map = {a: ix.name[ix.pos_of[a]] for a in app_ids[:40] if a in ix.pos_of}
            missing = writer.readable_missing(graph.missing + exec_res.missing)
            plines = profile_lines(profile)
            vf = verifier.Verifier(store, message=message,
                                   allowed_text=verifier.allowed_text_from(qs, plines) + missing + [qs.confirm],
                                   allowed_appids=set(app_ids) | set(recipes.resolved_appids(qs)) | set(state.focus),
                                   matcher=verifier.matcher_for(names), own_host=opts.own_host,
                                   freshness={k: v.get("freshness", "") for k, v in executor.tool_spec_fields().items()})
            # 問特定遊戲時，先送出遊戲卡（價格、好評率直接來自資料庫），撰寫 Agent 還在寫的時候畫面就有內容
            if recipe in EARLY_CARD_RECIPES:
                for appid in recipes.resolved_appids(qs)[:EARLY_CARDS]:
                    if appid in ix.pos_of:
                        await out.block(writer.Card(appid=appid))
            for e in evs:
                if e.field == "price_chart":
                    await out.send("chart", {"appid": e.appid, "kind": "price_history", "evidence_id": e.id, **e.value})
                    out.cited.add(e.id)
            notes = [n for n in graph.notes if not n.startswith(INTERNAL_NOTES)]
            lead = recipe in ("R4", "R5") and any(e.field == "search_result" for e in evs)
            if lead:   # AGENT-2：工具完成就先送第一句，不等模型
                await out.send("text", {"block": writer.Paragraph(text=TEXT["lead"]).model_dump(), "evidence": {}})
                notes.append("畫面已經先顯示開場句，不要再寫開場，直接從遊戲卡開始。")
                route_info["candidate_total"] = int(ranking.filter_candidates(ix, router.to_ranking_query(qs))[0].size)
            if any(e.field == "price_chart" for e in evs):
                notes.append("畫面已經顯示價格走勢圖，不要逐筆重述歷史價格。")
            notes += [f"畫面已經顯示提示「{n.split(':', 1)[1]}」，不要再用 notice 區塊寫一次" for n in graph.notes
                      if n.startswith("notice:")]
            if route_info.get("rerank", {}).get("status") == "ok":
                notes.append(f"search_result 已經依符合程度重新排序，依序推薦前 {min(qs.output.count, rerank_agent.PICKS)} 款，"
                             "每款一張卡；明顯不符合玩家條件的就不要列，寧可少列；推薦理由引用 pick_reason 證據")
            if "compare_table" in graph.notes:
                table = compare_table(evs, recipes.resolved_appids(qs) or app_ids, name_map)
                if table is not None:
                    await out.block(table)
                    notes.append("畫面已經先顯示比較表，不要再輸出表格，直接寫差異重點與建議")
            proposed = False
            for e in evs:
                payload = memory_notice(e)
                if payload:
                    await out.send("notice", payload)
                    proposed = True
            relax = next((e for e in evs if e.field == "constraint_diagnosis" and e.value.get("plans")), None)
            if relax is not None:
                await out.send("notice", {"kind": "relax_options", "text": TEXT["relax_options"], "data": relax.value})
                notes.append("畫面已經列出放寬方案讓玩家選，不要自行放寬條件，也不要再列一次方案")
            no_taste = next((e for e in evs if e.field == "taste_unavailable"), None)
            # 只有 personal=True 的 T3 會產生這筆提示；玩家沒提到自己的收藏時，每輪都跳這句只是干擾
            if no_taste is not None and PERSONAL_WORDS.search(message):
                await out.send("notice", {"kind": "info", "text": no_taste.display, "data": {"reason": no_taste.basis}})
                notes.append(f"畫面已經顯示提示「{no_taste.display}」，不要再用 notice 區塊寫一次")
            if any(e.field == "taste_reason" for e in evs):
                notes.append(TEXT["taste_note"])
            # 面向理由（T3）由程式算出，優先於重排 Agent 的理由
            ordered = sorted((e for e in evs if e.field == "pick_reason" and e.appid), key=lambda e: e.tool == "search_games")
            out.reasons = {e.appid: e.id for e in ordered}
            asks = [recipes.RECIPE_ASKS[r] for r in graph.recipes if r in recipes.RECIPE_ASKS]
            if len(asks) > 1:
                notes.append(f"玩家這句同時問了 {len(asks)} 件事：" + "、".join(asks) + "。每一件都要回答到，順序照玩家的問法")
            await turn.emit("status", {"stage": "writing", "text": TEXT["writing"]})
            wrecipe = "LLM" if pr is not None and pr.planned_by in ("llm", "loop") else recipe
            msgs = writer.build_messages(message, qs, wrecipe, evs, profile=plines, missing=missing, notes=notes,
                                         names=name_map, history=history_lines(state, ix))
            write_info = await write_answer(turn, out, vf, budget, messages=msgs, evs=evs, recipe=wrecipe,
                                            names=name_map, missing=missing, use_llm=opts.use_llm, lead_sent=lead,
                                            count=qs.output.count)
            if turn.cancel.is_set():
                status = "cancelled"
                return
            gaps = coverage_gaps(graph, store, out.cited, out.card_appids)
            route_info["coverage"] = {"recipes": list(graph.recipes), "gaps": [g for g, _ in gaps]}
            for _, part in gaps:
                # 撰寫 Agent 漏掉的意圖，用程式模板補上那部分的資料（ANS-9）
                for block in writer.template_blocks(recipe, part, name_map, [], lead_sent=True, count=qs.output.count,
                                                    tail=False):
                    await _emit_checked(out, vf, budget, block, part, write_info, allow_rewrite=False)
            # 收尾：語境狀態與記憶候選
            results = [e.appid for e in evs if e.field == "search_result" and e.appid]
            save_state(conn, turn, opts.persist, update_context(state, qs, out.card_appids, results, message=message,
                                                                answer=answer_text(out.sent)))
            if opts.account_id is not None and not proposed:
                cand = memory_candidate(rr.pre, profile)
                if cand:
                    payload = await propose_memory(turn, conn, opts, cand)
                    if payload:
                        await out.send("notice", payload)
        except Exception as exc:  # 任何未預期的錯誤都要結束這一輪，前端才不會一直等
            status = "error"
            route_info["exception"] = f"{type(exc).__name__}: {exc}"
            await turn.emit("error", {"code": "internal", "retryable": True, "message": TEXT["error"]})
        finally:
            if rconn is not None:
                rconn.close()
            now = time.time()
            sent = out.sent if out else []
            store = out.store if out else {}
            if opts.persist and (status != "error" or sent):   # 中斷前送出的段落要留下（CHATA-2）
                save_messages(conn, turn, sent, now, resume=opts.resume)
                if out:
                    save_snapshots(conn, turn, store, out.cited, now)
            vsum = vf.summary() if vf else {"violations": [], "counts": {}, "total": 0}
            latency = round((now - t0) * 1000)
            if agent_fallback:   # Agent 失敗後改走原流程：失敗經過與它的模型呼叫一起留在追蹤紀錄
                route_info["agent_fallback"] = agent_fallback
            # 階段計時：舊流程沒有逐步記錄，用 marks 換成同一種清單；Agent 先失敗時它自己的 timeline 在 agent_fallback 裡
            origin = (agent_fallback or {}).get("started_at") or t0   # 這一輪真正開始的時間（Agent 先失敗時比 t0 早）
            route_info["timeline"] = timeline.from_marks(t0, route_info.get("marks") or {}, now, origin=origin)
            route_info["timing"] = {**timeline.summary(route_info["timeline"]), "total_ms": round((now - origin) * 1000),
                                    "first_event_ms": None if turn.first_event_ms is None else round(turn.first_event_ms),
                                    "first_text_ms": None if turn.first_text_ms is None else round(turn.first_text_ms)}
            finish_trace(conn, turn, status=status, primary_intent=route_info.get("primary", ""),
                         recipe=route_info.get("recipe", ""),
                         planned_by=(route_info.get("planner") or {}).get("planned_by", "recipe"), route_json=route_info,
                         graph_json=graph.model_dump() if graph else {},
                         nodes_json=[r.as_dict() for r in exec_res.nodes.values()] if exec_res else [],
                         model_calls_json=[c.as_dict() if hasattr(c, "as_dict") else c.__dict__ for c in calls],
                         verifier_json={**vsum, "writer": write_info}, blocks_json=sent,
                         budget_json=budget.summary(), violations=vsum["total"], latency_ms=latency,
                         first_event_ms=turn.first_event_ms, first_text_ms=turn.first_text_ms)
            if status == "cancelled":
                await turn.emit("status", {"stage": "cancelled", "text": TEXT["cancelled"]})
            if status != "error":
                qd = route_info.get("qs") or {}
                await turn.emit("done", {"turn_id": turn.id, "thread_id": turn.thread_id, "status": status,
                                         "recipe": route_info.get("recipe", ""),
                                         "library": bool(qd.get("hard") or qd.get("keywords") or qd.get("soft"))
                                         and graph is not None and any(n.tool == "search_games" for n in graph.nodes),
                                         "candidate_total": route_info.get("candidate_total"),
                                         "personal_sources": personal_sources(
                                             list(exec_res.nodes.values()) if exec_res else [],
                                             route_info.get("hardware_from"), opts.permissions),
                                         "latency_ms": latency, "cited": sorted(out.cited) if out else []})
