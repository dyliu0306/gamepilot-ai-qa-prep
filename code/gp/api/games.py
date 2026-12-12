"""站內遊戲資料（LIBA-7、LIBA-8）：詳細頁與名稱搜尋。

詳細頁的數字直接取自 T2、T4、T5、T7、T10 的證據，所以和主聊天回答的數字相同。
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request

from gp.api import library as lib
from gp.api import schemas
from gp.api.deps import current_session, get_conn
from gp.auth.accounts import Session
from gp.search import index as gindex

router = APIRouter(prefix="/api/games")
FACT_GROUPS = ["basic", "languages", "platforms", "modes", "requirements", "content", "features", "tags"]


@router.get("/search", response_model=schemas.GameSearchOut, response_model_exclude_unset=True)
def search_names(q: str = "", limit: int = 8, conn=Depends(get_conn)):
    """中英文名稱與別名搜尋，「法環」找得到艾爾登法環。"""
    from gp.runtime import entity
    q = q.strip()[:40]
    items = entity.suggest(entity.get(conn), q, limit=max(1, min(limit, 20))) if q else []
    if items:   # 搜尋框的下拉選單要顯示封面、年份和價格
        ids = [i["appid"] for i in items]
        rows = {r["appid"]: r for r in conn.execute(
            f"SELECT appid, header_image, release_year, price_twd, is_free, discount_pct FROM games "
            f"WHERE appid IN ({','.join('?' * len(ids))})", ids)}
        for i in items:
            r = rows.get(i["appid"])
            if r is not None:
                i.update(header_image=r["header_image"], year=r["release_year"], price_twd=r["price_twd"],
                         is_free=bool(r["is_free"]), discount_pct=r["discount_pct"] or 0)
    return {"items": items}


@router.get("/deals", response_model=schemas.GameDealsOut, response_model_exclude_unset=True)
def deals(limit: int = 12, conn=Depends(get_conn)):
    """主聊天空白頁的「今天的特價」：現在有折扣、評論 1,000 篇以上、貝氏好評率 85% 以上的遊戲，依評論數排序。

    只讀索引，不碰玩家的遊戲庫條件，所以訪客也能看。
    """
    import numpy as np
    from gp.search import ranking
    ix = gindex.get_index(conn)
    allidx = np.arange(len(ix.appids))
    q = ranking.quality(ix, allidx)
    keep = ((ix.discount > 0) & (ix.type == "game") & (ix.total >= 1000) & (q >= 0.85)
            & (ix.required_age < 18) & (ix.price == ix.price))
    idx = allidx[keep]
    idx = idx[np.argsort(-ix.total[idx], kind="stable")][: max(1, min(limit, 24))]
    items = []
    for i in idx:
        appid = int(ix.appids[i])
        items.append({
            "appid": appid, "name": ix.name[i], "type": str(ix.type[i]), "is_free": bool(ix.is_free[i]),
            "price_twd": float(ix.price[i]), "discount_pct": int(ix.discount[i] or 0),
            "review_total": int(ix.total[i]), "review_bayes": round(float(q[i]) * 100, 1),
            "price_state": [k for k, b in gindex.PRICE_STATES.items() if int(ix.price_bits[i]) & b],
            "low_twd": None if ix.low_twd[i] != ix.low_twd[i] else float(ix.low_twd[i]),
            "header_image": f"https://cdn.akamai.steamstatic.com/steam/apps/{appid}/header.jpg",
        })
    return {"items": lib.enrich(conn, items)}


@router.get("/sale", response_model=schemas.GameSaleOut, response_model_exclude_unset=True)
def sale(sort: str = "popular", only_low: bool = False, max_price: Optional[float] = None, zh: bool = False,
         deck: bool = False, min_reviews: int = 200, offset: int = 0, limit: int = 48, conn=Depends(get_conn)):
    """特價頁：現在有折扣的遊戲。sort 是 popular 評論數、discount 折扣、price 現價、rating 好評率、ending 快結束。

    只讀索引，不碰玩家遊戲庫的條件，所以和遊戲庫的篩選互不影響。
    """
    import numpy as np
    from gp.api import gamepage
    from gp.search import ranking
    ix = gindex.get_index(conn)
    allidx = np.arange(len(ix.appids))
    q = ranking.quality(ix, allidx)
    keep = ((ix.discount > 0) & (ix.type == "game") & ~ix.delisted & (ix.required_age < 18) & (ix.price == ix.price)
            & (ix.total >= max(0, min_reviews)))
    if only_low:
        keep &= (ix.price_bits & gindex.PRICE_STATES["low"]) > 0
    if max_price is not None:
        keep &= ix.price <= max_price
    if zh:
        keep &= ix.zh_interface
    if deck:
        keep &= ix.deck == "verified"
    idx = allidx[keep]
    if sort == "ending":
        ends = {r["appid"]: r["discount_end_at"] for r in conn.execute(
            "SELECT appid, discount_end_at FROM games WHERE discount_pct > 0 AND discount_end_at IS NOT NULL")}
        key = np.array([ends.get(int(ix.appids[i]), 1e12) for i in idx])
    else:
        key = {"discount": -ix.discount[idx], "price": ix.price[idx], "rating": -q[idx]}.get(sort, -ix.total[idx].astype(float))
    idx = idx[np.argsort(key, kind="stable")]
    page = [int(ix.appids[i]) for i in idx[max(0, offset): max(0, offset) + max(1, min(limit, 96))]]
    return {"total": int(len(idx)), "offset": offset, "items": gamepage.cards(conn, ix, page)}


@router.get("/home", response_model=schemas.GameHomeOut, response_model_exclude_unset=True)
def home(conn=Depends(get_conn)):
    """首頁：焦點輪播、貨架與依類型逛。只讀索引，訪客也能看。"""
    from gp.api import gamepage
    return gamepage.home(conn)


def _sse(event: str, data: Any) -> str:
    import json
    body = json.dumps(data, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return f"event: {event}\ndata: {body}\n\n"


@router.get("/{appid}/stream")
async def game_stream(appid: int, request: Request):
    """詳細頁分段串流（SSE）：core 先到，前端立刻有名稱、價格、介紹和媒體；history、aspects、related 算完再補。
    每個事件的 data 是那一段的欄位，前端併進同一份資料；最後送 done。找不到遊戲送 error（status 404）。
    連線在串流途中自己開，不用依賴會在回應開始就關掉的 get_conn。"""
    from fastapi.responses import StreamingResponse

    from gp.api import gamepage
    from gp.data import db

    async def gen():
        conn = db.demo_db(any_thread=True)
        got = False
        try:
            async for name, part in gamepage.page_parts(conn, appid):
                if await request.is_disconnected():
                    return
                got = True
                yield _sse(name, part)
            yield _sse("done", {}) if got else _sse("error", {"status": 404})
        except Exception:  # noqa: BLE001 串流中途出錯不能讓連線卡著，前端靠 error 事件顯示重試
            yield _sse("error", {"status": 500})
        finally:
            conn.close()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/{appid}/engage")
async def game_engage(appid: int, session: Optional[Session] = Depends(current_session), conn=Depends(get_conn)):
    """遊戲頁價格欄下方的投入預估：依登入者的遊戲庫估會玩多久、超過主線的機率、入坑風險與口味契合。

    和聊天用同一個 assistant/gpa/engage.py；訪客或沒公開遊戲庫時只回同款玩家的一般時數（reason=login）。"""
    import asyncio

    from gp.auth import accounts
    from gp.runtime import gpa_bridge
    ag = await gpa_bridge.get_agent()
    owned: dict = {}
    if session is not None:
        owned = gpa_bridge._owned(conn, session.effective_id, accounts.permissions(conn, session.effective_id))
    from gpa import engage
    est = await asyncio.to_thread(engage.estimate, ag.kb, owned, int(appid))
    if est is None:
        raise HTTPException(404, detail={"error": "not_found", "message": "找不到這款遊戲"})
    return est


@router.get("/{appid}/reviews/digest")
async def game_reviews_digest(appid: int, rebuild: int = 0, conn=Depends(get_conn)):
    """取得或背景生成單款遊戲的 AI 口碑總結（硬儲存於 data/review_digest.db）。"""
    from gp.data import odd_games
    if odd_games.is_hidden(conn, appid):
        raise HTTPException(404, detail={"error": "not_found", "message": "資料庫沒有這款遊戲"})
    from gp.api import review_insights
    return review_insights.get_digest_response(appid, rebuild=bool(rebuild))


@router.get("/{appid}/reviews")
async def game_reviews_list(
    appid: int,
    stance: str = "all",
    tier: str = "all",
    aspect: str = "",
    lang: str = "all",
    q: str = "",
    sort: str = "helpful",
    show_memes: int = 0,
    offset: int = 0,
    limit: int = 8,
    conn=Depends(get_conn),
):
    """互動式評論探索器：支援推薦傾向、遊玩時數、面向、語系、關鍵字搜尋、排序與隱藏玩梗短評。"""
    from gp.data import odd_games
    if odd_games.is_hidden(conn, appid):
        raise HTTPException(404, detail={"error": "not_found", "message": "資料庫沒有這款遊戲"})
    from gp.api import review_insights
    return review_insights.query_reviews(
        appid,
        stance=stance,
        tier=tier,
        aspect=aspect,
        lang=lang,
        q=q,
        sort=sort,
        show_memes=bool(show_memes),
        offset=offset,
        limit=limit,
    )


@router.get("/{appid}/page", response_model=schemas.GamePageOut, response_model_exclude_unset=True)
async def game_page(appid: int, conn=Depends(get_conn)):
    """遊戲詳細頁需要的全部資料，值都是可以直接顯示的中文標籤（gp/api/gamepage.py）。"""
    from gp.api import gamepage
    out = await gamepage.page(conn, appid)
    if out is None:
        raise HTTPException(404, detail={"error": "not_found", "message": "資料庫沒有這款遊戲"})
    return out


def _collect(evidence: list) -> tuple[dict[str, Any], dict[str, float]]:
    values: dict[str, Any] = {}
    fetched: dict[str, float] = {}
    for e in evidence:
        if e.kind == "notice":
            continue
        if e.field in values:
            cur = values[e.field]
            values[e.field] = (cur if isinstance(cur, list) else [cur]) + [e.value]
        else:
            values[e.field] = e.value
        if e.fetched_at:
            fetched[e.field] = e.fetched_at
    return values, fetched


@router.get("/{appid}", response_model=schemas.GameDetailOut, response_model_exclude_unset=True)
async def detail(appid: int, request: Request, conditions: bool = False, conn=Depends(get_conn),
                 session: Optional[Session] = Depends(current_session)):
    """conditions=true 時附上這款遊戲對目前遊戲庫條件的符合情形。"""
    from gp.data import db
    from gp.runtime import executor
    ix = gindex.get_index(conn)
    if appid not in ix.pos_of:
        raise HTTPException(404, detail={"error": "not_found", "message": "資料庫沒有這款遊戲"})
    rconn = db.reviews_db()
    ctx = executor.ToolContext(conn=conn, extra={"reviews_conn": rconn, "index": ix})
    calls = [("game_facts", {"appids": [appid], "fields": FACT_GROUPS}), ("review_stats", {"appids": [appid]}),
             ("review_aspects", {"appids": [appid]}), ("price", {"appids": [appid]}),
             ("playtime_estimate", {"appids": [appid]})]
    evidence = []
    try:
        for name, params in calls:
            evidence += (await executor.invoke_tool(name, params, ctx)).evidence
    finally:
        rconn.close()
    values, fetched = _collect(evidence)
    aspects = {k.removeprefix("aspect_"): v for k, v in values.items() if k.startswith("aspect_")}
    row = conn.execute("SELECT visible, has_purchase_option, is_free, discount_end_at, price_fetched_at, header_image "
                       "FROM games WHERE appid=?", (appid,)).fetchone()
    price = {k: values.get(k) for k in ("price_current", "price_initial", "discount_pct", "price_low", "price_vs_low")}
    out: dict[str, Any] = {
        "appid": appid, "name": ix.name[ix.pos_of[appid]], "short_desc": values.get("short_desc"),
        "header_image": row["header_image"] if row else None, "store_url": f"https://store.steampowered.com/app/{appid}/",
        "price": {**price, "purchase_state": lib.purchase_state(row), "discount_end_at": row["discount_end_at"] if row else None,
                  "price_as_of": row["price_fetched_at"] if row else None},
        "reviews": {"overall": values.get("review_overall"), "recent_30d": values.get("review_recent_30d"),
                    "by_playtime": values.get("review_by_playtime")},
        "aspects": aspects, "playtime": values.get("playtime"),
        "facts": {k: v for k, v in values.items() if k not in price and not k.startswith(("aspect_", "review_"))
                  and k != "playtime"},
        "fetched_at": fetched,
    }
    if conditions:
        owner, _ = lib.owner_of(request, session)
        out["conditions"] = lib.why(ix, lib.load_state(conn, owner), appid, lib._aspects(request), lib.owned_set(conn, session))
    return out
