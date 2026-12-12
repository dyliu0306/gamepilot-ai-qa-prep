"""主聊天 API（定稿第 13 章；指南 11.1、11.2）。

- POST /api/chat/turns：建立一輪，回傳 turn_id 與 thread_id；回答在背景產生。
- GET  /api/chat/turns/{turn_id}/stream：SSE 事件串流。
- POST /api/chat/turns/{turn_id}/cancel：停止。
- POST /api/chat/turns/{turn_id}/feedback：回饋按鈕（有幫助、沒幫助、資料有錯）。
- GET  /api/chat/turns/{turn_id}/trace：這一輪的追蹤紀錄（D23 的追蹤面板使用）。
- GET/PATCH/DELETE /api/chat/threads…：聊天串列表、讀取、重新命名、刪除。
- POST /api/chat/memory/{pending_id}：記憶確認按鈕。

訪客可以聊天，但聊天串不保存（指南 12.1）：thread_id 以 g_ 開頭，語境放在記憶體。
"""
from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from typing import Any, Literal, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from gp import config
from gp.api import cooldown, schemas
from gp.api.deps import current_session, get_conn
from gp.api import library as lib
from gp.api.library import GUEST_COOKIE, check_csrf, owner_of
from gp.auth import accounts, library_sync
from gp.auth.accounts import Session
from gp.data import db
from gp.runtime.ledger import LedgerOp
from gp.runtime import executor, ledger as ledgermod, pipeline, sse

router = APIRouter(prefix="/api/chat")
SNIPPET = 30   # 搜尋結果片段：關鍵字前後各取的字數
MAX_MESSAGE = 2000   # 研究紀錄 42C：沒登入也能貼遊戲清單（39 款約 700 字）


STALE_AFTER_S = 86400


class ClarifyAnswer(BaseModel):
    id: str = Field(..., description="clarify 事件裡的題目編號")
    value: Any = Field(None, description="選項的 value；null 代表跳過這一題，後端採用預設值")


class TurnBody(BaseModel):
    message: str = Field(..., min_length=1, max_length=MAX_MESSAGE)
    thread_id: Optional[str] = Field(None, max_length=40)
    handoff: Optional[dict[str, Any]] = None
    attached_appids: Optional[list[int]] = Field(
        None, max_length=20, description="玩家拖曳或按鈕連結到提問的遊戲 appid 清單")
    visible_appids: Optional[list[int]] = Field(
        None, max_length=30, description="前端目前顯示中的清單 appid 順序")
    clarify_answers: Optional[list[ClarifyAnswer]] = Field(
        None, description="回答上一輪的反問。給這個欄位時，後端用原本的問題繼續；空陣列代表全部跳過")


class RenameBody(BaseModel):
    title: str = Field(..., min_length=1, max_length=40)


class PinBody(BaseModel):
    pinned: bool


class FeedbackBody(BaseModel):
    value: Optional[Literal["helpful", "unhelpful", "wrong_data"]] = Field(..., description="null 代表取消回饋")
    note: str = Field("", max_length=300)
    evidence_id: Optional[str] = Field(None, max_length=20, description="指出哪一筆資料有錯")


class ApprovalBody(BaseModel):
    approval_id: str = Field(..., max_length=40)
    granted: bool


class ThreadLedgerBody(BaseModel):
    ops: list[LedgerOp] = Field(..., min_length=1, max_length=20)


class MemoryBody(BaseModel):
    accept: bool


def _respond(payload: dict[str, Any], new_guest: Optional[str], status: int = 200) -> JSONResponse:
    resp = JSONResponse(payload, status_code=status)
    if new_guest:
        resp.set_cookie(GUEST_COOKIE, new_guest, max_age=30 * 86400, httponly=True, samesite="lax", path="/")
    return resp


def _own_thread(conn, thread_id: str, session: Session) -> dict[str, Any]:
    r = conn.execute("SELECT * FROM threads WHERE id=? AND account_id=?", (thread_id, session.effective_id)).fetchone()
    if r is None:
        raise HTTPException(404, detail={"error": "not_found", "message": "找不到這個聊天串"})
    return dict(r)


def _turn_for(turn_id: str, owner: str) -> sse.Turn:
    turn = sse.TURNS.get(turn_id)
    if turn is None or turn.owner != owner:
        raise HTTPException(404, detail={"error": "not_found", "message": "找不到這一輪對話"})
    return turn


async def _run(turn: sse.Turn, opts: pipeline.TurnOptions, first_turn: bool) -> None:
    import logging
    import os
    conn = db.demo_db(any_thread=True)
    try:
        if os.environ.get("GP_CHAT_ENGINE", "gpa").lower() == "legacy":
            await pipeline.run_turn(turn, conn, opts)
        else:
            from gp.runtime import gpa_bridge
            await gpa_bridge.run_turn_gpa(turn, conn, opts)
        if first_turn and opts.persist:
            try:
                await pipeline.set_title(conn, turn.thread_id, turn.message, opts.use_llm)
            except Exception:  # noqa: BLE001 標題產生失敗不影響已完成的回答
                logging.getLogger("gp.api.chat").warning("自動命名聊天串失敗 thread_id=%s", turn.thread_id, exc_info=True)
    except Exception:  # noqa: BLE001 確保 SSE 一定會收到結束事件，避免前端永久轉圈
        logging.getLogger("gp.api.chat").exception("聊天回合發生未預期錯誤 turn_id=%s", turn.id)
    finally:
        if not turn.finished:
            await turn.emit("error", {"code": "server_error", "message": "回答產生時發生問題，請再試一次。"})
        conn.close()


def _use_llm() -> bool:
    import os
    return os.environ.get("GP_CHAT_LLM", "on").lower() != "off"


@router.post("/turns", response_model=schemas.TurnCreated, response_model_exclude_unset=True)
async def create_turn(body: TurnBody, request: Request, conn=Depends(get_conn),
                      session: Optional[Session] = Depends(current_session)):
    check_csrf(request, session)
    cooldown.check_ai(request)
    owner, new_guest = owner_of(request, session)
    now = time.time()
    first = False
    if session is not None:
        if body.thread_id:
            _own_thread(conn, body.thread_id, session)
            thread_id = body.thread_id
        else:
            thread_id = "t_" + secrets.token_urlsafe(9)
            conn.execute("INSERT INTO threads(id, account_id, title, created_at, updated_at) VALUES(?,?,?,?,?)",
                         (thread_id, session.effective_id, "", now, now))
            first = True
        account_id: Optional[int] = session.effective_id
        perms = accounts.permissions(conn, account_id)
    else:
        thread_id = body.thread_id if body.thread_id and body.thread_id.startswith("g_") else "g_" + secrets.token_urlsafe(9)
        if not pipeline.guest_owns(thread_id, owner):
            raise HTTPException(404, detail={"error": "not_found", "message": "找不到這個聊天串"})
        account_id, perms = None, set()
    turn = sse.TURNS.add(sse.Turn(id=secrets.token_urlsafe(12), thread_id=thread_id, owner=owner,
                                  account_id=account_id, message=body.message.strip()))
    host = urlparse(config.get_settings().PUBLIC_ORIGIN).hostname or ""
    handoff = dict(body.handoff) if isinstance(body.handoff, dict) else {}
    if body.attached_appids:
        handoff["attached_appids"] = [int(a) for a in body.attached_appids if isinstance(a, int) and a > 0]
    if body.visible_appids:
        handoff["visible_appids"] = [int(a) for a in body.visible_appids if isinstance(a, int) and a > 0][:30]
    opts = pipeline.TurnOptions(account_id=account_id, persist=session is not None, permissions=perms,
                                handoff=handoff or None, use_llm=_use_llm(), own_host=host,
                                clarify_answers=None if body.clarify_answers is None else
                                {a.id: a.value for a in body.clarify_answers})
    turn.task = asyncio.create_task(_run(turn, opts, first))
    return _respond({"turn_id": turn.id, "thread_id": thread_id}, new_guest)


@router.get("/turns/{turn_id}/stream")
async def stream_turn(turn_id: str, request: Request, session: Optional[Session] = Depends(current_session)):
    owner, _ = owner_of(request, session)
    turn = _turn_for(turn_id, owner)
    last = request.headers.get("Last-Event-ID", "")
    start = int(last) if last.isdigit() else 0
    return StreamingResponse(turn.stream(start), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/turns/{turn_id}/cancel", response_model=schemas.CancelOut, response_model_exclude_unset=True)
async def cancel_turn(turn_id: str, request: Request, session: Optional[Session] = Depends(current_session)):
    check_csrf(request, session)
    owner, _ = owner_of(request, session)
    turn = _turn_for(turn_id, owner)
    turn.cancel.set()
    return {"ok": True, "finished": turn.finished}


def _trace_row(conn, turn_id: str, request: Request, session: Optional[Session]) -> dict[str, Any]:
    r = conn.execute("SELECT * FROM traces WHERE turn_id=?", (turn_id,)).fetchone()
    if r is None:
        raise HTTPException(404, detail={"error": "not_found", "message": "找不到這一輪對話"})
    if session is not None and r["account_id"] == session.effective_id:
        return dict(r)
    owner, _ = owner_of(request, session)
    turn = sse.TURNS.get(turn_id)
    if r["account_id"] is None and turn is not None and turn.owner == owner:
        return dict(r)
    raise HTTPException(404, detail={"error": "not_found", "message": "找不到這一輪對話"})


@router.post("/turns/{turn_id}/feedback", response_model=schemas.OkOut, response_model_exclude_unset=True)
def feedback(turn_id: str, body: FeedbackBody, request: Request, conn=Depends(get_conn),
             session: Optional[Session] = Depends(current_session)):
    check_csrf(request, session)
    _trace_row(conn, turn_id, request, session)
    conn.execute("UPDATE traces SET feedback=?, feedback_note=?, feedback_evidence=? WHERE turn_id=?",
                 (body.value, body.note if body.value else "", body.evidence_id if body.value else None, turn_id))
    return {"ok": True}


def _spawn(conn, request: Request, session: Optional[Session], *, thread_id: str, message: str, **kw: Any) -> dict[str, Any]:
    """接續既有聊天串開新的一輪（授權、重試、重新查詢、改條件）。不再存一筆玩家訊息。"""
    owner, _ = owner_of(request, session)
    account_id = session.effective_id if session is not None else None
    perms = accounts.permissions(conn, account_id) if account_id is not None else set()
    turn = sse.TURNS.add(sse.Turn(id=secrets.token_urlsafe(12), thread_id=thread_id, owner=owner, account_id=account_id,
                                  message=message))
    host = urlparse(config.get_settings().PUBLIC_ORIGIN).hostname or ""
    opts = pipeline.TurnOptions(account_id=account_id, persist=session is not None, permissions=perms, use_llm=_use_llm(),
                                own_host=host, resume=True, **kw)
    turn.task = asyncio.create_task(_run(turn, opts, False))
    return {"turn_id": turn.id, "thread_id": thread_id}


@router.post("/turns/{turn_id}/approval", response_model=schemas.TurnCreated, response_model_exclude_unset=True)
async def approval(turn_id: str, body: ApprovalBody, request: Request, conn=Depends(get_conn),
                   session: Optional[Session] = Depends(current_session)):
    """回覆 approval 事件。同意就寫入權限，兩種回覆都開新的一輪，前端接著訂閱回傳的 turn_id。"""
    check_csrf(request, session)
    owner, _ = owner_of(request, session)
    turn = _turn_for(turn_id, owner)
    pending = turn.approval
    if pending is None or pending["approval_id"] != body.approval_id:
        raise HTTPException(404, detail={"error": "not_found", "message": "找不到這個授權要求"})
    if turn.next_turn:   # 重複送出時回傳同一輪
        return {"turn_id": turn.next_turn, "thread_id": turn.thread_id}
    if time.time() > pending["expires_at"]:
        raise HTTPException(410, detail={"error": "approval_expired", "message": "這個授權要求已經過期，請重新詢問"})
    if body.granted and session is not None:
        accounts.set_permission(conn, session.effective_id, pending["scope"], True)
        # 接續的那一輪馬上要讀收藏或願望清單，先同步
        await library_sync.sync_granted(conn, session.effective_id, {pending["scope"]}, force=True)
    out = _spawn(conn, request, session, thread_id=turn.thread_id, message=turn.message,
                 denied=set() if body.granted else {pending["scope"]}, approval=True)
    turn.next_turn = out["turn_id"]
    return out


def _replay(conn, turn_id: str, request: Request, session: Optional[Session], *, only_failed: bool) -> dict[str, Any]:
    r = _trace_row(conn, turn_id, request, session)
    if only_failed and r["status"] != "error":
        raise HTTPException(409, detail={"error": "not_failed", "message": "這一輪沒有出錯，不需要重試"})
    cooldown.check_ai(request)
    return _spawn(conn, request, session, thread_id=r["thread_id"], message=r["message"])


@router.post("/turns/{turn_id}/retry", response_model=schemas.TurnCreated, response_model_exclude_unset=True)
async def retry(turn_id: str, request: Request, conn=Depends(get_conn),
                session: Optional[Session] = Depends(current_session)):
    """重試出錯的一輪。已送出的段落保留在聊天串裡。"""
    check_csrf(request, session)
    return _replay(conn, turn_id, request, session, only_failed=True)


@router.post("/turns/{turn_id}/requery", response_model=schemas.TurnCreated, response_model_exclude_unset=True)
async def requery(turn_id: str, request: Request, conn=Depends(get_conn),
                  session: Optional[Session] = Depends(current_session)):
    """用同一句話重新查詢，給資料已經過時的舊回答用。"""
    check_csrf(request, session)
    return _replay(conn, turn_id, request, session, only_failed=False)


@router.post("/threads/{thread_id}/ledger", response_model=schemas.TurnCreated, response_model_exclude_unset=True)
async def thread_ledger(thread_id: str, body: ThreadLedgerBody, request: Request, conn=Depends(get_conn),
                        session: Optional[Session] = Depends(current_session)):
    """改條件列的條件，並用新條件開新的一輪。"""
    check_csrf(request, session)
    owner, _ = owner_of(request, session)
    if session is not None:
        _own_thread(conn, thread_id, session)
    elif not thread_id.startswith("g_") or not pipeline.guest_owns(thread_id, owner):
        raise HTTPException(404, detail={"error": "not_found", "message": "找不到這個聊天串"})
    holder = sse.Turn(id="ledger", thread_id=thread_id, owner=owner, account_id=None, message="")
    state = pipeline.load_state(conn, holder, session is not None)
    if not state.turns:
        raise HTTPException(409, detail={"error": "no_turn", "message": "這個聊天串還沒有可以重新查詢的問題"})
    cooldown.check_ai(request)
    state.ledger = ledgermod.apply_ops(state.ledger, body.ops, state.turn_no + 1)
    pipeline.save_state(conn, holder, session is not None, state)
    return _spawn(conn, request, session, thread_id=thread_id, message=state.turns[-1]["user"], ledger_ui=True)


@router.get("/turns/{turn_id}/trace", response_model=schemas.TraceOut, response_model_exclude_unset=True)
def trace(turn_id: str, request: Request, conn=Depends(get_conn),
          session: Optional[Session] = Depends(current_session)):
    # CHATA-4：開發資訊只給管理員與代入中的測試帳號
    s = config.get_settings()
    if session is None or not (session.acting_as or accounts.is_admin(conn, session.account_id, s.ADMIN_STEAM_IDS,
                                                                       s.ADMIN_EMAILS)):
        raise HTTPException(403, detail={"error": "forbidden", "message": "沒有權限查看追蹤資料"})
    r = _trace_row(conn, turn_id, request, session)
    for k in list(r):
        if k.endswith("_json") and isinstance(r[k], str):
            r[k] = json.loads(r[k])
    return r


# ---------- 聊天串 ----------

def _login(session: Optional[Session]) -> Session:
    if session is None:
        raise HTTPException(401, detail={"error": "login_required", "login_card": True,
                                         "message": "請先登入再保存聊天串"})
    return session


@router.get("/threads", response_model=schemas.ThreadsOut, response_model_exclude_unset=True)
def list_threads(q: str = "", conn=Depends(get_conn), session: Optional[Session] = Depends(current_session)):
    """釘選的聊天串排最前面，其餘依最後更新時間排序。q 搜尋標題與訊息內容（X02、CHATA-6），
    內容符合時帶 snippet：符合的那則訊息裡關鍵字前後的文字。"""
    if session is None:
        return {"threads": [], "guest": True}
    sql, params = "SELECT id, title, pinned, created_at, updated_at FROM threads WHERE account_id=?", [session.effective_id]
    like = ""
    if q.strip():
        like = "%" + re.sub(r"([%_!])", r"!\1", q.strip()[:40]) + "%"
        sql += (" AND (title LIKE ? ESCAPE '!' OR EXISTS (SELECT 1 FROM messages m WHERE m.thread_id = threads.id "
                "AND m.text LIKE ? ESCAPE '!'))")
        params += [like, like]
    rows = [dict(r) for r in conn.execute(sql + " ORDER BY pinned DESC, updated_at DESC LIMIT 200", params)]
    if like:
        key = q.strip()[:40].lower()
        for r in rows:
            m = conn.execute("SELECT text FROM messages WHERE thread_id=? AND text LIKE ? ESCAPE '!' ORDER BY id DESC "
                             "LIMIT 1", (r["id"], like)).fetchone()
            if m:
                i = m["text"].lower().find(key)
                r["snippet"] = ("…" if i > SNIPPET else "") + m["text"][max(0, i - SNIPPET):i + len(key) + SNIPPET]
    return {"threads": rows, "guest": False}


@router.get("/threads/{thread_id}", response_model=schemas.ThreadOut, response_model_exclude_unset=True)
def get_thread(thread_id: str, conn=Depends(get_conn), session: Optional[Session] = Depends(current_session)):
    s = _login(session)
    t = _own_thread(conn, thread_id, s)
    msgs = [{"turn_id": r["turn_id"], "role": r["role"], "text": r["text"], "blocks": json.loads(r["blocks_json"]),
             "created_at": r["created_at"]}
            for r in conn.execute("SELECT * FROM messages WHERE thread_id=? ORDER BY id", (thread_id,))]
    _memory_status(conn, s.effective_id, msgs)
    _data_age(conn, thread_id, msgs)
    feedback: dict[str, str] = {}
    models: dict[str, str] = {}
    for r in conn.execute("SELECT turn_id, feedback, route_json FROM traces WHERE thread_id=?", (thread_id,)):
        if r["feedback"] is not None:
            feedback[r["turn_id"]] = r["feedback"]
        if r["route_json"]:
            try:
                mname = json.loads(r["route_json"]).get("model")
                if isinstance(mname, str) and mname.strip():
                    models[r["turn_id"]] = mname.strip()
            except Exception:
                pass
    for m in msgs:
        if m["role"] == "assistant" and m["turn_id"] in models:
            m["model"] = models[m["turn_id"]]
    return {"thread": t, "messages": msgs, "feedback": feedback}


def _data_age(conn, thread_id: str, msgs: list[dict[str, Any]]) -> None:
    """每則回答帶資料時間（CHATA-5）：引用的證據裡最舊的取得時間，超過一天算過時。"""
    oldest: dict[str, float] = {}
    for r in conn.execute("SELECT turn_id, evidence_json FROM evidence_snapshots WHERE thread_id=?", (thread_id,)):
        at = json.loads(r["evidence_json"]).get("fetched_at")
        if at:
            oldest[r["turn_id"]] = min(at, oldest.get(r["turn_id"], at))
    now = time.time()
    for m in msgs:
        if m["role"] == "assistant":
            at = oldest.get(m["turn_id"])
            m["as_of"], m["stale"] = at, bool(at and now - at > STALE_AFTER_S)


def _memory_status(conn, account_id: int, msgs: list[dict[str, Any]]) -> None:
    """重新打開聊天串時，記憶確認按鈕要顯示已經做過的決定，而不是再顯示一次按鈕。"""
    for m in msgs:
        for b in m["blocks"]:
            data = b.get("data") or {}
            if b.get("event") == "notice" and data.get("kind") == "memory":
                pid = (data.get("data") or {}).get("pending_id")
                row = conn.execute("SELECT status FROM profile_pending WHERE id=? AND account_id=?",
                                   (pid, account_id)).fetchone()
                data.setdefault("data", {})["status"] = row["status"] if row else "expired"


@router.patch("/threads/{thread_id}", response_model=schemas.RenameOut, response_model_exclude_unset=True)
def rename_thread(thread_id: str, body: RenameBody, request: Request, conn=Depends(get_conn),
                  session: Optional[Session] = Depends(current_session)):
    s = _login(session)
    check_csrf(request, s)
    _own_thread(conn, thread_id, s)
    conn.execute("UPDATE threads SET title=? WHERE id=?", (body.title.strip(), thread_id))
    return {"ok": True, "title": body.title.strip()}


@router.post("/threads/{thread_id}/pin", response_model=schemas.PinOut, response_model_exclude_unset=True)
def pin_thread(thread_id: str, body: PinBody, request: Request, conn=Depends(get_conn),
               session: Optional[Session] = Depends(current_session)):
    s = _login(session)
    check_csrf(request, s)
    _own_thread(conn, thread_id, s)
    conn.execute("UPDATE threads SET pinned=? WHERE id=?", (int(body.pinned), thread_id))
    return {"ok": True, "pinned": body.pinned}


@router.delete("/threads/{thread_id}", response_model=schemas.DeleteThreadOut, response_model_exclude_unset=True)
def delete_thread(thread_id: str, request: Request, conn=Depends(get_conn),
                  session: Optional[Session] = Depends(current_session)):
    """刪除聊天串時一併刪除訊息、語境狀態與證據快照（指南 11.1）。"""
    s = _login(session)
    check_csrf(request, s)
    _own_thread(conn, thread_id, s)
    out = {}
    with db.transaction(conn):
        for t in accounts.THREAD_TABLES:
            out[t] = conn.execute(f"DELETE FROM {t} WHERE thread_id=?", (thread_id,)).rowcount
        conn.execute("DELETE FROM threads WHERE id=?", (thread_id,))
    return {"ok": True, "deleted": out}


# ---------- 記憶確認 ----------

@router.post("/memory/{pending_id}", response_model=schemas.MemoryOut, response_model_exclude_unset=True)
async def confirm_memory(pending_id: str, body: MemoryBody, request: Request, conn=Depends(get_conn),
                         session: Optional[Session] = Depends(current_session)):
    s = _login(session)
    check_csrf(request, s)
    ctx = executor.ToolContext(conn=conn, account_id=s.effective_id)
    row = conn.execute("SELECT status FROM profile_pending WHERE id=? AND account_id=?",
                       (pending_id, s.effective_id)).fetchone()
    if row is None or row["status"] != "pending":
        raise HTTPException(404, detail={"error": "not_found", "message": "這個確認已經處理過，或已經過期"})
    status = "confirmed" if body.accept else "rejected"
    conn.execute("UPDATE profile_pending SET status=?, decided_at=? WHERE id=?", (status, time.time(), pending_id))
    if not body.accept:
        return {"ok": True, "written": False}
    res = await executor.invoke_tool("user_profile", {"action": "write", "pending_id": pending_id}, ctx)
    if not res.ok:
        raise HTTPException(400, detail={"error": res.reason, "message": "偏好設定儲存失敗，請再試一次"})
    return {"ok": True, "written": True, "text": res.evidence[0].display if res.evidence else ""}


# ---------- @ 自動完成與「在遊戲庫打開」 ----------

@router.get("/suggest", response_model=schemas.SuggestOut, response_model_exclude_unset=True)
def suggest(q: str = "", conn=Depends(get_conn)):
    from gp.runtime import entity
    q = q.strip()[:40]
    return {"items": entity.suggest(entity.get(conn), q) if q else []}


@router.post("/turns/{turn_id}/to_library", response_model=schemas.ToLibraryOut, response_model_exclude_unset=True)
def to_library(turn_id: str, request: Request, conn=Depends(get_conn),
               session: Optional[Session] = Depends(current_session)):
    check_csrf(request, session)
    r = _trace_row(conn, turn_id, request, session)
    qs = (json.loads(r["route_json"]) or {}).get("qs") or {}
    owner, new_guest = owner_of(request, session)
    # 主聊天與遊戲庫用同一種條件，帳本直接帶過去。遊戲庫沒有的欄位（例如配備分數）不帶
    conds = [ledgermod.Condition.model_validate(c) for c in qs.get("ledger") or []]
    conds = [c for c in ledgermod.active(conds) if ledgermod.field_kind(c.field)]
    state = lib.load_state(conn, owner)
    state = state.model_copy(update={"ledger": conds, "keywords": list(qs.get("keywords") or [])[:8],
                                     "version": state.version + 1})
    lib.save_state(conn, owner, state)
    return _respond({"ok": True, "conditions": len(conds), "keywords": state.keywords}, new_guest)
