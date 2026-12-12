"""遊戲庫與 AI 客服（D13；定稿第十二章；指南第 10 章）。

處理一句話的流程：
1. S0 前處理、S1 實體連結與指代詞解析，和主聊天共用程式。
2. 先用規則把訊息轉成篩選變更（FilterOp）：S0 抽到的價格、好評率、年份、平台，概念詞庫對到的欄位與標籤，
   「第三個有手把支援嗎」這類查單款欄位（lookup），「哪個比較耐玩」這類需要評價判斷的問題（handoff）。
   規則涵蓋整句話時不呼叫模型，演示腳本的五句話都走這條路，結果更新才能在 2.5 秒內完成。
3. 規則涵蓋不了時，才把訊息、目前的篩選狀態、欄位詞表與標籤詞表交給小模型，輸出一組篩選變更。
4. 程式驗證篩選變更（欄位在詞表內、值的型別正確、標籤在詞表內；不在詞表的標籤先查概念詞庫，
   仍查不到就放進 keywords 並在回覆寫「未對應條件」）。小模型的變更驗證失敗時重試一次，
   仍失敗就回覆「這個條件我沒辦法轉成篩選，請用左側面板設定」。
5. 套用後 version 加一並保存歷史（filter_states 表），可以復原到上一版。
6. T3 的排序與過濾在記憶體陣列上重新查詢。結果為零時列出拿掉後款數最多的三個條件（指南 10.4 另外要求
   超過 500 款時建議加上的條件，使用者在 10-23 回饋說幾乎沒有人會點，所以拿掉）。這些計算都不經過 LLM。
   「為什麼在清單裡」也直接讀 T3 的分數明細。
7. 價格狀態分成免費、限時免費、原價、打折中、史低，預設不顯示免費遊戲（10-23 回饋）。
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import copy
import json
import re
import secrets
import time
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from gp import config
from gp.api import cooldown, schemas
from gp.api.deps import CSRF_HEADER, current_session, get_conn
from gp.auth import accounts
from gp.auth.accounts import Session
from gp.runtime import context as ctxmod
from gp.runtime import entity, preprocess, router as routermod
from gp.runtime import ledger as ledgermod
from gp.runtime.ledger import ALL_STATES, DEFAULT_STATES, STATE_LABEL, Condition, LedgerOp, default_cmp
from gp.runtime.router import ENUM_VALUES, residual, tone_of
from gp.search import concepts as conceptmod
from gp.search import index as gindex
from gp.search import diagnose, ranking

GUEST_COOKIE = "gp_guest"
PAGE = 24
CHAT_KEEP = 100
CANNOT = "此條件無法轉換為篩選項目，請開啟篩選面板手動設定。"
HANDOFF_TEXT = "這個問題不屬於篩選條件，無法在此直接回答。點擊下方按鈕即可在新分頁開啟 AI 對話，並自動送出這個問題。"
QUICK_INFO = "介紹這款遊戲的評價與特色"   # 引用遊戲時的快捷題，留在遊戲庫客服直接回答
# 引用遊戲後的這些說法仍然是在設定篩選，不交給問 AI
_FILTERISH = re.compile(r"篩選|過濾|找(?:出|一些|幾款|類似|相似|同類)?|像這|類似|相似|同類|同風格|條件|排除|拿掉|加上|只要|只看|以內|以上|以下|排序|便宜|打折|史低")

# 欄位詞表在 gp/runtime/ledger.py（FIELDS），主聊天與遊戲庫共用
# 價格狀態（gp/search/index.py）。遊戲庫預設不顯示免費遊戲；沒有售價的遊戲（na）不在面板上，跟著原價一起出現
PRICE_STATES = ("free", "giveaway", "full", "sale", "low")
LIST_TYPES = ledgermod.LIST_KINDS
SORTS = {"relevance": "相關度", "bayes": "好評率", "price": "價格", "release_date": "發行日期",
         "discount": "折扣幅度", "players": "同時在線人數", "reviews": "評論數", "taste": "你的口味"}
# (規則, 排序, 是否由高到低；None 代表用該排序的預設方向)
_SORT_RULES = [(re.compile(r"(?:依|照|按|用)?(?:我的)?(?:口味|契合|喜好)(?:度|分)?.{0,2}排"), "taste", True),
               (re.compile(r"(?:最)?貴的?(?:排前|先|在前)|價格.{0,3}(?:高到低|由高|從高)"), "price", True),
               (re.compile(r"便宜|價格.{0,3}(?:低|排序)|依價格"), "price", False),
               (re.compile(r"好評.{0,3}(?:低到高|由低|從低)|評價.{0,2}差的先"), "bayes", False),
               (re.compile(r"好評.{0,3}(?:高|排序|排前)|評價.{0,2}(?:高|排序)"), "bayes", True),
               (re.compile(r"(?:最)?舊的?(?:排前|先)|由舊到新|從舊到新|老遊戲先"), "release_date", False),
               (re.compile(r"最新|新.{0,2}(?:排前|的先)|發行.{0,3}排序"), "release_date", True),
               (re.compile(r"折扣.{0,3}(?:大|多|排序)|打折.{0,2}多"), "discount", True),
               (re.compile(r"人(?:數|氣).{0,3}(?:多|排序)|最多人玩"), "players", True)]
_QUESTION = re.compile(r"[嗎呢？?]\s*$|多少|怎麼樣|如何|幾(?:個|人|款|小時)|是什麼|介紹")
_INTRO = re.compile(r"介紹|怎麼樣|是什麼|在玩什麼")
_HANDOFF = re.compile(r"哪(?:個|款|一款)(?:比較|最)?(?:好玩|耐玩|好|值得|推薦|適合)|推薦(?:我|一款|哪)|值不值得|"
                      r"值得買|好不好玩|比較耐玩|哪個.{0,4}比較|差在哪|怎麼選")
_RESET = re.compile(r"全部(?:清掉|清除|重來)|重新開始|清除(?:所有|全部)條件|條件全部拿掉|重設條件")
_CLEAR = re.compile(r"(?:拿掉|清除|取消|不限|不管|移除|去掉|不要限制)(?:了)?\s*(價格|年份|好評率|好評|評價|語言|繁中|中文|平台|steam\s*deck\s*已?認證|deck\s*已?認證|steam\s*deck|deck|模式|標籤|折扣|手把|時數|通關)"
                    r"(?:的)?(?:條件|限制)?", re.I)
_CLEAR_FIELD = {"價格": ["price_twd", "is_free", "price_state"], "年份": ["release_year"], "好評": ["review_pct_min"],
                "好評率": ["review_pct_min"], "語言": ["language_zh_tw"], "繁中": ["language_zh_tw"],
                "平台": ["platforms"], "deck": ["deck_status"], "模式": ["mode"],
                "標籤": ["tags_include", "tags_exclude"], "折扣": ["discount_pct"], "手把": ["controller"],
                "評價": ["review_pct_min"], "中文": ["language_zh_tw"], "時數": ["playtime_main"], "通關": ["playtime_main"]}


def _clear_key(word: str) -> str:
    w = re.sub(r"\s+", "", word.lower())
    return "deck" if "deck" in w else w
# lookup 問到的詞 → T2 的欄位名稱（只查問到的欄位）
_LOOKUP_FIELDS = [(re.compile(r"多少錢|價格|價錢|史低|特價|打折|折扣|便宜"), ["price"]),
                  (re.compile(r"手把|控制器"), ["controller"]), (re.compile(r"中文|繁中|語言|字幕"), ["language_zh_tw"]),
                  (re.compile(r"配音|語音"), ["language_zh_tw", "languages"]),
                  (re.compile(r"deck", re.I), ["deck_status"]), (re.compile(r"mac|linux|平台", re.I), ["platforms"]),
                  (re.compile(r"幾人|連線|多人|合作|模式"), ["modes", "coop_max_players"]),
                  (re.compile(r"配備|需求|顯卡|顯示卡"), ["requirements_min", "requirements_rec"]),
                  (re.compile(r"dlc|擴充|資料片", re.I), ["dlc"]), (re.compile(r"開發"), ["developer"]),
                  (re.compile(r"發行商"), ["publisher"]), (re.compile(r"發售|上市|什麼時候出"), ["release_date"]),
                  (re.compile(r"存檔"), ["cloud_save"]), (re.compile(r"成就"), ["achievements"]),
                  (re.compile(r"創意工坊|模組|mod", re.I), ["workshop"]), (re.compile(r"內購|課金"), ["has_iap"]),
                  (re.compile(r"年齡|分級|血腥|暴力"), ["required_age", "content_descriptors"]),
                  (re.compile(r"標籤|類型"), ["tags"])]
_LOOKUP_ASPECT = re.compile(r"被罵|在罵|罵什麼|負評|評論|抱怨|優化|bug|翻譯|劇情|難度|課金|重複|內容量", re.I)
_LOOKUP_REVIEW = re.compile(r"評論|罵|負評|抱怨")
_MAIN_HOURS = re.compile(r"(?:主線|通關|破關)[^\d，,。]{0,4}(\d+)\s*(?:個)?(?:小時|hr|h)\s*(?:以內|以下|內)?", re.I)
_EA_UPDATE = re.compile(r"搶先(?:體驗)?(?:的|遊戲)?[^，,。]{0,6}?(?:最近|近)\s*(\d+|[一二三四五六七八九十兩]+)\s*(?:個)?(月|週|周|天)[^，,。]{0,8}(?:更新|維護)")
_ZH_NUM = {c: i for i, c in enumerate("一二三四五六七八九十", start=1)} | {"兩": 2}
_UNIT_DAYS = {"月": 30, "週": 7, "周": 7, "天": 1}
FILLER = re.compile(r"只要|不要|拿掉|去掉|排除|加上|還要|也要|改成|換成|出的|有|朋友|跟|可以|把|排(?:在)?前面|排前|最|先|看|遊戲|的|而且|還有|沒有|和|或"
                    r"|已認證|認證|支援|排在最前面|排最前面|最前面|前面|排在|幫我|幫|請|麻煩|一下|調到|調成|調整|設成|設定|價格|在|就好|好了|吧|給我|看看|想|要|現在|這|那|款|幾|條件|限制|剩下|只|換|再|順便")


# ---------- 資料結構（定稿 12.2、12.3） ----------

class FilterState(BaseModel):
    """格式與條件帳本相同，另外有排序、版本與結果清單（定稿 13.3）。"""
    ledger: list[Condition] = Field(default_factory=list, description="條件帳本")
    keywords: list[str] = Field(default_factory=list)
    sort: str = "relevance"
    sort_chosen: bool = Field(False, description="玩家自己選過排序；沒選過時，登入且遊戲庫夠大會預設依口味排序")
    sort_desc: Optional[bool] = Field(None, description="None 代表用該排序的預設方向（ranking.SORT_DEFAULT_DESC）")
    exclude_owned: bool = False
    exclude_owned_chosen: bool = Field(False, description="玩家是否手動切換過排除已擁有；未切換時登入者預設排除")
    focus: Optional[int] = Field(None, description="最近一次單款查詢的遊戲，「這款」「它」指的是它")
    version: int = 0
    last_results: list[int] = Field(default_factory=list, description="上一次顯示的結果，lookup 與 handoff 使用")

    @property
    def hard(self) -> list[Condition]:
        return ledgermod.hard(self.ledger)

    @property
    def soft(self) -> list[Condition]:
        return ledgermod.soft(self.ledger)

    def get(self, field: str) -> list[Condition]:
        return [c for c in self.hard if c.field == field]


class FilterOp(LedgerOp):
    """篩選變更：對帳本的操作（LedgerOp），加上排序、查單款、解釋與交接。"""
    op: Literal["set", "add", "remove", "clear", "reset", "update", "strength", "sort", "lookup", "explain", "handoff"]
    target: Optional[int] = Field(None, description="lookup：上一輪結果的第幾款（從 1 開始）或 appid")
    desc: Optional[bool] = Field(None, description="sort：true 由高到低、false 由低到高，不給就用預設方向")
    fields: list[str] = Field(default_factory=list, description="lookup：要查的 T2 欄位群")


class AgentOutput(BaseModel):
    ops: list[FilterOp]
    unmapped: list[str] = Field(default_factory=list, description="沒辦法對應到欄位或標籤的詞")


# ---------- 篩選狀態的保存與復原 ----------

def load_state(conn, owner: str) -> FilterState:
    r = conn.execute("SELECT state_json FROM filter_states WHERE owner=? ORDER BY version DESC LIMIT 1", (owner,)).fetchone()
    return FilterState.model_validate_json(r[0]) if r else FilterState()


def save_state(conn, owner: str, state: FilterState) -> None:
    conn.execute("INSERT OR REPLACE INTO filter_states(owner, version, state_json, created_at) VALUES(?,?,?,?)",
                 (owner, state.version, state.model_dump_json(), time.time()))


def undo(conn, owner: str) -> FilterState:
    cur = load_state(conn, owner)
    if cur.version == 0:
        return cur
    conn.execute("DELETE FROM filter_states WHERE owner=? AND version=?", (owner, cur.version))
    return load_state(conn, owner)


# ---------- 驗證與套用 ----------

field_type = ledgermod.field_kind


def _as_list(v: Any) -> list:
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def validate_op(op: FilterOp, tags: set[str], lex: conceptmod.Lexicon) -> tuple[list[FilterOp], list[str], list[str]]:
    """回傳 (修正後的變更, 錯誤, 未對應的詞)。標籤不在詞表時先查概念詞庫，再不行就當關鍵字。"""
    if op.op in ("reset", "handoff"):
        return [op], [], []
    if op.op == "explain":
        return ([op], [], []) if op.target is not None else ([], ["explain 缺少 target"], [])
    if op.op in ("update", "strength"):
        if not op.id and not op.field:
            return [], [f"{op.op} 要指定條件編號 id"], []
        if op.op == "strength" and not op.strength:
            return [], ["strength 要指定 hard 或 soft"], []
        return [op], [], []
    if op.op == "sort":
        return ([op], [], []) if op.value in SORTS else ([], [f"排序 {op.value} 不在選項內"], [])
    if op.op == "lookup":
        return ([op], [], []) if op.target is not None else ([], ["lookup 缺少 target"], [])
    if op.field == "exclude_owned":
        if op.op == "clear":
            return [op], [], []
        if op.op == "set" and isinstance(op.value, bool):
            return [op], [], []
        return [], ["exclude_owned 要用 set true/false 或 clear"], []
    if op.field == "is_free" and op.op in ("set", "add", "remove") and isinstance(op.value, bool):
        # 遊戲庫用價格狀態表示免費：要免費就只看免費，不要免費就從狀態裡拿掉
        want = bool(op.value) != (op.op == "remove")
        op = FilterOp(op="set" if want else "remove", field="price_state", value=["free"], note=op.note)
    ft = field_type(op.field or "")
    if ft is None:
        return [], [f"欄位 {op.field} 不在詞表內"], []
    if op.op == "clear":
        return [op], [], []
    if ft == "states":
        vals = _as_list(op.value)
        bad = [v for v in vals if v not in PRICE_STATES and v != "na"]
        if bad or not vals:
            return [], [f"price_state 的值 {bad} 不在詞表內，只能用 {list(PRICE_STATES)}"], []
        return [op.model_copy(update={"value": vals})], [], []
    if ft == "tags":
        good, out_ops, unmapped = [], [], []
        for t in _as_list(op.value):
            hit = next((x for x in tags if x.lower() == str(t).lower()), None)
            if hit:
                good.append(hit)
                continue
            ms = lex.match(str(t))
            mapped = [tg.target for m in ms for tg in m.concept.targets if tg.target_type == "tag" and tg.target in tags]
            if mapped:
                good += mapped
            else:
                unmapped.append(str(t))
        if good:
            out_ops.append(op.model_copy(update={"value": list(dict.fromkeys(good))}))
        if unmapped and op.field == "tags_include" and op.op in ("add", "set"):
            out_ops.append(FilterOp(op="add", field="keywords", value=unmapped))
        return out_ops, [], unmapped
    if ft == "enum":
        vals = _as_list(op.value)
        allowed = ENUM_VALUES.get(op.field, set())
        bad = [v for v in vals if v not in allowed]
        return ([], [f"{op.field} 的值 {bad} 不在詞表內，只能用 {sorted(allowed)}"], []) if bad else ([op], [], [])
    if ft == "bool":
        if not isinstance(op.value, bool):
            return [], [f"{op.field} 要是 true 或 false"], []
        return [op], [], []
    if ft in ("num", "aspect"):
        try:
            float(op.value)
        except (TypeError, ValueError):
            return [], [f"{op.field} 要是數字"], []
        if op.op == "add":
            return [op.model_copy(update={"op": "set"})], [], []
        return [op], [], []
    return [], [f"無法處理 {op.field}"], []


def apply_ops(state: FilterState, ops: list[FilterOp]) -> FilterState:
    s = copy.deepcopy(state)
    turn = state.version + 1
    for op in ops:
        if op.op == "reset":
            s.ledger = ledgermod.apply_op(s.ledger, op, turn)
            s.keywords, s.sort, s.sort_desc, s.exclude_owned, s.exclude_owned_chosen, s.sort_chosen = [], "relevance", None, False, False, False
        elif op.op == "sort":
            s.sort, s.sort_desc, s.sort_chosen = op.value, op.desc, True
        elif op.field == "exclude_owned":
            s.exclude_owned = False if op.op == "clear" else bool(op.value)
            s.exclude_owned_chosen = True
        elif op.field == "price_state" and op.op in ("set", "add", "remove"):
            _apply_states(s, op, turn)
        elif op.field == "keywords":
            vals = _as_list(op.value)
            s.keywords = [] if op.op == "clear" else [k for k in s.keywords if k not in vals] if op.op == "remove" else \
                list(dict.fromkeys(s.keywords + vals))
        elif op.op in ("set", "add", "remove", "clear", "update", "strength"):
            if op.op in ("add", "set") and op.field in ("tags_include", "tags_exclude"):
                vals = _as_list(op.value)
                # 標籤三檔（含／提升權重／不含）互斥：切到任一檔時從另外兩檔拿掉
                if op.field == "tags_include":
                    _drop_values(s, "tags_exclude", vals)
                    _drop_values(s, "tags_include", vals, strength="hard" if op.strength == "soft" else "soft")
                else:
                    _drop_values(s, "tags_include", vals)
            s.ledger = ledgermod.apply_op(s.ledger, op, turn)
    s.version = turn
    return s


def price_states(state: FilterState) -> list[str]:
    """目前允許的價格狀態；沒有設定時是預設值（不含免費）。"""
    c = next((c for c in state.get("price_state") if c.cmp == "has_any"), None)
    return list(_as_list(c.value)) if c else list(DEFAULT_STATES)


def _norm_states(vals: list[str]) -> list[str]:
    s = set(vals)
    if "sale" in s:
        s.discard("low")        # 打折已經包含史低的打折
    return [x for x in ALL_STATES[:4] + ["low", "na"] if x in s]


def _apply_states(s: FilterState, op: FilterOp, turn: int) -> None:
    cur, vals = price_states(s), _as_list(op.value)
    if op.op == "set":
        new = vals
    elif op.op == "add":
        new = cur + vals
    else:
        new = [v for v in cur if v not in vals]
        if "low" in vals and ({"sale", "giveaway"} & set(cur)):
            # 「不要史低」：打折的遊戲裡排除現在是史低的
            s.ledger = [c for c in s.ledger if not (c.field == "price_state" and c.cmp == "not_in")]
            s.ledger.append(ledgermod.make("price_state", "not_in", ["low"], turn=turn))
    new = _norm_states(new)
    s.ledger = [c for c in s.ledger if not (c.field == "price_state" and c.cmp == "has_any")]
    if op.op != "remove":
        # 重新選價格狀態（面板上按任何一個狀態）時拿掉「不要史低」；要同時排除史低，remove 要排在 set 後面
        s.ledger = [c for c in s.ledger if not (c.field == "price_state" and c.cmp == "not_in")]
    if new and new != DEFAULT_STATES:
        s.ledger.append(ledgermod.make("price_state", "has_any", new, turn=turn))


def _drop_values(s: FilterState, field: str, vals: list, strength: Optional[str] = None) -> None:
    for c in s.ledger:
        if c.field == field and c.status == "active" and (strength is None or c.strength == strength):
            c.value = [v for v in _as_list(c.value) if v not in vals]
    s.ledger = [c for c in s.ledger if not (c.field == field and c.status == "active" and not c.value)]


# ---------- 規則 ----------

_ADJUST = re.compile(r"^(?:那|就|再)?(?:改成|換成|改為|調成|調到|放寬到|降到|提高到)\s*(\d{1,5})\s*(?:%|％)?\s*"
                     r"(以上|以下|以內)?\s*(?:就好|好了|吧|就可以)?$")
_ADJUST_FIELDS = ("review_pct_min", "discount_pct", "review_count_min", "price_twd", "release_year")


def _adjust_existing(text: str, state: FilterState) -> Optional[FilterOp]:
    """整句只有「改成 N 以上」、沒有說是哪個欄位：改目前條件裡最後設定的那個數字條件，比較方向沿用原本的。
    同時有價格上限和下限時，依「以上」「以下」挑方向相符的那一個。"""
    m = _ADJUST.match(text.strip())
    if not m:
        return None
    word = m.group(2)
    want = ">=" if word == "以上" else "<=" if word in ("以下", "以內") else None
    for c in reversed(state.hard):
        if c.field in _ADJUST_FIELDS and c.cmp in ("<=", ">=") and (want is None or c.cmp == want):
            return FilterOp(op="set", field=c.field, cmp=c.cmp, value=float(m.group(1)))
    return None


def rule_ops(pre: preprocess.Pre, lex: conceptmod.Lexicon, state: FilterState,
             link: Optional[entity.LinkResult] = None) -> tuple[list[FilterOp], bool]:
    """回傳 (篩選變更, 規則是否涵蓋整句話)。"""
    ops, rest = rule_parse(pre, lex, state, link)
    return ops, not rest


def rule_parse(pre: preprocess.Pre, lex: conceptmod.Lexicon, state: FilterState,
               link: Optional[entity.LinkResult] = None) -> tuple[list[FilterOp], list[str]]:
    """回傳 (篩選變更, 規則沒有用到的字句)。字句有實質內容時要呼叫小模型，模型也處理不了就寫進回應的 unhandled。"""
    text = pre.text
    ops: list[FilterOp] = []
    spans: list[tuple[int, int]] = [(s.start, s.end) for s in pre.spans]
    cst = ctxmod.ContextState(last_results=state.last_results, focus=[state.focus] if state.focus else [])
    refs, notes = ctxmod.resolve_references(text, cst)
    spans += [tuple(n["span"]) for n in notes]
    if _HANDOFF.search(text):
        return [FilterOp(op="handoff", note=_HANDOFF.search(text).group(0))], []
    if any(n["kind"] == "nth" and not n["appids"] for n in notes):  # 「第三個」但清單不到三款：不改條件
        return [FilterOp(op="lookup", target=0, note=f"out_of_range:{len(state.last_results)}")], []
    nth = [n for n in notes if n["kind"] == "nth" and n["appids"]]
    groups = list(dict.fromkeys(g for rx, gs in _LOOKUP_FIELDS if rx.search(text) for g in gs))
    aspect = bool(_LOOKUP_ASPECT.search(text))
    clearing = bool(_CLEAR.search(text))
    if nth and not clearing:  # 「第三個有手把支援嗎」：只查欄位，不改條件
        return [_lookup(nth[0]["appids"][0], text, groups, aspect)], []
    # 遊戲卡的「問這款」會送出 @ 提及；之後的「有手把嗎」「它多少錢」問的是同一款
    named = [a for _, a in pre.mentions] or [a for n in notes if n["kind"] == "focus" for a in n["appids"]]
    if not named and state.focus and _QUESTION.search(text) and (groups or aspect):
        named = [state.focus]
    if named and not clearing and (_QUESTION.search(text) or groups or aspect):
        return [_lookup(named[0], text, groups, aspect)], []
    link_ids = [m.appid for m in (link.mentions if link else []) if m.status == "resolved" and m.appid]
    if not clearing and (pre.mentions or link_ids):
        target_id = pre.mentions[0][1] if pre.mentions else link_ids[0]
        link_spans = []
        if link:
            for mt in link.mentions:
                if mt.status == "resolved":
                    idx = text.find(mt.text)
                    if idx >= 0:
                        link_spans.append((idx, idx + len(mt.text)))
        if not _fragments(text, spans + link_spans) and not _FILTERISH.search(text):
            return [_lookup(target_id, text, groups, aspect)], []
    if _RESET.search(text):
        m = _RESET.search(text)
        return [FilterOp(op="reset")], _fragments(text, [(m.start(), m.end())])
    if (m := _MAIN_HOURS.search(text)):
        ops.append(FilterOp(op="set", field="playtime_main", cmp="<=", value=float(m.group(1))))
        spans.append((m.start(), m.end()))
    if (m := _EA_UPDATE.search(text)):
        n = int(m.group(1)) if m.group(1).isdigit() else _ZH_NUM.get(m.group(1), 1)
        ops.append(FilterOp(op="set", field="last_update_days", cmp="<=", value=n * _UNIT_DAYS[m.group(2)],
                            scope={"early_access": True}))
        spans.append((m.start(), m.end()))
    for m in _CLEAR.finditer(text):
        for f in _CLEAR_FIELD.get(_clear_key(m.group(1)), []):
            ops.append(FilterOp(op="clear", field=f))
        spans.append((m.start(), m.end()))
    sort_span = None
    for rx, key, desc in _SORT_RULES:
        m = rx.search(text)
        if m:
            ops.append(FilterOp(op="sort", value=key, desc=desc))
            spans.append((m.start(), m.end()))
            sort_span = (m.start(), m.end())
            break
    adjust = _adjust_existing(text, state)
    if adjust:  # 「好評 90 以上」之後說「改成 80 以上就好」：改原本的好評門檻，不是新增價格下限
        ops.append(adjust)
        spans.append((0, len(text)))
    elif pre.price_max is not None:
        ops.append(FilterOp(op="set", field="price_twd", cmp="<=", value=pre.price_max))
    if pre.price_min is not None and not adjust:
        ops.append(FilterOp(op="set", field="price_twd", cmp=">=", value=pre.price_min))
    for op_name, states in pre.price_states:   # 「只要打折、不要史低」是一個 set 加一個 remove
        ops.append(FilterOp(op=op_name, field="price_state", value=states))
    if pre.review_pct_min is not None:
        ops.append(FilterOp(op="set", field="review_pct_min", cmp=">=", value=pre.review_pct_min))
    if pre.discount_min is not None:
        ops.append(FilterOp(op="set", field="discount_pct", cmp=">=", value=pre.discount_min))
    if pre.year:
        ops.append(FilterOp(op="set", field="release_year", cmp=pre.year[0], value=pre.year[1]))
    for p in pre.platforms:
        if p == "deck":
            if not any(_clear_key(m.group(1)) == "deck" for m in _CLEAR.finditer(text)):
                ops.append(FilterOp(op="set", field="deck_status",
                                    value=["verified"] if re.search(r"已?認證|verified", text, re.I) else ["verified", "playable"]))
        else:
            ops.append(FilterOp(op="add", field="platforms", value=[p]))
    for m in lex.match(text):
        spans.append((m.start, m.end))
        if m.concept.hardness == "tone":
            continue
        if _EA_UPDATE.search(text) and m.phrase.startswith("搶先"):
            continue   # 這裡的搶先體驗是條件的適用範圍，不是「只看搶先體驗」
        # 語氣詞決定硬軟（定稿 5.5）。詞庫展開的條件記下玩家的說法，確認句才寫得出來
        strength = "soft" if tone_of(text, m.start, m.end) == "soft" else None
        lexicon = {"origin": "lexicon", "note": m.phrase, "strength": strength}
        if sort_span and m.start < sort_span[1] and sort_span[0] < m.end:
            continue  # 「最便宜的排前面」是排序，不是「便宜」的價格上限
        for t in m.concept.targets:
            if t.target_type == "tag" and t.weight >= 1.0:
                # 玩家直接寫標籤名稱（「RPG」「冒險」「恐怖遊戲」）不算替他展開
                from gp.api import gamepage
                zh = gamepage.TAG_ZH.get(t.target, "")
                p_low = m.phrase.strip().lower()
                p_base = re.sub(r"遊戲$", "", p_low)
                same = p_low in {t.target.lower(), zh.lower()} or (bool(zh) and p_base == zh.lower())
                ops.append(FilterOp(op="add", field="tags_exclude" if m.negated else "tags_include", value=[t.target],
                                    **{**lexicon, "strength": None if m.negated else strength,
                                       "origin": "user" if same else "lexicon"}))
            elif t.target_type == "field" and field_type(t.target):
                if t.target == "is_free":
                    continue  # 免費由前處理的價格狀態處理，「不要免費」才不會變成只看免費
                if t.target == "review_pct_min" and pre.review_pct_min is not None:
                    continue  # 「好評 90 以上」已經由規則抽到門檻，概念詞的預設 80 不用
                if t.target == "deck_status" and "deck" in pre.platforms:
                    continue
                ft = field_type(t.target)
                if ft in LIST_TYPES:
                    ops.append(FilterOp(op="remove" if m.negated else "add", field=t.target, value=_as_list(t.value),
                                        **lexicon))
                else:
                    val = (not t.value) if (m.negated and isinstance(t.value, bool)) else t.value
                    ops.append(FilterOp(op="set", field=t.target, cmp=t.op or None, value=val, **lexicon))
            elif t.target_type == "aspect":
                if t.op in ("posterior_le", "posterior_ge"):
                    fld = ledgermod.aspect_field(t.target, t.op)
                    ops.append(FilterOp(op="set", field=fld, cmp=t.op, value=t.value, **lexicon))
            elif t.target_type == "keyword":
                ops.append(FilterOp(op="add", field="keywords", value=[t.target]))
    if link:
        for mt in link.mentions:
            i = text.find(mt.text)
            if i >= 0:
                spans.append((i, i + len(mt.text)))
    return _merge(ops), _fragments(text, spans)


def _fragments(text: str, spans: list[tuple[int, int]]) -> list[str]:
    """沒有被規則用到的字句。去掉虛詞後只剩一兩個字的不算。"""
    chars = list(text)
    for s, e in spans:
        for i in range(s, min(e, len(chars))):
            chars[i] = "\0"
    out = []
    for part in re.split(r"[\0，,。、；;「」『』《》〈〉()（）\[\]【】\"\"''!！?？\s]+", "".join(chars)):
        if len(FILLER.sub("", part)) > 2:
            out.append(part)
    return out


def _lookup(appid: int, text: str, groups: list[str], aspect: bool) -> FilterOp:
    if not groups and not aspect:
        # 「介紹一下這款遊戲」：簡介、價格和評論重點
        return FilterOp(op="lookup", target=appid, fields=["short_desc", "tags", "price"], note="aspects")
    if not groups and _LOOKUP_REVIEW.search(text):
        return FilterOp(op="lookup", target=appid, note="reviews")   # 問評論就只回答評論
    if groups and _LOOKUP_REVIEW.search(text):
        return FilterOp(op="lookup", target=appid, fields=groups, note="fields+reviews")
    return FilterOp(op="lookup", target=appid, fields=groups, note="aspects" if aspect else "")


def _merge(ops: list[FilterOp]) -> list[FilterOp]:
    seen, out = set(), []
    for o in ops:
        k = (o.op, o.field, o.cmp, o.desc, o.strength, json.dumps(o.value, ensure_ascii=False, sort_keys=True, default=str))
        if k not in seen:
            seen.add(k)
            out.append(o)
    return out


# ---------- 小模型 ----------

def agent_messages(text: str, state: FilterState, tags: list[str], names: list[str],
                   errors: Optional[list[str]] = None) -> list[dict[str, str]]:
    fields = "；".join(f"{k}（{v.kind}）" for k, v in ledgermod.FIELDS.items())
    system = ("你是 Steam 遊戲庫頁面的篩選助手。只輸出篩選變更 JSON，不回答其他問題。\n"
              f"欄位詞表：{fields}；評論面向門檻欄位 aspect_<面向>_neg（cmp 用 posterior_le）或 aspect_<面向>_pos（cmp 用 posterior_ge），"
              "value 是 0～1 的比例，面向是 performance、bugs、grind、story、difficulty、monetization、translation、content、online。\n"
              "列舉值：" + "；".join(f"{k}：{', '.join(sorted(v))}" for k, v in ENUM_VALUES.items()) + "\n"
              f"排序：{', '.join(SORTS)}；sort 可以加 desc（true 由高到低、false 由低到高）。\n"
              "price_state 的值：free 免費、giveaway 限時免費、full 原價、sale 打折中、low 史低。"
              "預設不含免費遊戲；只看某幾種用 set，加上免費用 add，排除用 remove。\n"
              "操作：set 設定欄位（數值欄位要給 cmp，例如 <=）；add、remove 加入或移除清單欄位的值；clear 清除欄位；"
              "update 用條件 id 修改門檻或缺資料處理；strength 用條件 id 切換硬軟；條件只對部分遊戲生效時給 scope，"
              "例如「搶先體驗的只留三個月內有更新的」是 set last_update_days <= 90 加 scope {\"early_access\": true}。"
              "玩家說「最好」「希望」「偏向」「提升權重」「加權」時 strength 填 soft，否則不填。"
              "explain 說明清單第幾款（target）為什麼在清單裡；"
              "reset 清除全部；sort 設定排序；lookup 查上一輪結果第幾款（target 從 1 開始）的資料，不改條件；"
              "handoff 需要評價判斷的問題（哪個好玩、推薦哪款）交給主聊天。\n"
              "「被罵」沒有門檻時用 0.05，origin 填 lexicon，note 填玩家的說法。標籤只能用標籤詞表裡的英文標籤，對不到的詞放進 unmapped。\n"
              f"標籤詞表：{', '.join(tags)}")
    user = {"message": text, "current_filters": state.model_dump(exclude={"last_results", "version"}),
            "last_results": [f"{i + 1}. {n}" for i, n in enumerate(names[:10])]}
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False, default=str)}]
    if errors:
        msgs.append({"role": "user", "content": "上一次的變更沒有通過驗證：" + "；".join(errors) + "。請修正後重新輸出。"})
    return msgs


def _merge_set_ops(ops: list[FilterOp], text: str) -> list[FilterOp]:
    """模型有時把同一欄位拆成好幾次 set（介面、字幕、語音各一次），依序套用只會留下最後一個值。
    合併成一筆清單值；使用者沒提語音或配音時，「繁中」只要求介面與字幕。"""
    out: list[FilterOp] = []
    for op in ops:
        prev = next((o for o in out if o.op == "set" and op.op == "set" and o.field == op.field and o.cmp == op.cmp), None)
        if prev is None:
            out.append(op)
            continue
        vals = [v for x in (prev.value, op.value) for v in (x if isinstance(x, list) else [x])]
        out[out.index(prev)] = prev.model_copy(update={"value": list(dict.fromkeys(vals))})
    if not re.search(r"語音|配音|中配|音軌", text):
        for i, o in enumerate(out):
            if o.field == "language_zh_tw" and isinstance(o.value, list) and len(o.value) > 1 and "audio" in o.value:
                out[i] = o.model_copy(update={"value": [v for v in o.value if v != "audio"]})
    return out


async def agent_ops(text: str, state: FilterState, tags: set[str], lex, names: list[str]
                    ) -> tuple[Optional[list[FilterOp]], list[str]]:
    from gp.models import gateway
    errors: Optional[list[str]] = None
    for _ in (1, 2):
        res = await gateway.chat("intent", agent_messages(text, state, sorted(tags), names, errors), schema=AgentOutput,
                                 max_tokens=800, temperature=0.1, purpose="library_agent")
        if not res.ok or res.data is None:
            errors = [f"輸出無法解析：{res.reason}"]
            continue
        ops, errs, unmapped = [], [], list(res.data.unmapped)
        for op in res.data.ops:
            if op.op == "lookup" and op.target is not None and 1 <= op.target <= len(state.last_results):
                op = op.model_copy(update={"target": state.last_results[op.target - 1]})
            good, e, u = validate_op(op, tags, lex)
            ops += good
            errs += e
            unmapped += u
        if not errs:
            ops = _merge_set_ops(ops, text)
            if unmapped:
                ops.append(FilterOp(op="add", field="keywords", value=list(dict.fromkeys(unmapped))))
            return ops, list(dict.fromkeys(unmapped))
        errors = errs
    return None, []


# ---------- 查詢與建議 ----------

DEFAULT_PRICE_COND = ledgermod.make("price_state", "has_any", DEFAULT_STATES)


def effective_exclude_owned(state: FilterState, owned: Optional[set[int]]) -> bool:
    """登入且已載入擁有遊戲時，預設排除已擁有遊戲；使用者手動切換後以選擇為準。"""
    if not owned:
        return False
    return state.exclude_owned if state.exclude_owned_chosen else True


def to_query(state: FilterState, owned: Optional[set[int]] = None, *, price_default: bool = True) -> ranking.Query:
    """price_default：沒有設定價格狀態時套用預設的「不含免費遊戲」。算各價格狀態的款數時關掉。"""
    conds = list(state.hard)
    # is_free 條件可能從主聊天帶過來，有的話不套預設
    if price_default and not any((c.field == "price_state" and c.cmp == "has_any") or c.field == "is_free" for c in conds):
        conds.append(DEFAULT_PRICE_COND)
    hard, aspects = _hard_conditions(conds)
    for h in hard:
        h.fixed = h.ref == DEFAULT_PRICE_COND.id
    rq = routermod.to_ranking_query(routermod.QueryStructure(intents=[], soft=routermod.soft_view(state.ledger)))
    ex_owned = effective_exclude_owned(state, owned)
    if ex_owned:
        hard.append(ranking.Condition(field="exclude_owned", op="=", value=True, label="排除已擁有", fixed=True))
    return ranking.Query(hard=hard, aspects_hard=aspects, soft=rq.soft, tags=rq.tags, keywords=list(state.keywords),
                         owned=owned if ex_owned else None)


def field_conflict(before: FilterState, after: FilterState, ops: list[FilterOp]) -> Optional[dict[str, Any]]:
    """新條件和既有條件在欄位層級矛盾時不查詢，請玩家選要留哪一個（定稿 5.4）。選項的 ops 是對套用前的狀態送出。"""
    found = ledgermod.conflicts(after.ledger)
    if not found or ledgermod.conflicts(before.ledger):
        return None
    pair = found[0]
    names = "、".join(f"「{cond_label(c)}」" for c in pair)
    options = []
    for keep, drop in (pair, pair[::-1]):
        options.append({"label": f"僅保留「{cond_label(keep)}」", "keep": keep.id, "drop": drop.id,
                        "ops": [o.model_dump() for o in ops] + [_drop_op(after, drop).model_dump()]})
    return {"conditions": [c.id for c in pair], "labels": [cond_label(c) for c in pair], "options": options,
            "message": f"{names} 無法同時成立，請選擇要保留的條件。"}


def _hard_conditions(conds: list[Condition]) -> tuple[list[ranking.Condition], list[ranking.AspectCondition]]:
    hard, aspects = [], []
    for c in conds:
        extra = {"label": cond_label(c), "scope": c.scope, "missing": c.missing, "ref": c.id, "origin": c.origin}
        if ledgermod.parse_aspect(c.field):
            aspects.append(routermod.aspect_condition(c.field, c.value, **extra))
        elif c.field in ledgermod.FIELDS:
            hard.append(ranking.Condition(field=c.field, op=c.cmp, value=c.value, **extra))
    return hard, aspects


cond_label = ledgermod.label


def _drop_op(state: FilterState, c: Condition) -> FilterOp:
    is_tag = c.field in ("tags_include", "tags_exclude")
    same = [x for x in state.get(c.field) if x.strength == c.strength] if is_tag else state.get(c.field)
    strength = c.strength if is_tag else None
    if len(same) == 1:
        return FilterOp(op="clear", field=c.field, strength=strength)
    return FilterOp(op="remove", field=c.field, value=c.value, cmp=c.cmp, strength=strength)


def zero_suggestions(ix, state: FilterState, aspects=None, owned=None) -> list[dict[str, Any]]:
    """結果為零：列出最小修正集合（定稿 6.10，MATCH-3）。ops 送出後的款數與 count 相同。"""
    by_id = {c.id: c for c in state.ledger}
    out = []
    for p in diagnose.diagnose(ix, to_query(state, owned), aspects).plans:
        if not p.count:
            continue
        out.append({"label": diagnose.plan_label(p), "count": p.count, "consequence": p.consequence,
                    "remove": p.refs, "ops": [_drop_op(state, by_id[r]).model_dump() for r in p.refs]})
    if not any(c.field == "price_state" for c in state.hard):
        all_prices = ledgermod.make("price_state", "has_any", ALL_STATES)
        sub = state.model_copy(update={"ledger": state.ledger + [all_prices]})
        n = int(ranking.filter_candidates(ix, to_query(sub, owned), aspects)[0].size)
        if n:
            out.append({"label": f"包含免費遊戲（共 {n} 款）", "count": n,
                        "ops": [FilterOp(op="add", field="price_state", value=["free"]).model_dump()]})
    return sorted(out, key=lambda x: -x["count"])[:3]


def effective_sort(state: FilterState, owned=None) -> str:
    """實際使用的排序。登入且遊戲庫夠大（taste 不是 None）時：沒選過排序、也沒有打關鍵字 → 依口味；
    選了口味但算不出契合分 → 退回相關度。"""
    taste = getattr(owned, "taste", None)
    if state.sort == "taste":
        return "taste" if taste else "relevance"
    if state.sort == "relevance" and not state.sort_chosen and taste and not state.keywords:
        return "taste"
    return state.sort


def search(ix, state: FilterState, *, aspects=None, owned=None, offset: int = 0, limit: int = PAGE) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = to_query(state, owned)
    sort = effective_sort(state, owned)
    if sort == "taste":
        q.u = owned.taste
        q.owned_rank_last = set(owned)
    res = ranking.rank(ix, q, sort=sort, aspects=aspects, limit=limit, offset=offset,
                       desc=state.sort_desc if sort == state.sort else None)
    results = [card(ix, s) for s in res["results"]]
    conds = {cond_label(c): c for c in state.hard}
    for r in results:
        r["match_status"] = "unconfirmed" if r["unconfirmed"] else "match"
        r["unconfirmed_reasons"] = [_unconfirmed_reason(conds.get(label), label, r["appid"], aspects)
                                    for label in r["unconfirmed"]]
        if owned is not None:
            r["owned"] = r["appid"] in owned
    by_label = res.get("unconfirmed_by") or {}
    out = {"count": res["count"], "unconfirmed_count": res["unconfirmed_count"],
           "matched_count": res["count"] - res["unconfirmed_count"], "total": res["count"], "offset": offset,
           "results": results, "suggestions": [], "price_counts": price_counts(ix, state, aspects, owned),
           "insufficient": {conds[k].id: v for k, v in by_label.items() if k in conds},
           "sort_effective": sort, "taste_ready": bool(getattr(owned, "taste", None))}
    if res["count"] == 0:
        # 結果超過 500 款時的建議按鈕依 10-23 回饋拿掉了，只在結果為零時建議拿掉哪個條件
        out["suggestions"] = zero_suggestions(ix, state, aspects, owned)
        out["suggestion_kind"] = "zero"
    out["query_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def _unconfirmed_reason(c: Optional[Condition], label: str, appid: int, aspects) -> dict[str, Any]:
    """這款遊戲為什麼未確認：缺哪個條件、已標註幾篇。"""
    out: dict[str, Any] = {"condition": c.id if c else None, "label": label, "labeled": None, "text": f"{label}：沒有資料"}
    parsed = ledgermod.parse_aspect(c.field) if c else None
    if parsed and aspects is not None:
        row = (aspects.data.get(appid) or {}).get(parsed[0])
        if row and row.get("sample_n"):
            out["labeled"] = row["sample_n"]
            out["text"] = f"{label}：僅有 {row['sample_n']} 篇相關評論，數量不足以判斷"
    return out


def purchase_state(row) -> str:
    """available 可購買或可免費取得、unavailable 無法購買、unknown 尚無資料。GetItems 沒有回傳購買選項代表買不到。"""
    if row is None or row["visible"] is None:
        return "unknown"
    if row["is_free"]:
        return "available" if row["visible"] else "unavailable"
    return "available" if row["visible"] and row["has_purchase_option"] else "unavailable"


def price_counts(ix, state: FilterState, aspects=None, owned=None) -> dict[str, int]:
    """篩選面板上每個價格狀態旁的款數：套用價格狀態以外的全部條件後，各狀態有幾款。"""
    sub = state.model_copy(update={"ledger": [c for c in state.ledger if c.field != "price_state"]})
    idx = ranking.filter_candidates(ix, to_query(sub, owned, price_default=False), aspects)[0]
    return ranking.price_state_counts(ix, idx)


def card(ix, s: ranking.Scored) -> dict[str, Any]:
    """遊戲卡的欄位，順序依指南 14.3。數值都來自資料庫，前端不寫死。"""
    i = ix.pos_of[s.appid]
    price = None if ix.price[i] != ix.price[i] else float(ix.price[i])
    return {"appid": s.appid, "name": ix.name[i], "type": str(ix.type[i]), "price_twd": price,
            "is_free": bool(ix.is_free[i]), "discount_pct": int(ix.discount[i] or 0),
            "review_pct": None if ix.pct[i] != ix.pct[i] else round(float(ix.pct[i]), 1),
            "review_total": int(ix.total[i]), "year": int(ix.year[i]) if ix.year[i] >= 0 else None,
            "zh_interface": bool(ix.zh_interface[i]), "zh_audio": bool(ix.zh_audio[i]), "deck": str(ix.deck[i] or ""),
            "controller": str(ix.controller[i] or ""),
            "price_state": [k for k, b in gindex.PRICE_STATES.items() if int(ix.price_bits[i]) & b],
            "low_twd": None if ix.low_twd[i] != ix.low_twd[i] else float(ix.low_twd[i]),
            "review_bayes": None if s.breakdown.get("Q") is None else round(float(s.breakdown["Q"]) * 100, 1),
            "score": s.score, "breakdown": s.breakdown, "matched": s.matched, "unconfirmed": s.unconfirmed,
            "header_image": f"https://cdn.akamai.steamstatic.com/steam/apps/{s.appid}/header.jpg"}


def enrich(conn, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """補上索引裡沒有的卡片欄位：原價、價格取得時間、封面網址。"""
    if not results:
        return results
    ids = [r["appid"] for r in results]
    rows = {r["appid"]: r for r in conn.execute(
        f"SELECT appid, price_initial_twd, price_fetched_at, header_image, visible, has_purchase_option, is_free, "
        f"discount_end_at FROM games WHERE appid IN ({','.join('?' * len(ids))})",
        ids)}
    for r in results:
        row = rows.get(r["appid"])
        if row is None:
            continue
        r["price_initial_twd"] = row["price_initial_twd"]
        r["price_fetched_at"] = row["price_fetched_at"]
        r["price_as_of"] = row["price_fetched_at"]
        r["discount_end_at"] = row["discount_end_at"]
        r["purchase_state"] = purchase_state(row)
        if row["header_image"]:
            r["header_image"] = row["header_image"]
    from gp.api import gamepage
    return gamepage.card_extras(conn, gindex.get_index(conn), results)


def why(ix, state: FilterState, appid: int, aspects=None, owned=None) -> dict[str, Any]:
    """「為什麼在清單裡」：列出這款遊戲符合的條件與分數明細，直接讀 T3 的結果，不經過 LLM。"""
    if appid not in ix.pos_of:
        raise KeyError(appid)
    q = to_query(state, owned)
    i = ix.pos_of[appid]
    met, unknown, failed = [], [], []
    for c in q.hard:
        m, unk = ranking.condition_mask(ix, c, owned)
        (met if m[i] else unknown if unk[i] else failed).append(c.label)
    res = ranking.rank(ix, q, sort="relevance", use_mmr=False, aspects=aspects, limit=ix.size)
    row = next((r for r in res["results"] if r.appid == appid), None)
    return {"appid": appid, "name": ix.name[i], "met": met, "unconfirmed": unknown, "not_met": failed,
            "in_results": row is not None, "score": row.score if row else None,
            "breakdown": row.breakdown if row else None,
            "rank": (res["results"].index(row) + 1) if row else None}


# ---------- 回覆 ----------

def sort_desc_of(state: FilterState) -> bool:
    return ranking.SORT_DEFAULT_DESC.get(state.sort, True) if state.sort_desc is None else state.sort_desc


def sort_dir_label(state: FilterState) -> str:
    if state.sort in ("relevance", "taste"):
        return ""
    return "由高到低" if sort_desc_of(state) else "由低到高"


def _label_set(state: FilterState) -> set[str]:
    """回覆用的條件名稱。標籤條件拆成一個標籤一項，多加一個標籤時才不會說成「加上整組、拿掉整組」。"""
    from gp.api import gamepage
    out: set[str] = set()
    for c in ledgermod.active(state.ledger):
        lab = cond_label(c)
        if c.field in ("tags_include", "tags_exclude") and isinstance(c.value, list) and c.value:
            parts = lab.split("、")
            for i, v in enumerate(c.value):
                name = gamepage.TAG_ZH.get(str(v)) or (parts[i] if len(parts) == len(c.value) else str(v))
                prefix = "不含" if c.field == "tags_exclude" else ("提升權重：" if c.strength == "soft" else "")
                out.add(prefix + name)
        else:
            out.add(lab)
    return out


def reply_text(before: FilterState, after: FilterState, count: int, unmapped: list[str], ops: list[FilterOp],
               res: Optional[dict[str, Any]] = None, unhandled: Optional[list[str]] = None) -> str:
    b, a = _label_set(before), _label_set(after)
    added, removed = [x for x in a if x not in b], [x for x in b if x not in a]
    parts = []
    if any(o.op == "reset" for o in ops):
        parts.append("已清除所有篩選條件")
    if added:
        parts.append("已新增" + "、".join(f"「{x}」" for x in sorted(added)))
    if removed and not any(o.op == "reset" for o in ops):
        parts.append("已移除" + "、".join(f"「{x}」" for x in sorted(removed)))
    if (before.sort, before.sort_desc) != (after.sort, after.sort_desc):
        parts.append(f"已改為依{SORTS[after.sort]}{sort_dir_label(after)}排序")
    elif any(o.op == "sort" for o in ops):     # 要求的排序本來就是現在的排序：講清楚，不要回「條件沒有變」
        parts.append(f"現在已經是依{SORTS[after.sort]}{sort_dir_label(after)}排序")
    text = ("，".join(parts) + f"，目前共有 {count:,} 款。") if parts else f"篩選條件維持不變，目前共有 {count:,} 款。"
    res = res or {}
    if res.get("unconfirmed_count"):
        ids = res.get("insufficient") or {}
        names = "、".join(f"「{cond_label(c)}」" for c in after.hard if ids.get(c.id))
        text += f"其中 {res['matched_count']:,} 款確定符合條件，另有 {res['unconfirmed_count']:,} 款因{names or '相關'}資料不足而排在後方。"
    new_ids = {c.id for c in before.ledger}
    scoped = [c for c in after.hard if c.scope and c.id not in new_ids and c.scope.get("early_access")]
    if scoped:
        text += "這個條件只對搶先體驗的遊戲生效，正式版不受影響。"
    if any(c.field == "playtime_main" for c in after.hard):
        text += "主線時數是估計值。"
    text += ledgermod.confirm_sentence(after.ledger, after.version)
    if unhandled:
        text += "以下條件無法自動解析：" + "、".join(f"「{x}」" for x in unhandled) + "，請開啟篩選面板手動設定。"
    if unmapped:
        text += "未對應到欄位的條件：" + "、".join(unmapped) + "，已改為關鍵字搜尋。"
    return text


# ---------- API ----------

router = APIRouter(prefix="/api/library")


class ChatBody(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)


class OpsBody(BaseModel):
    ops: list[FilterOp]


# ---------- LIBA-14 條件分享 ----------
# 網址參數 f 的編碼：把帳本裡生效的條件、關鍵字、排序與「排除已擁有」寫成 JSON，
# 鍵依字母排序、不留空白，再做不補等號的 base64url。條件依內容排序，同一組條件一定得到同一個 f。
# 條件只帶 [欄位, 比較, 值, 硬軟, 範圍, 來源]，不帶編號、輪次與顯示文字，這些由載入的人重新產生。
SHARE_VERSION = 1
SHARE_MAX_LEN = 4000
SHARE_MAX_CONDITIONS = 40


def share_payload(state: FilterState) -> dict[str, Any]:
    conds = [[c.field, c.cmp, c.value, c.strength, c.scope, c.origin] for c in ledgermod.active(state.ledger)]
    conds.sort(key=lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True))
    return {"v": SHARE_VERSION, "c": conds, "k": sorted(state.keywords), "s": state.sort, "d": state.sort_desc,
            "o": state.exclude_owned}


def share_code(state: FilterState) -> str:
    raw = json.dumps(share_payload(state), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")


def parse_share(code: str, tags: set[str], lex: conceptmod.Lexicon) -> tuple[Optional[FilterState], list[str]]:
    """解開 f 並逐條驗證；任何一條不合法就整個拒絕，不默默略過，避免分享出去的條件和打開的不一樣。"""
    if not code or len(code) > SHARE_MAX_LEN:
        return None, [f"分享碼長度須介於 1 到 {SHARE_MAX_LEN} 個字元之間"]
    try:
        data = json.loads(base64.urlsafe_b64decode(code + "=" * (-len(code) % 4)).decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None, ["無法解析分享碼"]
    if not isinstance(data, dict) or data.get("v") != SHARE_VERSION:
        return None, [f"分享碼的版本不是 {SHARE_VERSION}"]
    conds, kws = data.get("c", []), data.get("k", [])
    if not isinstance(conds, list) or len(conds) > SHARE_MAX_CONDITIONS:
        return None, [f"條件必須為清單格式，且最多 {SHARE_MAX_CONDITIONS} 條"]
    if not isinstance(kws, list) or not all(isinstance(k, str) and 0 < len(k) <= 50 for k in kws) or len(kws) > 20:
        return None, ["關鍵字最多 20 組，且每組不得超過 50 字"]
    if data.get("s", "relevance") not in SORTS:
        return None, [f"排序 {data.get('s')} 不在選項內"]
    if data.get("d") not in (None, True, False) or not isinstance(data.get("o", False), bool):
        return None, ["排序方向與「排除已擁有」欄位必須為 true、false 或 null"]
    errors: list[str] = []
    ledger: list[Condition] = []
    for item in conds:
        if not isinstance(item, list) or len(item) != 6:
            errors.append(f"條件格式錯誤：{item}")
            continue
        field, cmp, value, strength, scope, origin = item
        try:
            op = FilterOp(op="set", field=field, cmp=cmp, value=value, strength=strength, scope=scope, origin=origin)
        except ValidationError as e:
            errors.append(f"{field}：{e.errors()[0]['msg']}")
            continue
        good, errs, unmapped = validate_op(op, tags, lex)
        if errs or unmapped or len(good) != 1 or good[0].field != field:
            errors += errs or [f"{field} 的數值 {value} 無效"]
            continue
        ledger.append(ledgermod.make(field, cmp, good[0].value, strength=strength, scope=scope, origin=origin))
    if errors:
        return None, errors
    return FilterState(ledger=ledger, keywords=list(kws), sort=data.get("s", "relevance"), sort_desc=data.get("d"),
                       exclude_owned=bool(data.get("o", False))), []


class LoadBody(BaseModel):
    f: str = Field(..., description="GET /api/library/share 回傳的分享碼")


def owner_of(request: Request, session: Optional[Session]) -> tuple[str, Optional[str]]:
    """登入的使用者用帳號，訪客用 gp_guest cookie；第二個值是要新設定的訪客 cookie。"""
    if session is not None:
        return f"a:{session.effective_id}", None
    g = request.cookies.get(GUEST_COOKIE)
    if g and re.fullmatch(r"[A-Za-z0-9_-]{16,64}", g):
        return f"g:{g}", None
    g = secrets.token_urlsafe(18)
    return f"g:{g}", g


def check_csrf(request: Request, session: Optional[Session]) -> None:
    """登入後改變狀態的請求要帶 CSRF 標頭；訪客沒有工作階段，靠 SameSite=Lax 的 cookie。"""
    if session is not None and request.headers.get(CSRF_HEADER, "") != session.csrf_token:
        raise HTTPException(403, detail={"error": "csrf", "message": "請重新整理頁面後再試一次"})


class Owned(set):
    """已擁有的 appid；taste 是全庫契合分（appid → 深玩機率），遊戲庫不夠大或模型不能用時是 None。"""
    taste: Optional[dict[int, float]] = None


_TASTE_CACHE: dict[tuple, dict[int, float]] = {}


def _taste_scores(hours: dict[int, float]) -> Optional[dict[int, float]]:
    """依玩過的遊戲算全庫契合分（assistant/gpa/fuse）。至少 3 款玩過 2 小時以上才算；同一份遊戲庫算一次就快取。"""
    if sum(1 for h in hours.values() if h >= 2) < 3:
        return None
    key = tuple(sorted((a, round(h, 1)) for a, h in hours.items() if h > 0))
    if key in _TASTE_CACHE:
        return _TASTE_CACHE[key]
    try:
        from gp.runtime.gpa_bridge import ASSISTANT_DIR
        import sys
        if str(ASSISTANT_DIR) not in sys.path:
            sys.path.append(str(ASSISTANT_DIR))
        from gpa import fuse
        sc = fuse.fused_scores(hours) if fuse.available() else {}
    except Exception:  # noqa: BLE001  契合模型不能用時退回原本的排序
        sc = {}
    if len(_TASTE_CACHE) > 64:
        _TASTE_CACHE.clear()
    _TASTE_CACHE[key] = sc or None
    return _TASTE_CACHE[key]


def owned_set(conn, session: Optional[Session]) -> Optional[set[int]]:
    if session is None or "steam_library" not in accounts.permissions(conn, session.effective_id):
        return None
    rows = conn.execute("SELECT appid, playtime_min FROM owned_games WHERE account_id=?", (session.effective_id,)).fetchall()
    out = Owned(r[0] for r in rows)
    out.taste = _taste_scores({int(r[0]): (r[1] or 0) / 60 for r in rows})
    return out


def _respond(payload: dict[str, Any], new_guest: Optional[str]) -> JSONResponse:
    resp = JSONResponse(payload)
    if new_guest:
        resp.set_cookie(GUEST_COOKIE, new_guest, max_age=30 * 86400, httponly=True, samesite="lax", path="/")
    return resp


def _aspects(request: Request):
    cached = getattr(request.app.state, "aspect_table", None)
    if cached is None:
        from gp.data import db
        try:
            cached = ranking.load_aspects(db.reviews_db())
        except Exception:  # 評論資料庫不存在時，面向條件全部標為未確認
            cached = ranking.AspectTable()
        request.app.state.aspect_table = cached
    return cached


def _commit(conn, owner, state: FilterState, ix, aspects, owned) -> tuple[FilterState, dict[str, Any]]:
    res = search(ix, state, aspects=aspects, owned=owned)
    enrich(conn, res["results"])
    state.last_results = [r["appid"] for r in res["results"][:20]]
    save_state(conn, owner, state)
    return state, res


def _state_out(state: FilterState, owned: Optional[set[int]] = None) -> dict[str, Any]:
    d = state.model_dump(exclude={"last_results", "ledger", "exclude_owned_chosen"})
    if owned is not None:
        d["exclude_owned"] = effective_exclude_owned(state, owned)
    active_conds = ledgermod.active(state.ledger)
    return {**d, "ledger": ledgermod.out(state.ledger),
            "price_states": price_states(state), "sort_desc_effective": sort_desc_of(state),
            "labels": [{"id": c.id, "field": c.field, "label": cond_label(c), "cmp": c.cmp, "value": c.value,
                        "strength": c.strength,
                        "removable_alone": sum(1 for x in active_conds if x.field == c.field and x.strength == c.strength) == 1}
                       for c in active_conds]}


@router.get("/state", response_model=schemas.LibraryOut, response_model_exclude_unset=True)
def get_state(request: Request, offset: int = 0, conn=Depends(get_conn),
              session: Optional[Session] = Depends(current_session)):
    owner, new_guest = owner_of(request, session)
    state = load_state(conn, owner)
    ix = gindex.get_index(conn)
    owned = owned_set(conn, session)
    res = search(ix, state, aspects=_aspects(request), owned=owned, offset=max(0, offset))
    enrich(conn, res["results"])
    return _respond({"state": _state_out(state, owned), **res}, new_guest)


@router.get("/tags", response_model=schemas.TagsOut, response_model_exclude_unset=True)
def get_tags(conn=Depends(get_conn)):
    """篩選面板的標籤選單：全部標籤依款數排序。
    中文名稱以 gp/data/tag_zh.json 為準（FPS、RPG、Roguelike 這類玩家習慣講英文的標籤直接顯示英文），
    沒有翻譯的才用概念詞庫裡最短的中文說法。aliases 是搜尋用的別名：tag_alias.json 的俗稱，
    加上概念詞庫裡正向對應到這個標籤的說法（polarity=1，排除「療癒 → 不要恐怖」這種反向的詞）。"""
    from gp.api import gamepage
    ix = gindex.get_index(conn)
    concept_zh: dict[str, str] = {}
    alias: dict[str, list[str]] = {t: list(v) for t, v in gamepage.TAG_ALIAS.items()}
    for r in conn.execute("SELECT phrase, target, weight, polarity FROM concepts WHERE target_type='tag' "
                          "ORDER BY LENGTH(phrase) DESC"):
        if r["polarity"] < 0:
            continue
        if r["weight"] >= 1 and re.search(r"[一-鿿]", r["phrase"]):
            concept_zh[r["target"]] = r["phrase"]
        if r["weight"] >= 0.6:
            alias.setdefault(r["target"], []).append(r["phrase"])
    items = []
    for t, arr in ix.tag_rank.items():
        zh = gamepage.TAG_ZH.get(t) or concept_zh.get(t)
        seen = {t.lower(), (zh or "").lower()}
        names = [a for a in alias.get(t, []) if not (a.lower() in seen or seen.add(a.lower()))]
        items.append({"tag": t, "zh": zh, "count": int((arr >= 0).sum()), "aliases": names})
    return {"tags": sorted(items, key=lambda x: (-x["count"], x["tag"]))}


@router.get("/fields", response_model=schemas.FieldsOut, response_model_exclude_unset=True)
def get_fields():
    """篩選面板的欄位表：型別、可選值、範圍與缺資料預設。面板與客服用同一份欄位，前端不用寫死選項。"""
    return {"fields": ledgermod.field_catalog(), "price_states": [{"value": k, "label": STATE_LABEL[k]} for k in PRICE_STATES]}


@router.get("/chat", response_model=schemas.LibraryChatOut, response_model_exclude_unset=True)
def get_chat(request: Request, conn=Depends(get_conn), session: Optional[Session] = Depends(current_session)):
    """目前使用者在遊戲庫客服的對話，重新整理後取回。訪客依 gp_guest cookie。"""
    owner, new_guest = owner_of(request, session)
    rows = conn.execute("SELECT role, text, data_json, created_at FROM library_chat WHERE owner=? ORDER BY id DESC LIMIT ?",
                        (owner, CHAT_KEEP)).fetchall()
    return _respond({"messages": [{"role": r["role"], "text": r["text"], "data": json.loads(r["data_json"]),
                                   "created_at": r["created_at"]} for r in reversed(rows)]}, new_guest)


@router.post("/ops", response_model=schemas.LibraryOut, response_model_exclude_unset=True)
def post_ops(body: OpsBody, request: Request, conn=Depends(get_conn),
             session: Optional[Session] = Depends(current_session)):
    """左側面板與建議按鈕直接送出的篩選變更，不經過模型。"""
    check_csrf(request, session)
    owner, new_guest = owner_of(request, session)
    before = load_state(conn, owner)
    tags = set(gindex.get_index(conn).tag_rank)
    lex = conceptmod.lexicon(conn)
    ops, errors = [], []
    for op in body.ops:
        g, e, _ = validate_op(op, tags, lex)
        ops += g
        errors += e
    if errors:
        raise HTTPException(400, detail={"error": "invalid_ops", "message": "；".join(errors)})
    ix = gindex.get_index(conn)
    owned = owned_set(conn, session)
    after = apply_ops(before, ops)
    conflict = field_conflict(before, after, ops)
    if conflict:
        return _respond({"state": _state_out(before, owned), "reply": conflict["message"], "conflict": conflict}, new_guest)
    state, res = _commit(conn, owner, after, ix, _aspects(request), owned)
    return _respond({"state": _state_out(state, owned), "reply": reply_text(before, state, res["count"], [], ops, res),
                     "undo_version": max(state.version - 1, 0) if state.version else None, **res}, new_guest)


@router.get("/share", response_model=schemas.ShareOut, response_model_exclude_unset=True)
def get_share(request: Request, conn=Depends(get_conn), session: Optional[Session] = Depends(current_session)):
    """目前條件的分享碼，前端放進網址的 ?f=。同一組條件一定得到同一個分享碼。"""
    owner, new_guest = owner_of(request, session)
    state = load_state(conn, owner)
    return _respond({"f": share_code(state), "conditions": len(ledgermod.active(state.ledger))}, new_guest)


@router.post("/load", response_model=schemas.LibraryOut, response_model_exclude_unset=True)
def post_load(body: LoadBody, request: Request, conn=Depends(get_conn),
              session: Optional[Session] = Depends(current_session)):
    """用分享碼取代目前的條件。任何一條條件不合法就回 400，不套用；套用後可以復原。"""
    check_csrf(request, session)
    owner, new_guest = owner_of(request, session)
    ix = gindex.get_index(conn)
    loaded, errors = parse_share(body.f, set(ix.tag_rank), conceptmod.lexicon(conn))
    if loaded is None:
        raise HTTPException(400, detail={"error": "invalid_share", "message": "；".join(errors)})
    before = load_state(conn, owner)
    loaded.version = before.version + 1
    owned = owned_set(conn, session)
    state, res = _commit(conn, owner, loaded, ix, _aspects(request), owned)
    return _respond({"state": _state_out(state, owned), "reply": f"已套用分享的條件，共 {res['count']:,} 款。",
                     "undo_version": before.version, **res}, new_guest)


@router.post("/undo", response_model=schemas.LibraryOut, response_model_exclude_unset=True)
def post_undo(request: Request, conn=Depends(get_conn), session: Optional[Session] = Depends(current_session)):
    check_csrf(request, session)
    owner, new_guest = owner_of(request, session)
    state = undo(conn, owner)
    ix = gindex.get_index(conn)
    owned = owned_set(conn, session)
    res = search(ix, state, aspects=_aspects(request), owned=owned)
    enrich(conn, res["results"])
    return _respond({"state": _state_out(state, owned), "reply": f"已回到上一步，目前共有 {res['count']:,} 款。", **res}, new_guest)


@router.get("/why/{appid}", response_model=schemas.WhyOut, response_model_exclude_unset=True)
def get_why(appid: int, request: Request, conn=Depends(get_conn),
            session: Optional[Session] = Depends(current_session)):
    owner, _ = owner_of(request, session)
    try:
        return why(gindex.get_index(conn), load_state(conn, owner), appid, _aspects(request), owned_set(conn, session))
    except KeyError:
        raise HTTPException(404, detail={"error": "not_found", "message": "資料庫中找不到這款遊戲"})


@router.post("/chat", response_model=schemas.LibraryOut, response_model_exclude_unset=True)
async def post_chat(body: ChatBody, request: Request, conn=Depends(get_conn),
                    session: Optional[Session] = Depends(current_session)):
    t0 = time.perf_counter()
    check_csrf(request, session)
    cooldown.check_ai(request)
    owner, new_guest = owner_of(request, session)
    payload = await _chat_turn(body, request, conn, session, owner)
    payload["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    data = {k: payload[k] for k in ("count", "stage", "unhandled") if k in payload}
    now = time.time()
    conn.execute("INSERT INTO library_chat(owner, role, text, created_at) VALUES(?,?,?,?)", (owner, "user", body.message, now))
    conn.execute("INSERT INTO library_chat(owner, role, text, data_json, created_at) VALUES(?,?,?,?,?)",
                 (owner, "assistant", payload.get("reply") or "", json.dumps(data, ensure_ascii=False), now))
    return _respond(payload, new_guest)


async def _chat_turn(body: ChatBody, request: Request, conn, session: Optional[Session], owner: str) -> dict[str, Any]:
    before = load_state(conn, owner)
    ix = gindex.get_index(conn)
    # 「回到上一步」「復原」：跟按復原鈕一樣，退回上一個版本的篩選條件
    if _UNDO.search(body.message) and len(body.message) <= 30:
        if before.version == 0:
            return {"state": _state_out(before), "reply": "目前已是最早的篩選狀態，沒有上一步可返回。", "ops": [], "stage": "rules"}
        state = undo(conn, owner)
        res = search(ix, state, aspects=_aspects(request), owned=owned_set(conn, session))
        enrich(conn, res["results"])
        return {"state": _state_out(state), "ops": [], "stage": "rules", "undo_version": max(state.version - 1, 0),
                "reply": f"已回到上一步，目前共有 {res['count']:,} 款。", **res}
    lex = conceptmod.lexicon(conn)
    tags = set(ix.tag_rank)
    pre = preprocess.preprocess(body.message)
    names = entity.get(conn)
    link = entity.link(names, pre.text, mentioned=[a for _, a in pre.mentions])
    derived = _derive_ops(conn, body.message, link, before)
    if derived is not None:
        ops_d, say = derived
        ops_r, rest = rule_parse(pre, lex, before, link)
        ops_r = [o for o in ops_r if o.op not in ("lookup", "handoff")]
        rest = [r for r in rest if not _DERIVE.search(r)]
        stage, unmapped, unhandled = "rules", [], []
        if rest:
            try:
                llm_ops, unmapped = await asyncio.wait_for(
                    agent_ops(pre.text, before, tags, lex,
                              [ix.name[ix.pos_of[a]] for a in before.last_results if a in ix.pos_of]),
                    timeout=max(float(config.get_settings().LIBRARY_LLM_TIMEOUT), 4.0))
            except asyncio.TimeoutError:
                llm_ops, unmapped = None, []
            if llm_ops is None:
                unhandled = rest
            else:
                ops_r = _merge(ops_r + llm_ops) if ops_r else llm_ops
                stage = "small"
        else:
            checked = []
            for op in ops_r:
                g, _, u = validate_op(op, tags, lex)
                checked += g
                unmapped += u
            ops_r = checked
        if any(o.field == "exclude_owned" for o in ops_r):
            ops_r = [o for o in ops_r if o.field != "exclude_owned"]
        all_ops = _merge(ops_d + ops_r)
        after_d = apply_ops(before, ops_d)
        after = apply_ops(after_d, ops_r)
        if link and link.appids:
            after.focus = link.appids[0]
        owned = owned_set(conn, session)
        conflict = field_conflict(before, after, all_ops)
        if conflict:
            return {"state": _state_out(before, owned), "reply": conflict["message"], "conflict": conflict,
                    "ops": [o.model_dump() for o in all_ops], "stage": stage, "unhandled": unhandled}
        state, res = _commit(conn, owner, after, ix, _aspects(request), owned)
        if ops_r or unhandled or unmapped:
            full_reply = say + reply_text(after_d, state, res["count"], unmapped, ops_r, res, unhandled)
        else:
            full_reply = say + f"套用後共有 {res['count']:,} 款。如果想恢復原本的條件，可以輸入「回到上一步」。"
        return {"state": _state_out(state, owned), "ops": [o.model_dump() for o in all_ops], "stage": stage,
                "unhandled": unhandled, "undo_version": max(state.version - 1, 0), "reply": full_reply, **res}
    quick_info = QUICK_INFO in body.message
    if pre.mentions and not quick_info:
        bare = pre.text
        for name, _ in pre.mentions:
            bare = bare.replace(name, " ")
        if bare.strip() and not _FILTERISH.search(bare) and not _QUESTION.search(bare):   # 引用遊戲後問的不是篩選（「我會不會喜歡」「難不難」）：交給問 AI
            return _handoff_payload(conn, before, pre, "rules")
    ops, rest = rule_parse(pre, lex, before, link)
    stage, unmapped, unhandled = "rules", [], []
    if rest or not ops:
        try:
            llm_ops, unmapped = await asyncio.wait_for(
                agent_ops(pre.text, before, tags, lex,
                          [ix.name[ix.pos_of[a]] for a in before.last_results if a in ix.pos_of]),
                timeout=max(float(config.get_settings().LIBRARY_LLM_TIMEOUT), 4.0))
        except asyncio.TimeoutError:
            llm_ops, unmapped = None, []
        if llm_ops is None:
            if not ops:
                if pre.mentions:
                    target_id = pre.mentions[0][1]
                    before.focus = target_id
                    save_state(conn, owner, before)
                    lu = await do_lookup(conn, FilterOp(op="lookup", target=target_id, fields=["price", "tags", "short_desc"], note="aspects"), question=body.message)
                    return {"state": _state_out(before), "lookup": lu, "reply": lu["reply"], "ops": [], "stage": "ai"}
                return _handoff_payload(conn, before, pre, "failed")
            unhandled = rest   # 模型逾時：規則做得到的先套用，沒處理的字句要講出來
        else:
            ops, stage = _merge(ops + llm_ops) if ops else llm_ops, "small"
    else:
        checked = []
        for op in ops:
            g, _, u = validate_op(op, tags, lex)
            checked += g
            unmapped += u
        ops = checked
    payload: dict[str, Any] = {"ops": [o.model_dump() for o in ops], "stage": stage}
    lookup = next((o for o in ops if o.op == "lookup"), None)
    if any(o.op == "handoff" for o in ops) or not ops:
        # 不是篩選、也不是單款查詢：不在客服裡回答，給「前往問 AI 頁詢問」的按鈕
        return _handoff_payload(conn, before, pre, stage)
    explain = next((o for o in ops if o.op == "explain"), None)
    if explain:
        return {**payload, **explain_reply(request, conn, session, owner, before, explain), "state": _state_out(before)}
    if lookup:
        if lookup.target:   # 記住問的是哪一款，下一句「它多少錢」才知道指的是誰；篩選條件與版本不變
            before.focus = lookup.target
            save_state(conn, owner, before)
        lu = await do_lookup(conn, lookup, question=body.message)
        payload.update(state=_state_out(before), lookup=lu)
        payload["reply"] = lu["reply"]
        return payload
    owned = owned_set(conn, session)
    if any(o.field == "exclude_owned" for o in ops):
        ops = [o for o in ops if o.field != "exclude_owned"]
    after = apply_ops(before, ops)
    conflict = field_conflict(before, after, ops)
    if conflict:
        payload.update(state=_state_out(before), reply=conflict["message"], conflict=conflict, unhandled=unhandled)
        return payload
    state, res = _commit(conn, owner, after, ix, _aspects(request), owned)
    payload.update(state=_state_out(state), unhandled=unhandled, undo_version=max(state.version - 1, 0),
                   reply=reply_text(before, state, res["count"], unmapped, ops, res, unhandled), **res)
    return payload


def _handoff_payload(conn, before: FilterState, pre, stage: str) -> dict[str, Any]:
    """交給問 AI 頁的問題：引用的遊戲名稱已經在 pre.text 裡；問「哪個比較好」這類比較題時附上目前清單的前五款。"""
    question = re.sub(r"\s+", " ", pre.text).strip()
    if not pre.mentions and before.last_results and _HANDOFF.search(question):
        ix = gindex.get_index(conn)
        names = [ix.name[ix.pos_of[a]] for a in before.last_results[:5] if a in ix.pos_of]
        if names:
            question += "（可從以下遊戲中選擇：" + "、".join(names) + "）"
    appids = [a for _, a in pre.mentions] or before.last_results[:10]
    return {"state": _state_out(before), "reply": HANDOFF_TEXT, "ops": [], "stage": stage,
            "handoff": {"appids": appids, "filters": _state_out(before),
                        "ledger": ledgermod.out(before.ledger), "question": question}}


_UNDO = re.compile(r"回到上一步|上一步|復原|還原|退回|取消剛剛|undo", re.I)
_DERIVE = re.compile(r"特徵|共同|共通|共同點|類似這些|像這些|像這幾款|這種感覺|套用.{0,4}篩選|當成篩選|轉成篩選|相似|類似|同類型|同風格|(?<![好畫偶肖])像(?!素|片|是)|跟.{1,30}一樣|那種|這種|這類|那類|類的|類遊戲")
_DERIVE_SKIP = {"Indie", "Singleplayer", "Action", "Adventure", "Casual", "2D", "3D", "Great Soundtrack", "Atmospheric",
                "Colorful", "Cute", "Funny", "Beautiful", "Masterpiece", "Classic", "Addictive", "Replay Value", "Controller",
                "Fantasy", "Family Friendly", "Moddable", "Early Access", "Free to Play", "Multiplayer", "Co-op"}


def _derive_ops(conn, text: str, link, state: Optional[FilterState] = None) -> Optional[tuple[list[FilterOp], str]]:
    """單款或多款引用時抽出代表標籤套用篩選（例如「篩選跟這款相似的遊戲」或「喜歡這幾款，抽出特徵套用篩選」）。"""
    ids = list(dict.fromkeys(m.appid for m in (link.mentions if link else []) if m.appid))
    if not ids and state and state.focus:
        ids = [state.focus]
    if not ids or not _DERIVE.search(text):
        return None
    from collections import Counter
    cnt: Counter = Counter()
    for a in ids:
        rows = conn.execute("SELECT tag FROM game_tags WHERE appid=? ORDER BY rank LIMIT 12", (a,)).fetchall()
        cnt.update(list(dict.fromkeys(r[0] for r in rows if r[0] not in _DERIVE_SKIP)))   # 保留標籤排名順序，同票時排名高的先選
    need = 2 if len(ids) >= 2 else 1
    common = [t for t, n in cnt.most_common() if n >= need][:3]
    if not common:
        return None
    loose = bool(re.search(r"從寬|寬鬆|放寬|不用太嚴|大概", text)) or len(ids) == 1
    ops = [FilterOp(op="add", field="tags_include", value=common,
                    origin="lexicon", note="、".join(common), strength="soft" if loose else None)]
    pcts = [r[0] for r in conn.execute(f"SELECT pct FROM review_summary WHERE appid IN ({','.join('?' * len(ids))})", ids) if r[0]]
    if pcts and len(ids) >= 2:
        ops.append(FilterOp(op="set", field="review_pct_min", cmp=">=", value=float(max(70, int(min(pcts)) - 5))))
    names = "、".join(m.text for m in link.mentions if m.appid) if link and link.mentions else ""
    if not names and ids:
        ix = gindex.get_index(conn)
        names = "、".join(ix.name[ix.pos_of[a]] for a in ids if a in ix.pos_of)
    from gp.api import gamepage
    common_zh = [gamepage.TAG_ZH.get(t) or t for t in common]
    ops[0].note = "、".join(common_zh)
    if len(ids) == 1:
        say = f"已依《{names}》的核心標籤（{'、'.join(common_zh)}）篩選相似遊戲，"
    else:
        say = (f"從 {names} 歸納出的共同特徵：{'、'.join(common_zh)}（至少兩款遊戲共有的玩家標籤）"
               + ("，採寬鬆比對（符合部分標籤即可）" if loose else "，須符合全部標籤")
               + (f"；好評率門檻則設定為這些遊戲中最低好評率再減 5 個百分點，即 {ops[-1].value:g}% 以上" if pcts else "") + "。")
    return ops, say


def explain_reply(request: Request, conn, session, owner: str, state: FilterState, op: FilterOp) -> dict[str, Any]:
    """「第二款為什麼在清單裡」：直接用 why() 的結果回答，不經過模型。"""
    target = op.target
    if target is not None and 1 <= target <= len(state.last_results):
        target = state.last_results[target - 1]
    try:
        w = why(gindex.get_index(conn), state, target, _aspects(request), owned_set(conn, session))
    except KeyError:
        return {"reply": "資料庫中找不到這款遊戲。"}
    parts = [w["name"] + ("位於目前的篩選清單中。" if w["in_results"] else "不在目前的篩選清單中。")]
    if w["met"]:
        parts.append("符合的條件：" + "、".join(w["met"]) + "。")
    if w["unconfirmed"]:
        parts.append("資料不足而無法確認的條件：" + "、".join(w["unconfirmed"]) + "。")
    if w["not_met"]:
        parts.append("不符合的條件：" + "、".join(w["not_met"]) + "。")
    return {"reply": "".join(parts), "why": w}


def price_line(conn, ix, appid: int) -> str:
    """單款查詢的價格：直接讀索引和 games 表，不呼叫 ITAD，所以在遊戲庫裡可以馬上回答。"""
    i = ix.pos_of[appid]
    bits = int(ix.price_bits[i])
    if bits & gindex.FREE:
        return "這款是免費遊戲"
    if bits & gindex.NA:
        return "Steam 目前沒有販售這款遊戲"
    price, low = float(ix.price[i]), ix.low_twd[i]
    row = conn.execute("SELECT price_initial_twd FROM games WHERE appid=?", (appid,)).fetchone()
    initial = row[0] if row and row[0] else price
    text = f"Steam 目前售價 NT${price:,.0f}"
    if bits & (gindex.SALE | gindex.GIVEAWAY):
        text += f"，原價 NT${initial:,.0f}，折扣 {int(ix.discount[i] or 100)}%"
    if low == low:
        text += "，現在就是史低" if bits & gindex.LOW else f"，史低是 NT${low:,.0f}（根據 IsThereAnyDeal 紀錄）"
    return text


def _sample_reviews(appid: int, limit_pos: int = 3, limit_neg: int = 2) -> tuple[list[str], list[str]]:
    """從 reviews.db 抽幾則有實質內容的正評與負評節錄（優先繁體／中文），讓 AI 講得出具體亮點與抱怨。"""
    from gp.data import db
    pos_out: list[str] = []
    neg_out: list[str] = []
    try:
        rconn = db.reviews_db()
    except Exception:   # noqa: BLE001
        return pos_out, neg_out
    try:
        for voted_up, lim, bucket in ((1, limit_pos, pos_out), (0, limit_neg, neg_out)):
            rows = rconn.execute(
                "SELECT text, playtime_at_review, lang FROM reviews "
                "WHERE appid=? AND voted_up=? AND length(text) >= 30 "
                "ORDER BY (CASE lang WHEN 'tchinese' THEN 0 WHEN 'schinese' THEN 1 ELSE 2 END), "
                "coalesce(playtime_at_review, 0) DESC LIMIT 12",
                (appid, voted_up),
            ).fetchall()
            for txt, hrs_val, _ in rows:
                clean = re.sub(r"\s+", " ", str(txt or "")).strip()
                if len(clean) < 25:
                    continue
                hrs = f"（已遊玩 {round(hrs_val):,} 小時）" if hrs_val and hrs_val >= 1 else ""
                bucket.append(f"{clean[:150]}{'…' if len(clean) > 150 else ''}{hrs}")
                if len(bucket) >= lim:
                    break
    except Exception:   # noqa: BLE001
        pass
    finally:
        rconn.close()
    return pos_out, neg_out


async def _ai_lookup_reply(conn, ix, appid: Optional[int], name: Optional[str], question: str,
                           facts_lines: list[str], fallback: str) -> str:
    """用真實遊戲資料、玩法標籤與正負評原文節錄，呼叫 LLM 生成有實質內容的繁體中文回覆（逾時或失敗才退回 fallback）。"""
    if not appid or not question.strip():
        return fallback
    from gp.models import gateway
    context_lines: list[str] = []
    if appid in ix.pos_of:
        i = ix.pos_of[appid]
        context_lines.append(f"遊戲名稱：{ix.name[i]}")
        context_lines.append(f"價格：{price_line(conn, ix, appid)}")
        if ix.pct[i] == ix.pct[i]:
            context_lines.append(f"Steam 好評率：{ix.pct[i]:.0f}%（共 {int(ix.total[i]):,} 篇評論）")
        if ix.playtime_main is not None and ix.playtime_main[i] == ix.playtime_main[i]:
            context_lines.append(f"主線通關約：{round(float(ix.playtime_main[i]), 1):g} 小時")
        if ix.year[i] >= 0:
            context_lines.append(f"發行年份：{int(ix.year[i])}")
        context_lines.append(f"繁中介面：{'有' if ix.zh_interface[i] else '無'}；中文語音：{'有' if ix.zh_audio[i] else '無'}")
        if ix.deck[i]:
            context_lines.append(f"Steam Deck：{ix.deck[i]}")
    row = conn.execute("SELECT developer, short_desc FROM games WHERE appid=?", (appid,)).fetchone()
    if row:
        if row[0]:
            context_lines.append(f"開發商：{row[0]}")
        if row[1]:
            context_lines.append(f"官方簡介：{str(row[1]).strip()[:360]}")
    tag_rows = conn.execute("SELECT tag FROM game_tags WHERE appid=? ORDER BY rank LIMIT 8", (appid,)).fetchall()
    if tag_rows:
        context_lines.append("核心玩法標籤：" + "、".join(str(r[0]) for r in tag_rows))
    for line in facts_lines:
        if line and line not in context_lines:
            context_lines.append(line)
    pos_q, neg_q = _sample_reviews(appid)
    if pos_q:
        context_lines.append("【玩家正評實際節錄】\n" + "\n".join(f"- {q}" for q in pos_q))
    if neg_q:
        context_lines.append("【玩家負評實際節錄】\n" + "\n".join(f"- {q}" for q in neg_q))
    clean_q = re.sub(r"@\[([^\]]+)\]\(\d+\)", r"《\1》", question).strip()
    msgs = [
        {
            "role": "system",
            "content": (
                "你是 GamePilot 的遊戲顧問，請用清楚、直接、有實質資訊的台灣繁體中文回答玩家提問。"
                "假設對方完全沒玩過這款遊戲，遵守以下規則：\n"
                "1. 先用 1 到 2 句說明實際玩法（玩家在遊戲中主要進行什麼操作與核心循環），不要只丟類型標籤。\n"
                "2. 只要提到劇情、玩法或某項特色，就必須依據官方簡介與玩家正評節錄講出具體細節；同時也要依據負評節錄與面向數據，點出實際被抱怨的缺點或上手門檻。\n"
                "3. 若問題涉及價格或值不值得買，直接對比現價、史低與主線通關時數，給出客觀參考，不要用「閉眼入」「買就對了」這類推銷詞。\n"
                "4. 文風與禁令：\n"
                "   - 採用正常網站的客觀說明口吻，主語一致，講完事實就停，不加感嘆或雞湯結尾。\n"
                "   - 禁止英式中文（「讓玩家能夠進行…」「對於…而言」「不僅…更…」）、禁止自問自答、禁止替中文詞彙亂加英文括號。\n"
                "   - 嚴禁空泛推銷廢話：絕不使用「非常好看」「極具口碑」「品質有保障」「相當札實」「精打細算」「強烈推薦」「值得一試」「值得一玩」「不容錯過」「隨時隨地享受」。\n"
                "   - 反例：這款遊戲不僅劇情非常好看，更讓玩家進行一場充滿驚喜的冒險，絕對值得一試！\n"
                "   - 正例：玩家主要透過潛行與環境互動解開線索，正評普遍肯定多線結局的分支設計，但負評指出中後期解謎提示過少，容易卡關。\n"
                "5. 僅依提供的資料與準確常識說明，絕不捏造未提供的價格或評論數字，百分比一律寫成 20% 格式；不用 Markdown 星號（**）或井號標題；控制在 200 到 340 字、分 2 到 3 段。"
            ),
        },
        {
            "role": "user",
            "content": f"玩家提問：{clean_q}\n\n【真實遊戲資料與評論】\n" + "\n".join(context_lines),
        },
    ]
    try:
        res = await asyncio.wait_for(
            gateway.chat("large", msgs, max_tokens=560, temperature=0.35, purpose="library_lookup_ai"),
            timeout=20.0,
        )
        txt = (res.text or "").replace("**", "").strip()
        # 代理端點被限流時會把「Submit Appeal: https://…」當正文回傳；不是中文回答就退回事實版
        cjk = len(re.findall(r"[一-鿿]", txt))
        if res.ok and cjk >= 40 and cjk / max(len(txt), 1) >= 0.3 and not re.search(r"appeal|https?://", txt, re.I):
            return txt
    except Exception:   # noqa: BLE001 模型失敗或逾時時安全降級
        pass
    return fallback


async def do_lookup(conn, op: FilterOp, question: str = "") -> dict[str, Any]:
    """lookup 只查欄位，不改篩選條件。取得真實事實與評論面向後，接入 AI 生成自然回答。"""
    if op.note.startswith("out_of_range:"):
        n = op.note.split(":")[1]
        return {"appid": None, "name": None, "evidence": [],
                "reply": f"目前的清單只有 {n} 款遊戲，無法對應到指定的遊戲。篩選條件維持不變。"}
    from gp.data import db
    from gp.runtime import executor
    if op.note == "reviews":
        r_out = await review_lookup(conn, op.target)
        ix = gindex.get_index(conn)
        r_out["reply"] = await _ai_lookup_reply(conn, ix, op.target, r_out.get("name"), question, [r_out["reply"]], r_out["reply"])
        return r_out
    if op.note == "fields+reviews":
        a = await do_lookup(conn, op.model_copy(update={"note": ""}), question="")
        b = await review_lookup(conn, op.target)
        head = a["reply"].replace("篩選條件維持不變。", "").rstrip()
        nl = chr(10)
        tail = b["reply"].split(nl, 1)[1] if nl in b["reply"] else b["reply"]
        fallback = head + nl + "負評重點：" + nl + tail
        ix = gindex.get_index(conn)
        reply = await _ai_lookup_reply(conn, ix, op.target, a.get("name"), question, [head, "負評重點：" + tail], fallback)
        return {**a, "evidence": a["evidence"] + b["evidence"], "reply": reply}
    rconn = db.reviews_db()
    ctx = executor.ToolContext(conn=conn, extra={"reviews_conn": rconn})
    evidence = []
    facts = [f for f in op.fields if f != "price"]
    if facts:
        r = await executor.invoke_tool("game_facts", {"appids": [op.target], "fields": facts}, ctx)
        evidence += r.evidence
    if op.note == "aspects" or not op.fields:
        r = await executor.invoke_tool("review_aspects", {"appids": [op.target]}, ctx)
        evidence += r.evidence
    rconn.close()
    ev = [e.model_dump() for e in evidence]
    ix = gindex.get_index(conn)
    name = ix.name[ix.pos_of[op.target]] if op.target in ix.pos_of else None
    # 同一個欄位的多筆資料（例如每個標籤一筆）合成一行，每個欄位各占一行
    lines: dict[str, list[str]] = {}
    for e in evidence:
        if e.display:
            lines.setdefault(e.field, []).append(e.display.rstrip("。"))
    shown = [("標籤：" + "、".join(v[:6])) if f == "tags" else "、".join(v[:4]) for f, v in lines.items()][:6]
    if "price" in op.fields and op.target in ix.pos_of:
        shown.insert(0, price_line(conn, ix, op.target))
    if shown:
        head = f"{name}\n" if name else ""
        fallback = head + "\n".join(f"・{x}" + ("" if x[-1:] in "。.!?！？" else "。") for x in shown) + "\n篩選條件維持不變。"
    else:
        fallback = (f"{name}：" if name else "") + "查無相關資料。篩選條件維持不變。"
    reply = await _ai_lookup_reply(conn, ix, op.target, name, question, shown, fallback)
    return {"appid": op.target, "name": name, "evidence": ev, "reply": reply}


REVIEW_TOP = 3


def _quote(rconn, review_id: str) -> Optional[dict[str, Any]]:
    r = rconn.execute("SELECT text, playtime_at_review FROM reviews WHERE review_id=?", (review_id,)).fetchone()
    if not r:
        return None
    text = re.sub(r"\s+", " ", r[0] or "").strip()
    return {"review_id": review_id, "text": text[:120] + ("…" if len(text) > 120 else ""), "playtime_h": r[1]}


def _quote_line(q: dict[str, Any]) -> str:
    hours = "" if q["playtime_h"] is None else f"（評論者遊玩 {q['playtime_h']:,.0f} 小時）"
    return f"「{q['text']}」{hours}"


async def review_lookup(conn, appid: int) -> dict[str, Any]:
    """「評論都在罵什麼」：取負評比例最高的面向與引文，附評論者時數；沒有面向資料時改查評論原文（定稿 18.1）。"""
    from gp.data import db
    from gp.runtime import executor
    ix = gindex.get_index(conn)
    name = ix.name[ix.pos_of[appid]] if appid in ix.pos_of else None
    rconn = db.reviews_db()
    ctx = executor.ToolContext(conn=conn, extra={"reviews_conn": rconn})
    try:
        r = await executor.invoke_tool("review_aspects", {"appids": [appid]}, ctx)
        rows = [e for e in r.evidence if e.kind != "notice" and e.value.get("neg")]
        rows.sort(key=lambda e: -e.value["neg"] / max(e.value["sample_n"], 1))
        lines, evidence = [], list(r.evidence)
        for e in rows[:REVIEW_TOP]:
            v = e.value
            line = f"{e.display}（負評占總評論數的 {v['neg'] / v['sample_n']:.0%}）。"
            quotes = [q for q in (_quote(rconn, i) for i in v["neg_quote_ids"]) if q]
            if quotes:
                line += "例如：" + _quote_line(quotes[0])
            lines.append(line)
        if not lines:
            s = await executor.invoke_tool("review_search", {"appid": appid, "query": "負評 抱怨 問題"}, ctx)
            evidence += s.evidence
            quotes = [e.value for e in s.evidence if e.field == "review_quote" and not e.value["voted_up"]]
            lines = [_quote_line({"text": q["text"], "playtime_h": q["playtime_h"]}) for q in quotes[:REVIEW_TOP]]
    finally:
        rconn.close()
    if lines:
        reply = (f"{name}\n" if name else "") + "\n".join(f"・{x}" for x in lines) + "\n篩選條件維持不變。"
    else:
        reply = (f"{name}：" if name else "") + "目前查無這款遊戲的負面評論資料。篩選條件維持不變。"
    return {"appid": appid, "name": name, "evidence": [e.model_dump() for e in evidence], "reply": reply}
