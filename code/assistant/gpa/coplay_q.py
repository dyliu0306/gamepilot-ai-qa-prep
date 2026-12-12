"""「深度投入 A 的玩家中，有多少比例也深度投入 B」：直接查 research.db（唯讀）回答（研究紀錄 42C）。

- 深度投入：玩家在該款的時數落在「擁有且玩過（時數 > 0）的玩家」前 X%（預設 25%，玩家可指定）。
- 只用訓練、驗證與校準切分的玩家（u < 0.9），測試切分不讀，跟研究同一條規則。
- 只回傳匿名的計數與比例，不碰任何 SteamID 以外的資料，也不把 SteamID 寫出去。
- research.db 沒有 appid 索引，一次查詢約 5 秒；同一組問題的結果會快取。
"""
from __future__ import annotations

import hashlib
import re
import sqlite3

import numpy as np

from .kb import DATA

Q = re.compile(r"(深度投入|深玩|前\s*\d+\s*[%％]|玩很久|玩很深).{0,60}(玩家|的人).{0,40}(比例|多少|幾成|百分之|機率)")
TOP = re.compile(r"前\s*(\d+)\s*[%％]")
SALT = "gamepilot-2026"
_cache: dict = {}


def _u(sid: str) -> float:
    h = hashlib.sha1(f"{SALT}|p{sid}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def stats(a: int, b: int, top: float = 0.25) -> dict | None:
    key = (a, b, top)
    if key in _cache:
        return _cache[key]
    p = DATA / "research.db"
    if not p.exists():
        return None
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        rows = c.execute("SELECT steamid, appid, playtime_forever FROM lib_obs WHERE snap=1 AND appid IN (?, ?) AND playtime_forever > 0",
                         (a, b)).fetchall()
        n_all = c.execute("SELECT COUNT(DISTINCT steamid) FROM lib_snap").fetchone()[0]
    finally:
        c.close()
    keep = {}
    for sid, app, pt in rows:
        if sid not in keep:
            keep[sid] = _u(sid) < 0.9
    ha = {s: pt for s, app, pt in rows if app == a and keep[s]}
    hb = {s: pt for s, app, pt in rows if app == b and keep[s]}
    if len(ha) < 30 or len(hb) < 30:
        return None
    ta, tb = np.quantile(list(ha.values()), 1 - top), np.quantile(list(hb.values()), 1 - top)
    da = {s for s, v in ha.items() if v >= ta}
    db = {s for s, v in hb.items() if v >= tb}
    own_b = da & set(hb)
    out = {"n_players": int(round(n_all * 0.9)), "na": len(ha), "nb": len(hb), "deep_a": len(da), "deep_b": len(db),
           "a_own_b": len(own_b), "both": len(da & db), "ta_h": ta / 60, "tb_h": tb / 60, "top": top,
           "base_b_among_b": len(db) / len(hb)}
    _cache[key] = out
    return out


def answer(kb, a: int, b: int, text: str) -> str | None:
    from . import respond as R
    m = TOP.search(text)
    top = min(max(float(m.group(1)) / 100, 0.05), 0.5) if m else 0.25
    s = stats(a, b, top)
    if not s:
        return None
    na, nb = R.name(kb.games[a]), R.name(kb.games[b])
    pct = f"{top * 100:.0f}%"
    r1 = s["both"] / s["deep_a"] if s["deep_a"] else 0
    r2 = s["both"] / s["a_own_b"] if s["a_own_b"] else 0
    return (f"本項數據直接統計自 GamePilot 收錄的公開 Steam 個人遊戲庫資料（排除研究資料庫中的測試集玩家），並非模型推估。"
            f"統計僅計入有實際遊玩紀錄（時數大於 0）的玩家，並將「深度投入」定義為遊玩時數位於該款遊戲玩家的前 {pct}。\n"
            f"- {na} 的前 {pct} 門檻為 {s['ta_h']:.0f} 小時，符合的玩家共 {s['deep_a']:,} 位（在 {s['na']:,} 位玩過的玩家中）。\n"
            f"- {nb} 前 {pct} 的門檻是 {s['tb_h']:.0f} 小時。\n"
            f"- 在深度投入 {na} 的 {s['deep_a']:,} 位玩家中，同時深度投入 {nb} 的有 {s['both']:,} 位（約占 {r1:.0%}）；"
            f"若僅計算其中也玩過 {nb} 的 {s['a_own_b']:,} 位玩家，比例則約為 {r2:.0%}。\n"
            f"- 基準對照：所有玩過 {nb} 的玩家中，依定義本來就有 {s['base_b_among_b']:.0%} 落在前 {pct}；"
            f"因此 {r2:.0%} 與 {s['base_b_among_b']:.0%} 的差距，才代表「深度遊玩 {na} 的玩家也較容易深度遊玩 {nb}」的關聯程度。\n"
            "註：本統計僅反映願意公開個人遊戲庫的 Steam 玩家群體，不一定能代表全體 Steam 玩家。")
