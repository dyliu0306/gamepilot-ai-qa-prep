"""單款遊戲的「投入預估」：會玩多久、超過主線時數的機率、入坑風險、口味契合。

聊天（「我會願意投入這款嗎」「這款我會玩多久」）與遊戲頁價格欄下方共用同一份資料。
數字都來自已驗證的模型，這裡只負責組合與措辭：
- 個人時數區間：研究紀錄 35A（personal_hours）；不在品味表的遊戲退回停玩時數模型（survsvc）。
- 超過主線通關時數的機率：研究紀錄 36A（prob_over），只在 0.5–100 小時內有效。
- 入坑風險：研究紀錄 20／21A／28A（taste.risk），是相近玩家的群體統計，不是個人預測。
- 口味契合：融合分數在玩家還沒有的遊戲裡的名次（more.personal_fit）。
"""
from __future__ import annotations

from . import more, taste
from . import respond as R

RISK_LABEL = {"low": "入坑風險偏低", "mid": "入坑風險中等", "high": "入坑風險偏高"}


def _h(x: float | None) -> str:
    if x is None:
        return ""
    if x < 1:
        return "不到 1 小時"
    return f"{x:.0f} 小時" if x >= 10 else f"{x:.1f}".rstrip("0").rstrip(".") + " 小時"


def _odd_main(g) -> bool:
    """IGDB 主線遠高於評論者時數時多半是沒有結局的多人遊戲或回報錯誤，不拿來當門檻（同 agent.hours_text）。"""
    return bool(g.hltb_main) and (g.hltb_main > 300 or bool(g.pt_p75 and g.pt_n >= 50 and g.hltb_main > 3 * g.pt_p75))


def estimate(kb, owned: dict | None, appid: int) -> dict | None:
    """回傳前端與聊天共用的結構；遊戲不存在回 None。沒登入或遊戲庫太小時 pred／risk／fit 為 None，並在 reason 說明。"""
    g = kb.games.get(int(appid))
    if g is None:
        return None
    own = {a: v for a, v in (owned or {}).items() if a in kb.games}
    typ = taste.typical_hours(g.appid)
    out: dict = {"appid": g.appid, "name": R.name(g), "logged": bool(own), "owned_hours": None,
                 "typical": round(typ, 1) if typ else (round(g.pt_med, 1) if g.pt_med else None),
                 "typical_src": "players" if typ else ("reviewers" if g.pt_med else None),
                 "main": None if _odd_main(g) or not g.hltb_main else float(g.hltb_main),
                 "pred": None, "over": None, "risk": None, "fit": None, "reason": ""}
    if not own:
        out["reason"] = "login"
        return out
    if g.appid in own:
        out["owned_hours"] = float(own[g.appid].get("hours") or 0)
        out["reason"] = "owned"
        return out
    if not taste.is_personal_ready(own):
        out["reason"] = "few"
        return out
    p = more.hours_for(own, [g.appid]).get(g.appid)
    if p and p.get("med") is not None:
        out["pred"] = {"lo": round(float(p.get("lo") or 0), 1), "med": round(float(p["med"]), 1),
                       "hi": round(float(p["hi"]), 1) if p.get("hi") else None, "n": int(p.get("n") or 0)}
        if "r" in p and out["main"] and 0.5 <= out["main"] <= 100:
            po = taste.prob_over(g.appid, out["main"], p["r"])
            if po is not None:
                out["over"] = {"t": out["main"], "p": int(round(po * 100 / 5) * 5)}
    try:
        r = taste.risk(own, g.appid)
    except Exception:  # noqa: BLE001
        r = None
    if r:
        lvl = "high" if r["bin"] == 0 else "low" if r["bin"] == 4 else "mid"
        out["risk"] = {"level": lvl, "label": RISK_LABEL[lvl], "hook": int(round(r["hook"] * 100)),
                       "bounce": int(round(r["bounce"] * 100)),
                       "basis": [R.name(kb.games[b]) for b in r.get("basis") or [] if b in kb.games][:2]}
    try:
        fit = more.personal_fit(kb, own, g.appid)
    except Exception:  # noqa: BLE001
        fit = None
    if fit:
        out["fit"] = {"top_pct": round(max(fit["top_pct"] * 100, 0.1), 1), "rank": fit["rank"], "total": fit["total"],
                      "similar": [{"appid": b, "name": R.name(kb.games[b]), "hours": h} for b, h in fit["similar"][:3]]}
    if not (out["pred"] or out["risk"] or out["fit"]):
        out["reason"] = "model"
    return out


def lines(est: dict | None) -> list[str]:
    """資料區用的條列（不經過模型，數字原樣）。"""
    if not est:
        return []
    nm = est["name"]
    typ = est.get("typical")
    typ_s = (f"{'一般玩家（含只玩一下的人）' if est.get('typical_src') == 'players' else '評論者'}的時數中位數約 {_h(typ)}") if typ else ""
    if est["reason"] == "login":
        return [f"登入 Steam 並公開遊戲庫後，系統才能依你的遊玩紀錄預估《{nm}》的投入時數與入坑風險" + (f"；目前只能提供{typ_s}" if typ_s else "")]
    if est["reason"] == "owned":
        return [f"你的遊戲庫已有《{nm}》，目前玩了 {_h(est['owned_hours']) or '0 小時'}" + (f"；{typ_s}" if typ_s else "")]
    if est["reason"] == "few":
        return ["你的遊戲庫裡遊玩滿 2 小時的遊戲不到 3 款，資料不足以預估投入時數"]
    out = []
    p = est.get("pred")
    if p:
        if p["med"] < 1:
            s = "依你的遊戲庫預估：遊玩時數可能不到 1 小時"
        elif p.get("hi"):
            lo = "1 小時內" if p["lo"] < 1 else _h(p["lo"])
            s = f"依你的遊戲庫預估：總遊玩時數中間值約 {_h(p['med'])}，相近的玩家約 60% 落在 {lo}到 {_h(p['hi'])}之間"
        else:
            s = f"依你的遊戲庫預估：通常至少會玩 {_h(p['lo'])}，中間值約 {_h(p['med'])}"
        out.append(s + (f"（{typ_s}）" if typ_s else ""))
    elif typ_s:
        out.append(f"這款不在個人時數模型的範圍內，只能提供{typ_s}")
    o = est.get("over")
    if o:
        out.append(f"開始玩之後，超過主線通關時數（{_h(o['t'])}）的機率約 {o['p']}%")
    r = est.get("risk")
    if r:
        bar = f"（{_h(typ)}）" if typ else ""
        out.append(f"{r['label']}：遊玩紀錄和你相近的玩家中，約 {r['bounce']}% 開始後兩週內玩不到 1 小時；"
                   f"兩週內就玩到同款玩家一般時數{bar}的約 {r['hook']}%（群體統計，不是個人預測）")
    f = est.get("fit")
    if f:
        sim = "、".join(f"《{x['name'].strip('《》')}》{_h(x['hours'])}" for x in f["similar"][:2] if x["hours"])
        out.append(f"口味契合：在你還沒有的 {f['total']:,} 款遊戲裡排第 {f['rank']:,} 名（{more.fit_tier(f['rank'])}）" + (f"，最接近你玩過的{sim}" if sim else ""))
    return out
