"""額外的事實段落與遊戲庫問答：買或等、顯卡比對、遊戲庫。"""
from __future__ import annotations

import bisect
import math
import time

from . import survsvc
from . import respond as R, taste, tools
from .extra import GPU, next_sale

_gpu = None


def timing_text(kb, g) -> str:
    """買或等：只陳述資料（現價與史低的差距、過去一年的折扣節奏、下一次官方特賣），不預測。"""
    es = kb.sales.get(g.appid, [])
    now = time.time()
    rec = [e for e in es if e[3] > 0 and e[0] >= now - 365 * 86400]
    parts = []
    if g.discount > 0:
        parts.append(f"現在正在打折（-{g.discount}%）")
    if g.low is not None and g.price is not None and g.low > 0:
        parts.append("現價就是史低" if g.price <= g.low else f"現價比史低 {R.money(g.low)} 高 {g.price / g.low * 100 - 100:.0f}%")
    if rec:
        cuts = sorted(e[3] for e in rec)
        last = max(e[0] for e in rec)
        parts.append(f"過去 12 個月打折 {len(rec)} 次，折扣 {cuts[0]}%–{cuts[-1]}%，最近一次 {time.strftime('%Y-%m-%d', time.localtime(last))}")
    elif es:
        parts.append("過去 12 個月沒有打折紀錄")
    ns = next_sale()
    if ns:
        parts.append(f"下一次官方{ns['label']}：{ns['start']} 到 {ns['end']}" + ("（進行中）" if ns["ongoing"] else f"（還有 {ns['days']} 天）"))
    return "；".join(parts) + "。以上僅為歷史價格紀錄，並非未來折扣預測，請自行評估購買時機。"


def hw_text(g, text: str) -> str:
    global _gpu
    if _gpu is None:
        _gpu = GPU()
    u = _gpu.find(text or "")
    if not u:
        from . import nlu
        ig = nlu.igpu(text or "")
        if ig:
            u = (ig[0], float(ig[1]), False)
    if not u:
        return "請提供顯示卡或內顯型號（例如 RTX 3060、Intel Iris Xe），系統將比對這款遊戲的系統需求。"
    name, sc, lap = u
    mn, rc = (g.req_min or {}).get("gpu_score"), (g.req_rec or {}).get("gpu_score")
    if not mn and not rc:
        return f"{name}：這款遊戲缺少可供比對的顯示卡需求資料。"
    if rc and sc >= rc:
        v = "高於建議系統需求"
    elif mn and sc >= mn:
        v = "效能介於最低與建議系統需求之間，可執行遊戲，但可能需要調低畫質"
    elif mn:
        v = "效能低於最低系統需求，執行時可能會出現卡頓或掉幀"
    else:
        v = "低於建議系統需求"
    def f(x):
        return f"約 {x:,.0f} 分" if x else "未列"
    return (f"你的 {name}{'（筆電版）' if lap else ''} 效能約為 {sc:,.0f} 分；這款遊戲的最低需求為{f(mn)}、建議需求為{f(rc)}"
            f"（3DMark Time Spy 近似分數）→ **{v}**。本項僅比對顯示卡，處理器與記憶體請另行確認官方系統需求。")


HOURS_LAMBDA = 0.1   # 研究紀錄 26A：EASE b 風險降權 λ=0.1，R@20 +0.001 [+0.000, +0.004]、踩雷比例 −0.002 [−0.006, +0.000]


def hours_for(own: dict, ids: list) -> dict:
    """顯示用的個人時數：有品味模型的遊戲用 35A 的相似遊戲相對投入（lo／med／hi），其餘用停玩時數模型。

    停玩時數模型的 s1、s2 等欄位保留（排序加權與入坑提示仍用它）；時數服務沒開時，35A 的預估照樣可用。
    """
    sv = survsvc.predict(own, ids) if ids else {}
    pc = taste.personal_hours(own, ids) if ids else {}
    out = {}
    for a in ids:
        p = dict(sv.get(a) or {})
        p.update(pc.get(a) or {})
        if p.get("med") is not None:
            out[a] = p
    return out


def fuse_ok() -> bool:
    try:
        from . import fuse
        return fuse.available()
    except Exception:  # noqa: BLE001
        return False


FIT_LOG_K = 100.0


def fit_score_from_top_pct(top_frac: float) -> float:
    """統一的全庫對數排名契合分（0–1）：top_frac＝(rank - 1) / total。

    搭配 60 + 38 * u 映射後：前 ~4%（高度／中高度契合）落在 85–98（非常符合），
    前 ~4%–32%（中度契合）落在 70–84（值得參考），其餘（契合度偏低／差異較大）落在 60–69。"""
    p = min(max(float(top_frac), 0.0), 1.0)
    return 1.0 - math.log1p(FIT_LOG_K * p) / math.log1p(FIT_LOG_K)


def global_fit_scores(own: dict, appids: list[int] | None = None) -> dict[int, float]:
    """用全庫融合分數計算指定遊戲（或全部）的統一契合分（0–1）。"""
    if not taste.is_personal_ready(own) or not fuse_ok():
        return {}
    from . import fuse
    sc = fuse.fused_scores(own)
    if not sc:
        return {}
    others = sorted(v for a, v in sc.items() if a not in own)
    total = max(len(others), 1)
    targets = sc.keys() if appids is None else appids
    out: dict[int, float] = {}
    for a in targets:
        a_int = int(a)
        if a_int in sc:
            above = len(others) - bisect.bisect_right(others, sc[a_int])
            out[a_int] = fit_score_from_top_pct(above / total)
    return out


def personalize(own: dict, recs: list) -> list:
    """【融合接點】recs＝[(appid, 品味分數, 依據遊戲)]。用全庫融合分數重排並換算成統一契合分（0–1）。"""
    if len(recs) < 2 or not fuse_ok():
        return recs
    from . import fuse
    all_sc = fuse.fused_scores(own)
    if not all_sc:
        return recs
    others = sorted(v for a, v in all_sc.items() if a not in own)
    total = max(len(others), 1)
    order = sorted(recs, key=lambda x: -all_sc.get(x[0], 0.0))
    out = []
    for a, _, w in order:
        if a in all_sc:
            above = len(others) - bisect.bisect_right(others, all_sc[a])
            u = fit_score_from_top_pct(above / total)
        else:
            u = 0.0
        out.append((a, u, w))
    return out


def personal_fit(kb, own: dict, appid: int) -> dict | None:
    """「我會喜歡 X 嗎」：X 在玩家全庫未擁有遊戲裡的融合分數名次，加上最像的已玩遊戲與共同標籤。未達門檻或 fuse 不可用回 None。"""
    if not taste.is_personal_ready(own) or not fuse_ok():
        return None
    from . import fuse
    sc = fuse.fused_scores(own)
    if not sc or appid not in sc:
        return None
    s = sc[appid]
    others = [v for a, v in sc.items() if a not in own]
    above = sum(1 for v in others if v > s)
    top = above / max(len(others), 1)
    ex = fuse.explain(own, appid) or {}
    sim = [(x["appid"], (own.get(x["appid"]) or {}).get("hours") or 0) for x in ex.get("similar_owned", []) if x["appid"] in kb.games]
    rank = above + 1
    return {"top_pct": top, "rank": rank, "total": len(others), "similar": sim, "tags": ex.get("shared_tags") or []}


def fit_tier(rank: int) -> str:
    """契合度等級看「絕對名次」：全庫四萬多款，前 1.6% 仍有兩千多款排在前面，不能算高度契合。"""
    # 級距隨名次放寬（約對數尺度）：越往後，同一級涵蓋的名次越多
    for cut, name in FIT_TIERS:
        if rank <= cut:
            return name
    return "差異較大"


FIT_TIERS = [(150, "高度契合"), (1000, "中高度契合"), (5000, "中度契合"), (15000, "契合度偏低")]


def fit_text(fit: dict) -> str:
    return f"在玩家還沒有的 {fit['total']:,} 款遊戲裡排第 {fit['rank']:,} 名（{fit_tier(fit['rank'])}）"


def fused_recommend(own: dict, k: int, ok, st):
    """全庫品味推薦：候選是全部 45,460 款（含品味表外），排除已擁有，依融合分數排序。
    回傳 (recs, pct)：recs＝[(appid, 名次分數, 依據遊戲)]，pct＝{appid: 融合分數在全庫未擁有遊戲中的百分位 0–1}。fuse 不可用回 None。"""
    if not fuse_ok():
        return None
    from . import fuse
    sc = fuse.fused_scores(own)
    if not sc:
        return None
    m = taste.model()
    f = taste.edit_weights(st.taste_mute, st.taste_boost)
    items = []
    for a, s in sc.items():
        if a in own or s <= 0:
            continue
        if f is not None and m and a in m["idx"]:
            s *= f[m["idx"][a]]
        items.append((a, s))
    items.sort(key=lambda x: -x[1])
    n = len(items)
    pct = {a: 1 - i / n for i, (a, _) in enumerate(items)}
    picked = []
    for a, _ in items:
        if ok(a):
            picked.append(a)
            if len(picked) >= k:
                break
    out = []
    for i, a in enumerate(picked):
        ex = (fuse.explain(own, a) or {}) if i < 30 else {}
        out.append((a, 1 - i / len(picked), [x["appid"] for x in ex.get("similar_owned", [])][:2]))
    return out, pct


def rerank_hours(own: dict, recs: list) -> list:
    """簡介 v5「推薦兼顧遊玩時數」：前 60 名直接以統一契合分乘上 1−λ(1−S(1h))，不做單批 min-max。

    時數服務沒開時維持原排序；第 61 名起保留原本相對差距，只在分數高於前段下緣時等比例收斂，避免全部歸零。
    """
    if len(recs) < 2:
        return recs
    head, tail = recs[:60], recs[60:]
    hrs = survsvc.predict(own, [b for b, _, _ in head])
    if not hrs:
        return recs
    def z(x):
        p = hrs.get(x[0])
        return x[1] * (1 - HOURS_LAMBDA * (1 - p["s1"])) if p else x[1]
    ranked = sorted(((x[0], z(x), x[2]) for x in head), key=lambda x: -x[1])
    if not tail:
        return ranked
    floor = ranked[-1][1]
    tail_hi = max((x[1] for x in tail), default=0.0)
    if tail_hi > floor and tail_hi > 0:
        scale = (floor * 0.999) / tail_hi if floor > 0 else 0.0
        rest = [(x[0], x[1] * scale, x[2]) for x in tail]
    else:
        rest = list(tail)
    return ranked + rest


def risk_note(r) -> str:
    """只在最兩端的五分之一才提示；中間三組的差距不大，提示只會變成雜訊。"""
    if not r or r["bin"] not in (0, 4):
        return ""
    if r["bin"] == 0:
        return f"｜群體紀錄：遊玩紀錄相近的玩家中，約 {r['bounce']:.0%} 在兩週內遊玩未滿 1 小時"
    if r.get("guarantee"):
        return "｜群體紀錄：這類遊戲的早期放棄比例偏低，依相近玩家的紀錄估計，兩週內遊玩未滿 1 小時的機率約 20%"   # 紀錄 28A：psim＋遊戲踩雷率，清單上 ≤25% 有保證，val 實測 21%
    return f"｜群體紀錄：遊玩紀錄相近的玩家中，約 {r['hook']:.0%} 在兩週內達到一般玩家的遊玩時數"


def risk_card_note(r) -> str:
    """卡片上的入坑風險附註：一句話，只在最兩端的五分之一才有（同 risk_note）。"""
    if not r or r["bin"] not in (0, 4):
        return ""
    if r["bin"] == 0:
        return f"遊玩紀錄相近的玩家中，約 {r['bounce']:.0%} 在兩週內遊玩未滿 1 小時（此為群體統計，非個人預測）。"
    if r.get("guarantee"):
        return "這類遊戲的早期放棄比例偏低，依相近玩家的紀錄估計，兩週內遊玩未滿 1 小時的機率約 20%（此為群體統計，非個人預測）。"
    return f"遊玩紀錄相近的玩家中，約 {r['hook']:.0%} 在兩週內達到一般玩家的遊玩時數（此為群體統計，非個人預測）。"


def do_library(kb, plan, st, gids) -> dict:
    res = _do_library(kb, plan, st, gids)
    if res.get("cards") and not res.pop("_enriched", False):    # 沒有自己補欄位的清單（有沒有、統計、庫內搜尋）：只補 owned 與投入程度
        from . import enrich
        enrich.attach(kb, res, st, None)
    return res


def _do_library(kb, plan, st, gids) -> dict:
    if not st.owned:
        return {"text": "尚未取得個人遊戲庫資料。請登入 Steam 並將遊戲詳細資料設為公開，系統才能依據收藏提供查詢與推薦。", "cards": [], "ids": []}
    own = {a: v for a, v in st.owned.items() if a in kb.games}
    sub = plan.get("lib") or ("check" if gids else "stats")
    if sub == "stats" and gids:                 # 「我遊戲庫裡雙人成行玩了多久」：點名了就直接回那幾款
        sub = "check"
    if sub == "check" and gids:
        lines = [f"- {R.name(kb.games[a])}：" + (f"已擁有（遊玩 {own[a]['hours']:g} 小時）" if a in own else "未擁有") for a in gids]
        return {"text": "\n".join(lines), "cards": [R.card(kb.games[a]) for a in gids], "ids": gids}
    if sub == "backlog":
        pool = [a for a, v in own.items() if (v["hours"] or 0) < 1]
        ask_k = plan.get("k")
        pool_k = ask_k or 300
        disp_k = ask_k or 30
        res = tools.search(kb, plan, pool=pool, k=pool_k, auto_quality=False)
        if not res["ids"]:
            return {"text": f"個人遊戲庫共有 {len(pool)} 款遊玩未滿 1 小時的待玩遊戲，但其中沒有符合目前篩選條件的作品。", "cards": [], "ids": []}
        ids, hrs, weekly = res["ids"], {}, plan.get("weekly")
        lib = {a: v for a, v in own.items() if a not in set(pool)}
        sc = taste.score_owned(lib or own, res["all"])          # 簡介 v5「待玩清單排序」：品味分數＋時數加權
        if len(sc) >= 2:
            rr = rerank_hours(lib, personalize(lib, sc))
            ordered = [a for a, _, _ in rr]
            ids = (ordered + [a for a in res["all"] if a not in set(ordered)])[:pool_k]
            hrs = hours_for(lib, ids[:disp_k])                        # 研究紀錄 35A：相似遊戲相對投入，冷門遊戲退回時數模型
        lines, acc = [], 0.0
        side = []
        for i, a in enumerate(ids[:disp_k]):
            ln = R.line(i + 1, kb.games[a], plan.get("fields") or ["hltb", "reviews"])
            p = hrs.get(a)
            if p:
                ln += survsvc.note(p, taste.typical_hours(a))
                if weekly:
                    w0 = acc / weekly
                    acc += max(p["med"], 1.0)
                    ln += f"｜若每週遊玩 {weekly:g} 小時，預計於第 {int(w0) + 1} 週開始"
            lines.append(ln)
        head = R.search_lead(res["total"], plan.get("filters") or {}, plan, extra=["個人遊戲庫", "遊玩未滿 1 小時"])
        text = head + "\n" + "\n".join(lines)
        sd = ("排序主要依據候選作品與深度遊玩遊戲的相似程度，並略微優先顯示預估遊玩時間超過 1 小時的遊戲。預估時數為同類玩家的中位數，實際遊玩時間仍可能有數倍差異"
              + ("；排程週數是將各款預估時數累加計算，僅供粗略參考" if weekly else "；若輸入「每週可以玩 10 小時」，系統可估算各款遊戲的開始週數") + "。")
        if hrs and st.structured:
            side.append(sd)
        elif hrs:
            text += f"\n\n（{sd}）"
        out = {"text": text, "cards": [R.card(kb.games[a]) for a in ids], "ids": ids, "ids_all": res["all"], "_enriched": True}
        if side:
            out["notes"] = side
        from . import enrich
        per, cache = {}, {}
        if len(sc) >= 2:
            zm = {a: (z, w) for a, z, w in rr}
            zmax = max((z for z, _ in zm.values()), default=0) or 1.0
            has_fuse = fuse_ok()
            for a in ids:
                if a in zm:
                    per[a] = enrich.explain_taste(kb, lib or own, a, zm[a][0], zmax, zm[a][1], cache,
                                                  pct=(zm[a][0] if has_fuse else None))
        enrich.attach(kb, out, st, "library", per=per, plan=plan,
                      hours={a: p["med"] for a, p in hrs.items() if p.get("med")})
        return out
    if sub == "taste":
        return do_taste(kb, plan, st, own)
    if sub == "recommend":
        ask_k = plan.get("k")
        k = ask_k or 300
        disp_k = ask_k or 30
        f = plan.get("filters") or {}
        ta, tn, tx = plan.get("tags_all") or [], plan.get("tags_any") or [], plan.get("tags_none") or []
        if not tn and getattr(st, "taste_pos", None):     # 之前說過「多推劇情或經營」：沒有新的偏好就沿用
            tn = list(st.taste_pos)

        def ok(a):
            g = kb.games.get(a)
            if not g or not tools.passes(g, f) or g.pct is None or g.pct < 70 or g.reviews < 10:
                return False
            if a in st.taste_block_ids or (st.taste_tag_block and set(g.tags[:10]) & set(st.taste_tag_block)):
                return False
            if (ta or tx) and tools.tag_score(g, kb, ta, [], tx) is None:
                return False
            return not tn or bool(set(g.tags[:15]) & set(tn))
        # 研究紀錄 42C：EASE（含弱種子）排序比融合分數準（深玩 ≥ 8 款 R@10 +0.010、2–7 款 +0.038），改成主排序；
        # 分數改用全庫未擁有遊戲的對數排名契合分（0–1），不做單批 min-max；品味表外候選不夠時才用融合分數補
        cat_total = max(len(kb.games) - len(own), 1)
        ranked_ease = taste.recommend_ranked(
            own, k=max(2 * k, 30), ok=ok, mute=st.taste_mute, boost=st.taste_boost, catalog_total=cat_total,
        )
        recs = [(a, fit_score_from_top_pct(top_frac), w) for a, _, w, top_frac in ranked_ease]
        if len(recs) < k:
            fr = fused_recommend(own, max(2 * k, 30), ok, st)
            if fr:
                have = {a for a, _, _ in recs}
                lo = min((x for _, x, _ in recs), default=1.0)
                fr_pct = fr[1]
                extra = []
                for a, _, w in fr[0]:
                    if a in have:
                        continue
                    u = fit_score_from_top_pct(1.0 - fr_pct.get(a, 0.0))
                    if recs:
                        u = min(u, lo * 0.999)
                    extra.append((a, u, w))
                recs = recs + extra[: k - len(recs)]
        recs = rerank_hours(own, recs)[:k]
        fpct = {b: sc_ for b, sc_, _ in recs}
        if recs:
            deep_i = set(taste.deep_games(own))
            m_idx = (taste.model() or {}).get("idx", {})
            seed = len(deep_i)
            verb = "深度遊玩" if seed else "遊玩過"
            pos = dict(zip(*taste.played_pct(own)))
            shown_recs = recs[:disp_k]
            risks = {b: taste.risk(own, b, pos) for b, _, _ in shown_recs}
            hrs = hours_for(own, [b for b, _, _ in shown_recs])  # 研究紀錄 35A；不在品味模型內的遊戲用停玩時數模型（24B、25A）
            bins = [r["bin"] for r in risks.values() if r]
            common = max(set(bins), key=bins.count) if bins else None
            shared = common in (0, 4) and bins.count(common) >= 0.75 * len(shown_recs)
            lines, side, per, cache = [], [], {}, {}
            from . import enrich
            smax = max((x for _, x, _ in recs), default=0) or 1.0
            for i, (b, sc_, why) in enumerate(recs[:disp_k]):
                ln = R.line(i + 1, kb.games[b], plan.get("fields"))
                if why:                                 # 弱種子（玩過但沒到中位數）不能說成「深玩了」
                    v1 = verb if all(m_idx.get(w) in deep_i for w in why) else "遊玩過"
                    ln += f"｜依據{v1}的 {'、'.join(R.name(kb.games[w]) for w in why if w in kb.games)}"
                r = risks.get(b)
                pr = enrich.explain_taste(kb, own, b, sc_, smax, why or (r or {}).get("basis") or [], cache,
                                          pct=fpct.get(b), fuse_on=(b not in m_idx and fuse_ok()))
                if not (shared and r and r["bin"] == common):
                    ln += risk_note(r)
                    pr["note"] = risk_card_note(r)
                per[b] = pr
                ln += survsvc.note(hrs.get(b), taste.typical_hours(b))
                lines.append(ln)
            eff_plan = {
                "tags_all": ta,
                "tags_any": tn,
                "tags_none": list(dict.fromkeys(list(tx) + list(st.taste_tag_block.keys()))),
                "easier": plan.get("easier"),
            }
            extra = [f"依個人遊戲庫口味（參考 {seed} 款深度遊玩作品）" if seed else "依個人遊戲庫遊玩紀錄"]
            head = R.search_lead(len(recs), f, eff_plan, extra=extra)
            if shared:
                r0 = next(r for r in risks.values() if r and r["bin"] == common)
                if st.structured:
                    side.append("群體統計（非個人預測）：這類遊戲的早期放棄比例偏低，依相近玩家的紀錄估計，兩週內遊玩未滿 1 小時的機率約 20%。" if common == 4 else
                                f"群體統計（非個人預測）：在遊玩紀錄相近的玩家中，約 {r0['bounce']:.0%} 於開始這類遊戲兩週內遊玩未滿 1 小時。")
                else:
                    head += ("\n（群體統計，非個人預測：這類遊戲的早期放棄比例偏低，依相近玩家的紀錄估計，兩週內遊玩未滿 1 小時的機率約 20%。）" if common == 4 else
                             f"\n（群體統計，非個人預測：你在相似遊戲上的遊玩時數多半低於一般玩家；在遊玩紀錄相近的玩家中，約 {r0['bounce']:.0%} 於開始這類遊戲兩週內遊玩未滿 1 小時。）")
            ed = edits_text(st)
            if ed:
                head += f"\n（已套用口味設定：{ed}。若需恢復預設值，請輸入「重設口味」。）"
            text = head + "\n" + "\n".join(lines)
            ids = [b for b, _, _ in recs]
            wants = taste.want(own, k=3, ok=ok, exclude=set(ids), mute=st.taste_mute, boost=st.taste_boost)
            if wants and not st.structured:
                text += ("\n\n另外，以下幾款近期常被加入願望清單的作品，也符合你的品味偏好："
                         + "、".join(R.name(kb.games[a]) for a in wants) + "。")
            if hrs:
                if st.structured:
                    side.append("預估時數為依個人遊戲庫推算的中位數，實際遊玩時間常有數倍差異；投入程度則代表該預估時數在同款遊戲玩家分布中的百分位。")
                else:
                    text += ("\n\n（預估時數是模型依據個人遊戲庫推算的中位數，僅供參考，實際遊玩時間常有數倍差異；「同款玩家一般」則代表其他玩家遊玩時數的中位數。）")
            out = {"text": text, "cards": [R.card(kb.games[b]) for b in ids], "ids": ids, "ids_all": ids, "_enriched": True,
                   "score": {b: round(sc, 6) for b, sc, _ in recs}, "score_kind": "taste_pct",
                   "why": {b: why for b, _, why in recs}, "risk": risks, "want": wants, "hours_pred": hrs}
            if side:
                out["notes"] = side
            enrich.attach(kb, out, st, "taste", per=per, plan=plan, hours={a: p["med"] for a, p in hrs.items() if p.get("med")})
            if wants:                                   # 願望清單的幾款也出卡片，kind 是 wish
                w = {"cards": [R.card(kb.games[a]) for a in wants]}
                wp = {}
                for a in wants:
                    ex = tools.explain(kb, a, enrich.seed_list(own, []), cache=cache) or {}
                    wp[a] = {"basis": ex.get("basis"), "tags": ex.get("tags"), "parts": ex.get("parts")}
                enrich.attach(kb, w, st, "wish", per=wp, hours=enrich.estimates(own, wants))
                out["cards"] += w["cards"]
                out["meta"].update(w["meta"])
            return out
        top = sorted(own, key=lambda a: -(own[a]["hours"] or 0))[:5]
        res = tools.similar(kb, top, plan, k=k, exclude=set(own))
        if not res["ids"]:
            return {"text": "依據個人遊戲庫，找不到尚未擁有且符合條件的遊戲。", "cards": [], "ids": []}
        lines = [R.line(i + 1, kb.games[b], plan.get("fields")) for i, b in enumerate(res["ids"][:disp_k])]
        an = "、".join(f"《{R.name(kb.games[a])}》" for a in top[:3] if a in kb.games)
        head = R.search_lead(len(res["ids"]), plan.get("filters") or {}, plan, extra=[f"與常玩遊戲（{an}）相似"])
        out = {"text": head + "\n" + "\n".join(lines), "_enriched": True,
               "cards": [R.card(kb.games[b]) for b in res["ids"]], "ids": res["ids"], "ids_all": res["ids"],
               "score": res["score"], "score_kind": "taste_pct"}
        from . import enrich
        enrich.attach(kb, out, st, "similar", per=res.get("meta"), plan=plan)
        return out
    if (plan.get("filters") or plan.get("tags_any") or plan.get("tags_all")) and (sub == "stats" or (sub == "check" and not gids)):
        ask_k = plan.get("k")
        res = tools.search(kb, {**plan, "sort": plan.get("sort") or "relevance"}, pool=list(own), k=ask_k or 300, auto_quality=False)
        if not res["ids"]:
            return {"text": "個人遊戲庫中沒有符合條件的遊戲。", "cards": [], "ids": []}
        lines = [R.line(i + 1, kb.games[a], plan.get("fields")) + f"｜已遊玩 {own[a]['hours']:g} 小時" for i, a in enumerate(res["ids"][: ask_k or 30])]
        head = R.search_lead(res["total"], plan.get("filters") or {}, plan, extra=["個人遊戲庫"])
        return {"text": head + "\n" + "\n".join(lines),
                "cards": [R.card(kb.games[a]) for a in res["ids"]], "ids": res["ids"], "ids_all": res["all"]}
    tot = sum(v["hours"] or 0 for v in own.values())
    unplayed = sum(1 for v in own.values() if (v["hours"] or 0) < 1)
    top = sorted(own, key=lambda a: -(own[a]["hours"] or 0))[: plan.get("k") or 5]
    lines = [f"{i + 1}. {R.name(kb.games[a])}：{own[a]['hours']:g} 小時" for i, a in enumerate(top)]
    return {"text": f"個人遊戲庫共有 {len(own)} 款遊戲，累計遊玩 {tot:,.0f} 小時，其中 {unplayed} 款遊玩未滿 1 小時。以下為遊玩時間最長的作品：\n" + "\n".join(lines),
            "cards": [R.card(kb.games[a]) for a in top], "ids": top}


GENERIC = {"Indie", "Singleplayer", "Action", "Adventure", "Casual", "Multiplayer", "Great Soundtrack", "Atmospheric",
           "2D", "3D", "Colorful", "Cute", "Funny", "Story Rich", "Simulation", "Strategy", "RPG", "Early Access",
           "Free to Play", "Family Friendly", "Fantasy", "Exploration", "Replay Value", "Sandbox", "Beautiful",
           "Classic", "Masterpiece", "Great Soundtrack", "Addictive", "Controller", "Moddable", "Open World"}


def taste_label(kb, games: list) -> str:
    return "、".join(R.tz(t) for t in taste_label_tags(kb, games)) or "未命名的口味"


def taste_label_tags(kb, games: list) -> list:
    """口味名稱：這位玩家在這個口味的代表作共有的標籤（研究紀錄 17：維度的全域名稱只對維度最前面的遊戲成立，
    套到個別玩家常常對不上，所以給玩家看的名稱一律由他自己的遊戲歸納）。"""
    from collections import Counter
    gs = [kb.games[a] for a in games if a in kb.games]
    if not gs:
        return []
    c = Counter(t for g in gs for t in g.tags[:12] if t not in GENERIC)
    need = 1 if len(gs) == 1 else 2
    return [t for t, n in c.most_common() if n >= need][:3] or [t for t, _ in c.most_common(2)]


def _dname(d, st=None) -> str:
    if st is not None and d in st.taste_labels:
        return st.taste_labels[d]
    D = taste.dims()
    return D["names"][d]["name"] if D else str(d)


def edits_text(st) -> str:
    parts = [("不推" if pw >= 3 else "少推") + f"「{_dname(d, st)}」" for d, pw in st.taste_mute.items()]
    parts += [f"多推「{_dname(d, st)}」" for d in st.taste_boost]
    if getattr(st, "taste_pos", None):
        parts.append("多推帶「" + "、".join(R.tz(t) for t in st.taste_pos[:4]) + "」標籤的遊戲")
    if st.taste_tag_block:
        parts.append("不推帶「" + "、".join(st.taste_tag_block.values()) + "」標籤的遊戲")
    if st.taste_block_ids:
        parts.append(f"排除指定的 {len(st.taste_block_ids)} 款遊戲")
    return "、".join(parts)


def _block_tag(st, d, named=None):
    """「不要」某一類：除了調分數，也擋掉這一類最有代表性的標籤（別類口味的名稱沒有用到的那個）。
    名稱只對潛在維度調分數時，像「類魂」這種玩家點名的標籤仍可能留在清單裡（新玩家代理實測），所以要真的濾掉。"""
    tags = st.taste_ltags.get(d) or []
    if named:
        for t in tags:
            if R.tz(t) == named:
                st.taste_tag_block[t] = named
                return
    others = {t for k, v in st.taste_ltags.items() if k != d for t in v}
    for t in tags:
        if t not in others:
            st.taste_tag_block[t] = R.tz(t)
            return


def do_taste(kb, plan, st, own) -> dict:
    """我的口味：列出品味組成（含證據遊戲），可以拿掉或加強某個口味，之後的遊戲庫推薦跟著重算。

    研究紀錄 17：拿掉最大口味（三次方懲罰）後，清單裡屬於該口味的比例 37% → 3%，其他口味的命中率沒有下降。
    """
    ed = plan.get("taste_edit") or {}
    op, dims = ed.get("op"), ed.get("dims") or []
    done = ""
    if op == "range":
        have = ed.get("have") or 0
        msg = (f"目前的品味輪廓僅列出 {have} 類（第 1 至第 {have} 項），沒有第 {max(ed['n'])} 項。" if have else
               "尚未分析品味輪廓。請先查詢「我的口味是什麼」，再指定要調整的項目編號。")
        return {"text": msg, "cards": [], "ids": []}
    if op == "unknown":
        names = "、".join(f"第 {i + 1} 個「{_dname(d, st)}」" for i, d in enumerate(st.taste_shown)) or "（尚未列出）"
        return {"text": f"無法辨識指定的品味類別。目前列出的類別有：{names}，可以輸入「不要再推第 N 個」進行調整。", "cards": [], "ids": []}
    if op == "block":
        ids = [st.last_ids[n - 1] for n in ed.get("n", []) if 0 < n <= len(st.last_ids)]
        if not ids:
            return {"text": f"上一份推薦清單僅有 {len(st.last_ids)} 款遊戲，找不到指定的編號。", "cards": [], "ids": []}
        st.taste_block_ids += [a for a in ids if a not in st.taste_block_ids]
        done = "之後不推「" + "、".join(R.name(kb.games[a]) for a in ids if a in kb.games) + "」。"
    elif op == "reset":
        st.taste_mute, st.taste_boost, st.taste_tag_block, st.taste_block_ids = {}, [], {}, []
        st.taste_pos = []
        done = "已將口味設定重設為預設值。"
    elif op in ("mute", "soft") and dims:
        for d in dims:
            st.taste_mute[d] = 3.0 if op == "mute" else 1.0
            if d in st.taste_boost:
                st.taste_boost.remove(d)
            if op == "mute":
                _block_tag(st, d, ed.get("tag"))
        done = ("之後不推" if op == "mute" else "之後少推") + "、".join(f"「{_dname(d, st)}」" for d in dims) + "這類遊戲。"
    elif op == "boost" and dims:
        for d in dims:
            st.taste_mute.pop(d, None)
            for t in st.taste_ltags.get(d) or []:
                st.taste_tag_block.pop(t, None)
            if d not in st.taste_boost:
                st.taste_boost.append(d)
        done = "之後多推" + "、".join(f"「{_dname(d, st)}」" for d in dims) + "這類遊戲。"
    if done:
        res = do_library(kb, {**plan, "lib": "recommend", "taste_edit": None}, st, [])
        res["text"] = done + chr(10) + res["text"]
        return res
    p = taste.profile(own)
    if not p or not p["dims"]:
        return {"text": "深度遊玩的遊戲數量不足（至少需要 3 款），目前無法歸納出明確的品味輪廓。", "cards": [], "ids": []}
    st.taste_shown = [x["dim"] for x in p["dims"][:5]]
    for x in p["dims"][:5]:
        st.taste_ltags[x["dim"]] = taste_label_tags(kb, x["games_all"])
        x["label"] = "、".join(R.tz(t) for t in st.taste_ltags[x["dim"]]) or "未命名的口味"
        st.taste_labels[x["dim"]] = x["label"]
    lines = []
    for i, x in enumerate(p["dims"][:5]):
        ev = "、".join(R.name(kb.games[a]) for a in x["games"] if a in kb.games)
        pw = st.taste_mute.get(x["dim"])
        tag = "（已設定不推）" if pw and pw >= 3 else "（已設定少推）" if pw else "（已設定多推）" if x["dim"] in st.taste_boost else ""
        lines.append(f"{i + 1}. **{x['label']}**{tag}，約占 {x['share']:.0%}" + (f"｜代表作：{ev}" if ev else ""))
    head = (f"根據深度遊玩的 {p['n']} 款遊戲，與數萬名玩家的遊玩紀錄比對後，歸納出以下主要品味類別：" if p["deep"] else
            f"目前尚無深度遊玩的遊戲，因此系統先依據遊玩時間最長的 {p['n']} 款遊戲，與數萬名玩家的紀錄比對後，歸納出以下主要品味類別：")
    tail = []
    if p["other"] >= 0.05:
        tail.append(f"其餘約 {p['other']:.0%} 為較分散的遊玩紀錄，無法歸納為單一明確類別。")
    n = min(len(p["dims"]), 5)
    tail.append(f"若要調整推薦方向，可輸入「不要再推第 {n} 個」「少推第 1 個」" + (f"「多推第 {min(2, n)} 個」" if n > 1 else "") + "，或輸入「重設口味」恢復預設。")
    ids = list(dict.fromkeys(a for x in p["dims"][:5] for a in x["games"] if a in kb.games))[:8]
    return {"text": head + chr(10) + chr(10).join(lines) + chr(10) + chr(10) + chr(10).join(tail), "cards": [R.card(kb.games[a]) for a in ids],
            "ids": ids, "taste": p["dims"][:5]}
