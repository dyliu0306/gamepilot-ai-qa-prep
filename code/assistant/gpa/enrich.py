"""把一份推薦結果補上卡片欄位（owned、kind、anchor、match、engagement、note、reason），放進 res["meta"][appid]。

呼叫端（agent、more）只要告訴這裡「這是哪種情境」以及每款的依據；理由句型、投入程度、欄位格式都在這裡統一處理。
欄位都是選填：沒有就不放，不捏造。
"""
from __future__ import annotations

from . import cardmeta as C, more, respond as R, taste, tools


def _own_ready(own: dict) -> bool:
    return taste.is_personal_ready(own)


def estimates(own: dict, ids: list) -> dict:
    """還沒擁有的遊戲 → 預估時數（個人化中間值）。遊戲庫太小、時數服務沒開又不在品味模型內的遊戲不會出現在結果裡。"""
    if not own or not _own_ready(own):
        return {}
    try:
        return {a: p["med"] for a, p in more.hours_for(own, ids[:30]).items() if p.get("med")}
    except Exception:  # noqa: BLE001
        return {}


def _fmt_hours(h: float | None) -> str:
    if not h or h <= 0:
        return ""
    if h < 1:
        return "不到 1 小時"
    return f"{h:.0f} 小時" if h >= 10 else f"{h:.1f}".rstrip("0").rstrip(".") + " 小時"


def _source_ref(kb, own: dict, appid: int) -> str:
    """以精簡名稱組出貢獻來源遊戲與個人時數，避免中英日並列長名稱塞爆卡片。"""
    g = kb.games.get(appid)
    if g is None:
        return ""
    nm = f"《{C.short(g)}》"
    h = (own.get(appid) or {}).get("hours")
    hs = _fmt_hours(h)
    return f"{nm}（{hs}）" if hs else nm


def attach(kb, res: dict, st, kind: str, per: dict | None = None, plan: dict | None = None, hours: dict | None = None,
           wish: list | None = None) -> None:
    """kind：taste | similar | search | wish，或 "library"（遊戲庫內的待玩清單，輸出 kind 仍是 taste）；None 只補 owned 與投入程度。

    per：{appid: {anchor, basis, tags(英文), parts, note, surprise}}，沒有的欄位就不放。
    hours：{appid: 預估時數}，呼叫端已經算過就傳進來，避免再問一次時數服務。
    """
    ids = [c["appid"] for c in res.get("cards") or []]
    own = st.owned or {}
    per = per or {}
    meta = res.setdefault("meta", {})
    est = hours if hours is not None else estimates(own, [a for a in ids if a not in own or (own[a].get("hours") or 0) < 1])
    rs = C.Reasoner()
    plan_tags = list(dict.fromkeys((plan or {}).get("tags_all") or []) | dict.fromkeys((plan or {}).get("tags_any") or []))
    # 統計同批前 10 款的標籤出現次數，讓相似推薦能挑出區分彼此的特色標籤
    top_ids = [a for a in ids[:10] if a in kb.games]
    tag_freq: dict[str, int] = {}
    for a in top_ids:
        for t in kb.games[a].tags[:8]:
            if t not in more.GENERIC:
                tag_freq[t] = tag_freq.get(t, 0) + 1
    for a in ids:
        if a not in kb.games:
            continue
        p = per.get(a, {})
        m = meta.setdefault(a, {})
        if kind:
            m["kind"] = "taste" if kind == "library" else kind
        if own:
            m["owned"] = a in own
        basis = [x for x in p.get("basis") or [] if x in kb.games]
        blocked = set((plan or {}).get("tags_none") or []) | set(getattr(st, "taste_tag_block", None) or {})
        tags = [t for t in p.get("tags") or [] if t not in blocked]     # 玩家剛說不要的標籤，不拿來當「都有」的理由
        if p.get("anchor") and kind == "similar":
            m["anchor"] = int(p["anchor"])
        mt = {}
        if kind == "search":
            hit = [t for t in plan_tags if t in kb.games[a].tags[:15]][:3]
            if hit:
                mt["tags"] = C.tags_zh(hit)
                tags = hit
        elif tags:
            mt["tags"] = C.tags_zh(tags[:3])
        if p.get("parts"):
            mt["parts"] = p["parts"]
        if basis:
            mt["basis"] = [int(x) for x in basis[:2]]
        if mt:
            m["match"] = mt
        if p.get("note"):
            m["note"] = p["note"]
        # 投入程度：自己的遊戲用實際時數，其他用預估時數
        act = (own.get(a) or {}).get("hours") or 0
        e = C.engagement(kb, a, act if act >= 1 else est.get(a))
        if e:
            m["engagement"] = e
        if not kind:
            continue
        # 推薦理由（全由程式依模型權重與資料欄位組裝，對應規格書表 4-12）
        A = C._gen(kb, basis[:1])
        B = C._gen(kb, basis[1:2])
        g = kb.games[a]
        cond = search_reason(kb, g, plan or {}, [], fallback=False, praise=False) if kind != "search" else ""
        praise = _praise(g)
        if kind == "similar":
            if p.get("anchor") and not basis:
                A = C._gen(kb, [p["anchor"]])
            co = ((p.get("parts") or {}).get("coplay") or 0) >= 0.1
            # 挑出這款相對同批候選的特色標籤，避免前 5 張卡片理由重複
            uniq = [t for t in g.tags[:8] if t not in more.GENERIC and t not in blocked and t not in tags[:2] and tag_freq.get(t, 0) <= 2][:2]
            segs = []
            if A and tags:
                segs.append(f"與{A}共有{C.tj(tags[:2])}")
            elif A:
                segs.append(rs.pick("similar", A, B, C.tj(tags[:2]), co=co).rstrip("。"))
            if uniq:
                segs.append(f"特色偏向{C.tj(uniq)}")
            elif co and A:
                segs.append(f"深度遊玩{A}的玩家也常投入此作")
            if co and A and uniq:
                segs.append("共玩關聯高")
            m["reason"] = _join(segs, cond, praise) or rs.pick("similar", A, B, C.tj(tags[:2]), co=co)
        elif kind == "library":
            segs = ["買了還沒怎麼玩"]
            if basis:
                segs.append(f"像你玩過的{_source_ref(kb, own, basis[0])}")
            if tags:
                segs.append(f"共有{C.tj(tags[:2])}")
            m["reason"] = _join(segs, cond, praise) or rs.pick("library", A, "", C.tj(tags[:2]))
        elif kind == "wish":
            segs = ["近期常被加入願望清單"]
            if basis:
                segs.append(f"與你玩過的{_source_ref(kb, own, basis[0])}方向相近")
            if tags:
                segs.append(f"共有{C.tj(tags[:2])}")
            m["reason"] = _join(segs, cond, praise) or rs.pick("wish", A, "", C.tj(tags[:2]))
        elif kind != "search":
            # 個人化品味排序（taste）：開頭指出貢獻最高來源遊戲與時數（規格書表 4-12）
            segs = []
            if p.get("surprise"):
                segs.append("跳脫平時常見類型，但玩家受眾重疊")
            if basis:
                segs.append(f"像你玩過的{_source_ref(kb, own, basis[0])}")
            if tags:
                segs.append(f"共有{C.tj(tags[:2])}")
            m["reason"] = _join(segs, cond, praise) or rs.pick("taste", A, "", C.tj(tags[:2]))
        else:
            base_reason = search_reason(kb, g, plan or {}, tags) or rs.pick("search", "", "", C.tj(tags[:2]))
            if basis:
                ref = f"像你玩過的{_source_ref(kb, own, basis[0])}"
                m["reason"] = f"{ref}；{base_reason}" if base_reason else f"{ref}。"
            else:
                m["reason"] = base_reason


def _praise(g) -> str:
    it = [(k, v) for k, v in (g.aspects or {}).items() if v[1] >= 5 and v[1] >= 2 * v[2]]
    if not it:
        return ""
    k, (m_, p, n) = max(it, key=lambda x: x[1][1])
    return f"玩家常稱讚{R.ASPECT.get(k, k)}"


def _join(segs: list, cond: str, praise: str) -> str:
    """相似／口味卡片的理由：依據遊戲與共同標籤、剛加的條件怎麼符合、評論最常稱讚什麼，最多四段。"""
    out = [x for x in segs if x]
    if cond:
        out += [x for x in cond.rstrip("。").split("；") if x]
    if praise and len(out) < 4:
        out.append(praise)
    return "；".join(out[:4]) + ("。" if out else "")


def search_reason(kb, g, plan: dict, hit_tags: list, fallback: bool = True, praise: bool = True) -> str:
    """依條件找出來的卡片：講這款怎麼符合玩家剛加的條件（人數、Deck、配備、時數、排除項），再加一句評論最常稱讚什麼。
    價格、好評率這些卡片本身就有的不重複。"""
    f = plan.get("filters") or {}
    out = []
    if plan.get("_only_wish"):
        out.append("已加入個人願望清單" + (f"，目前優惠 -{g.discount}%" if g.discount else ""))
    if f.get("near_low_pct") is not None and g.low and g.price is not None:
        out.append("現價即為史低" if g.price <= g.low + 0.5 else f"史低 NT${g.low:,.0f}")
    if hit_tags:
        out.append("符合標籤：" + "、".join(R.tz(t) for t in hit_tags[:3]))
    if f.get("players_min") or f.get("coop") or f.get("online_coop"):
        bits = []
        if g.coop_max:
            bits.append(f"最多 {g.coop_max} 人")
        if "online_coop" in g.modes:
            bits.append("線上合作")
        elif {"local_coop", "split_screen"} & g.modes:
            bits.append("本機合作")
        if bits:
            out.append("、".join(bits))
    if f.get("deck") == "verified" and g.deck == "verified":
        out.append("通過 Steam Deck 驗證")
    if f.get("gpu_max") and (g.req_min or {}).get("gpu_score"):
        out.append(f"最低系統需求顯卡約 {g.req_min['gpu_score']:,.0f} 分")
    if f.get("hltb_max") or f.get("hltb_min"):
        h, _ = tools.hours(g)
        if h:
            out.append(f"主線通關約 {h:g} 小時")
    if f.get("reviews_max") and g.reviews:
        out.append(f"評論數僅 {g.reviews:,} 則的小眾作品")
    tn = [t for t in plan.get("tags_none") or [] if t not in g.tags]
    if tn and len(out) < 3:
        out.append("不含" + "、".join(dict.fromkeys(R.tz(t) for t in tn[:2])) + "標籤")
    if plan.get("easier") and tools.hardness(g) < 0.35:
        out.append("玩家評論極少反映難度過高")
    if praise and _praise(g):
        out.append(_praise(g))
    if not out and fallback:                       # 沒有可講的條件命中：講這款在玩家標籤裡最有代表性的兩個
        tt = [R.tz(t) for t in g.tags[:6] if t not in more.GENERIC][:2]
        if tt:
            out.append("主要玩家標籤為" + "、".join(tt))
    return "；".join(out[:4]) + ("。" if out else "")


def seed_list(own: dict, why: list, n: int = 4) -> list[int]:
    """解釋用的種子：品味模型指出的來源，加上玩得最久的幾款。"""
    top = sorted(own, key=lambda a: -(own[a].get("hours") or 0))
    return list(dict.fromkeys([int(x) for x in why] + [int(a) for a in top]))[:n]


def explain_taste(kb, own: dict, b: int, score: float, smax: float, why: list, cache: dict,
                  pct: float | None = None, fuse_on: bool = False) -> dict:
    """一款「依遊戲庫」推薦的拆解與依據；score／smax 是排序分數與這批的最高分。
    pct：融合分數在全庫的百分位（0–1），給了就當 parts.taste 的依據。fuse_on：依據與標籤改用 fuse.explain（similar_owned、shared_tags）。"""
    seeds = seed_list(own, why)
    ex = tools.explain(kb, b, seeds, taste_norm=(pct if pct is not None else (score / smax if smax > 0 else 0.0)), cache=cache) or {}
    refs = list(dict.fromkeys(list(why) + seeds))
    tags = C.overlap_tags(kb, b, refs, 3)
    if fuse_on:
        from . import fuse
        fx = fuse.explain(own, b) or {}
        tags = (fx.get("shared_tags") or tags)[:3]
        if not why:
            why = [x["appid"] for x in fx.get("similar_owned", [])][:2]
    return {"basis": [int(x) for x in why[:2]] or ex.get("basis") or [], "tags": tags, "parts": ex.get("parts"), "surprise": not tags}
