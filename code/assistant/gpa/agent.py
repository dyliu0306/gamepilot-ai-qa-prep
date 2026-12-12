"""對話主流程：一輪最多一次「計畫」LLM 呼叫，加上建議題的一次「寫作」呼叫。

速度設計：
1. 本機先做名稱辨識與規則判斷（< 10 ms）；單純的事實題直接查資料、用範本回答，完全不呼叫模型。
2. 其餘題目同時送 SubQ 與 Gemini 產生計畫，取最快的合格結果（約 0.6–1.3 秒）。
3. 工具全部在記憶體裡算（< 50 ms）。
4. 只有比較、適不適合我、懶人包這類需要文字建議的題目，才再呼叫一次模型寫回答；資料表格一律由程式組出。
"""
from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field

from . import enrich, evidence, llm, more, nlu, respond as R, tools
from .kb import DATA, KB
from .link import Linker

NL = chr(10)


EASY = re.compile(r"(比較|更|稍微|再)(簡單|容易|好上手)|簡單一點|容易一點|沒(那麼|這麼)難|不要(太|那麼)?難|難度(低|不高|低一點)|手殘|新手(也)?(能|可以)玩")
BUY_Q = re.compile(r"買|入手|划算|CP\s*值|值得|值不值|下手")
# 玩家明確問自己遊戲庫裡的東西（「我遊戲庫裡哪款最短」「我有的遊戲中…」）：只在庫內找；說「包含已有的」：不排除但也不限庫內
ONLY_OWNED = re.compile(r"我(的)?(遊戲庫|庫存|收藏)|我(已經|現在)?(有|買過|擁有|玩過)的")
INCLUDE_OWNED = re.compile(r"包含(我)?(已經|已)?(有|擁有|買過)的?|連(我)?(已經|已)?(有|擁有)的")
PRONOUN = re.compile(r"它|這款|那款|這個|這一款|跟.{0,2}有點像|類似的|像的")
LIB_WORDS = re.compile(r"我的|遊戲庫|收藏|庫存|我(買|有|玩)(過|的|了)|已經有|願望清單|積灰|沒開過|backlog", re.I)
NO_EA = re.compile(r"(不要|別|排除|不想要|拿掉).{0,8}(搶先體驗|搶先版|early access|沒做完|還在開發|未完成)", re.I)
WISH_Q = re.compile(r"願望清單|願望單|wishlist", re.I)
PRICE_Q = re.compile(r"史低|打折|特價|特賣|折扣|價格|多少錢|等(下次|特賣|打折)|現在買|該買|過去一年")
HW_Q = re.compile(r"RTX|GTX|RX\s?\d|顯卡|內顯|筆電|跑得動|跑不動|配備|Deck|Mac", re.I)
QUAL = re.compile(r"評論|評價|口碑|罵|抱怨|負評|好評|撐得住|適合|喜歡|會不會|穩了|如何|怎麼樣|怎樣|好不好|農不農|耐玩|友善")
NOT_OWNED = re.compile(r"還沒(有|買|玩)|沒(玩|買|有)過|未(擁有|入手)")
# 「遊戲庫裡已經有的幫我濾掉」「不要我已經有的」：排除已擁有，不是只在遊戲庫裡找
DROP_OWNED = re.compile(r"(遊戲庫|庫存|收藏|已經有|已有|擁有|買過)[^，。；]{0,8}(濾掉|過濾|排除|拿掉|去掉|刪掉|不要|別推|別列)|(不要|排除|濾掉|去掉)(我)?(已經|已)?(有|買過|擁有|玩過)的")
# 回到上一步、只拿掉某個條件
UNDO = re.compile(r"回到上一步|上一步|退回(上一|剛剛)|復原|還原(剛剛|上一)|取消剛剛|剛剛(那個|的)條件不要|undo", re.I)
DROP = re.compile(r"(拿掉|去掉|取消|移除|刪掉|不要限制|不限|放寬|不用管|不管|不需要)(.{0,28})")
DROP_KEYS = [(r"價格|預算|價錢|\d+\s*元|錢", ["price_max", "price_min", "orig_min", "orig_max"]), (r"Deck|掌機", ["deck"]),
             (r"中文|繁中|語言", ["zh", "zh_audio"]), (r"好評|評價|口碑|\d+\s*%", ["pct_min"]),
             (r"折扣|特價|打折|史低", ["discount_min", "on_sale", "near_low_pct"]), (r"時數|通關|多久|小時|破完", ["hltb_max", "hltb_min"]),
             (r"人數|合作|連線|多人|幾人|朋友", ["players_min", "coop", "online_coop", "local_coop", "split_screen"]),
             (r"年份|日期|時間|上架|\d{1,2}/\d{1,2}|新作|\d{4}\s*年|最近|上週|上禮拜|這個月|上個月|這週|本週|週內|周內|天內|個月內|春天|夏天|秋天|冬天|雙\s*11|雙\s*12", ["date_min", "date_max", "year_min", "year_max"]), (r"評論數|冷門|熱門", ["reviews_min", "reviews_max"]),
             (r"Mac|蘋果", ["mac"]), (r"搶先", ["exclude_early_access"]), (r"手把", ["controller"]), (r"單人", ["single"]),
             (r"顯卡|內顯|配備|筆電", ["gpu_max"])]
# 明講要比較或問清單裡的某幾款：這時才走比較或清單路徑；只有追加條件就在原清單上再篩
COMPARE_Q = re.compile(r"比較|比一下|比起來|差在哪|哪款|哪一款|哪個|哪一個|選哪|先買|先玩|還是|vs|跟.{1,12}比|第\s*[\d一二三四五六七八九十]+\s*(款|個)|這幾款|這些|其中", re.I)
# 「我喜歡《X》這種」「像 X 那樣的」：X 是參考遊戲，要找同類
LIKE_SEED = re.compile(r"(喜歡|愛|迷上|玩過|推|找).{0,4}(這種|這類|那種|那類|這樣|那樣|類型|風格|感覺)|這種感覺|那種感覺|像.{1,20}(的|那樣|這樣)")
BACKLOG = re.compile(r"買了.{0,6}(沒開|沒玩|還沒玩|沒碰)|沒開過|沒碰過|積灰|待玩|backlog|庫裡.{0,6}沒玩|已經買.{0,6}沒玩", re.I)
BLOCK_G = re.compile(r"(不要|別|不想|不用|不必)(再)?(推|給我看|出現|列|看到)")
SEARCHY_NEW = re.compile(r"換個|換一類|換別的|改找|重新找|另外找|不要剛剛那|算了.{0,4}(找|推)|改成找")
NEWBIE = re.compile(r"入門|新手|第一次玩|沒玩過.{0,6}(類|款|這種)|從哪(款|裡|個)開始|上手")
# 「多推一點劇情或經營」：正向偏好 → 標籤
POS_STYLE = [(r"劇情|故事|敘事", ["Story Rich"]), (r"經營|模擬|管理", ["Management", "Simulation", "Building"]),
             (r"卡牌|牌組", ["Card Game", "Deckbuilding"]), (r"肉鴿|roguelike|roguelite", ["Roguelike", "Roguelite"]),
             (r"解謎", ["Puzzle"]), (r"策略", ["Strategy"]), (r"輕鬆|休閒|放鬆|療癒", ["Relaxing", "Casual", "Cozy"]),
             (r"合作", ["Co-op", "Online Co-Op"]), (r"推理|偵探", ["Detective", "Mystery"]), (r"農場", ["Farming Sim"]),
             (r"城市建造|蓋城", ["City Builder"]), (r"動作", ["Action"]), (r"恐怖", ["Horror"]), (r"開放世界", ["Open World"])]
# 玩家明講要怎麼排（不是條件）：「不超過 300 元」是條件，「最便宜的」才是排序要求
SORT_ASK = re.compile(r"最便宜|越便宜越|價格(由|從)低|最多折|折扣最|打最多折|折扣(由|從)高|最新|新作|剛出|新出|剛上市|最多人|人氣最|最熱門|評論最多|"
                      r"好評率最高|評價最高|分數最高|口碑最好|最好評|神作|必玩|名作|經典|最短|最長|離史低最近|排序|[依照按].{0,8}排")
# 「我會願意投入這款嗎」「這款我會玩多久」「適合我嗎」「推薦我玩嗎」：單款個人評估，一律走投入預估（engage.py）
# 注意：單純問「要玩多久」「主線要玩多久」是事實查詢（hltb），不能被此規則攔截
ENGAGE_Q = re.compile(r"願意投入|投入(遊玩|下去|多少|多久)?|玩得下去|玩得進去|玩不玩得|會(不會)?(一直)?玩(很)?久|"
                      r"我.{0,4}(大概|通常)?(會|能|可以)?玩多久|(會|能|可以)玩多久|"
                      r"會(不會)?喜歡|合(不合)?我(的)?(口味|胃口)|適(不)?適合我|適合我|入坑|會不會膩|玩得完|撐得了多久|會(不會)?棄坑|"
                      r"推薦我玩|推不推|值不值得玩|建議我玩|該不該玩")
# 這句話有沒有在問評論：沒問時，建議題的資料區不放評論統計（避免把上一輪的評論資料帶進來）
REVIEW_Q = re.compile(r"評論|評價|口碑|罵|抱怨|負評|好評|優點|缺點|優缺|正負評|玩家(怎麼|怎樣)說|bug|錯誤|效能|優化|翻譯|連線|伺服器", re.I)
BUY_BAD = re.compile(
    r"很適合你|非常適合你|優先考慮|推薦你買|推薦購買|值得買|值得購買|值得入手"
    r"|建議購買|可以入手|直接入手|安心入手|放心入手|閉眼入|直接買|先買|必買|買就對了|不建議買|不要買"
)

@dataclass
class State:
    last_plan: dict | None = None
    last_ids: list = field(default_factory=list)
    last_intent: str = ""
    focus: list = field(default_factory=list)       # 最近討論的遊戲
    pasted: dict = field(default_factory=dict)      # 沒登入時玩家貼在對話裡的遊戲清單（appid → 時數），整段對話有效
    history: list = field(default_factory=list)     # [(使用者, 助理摘要)]
    owned: dict = field(default_factory=dict)       # appid → 時數（登入後才有）
    defer: bool = False                             # 漸進顯示：先回資料，LLM 的補充另外送
    structured: bool = False                        # 前端有卡片與附註區塊：警語放 res["notes"]，不塞進主文；欄位放 res["meta"]
    taste_mute: dict = field(default_factory=dict)  # 「我的口味」拿掉的維度 → 強度（1＝少推、3＝不要）
    taste_boost: list = field(default_factory=list) # 「我的口味」加強的維度
    taste_shown: list = field(default_factory=list) # 上一次列出的口味（給「第 2 個」用）
    taste_labels: dict = field(default_factory=dict) # 維度 → 給這位玩家看的口味名稱
    taste_ltags: dict = field(default_factory=dict)  # 維度 → 口味名稱用到的標籤（英文原名）
    sort_asked: str | None = None                          # 玩家明講過的排序（追加條件時沿用）
    text_now: str = ""                                     # 這一輪玩家說的話（存在各自的 State，並發時不會互相覆蓋）
    taste_pos: list = field(default_factory=list)          # 「多推劇情或經營」：之後的遊戲庫推薦都偏向這些標籤（重設口味會清掉）
    taste_tag_block: dict = field(default_factory=dict)  # 「不要」某一類時一起擋掉的標籤（英文 → 中文）
    taste_block_ids: list = field(default_factory=list)  # 玩家說「不要再推第 N 款」擋掉的遊戲
    wish: list = field(default_factory=list)        # 玩家自己的願望清單（登入後才有）
    traits: list = field(default_factory=list)      # 玩家自述的條件（手殘、零碎時間、怕恐怖…），整段對話都有效
    concerns: list = field(default_factory=list)    # 最近一輪問的顧慮（難度、翻譯、連線…），追問「那這款呢」時沿用
    plan_stack: list = field(default_factory=list)  # 「回到上一步」用：之前的 (計畫, 清單)
    progress: object = None                         # 解讀生成階段的回呼（async (key: str) -> None）；8010 用來推送推理階段給前端
    pinned_appids: list = field(default_factory=list)  # 玩家拖曳或按鈕連結到提問的指定遊戲 appid

    def describe(self, kb) -> str:
        hist = ""
        if self.history:
            recent = "；".join(f"問「{q[:40]}」答「{a[:60]}」" for q, a in self.history[-2:])
            hist = f"最近對話：{recent}。"
        if not self.last_plan:
            foc = "、".join(R.name(kb.games[a]) for a in self.focus[:3] if a in kb.games)
            if foc:
                return f"前文：{hist}最近談的遊戲：{foc}（句子用「它、這款」時指的就是它）。"
            return f"前文：{hist}" if hist else "（無前文）"
        names = "、".join(R.name(kb.games[a]) for a in self.last_ids[:10] if a in kb.games)
        f = json.dumps({k: v for k, v in self.last_plan.items() if k in ("intent", "lib", "filters", "tags_all", "tags_any", "anchor")}, ensure_ascii=False)
        foc = "、".join(R.name(kb.games[a]) for a in self.focus[:3] if a in kb.games)
        return f"前文：{hist}上一輪計畫 {f}；清單 {len(self.last_ids)} 款：{names}；最近談的遊戲：{foc}。"
class Agent:
    def __init__(self, kb: KB | None = None):
        self.kb = kb or KB.load()
        self.linker = Linker(self.kb)
        import os
        from .pcache import PlanCache
        self.pcache = PlanCache(self.linker, self.kb) if os.environ.get("PLAN_CACHE", "1") != "0" else None
        from . import taste
        if taste.dims():                                 # 先載入品味維度與 scipy，第一次問「我的口味」才不會多等 1 秒
            from scipy.optimize import nnls  # noqa: F401

    # ---------- 解析遊戲 ----------
    def resolve_names(self, names, hits, owned: dict | None = None) -> tuple[list[int], list[str]]:
        ids, unknown = [], []
        own_ids = [a for a in (owned or {}) if a in self.kb.games]
        for n in names or []:
            raw = str(n)
            r = self.linker.resolve(raw)
            if not r and own_ids:
                kn = self._n(raw)
                if len(kn) >= 2:
                    for a in own_ids:
                        g = self.kb.games[a]
                        if kn in self._n(g.name_zh) or kn in self._n(g.name_en):
                            r = {"appid": a, "alias": raw}
                            break
            if r and r["appid"] not in ids:
                ids.append(r["appid"])
            elif not r:
                unknown.append(raw)
        for h in hits:
            if h["appid"] not in ids and any(h["alias"] in self._n(x) for x in (names or [])):
                ids.append(h["appid"])
        return ids, unknown

    EXPLAIN_EST_Q = re.compile(
        r"(為什麼|為何|怎麼會).{0,10}(預估|範圍|區間|落差|差距|這麼寬|這麼大|這麼長)"
        r"|(預估|時數).{0,6}(怎麼算|如何算|準不準|可靠嗎)"
    )

    def _explain_estimate_answer(self, st: State) -> dict | None:
        if not st.focus and not st.history:
            return None
        g = self.kb.games.get(st.focus[0]) if st.focus else None
        nm = f"《{R.name(g)}》" if g else "這款遊戲"
        parts = [
            f"{nm}的個人預估時數區間，是系統依據同款遊戲其他玩家的實際遊玩時數分布，再對照你在相似遊戲上的投入比例推算出的 60% 相近玩家落點範圍。",
            "範圍較寬，是因為同款遊戲裡，只跑主線的玩家與會深入探索支線、重複挑戰的玩家，實際遊玩時數本來就常相差好幾倍；系統刻意保留這個區間，避免用單一平均值誤導判斷。",
        ]
        if g and g.pt_p25 and g.pt_p75 and g.pt_med:
            parts.append(
                f"以公開評論者的紀錄來看，{nm}的中位數是 {g.pt_med:g} 小時，中間一半的評論者落在 {g.pt_p25:g} 到 {g.pt_p75:g} 小時之間。"
            )
        chips = [f"{nm}只跑主線大概要多久？", f"{nm}全收集大概要多久？", f"推薦幾款像{nm}的遊戲"] if g else []
        return {
            "text": "\n\n".join(parts),
            "cards": [],
            "ids": list(st.focus[:1]),
            "chips": chips[:3],
            "intent": "general",
        }
    @staticmethod
    def _has_explicit_k(text: str) -> bool:
        cleaned = re.sub(
            r"(?:這|那|哪|每|任|任何|某|同)[一兩二三]?[款個部項]"
            r"|第\s*(?:\d+|[一二三四五六七八九十兩]+)\s*[款個部項名]"
            r"|(?:\d+|[一二三四五六七八九十兩]+)\s*個?\s*(?:多|半)?\s*(?:月|禮拜|星期|小時|鐘頭|週|周|週末|周末|下午|晚上|晚|寒假|暑假|連假|季|季度|人|朋友|好友|室友|同學|兄弟|姊妹|平台|標籤|面向|系列|問題|版本)",
            " ", text,
        )
        return bool(re.search(r"(\d+|[一二三四五六七八九十兩]+)\s*(款|個|部|項|名)|前\s*(?:\d+|[一二三四五六七八九十兩]+)|top\s*\d+", cleaned, re.I))

    @staticmethod
    def _n(s):
        from .link import norm
        return norm(s)

    # ---------- 主流程 ----------
    async def turn(self, text: str, st: State) -> dict:
        t0 = time.time()
        kb = self.kb
        st.text_now = text
        try:
            kb.refresh_prices(1800)          # 排程每天更新價格，快取不重建也要跟上（史低、特價判斷都靠現價）
        except Exception:  # noqa: BLE001
            pass
        pr = None
        if not st.owned:                                # 研究紀錄 42C：沒登入也能貼清單，貼過的整段對話都算
            from . import paste
            pr = paste.parse(text, self.linker)
            if pr["owned"]:
                st.pasted = {a: {"hours": v["hours"] or 0.0} for a, v in pr["owned"].items()}
            else:
                pr = None
            if st.pasted:
                st.owned = dict(st.pasted)
        if st.pasted and st.owned is not None and set(st.owned) >= set(st.pasted):
            res = self._pasted_turn(text, st, pr)
            if res is not None:
                return await self._finish(res, st, res.pop("_plan", None), t0, 0.0, "規則", text)
        mention_ids: list[int] = []
        for m_at in re.finditer(r"@\[([^\]]{1,120})\]\((\d{1,10})\)", text):
            aid = int(m_at.group(2))
            if aid in kb.games and aid not in mention_ids:
                mention_ids.append(aid)
        if mention_ids:
            text = re.sub(r"@\[([^\]]{1,120})\]\(\d{1,10}\)", r"\1", text)
            st.text_now = text
        for raw_aid in (getattr(st, "pinned_appids", None) or []):
            try:
                aid = int(raw_aid)
                if aid in kb.games and aid not in mention_ids:
                    mention_ids.append(aid)
            except (TypeError, ValueError):
                pass
        explicit_hits = [
            {"appid": aid, "alias": R.name(kb.games[aid]), "start": idx, "explicit": True}
            for idx, aid in enumerate(mention_ids)
        ]
        explicit_set = set(mention_ids)
        scanned_hits = [h for h in self.linker.scan(text) if h["appid"] not in explicit_set and not self._generic_hit(h, text, st)]
        hits = explicit_hits + scanned_hits
        if pr:                                          # 清單裡的遊戲是背景資料，不是這句話在問的對象
            hits = [h for h in hits if h["appid"] not in st.pasted]
        from . import coplay_q
        if len(hits) >= 2 and coplay_q.Q.search(text):  # 「深度投入 A 的玩家中，多少比例也深度投入 B」
            hs = sorted(hits, key=lambda h: h["start"])
            ans = await asyncio.to_thread(coplay_q.answer, kb, hs[0]["appid"], hs[1]["appid"], text)
            if ans:
                ids = [hs[0]["appid"], hs[1]["appid"]]
                return await self._finish({"text": ans, "cards": [R.card(kb.games[a]) for a in ids], "ids": ids},
                                          st, None, t0, 0.0, "規則", text, keep_list=True)
        for t in evidence.traits(text):                 # 玩家自述的條件：整段對話都記著
            if t not in st.traits:
                st.traits.append(t)
        det = self._concerns(text, st)
        qual = bool(det["concerns"] or det["reviews"] or det["neg"] or (st.traits and QUAL.search(text)))
        self._qual = qual
        bracket = re.findall(r"[《「]([^》」]{1,40})[》」]", text)
        listy = st.last_ids and re.search(r"這些|這幾款|上面|剛剛那|第\s*[\d一二三四五六七八九十兩]+\s*[款個]|前\s*[\d一二三四五六七八九十兩]+\s*[款個]|哪一款|哪款", text)
        tr = nlu.taste_rule(text, st.taste_shown, st.last_plan, st.taste_labels)
        # 「不要那種壓力很大的射擊」不是在改口味：只有登入、句子提到遊戲庫或口味、或上一輪就在遊戲庫推薦時才算
        if tr and not (st.owned and (LIB_WORDS.search(text) or re.search(r"口味|品味|以後|之後|再推", text)
                                      or (st.last_plan or {}).get("intent") == "library")):
            tr = None
        if self.EXPLAIN_EST_Q.search(text) and not hits:
            exp = self._explain_estimate_answer(st)
            if exp is not None:
                return await self._finish(exp, st, None, t0, 0.0, "規則", text, keep_list=True, intent="general")
        lp0 = st.last_plan or {}
        if st.owned and BACKLOG.search(text):
            tr = {"intent": "library", "lib": "backlog", "_rule": True, "filters": nlu.quick_filters(text),
                  "tags_none": nlu.neg_tags(text), "tags_all": [], "tags_any": []}
        elif st.owned and lp0.get("intent") == "library" and lp0.get("lib") == "backlog" and not hits \
                and (nlu.quick_filters(text) or nlu.neg_tags(text) or nlu.REFINE.search(text)) and not tr:
            tr = self.merge(lp0, {"filters": nlu.quick_filters(text), "tags_none": nlu.neg_tags(text)})
            tr.update({"intent": "library", "lib": "backlog", "_rule": True})
        elif st.owned and lp0.get("intent") == "library" and lp0.get("lib") == "recommend" and not hits and not tr \
                and not LIB_WORDS.search(text):
            pos_tags = list(dict.fromkeys(t for rx, ts in POS_STYLE if re.search(rx, text, re.I) for t in ts))
            qf = nlu.quick_filters(text)
            nt = nlu.neg_tags(text)
            if qf or nt or pos_tags:
                tr = self.merge(lp0, {"filters": qf, "tags_none": nt, "tags_any": pos_tags})
                tr.update({"intent": "library", "lib": "recommend", "_rule": True})
        # 清單之後問「在這清單中我會更喜歡哪些」「從我的口味看哪款最適合」：依個人口味從清單中篩出多款，不截斷成前 2 款
        ask_list_pref = bool(
            st.last_ids
            and lp0.get("intent") in ("search", "similar", "count")
            and not hits
            and re.search(r"這(份|個)?清單|這幾款|這些|上面|裡面|其中", text)
            and re.search(r"喜歡|適合|口味|品味|玩得下去|玩進去|優先|推薦", text)
        )
        taste_pick = ask_list_pref or bool(
            tr and tr.get("lib") == "taste" and not tr.get("taste_edit") and st.last_ids
            and re.search(r"哪(一)?款|哪個|哪幾款|哪些", text) and lp0.get("intent") in ("search", "similar", "count")
        )
        if taste_pick:
            tr = None
            det["concerns"] = list(dict.fromkeys(list(det["concerns"]) + ["taste"]))
            qual = True
        # 「推薦幾款我沒買的、跟我口味相近的」是要推薦，不是看口味分析
        if tr and tr.get("lib") == "taste" and not tr.get("taste_edit") and re.search(r"推薦|推幾|推一些|沒買|還沒有|沒玩過|還沒玩", text):
            tr = {"intent": "library", "lib": "recommend", "_rule": True, "filters": {}, "tags_all": [], "tags_any": [], "tags_none": []}
        if tr:
            listy = False
            if tr.get("lib") != "backlog":
                self._taste_extra(tr, text, st)
        # 「不要推逆轉裁判，之後都別推」：擋掉點名的遊戲（整段對話有效），重跑上一份清單
        if hits and not tr and BLOCK_G.search(text) and not LIKE_SEED.search(text):
            ids = [h["appid"] for h in hits]
            st.taste_block_ids += [a for a in ids if a not in st.taste_block_ids]
            say = "之後不再推薦「" + "、".join(R.name(kb.games[a]) for a in ids if a in kb.games) + "」（本次對話期間皆有效）。"
            lp = st.last_plan or {}
            if lp.get("intent") == "library" and lp.get("lib") == "recommend":
                res = self.do_library({**lp}, st, [])
            elif lp.get("intent") in ("search", "similar", "count"):
                anc = lp.get("_anchor_ids")
                res = self.do_similar(anc, lp, st, [], []) if lp.get("intent") == "similar" and anc else self.do_search(lp, st, [], [])
            else:
                return await self._finish({"text": say, "cards": [], "ids": []}, st, None, t0, 0.0, "規則", text, keep_list=True)
            res["text"] = say + NL + res.get("text", "")
            return await self._finish(res, st, {**lp, "_undo": True}, t0, 0.0, "規則", text)
        ctl = self._resort(text, st) or (None if tr else self._control(text, st))
        if ctl is not None:
            if ctl.get("_msg"):
                return await self._finish({"text": ctl["_msg"], "cards": [], "ids": []}, st, None, t0, 0.0, "規則", text, keep_list=True)
            anc = ctl.get("_anchor_ids")
            res = self.do_similar(anc, ctl, st, [], []) if ctl.get("intent") == "similar" and anc else \
                self.do_search(ctl, st, [], [], count=ctl.get("intent") == "count")
            res["text"] = ctl["_say"] + "\n" + res.get("text", "")
            return await self._finish(res, st, ctl, t0, 0.0, "規則", text)
        # 單款個人投入評估（「推薦我玩嗎」「我會喜歡玩法環嗎」）優先於一般 nlu.rules，避免預設塞入未詢問的規格欄位
        engage_plan = None
        if not tr and not taste_pick and not listy and ENGAGE_Q.search(text) and not COMPARE_Q.search(text) \
                and not re.search(r"推薦(?!我玩)|推幾|有沒有|哪些|幾款|類似|像|找|給我|列出", text):
            one = list(dict.fromkeys(h["appid"] for h in hits))
            if len(one) == 1 or (not one and st.focus and (PRONOUN.search(text) or len(text) <= 16)):
                asked_fields = ["engage"]
                for pat, fs in nlu.FACT_WORDS:
                    if re.search(pat, text.lower()):
                        asked_fields += [f for f in fs if f not in asked_fields and f != "hltb"]
                engage_plan = {
                    "intent": "advice",
                    "_rule": True,
                    "_engage": True,
                    "fields": asked_fields,
                    "games": [h["alias"] for h in hits[:1]],
                    "filters": {},
                }
                if not one:
                    engage_plan["_focus"] = True
        plan = tr or ({"intent": "list_q", "_rule": True, "filters": {}} if taste_pick else None) or engage_plan or (
            None if listy else (
                nlu.rules(text, hits) or (
                    nlu.followup_rule(text, st.focus)
                    if not hits and not (st.last_intent in ("search", "similar", "count") and not re.search(r"[嗎呢？?]|多少|幾|多久|怎樣|如何", text))
                    else None
                )
            )
        )
        who, t_plan = "規則", 0.0
        if plan is None:
            first = st.last_plan is None and not st.history         # 快取只用在沒有前文的第一輪
            got = self.pcache.get(text) if (first and self.pcache) else None
            if got:
                plan, who, t_plan = got[0], f"計畫快取（相似度 {got[1]:.2f}）", 0.0
            else:
                plan, who, t_plan = await nlu.llm_plan(kb, text, st.describe(kb))
                if first and self.pcache and who != "本機備援":
                    self.pcache.put(text, plan)
        plan = tools.normalize_plan(plan, kb)
        # 沒提到自己的遊戲庫，卻被判成 library（「周末想跟朋友連線」「不要那種還沒做完的」）：有前文就當追加條件，沒有就當找遊戲
        if plan.get("intent") == "library" and not LIB_WORDS.search(text) and not plan.get("_rule"):
            plan = {**plan, "intent": (st.last_plan.get("intent") or "search") if st.last_plan else "search", "refine": bool(st.last_plan)}
        # 沒點名遊戲、只問顧慮（「翻譯得如何？後期會不會很農？」）：問的是剛剛談的那款
        refine_like = bool(nlu.quick_filters(text) or nlu.REFINE.search(text) or re.search(r"\d+\s*(元|%|％|塊|人)|以上|以下|以內", text))
        if not hits and st.focus and (det["concerns"] or det["reviews"] or det["neg"]) and plan.get("intent") in ("chat", "general", "facts", "search", "count")                 and not nlu.SEARCHY.search(text) and not plan.get("games") and not refine_like                 and (st.last_intent not in ("search", "similar", "count") or PRONOUN.search(text)):
            plan = {**plan, "intent": "advice", "_focus": True}
        # 清單之後只追加條件（「每人 300 元以下、好評 85%」「不要太恐怖」「要 Deck 認證、有繁中」）：在原清單的條件上再篩，
        # 不是拿清單前兩款做比較；只有明講比較、點名第幾款、或說「這幾款」才走比較或清單路徑
        lp = st.last_plan or {}
        neg0 = nlu.neg_tags(text)
        sf = nlu.scene_filters(text)
        adds = bool(refine_like or neg0 or sf or NO_EA.search(text))
        if lp.get("intent") in ("search", "similar", "count") and not hits and adds and not COMPARE_Q.search(text) \
                and not WISH_Q.search(text) and plan.get("intent") in ("compare", "advice", "facts", "list_q", "chat", "general", "search", "count", "similar"):
            if plan.get("intent") not in ("search", "count", "similar") or plan.get("_focus"):
                plan = {"intent": lp["intent"], "filters": dict(plan.get("filters") or {}), "tags_none": list(plan.get("tags_none") or []),
                        "tags_all": [], "tags_any": []}
            if not (plan.get("tags_all") and set(plan["tags_all"]) - set(lp.get("tags_all") or [])) and not SEARCHY_NEW.search(text):
                plan["refine"] = True
                plan["intent"] = lp["intent"]
        # 「我喜歡《Mouthwashing》這種…」「像星露谷那樣的」：點名的遊戲是參考，要找同類
        seeds = [h["alias"] for h in hits] or [b for b in bracket if self.linker.resolve(b)]
        if seeds and LIKE_SEED.search(text) and plan.get("intent") in ("search", "count", "advice", "facts") \
                and not re.search(r"適合我|會喜歡|值得|該買|評論|評價|負評|史低", text):
            plan = {**plan, "intent": "similar", "anchor": seeds[:3], "games": seeds[:3], "refine": False}
        if NEWBIE.search(text) and plan.get("intent") in ("search", "similar", "count"):
            plan["easier"] = True
            plan["tags_none"] = list(dict.fromkeys((plan.get("tags_none") or []) + ["Difficult"]))
        if WISH_Q.search(text):
            if not st.wish:
                return {"text": "目前無法讀取願望清單。登入 Steam 並將個人檔案的遊戲詳細資料設為公開後，即可查詢清單中的史低、特價資訊，或比較清單內的遊戲。",
                        "cards": [], "chips": [], "intent": "library", "plan": plan, "who": who}
            plan = {**plan, "intent": "search" if plan.get("intent") not in ("count",) else "count", "_only_wish": True, "refine": False}
            if re.search(r"史低|最低價", text):
                plan.setdefault("filters", {})["near_low_pct"] = 5 if re.search(r"快|接近|附近", text) else 0
                plan["sort"] = "low_gap"
            elif re.search(r"打折|特價|折扣", text):
                plan.setdefault("filters", {})["on_sale"] = True
                plan["sort"] = "discount"
        neg = nlu.neg_tags(text)
        if neg and plan.get("intent") in ("search", "similar", "count", "list_q", "library"):
            plan["tags_none"] = list(dict.fromkeys((plan.get("tags_none") or []) + neg))
            if st.last_plan and plan.get("intent") == st.last_plan.get("intent") and not hits:
                plan["refine"] = True
        boost = nlu.boost_tags(text)
        if boost and plan.get("intent") in ("search", "similar", "count", "list_q", "library"):
            boost_set = set(boost)
            plan["tags_boost"] = list(dict.fromkeys((plan.get("tags_boost") or []) + boost))
            plan["tags_all"] = [t for t in (plan.get("tags_all") or []) if t not in boost_set]
            if st.last_plan and plan.get("intent") == st.last_plan.get("intent") and not hits:
                plan["refine"] = True
        if NO_EA.search(text) and plan.get("intent") in ("search", "similar", "count", "list_q"):
            plan.setdefault("filters", {})["exclude_early_access"] = True
        if plan.get("intent") in ("search", "similar") and EASY.search(text):
            plan["easier"] = True
        if plan.get("intent") in ("search", "similar") and st.traits:
            self._apply_traits(plan, st.traits)
        if nlu.COUNT.search(text) and plan.get("intent") == "search":
            plan["intent"] = "count"
        if listy and plan.get("intent") in ("search", "similar", "count") and re.search(r"這些|這幾款|上面|剛剛那|其中|裡面", text)                 and not re.search(r"再補|補到|換|更多|再找|再推薦", text):
            plan["intent"] = "list_q"
        if plan.get("intent") in ("search", "similar", "count", "list_q"):
            qf = nlu.quick_filters(text)
            if any(k in qf for k in ("date_min", "date_max", "year_min", "year_max")):
                for dk in ("date_min", "date_max", "year_min", "year_max"):
                    plan["filters"].pop(dk, None)
            for k, v in qf.items():
                if k in ("year_min", "year_max", "date_min", "date_max") or k in nlu.FORCE_KEYS:
                    plan["filters"][k] = v      # 相對日期以本機日曆為準；人數、配備、時數區間以本機解析為準
                else:
                    plan["filters"].setdefault(k, v)
            if plan["filters"].get("players_min") == 1:
                plan["filters"].pop("players_min")
            # 「我的 GTX 1050 能跑的」：說出顯卡又在找遊戲 → 最低配備不超過這張卡
            if HW_Q.search(text) and not plan["filters"].get("gpu_max"):
                from .extra import GPU
                u = GPU().find(text)
                if u:
                    plan["filters"]["gpu_max"] = u[1]
            # 「週末可以破完」是時數區間，不是越短越好；「下班只有一小時」講的是單次時間，不看整款長度
            if "hltb_min" in sf and plan.get("sort") == "hltb":
                plan["sort"] = "best"
            # 「推薦新的」多半是「我還沒玩過的」，不是依發行日期；只有明講最新、新作、剛出才照日期排
            if plan.get("sort") == "newest" and not re.search(r"最新|新作|剛出|新出|剛上市|新上市|今年|近期(推出|上市|發售|發行)|最近(推出|上市|發售|發行)", text):
                plan["sort"] = None
            # 「教學好的」「新手友善」：是偏簡單的取向，不是硬性要有「教學」標籤
            if re.search(r"教學|新手友善|好上手", text):
                for k in ("tags_all", "tags_any"):
                    if "Tutorial" in (plan.get(k) or []):
                        plan[k] = [t for t in plan[k] if t != "Tutorial"]
                        plan["easier"] = True
            if nlu.session_only(text):
                for k in ("hltb_min", "hltb_max"):
                    plan["filters"].pop(k, None)
                if plan.get("sort") == "hltb":
                    plan["sort"] = "best"
        if plan.get("intent") == "list_q":
            for k, v in nlu.list_hint(text).items():
                if k == "sort" or not plan.get(k):
                    plan[k] = v
            if plan.get("sort") == "hltb":
                plan["fields"] = list(dict.fromkeys((plan.get("fields") or []) + ["hltb"]))
        # 同一參考遊戲、同一意圖又加了條件 → 視為追加
        if st.last_plan and not plan.get("refine") and plan.get("intent") == st.last_plan.get("intent") == "similar"                 and set(plan.get("anchor") or []) <= set(st.last_plan.get("anchor") or []) and nlu.REFINE.search(text):
            plan["refine"] = True
        # 剛比較或建議完，接著補充自己的口味 → 還是對同幾款給建議
        if st.last_intent in ("compare", "advice") and not hits and plan.get("intent") in ("search", "similar", "chat", "general", "facts")                 and re.search(r"這樣|會改變|該選|選哪|先買哪|哪款|哪一款|還是推薦|適合", text):
            plan = {**plan, "intent": "advice", "games": [], "_focus": True,
                    "fields": ["price", "hltb", "reviews", "aspects", "tags", "desc"]}
        # 有點名遊戲就不是一般知識題
        if plan.get("intent") == "general" and hits:
            plan = {**plan, "intent": "compare" if len(hits) > 1 else "advice", "games": [h["alias"] for h in hits],
                    "fields": plan.get("fields") or ["price", "hltb", "reviews", "aspects", "tags", "desc"]}
        # 「4 人」「一個月」不是款數：句子沒講款數時，不採用模型給的 k
        if plan.get("k") and not self._has_explicit_k(text) and plan.get("intent") != "list_q":
            plan.pop("k")
        intent = plan.get("intent", "search")
        names = list(dict.fromkeys((plan.get("games") or []) + (plan.get("anchor") or [])))
        gids, unknown = self.resolve_names(names, hits, owned=st.owned)
        many = bool(re.search(r"三款|三個|這幾款|這些|哪些|都|全部|幾款", text))
        if plan.get("_focus"):
            gids = st.focus[:1] if plan.get("_engage") else st.focus[:4] if many else st.focus[:2]
        elif plan.get("_engage"):
            gids = gids[:1]
        if intent == "list_q" and st.last_ids and re.search(r"比較|比一下|比起來|差在哪", text):
            intent = plan["intent"] = "compare"
        if intent in ("compare", "advice", "facts"):
            ords = [n for n in nlu._ords(text) if re.search(r"第\s*(?:\d{1,2}|[二三]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*[款個]", text)]
            m_top = re.search(r"前\s*(\d{1,2}|十|[二三四五六七八九])\s*[款個]", text)
            if m_top and not ords and st.last_ids:
                tn = nlu.cnum(m_top.group(1))
                if tn and tn >= 2:
                    ords = list(range(1, min(tn, 6, len(st.last_ids)) + 1))
            if ords and st.last_ids:
                picked = [st.last_ids[n - 1] for n in ords if 0 < n <= len(st.last_ids)]
                if PRONOUN.search(text) and st.focus and st.focus[0] not in picked:
                    picked = [st.focus[0]] + picked
                gids = list(dict.fromkeys(picked + [g for g in gids if g not in picked]))
                if len(gids) > 1:
                    intent = plan["intent"] = "compare" if intent == "facts" and re.search(r"比|哪", text) else intent
            elif len(gids) == 1 and st.focus and st.focus[0] != gids[0] \
                    and (intent == "compare" or re.search(r"跟.{1,24}比|比起|相比|相較|還是|哪(一)?個|哪(一)?款", text)):
                gids = [st.focus[0]] + gids
                intent = plan["intent"] = "compare"
        for b in bracket:
            if not self.linker.resolve(b) and b not in unknown:
                unknown.append(b)
        anchors, _ = self.resolve_names(plan.get("anchor") or [], hits, owned=st.owned)
        if plan.get("intent") == "similar" and not anchors and not plan.get("refine") and st.focus and PRONOUN.search(text):
            anchors = st.focus[:1]
            plan["anchor"] = [R.name(kb.games[a]) for a in anchors if a in kb.games]
        excl, _ = self.resolve_names(plan.get("exclude") or [], [])
        if intent in ("search", "similar", "count", "list_q"):
            if st.owned and DROP_OWNED.search(text):
                plan["_drop_owned"] = True
                ex = plan.get("exclude")
                ex = [ex] if isinstance(ex, str) else list(ex or [])
                plan["exclude"] = [x for x in ex if not re.search(r"遊戲庫|庫存|已有|已經有|擁有|買過|owned|library", str(x), re.I)]
            elif st.owned and not NOT_OWNED.search(text):
                if INCLUDE_OWNED.search(text):
                    plan["_keep_owned"] = True
                elif ONLY_OWNED.search(text):
                    plan["_only_owned"] = True
                    plan["_keep_owned"] = True
        out = {"text": "", "cards": [], "chips": [], "intent": intent, "plan": plan, "who": who}
        t_tool = time.time()

        if intent == "general":
            return await self._finish(await self.do_general(text, plan), st, None, t0, t_plan, who, text, intent="general")
        if intent == "chat":
            out["text"] = "不客氣，有其他想找的遊戲或資料都可以隨時查詢。" if re.search(r"謝|感謝|thx|thank", text, re.I) else R.HELP
        elif intent == "oos":
            other = re.search(r"epic|gog|ps\s*store|playstation|switch|xbox|eshop|蝦皮|實體版", text, re.I)
            explicit_oos = re.search(r"幫我買|下單|結帳|付款|退款|退費|退錢|帳號|密碼|客服|聯絡|檢舉|申訴|天氣|股價|翻譯這段|寫程式", text, re.I)
            if other and not re.search(r"幫我買|下單|結帳|付款", text):
                # 問其他商店的價格：不是「沒辦法操作」，是沒有那邊的資料；改告訴玩家這裡查得到什麼
                out["text"] = ("本系統僅收錄 Steam 台灣區的價格與折扣紀錄，沒有 Epic、GOG 或主機商店的價格，因此無法跨平台比價。"
                               "針對 Steam 遊戲，輸入遊戲名稱即可查詢目前售價、史低、過去一年的折扣次數，以及下一檔官方特賣資訊。")
            elif not other and not explicit_oos and len(text.strip()) <= 12:
                # 很短的詞（例如「酒鬼」）可能是遊戲簡稱或題材關鍵字，先嘗試比對遊戲名稱再引導補充
                hit = self.linker.resolve(text.strip(), cutoff=70)
                if hit:
                    res = await self.do_facts([hit["appid"]], {**plan, "intent": "facts", "fields": ["price", "reviews", "hltb", "langs", "deck", "tags", "desc"]}, text, "facts", [], st)
                    return await self._finish(res, st, None, t0, t_plan, who, text, focus=[hit["appid"]], intent="facts")
                out["text"] = f"在資料庫中找不到「{text.strip()}」對應的 Steam 遊戲或標籤。如果這是遊戲簡稱，請輸入完整中英文名稱，或告訴我你想找的玩法類型。"
            else:
                out["text"] = R.OOS + (R.OOS_REFUND if re.search(r"退款|退費|退錢", text) else "") \
                    + ("本系統僅收錄 Steam 台灣區的價格與折扣紀錄，沒有 Epic、GOG 或主機商店的價格。" if other else "")
        elif intent in ("search", "count") or (intent == "similar" and not anchors):
            if plan.get("refine") and st.last_plan:
                plan = self.merge(st.last_plan, plan)
                if st.last_plan.get("intent") == "similar" and st.last_plan.get("_anchor_ids"):
                    plan["_anchor_ids"] = st.last_plan["_anchor_ids"]
                    return await self._finish(self.do_similar(st.last_plan["_anchor_ids"], plan, st, excl, unknown), st, plan, t0, t_plan, who, text)
            if intent == "search" and not plan.get("refine") and not unknown and plan.get("sort") in (None, "", "best", "relevance") and not any(plan.get(k) for k in ("filters", "tags_all", "tags_any", "tags_boost", "tags_none", "taste")):
                p0 = {"intent": "search", "sort": "best", "filters": {"year_min": nlu.today_tw().year - 2, "pct_min": 90, "reviews_min": 2000},
                      "tags_all": [], "tags_any": [], "tags_none": []}
                res = self.do_search(p0, st, excl, [])
                res["text"] = ("以下先列出近兩年評價較高的一批遊戲作為參考，歡迎補充喜歡的類型、遊玩人數（單人或多人）與預算上限以縮小範圍：\n"
                               + res.get("text", ""))
                res["chips"] = ["想跟朋友一起玩", "預算 300 元以內", "輕鬆好上手的遊戲"]
                return await self._finish(res, st, p0, t0, t_plan, who, text)
            res = self.do_search(plan, st, excl, unknown, count=(intent == "count"))
            return await self._finish(res, st, plan, t0, t_plan, who, text)
        elif intent == "similar":
            if plan.get("refine") and st.last_plan and st.last_plan.get("intent") == "similar":
                anchors = anchors or st.last_plan.get("_anchor_ids") or []
                plan = self.merge(st.last_plan, plan)
            plan["_anchor_ids"] = anchors
            return await self._finish(self.do_similar(anchors, plan, st, excl, unknown), st, plan, t0, t_plan, who, text)
        elif intent == "list_q":
            deep = bool(BUY_Q.search(text) or nlu.ADVICE.search(text) or re.search(r"多講|多說|介紹|詳細|說說|聊聊|優先順序|排一下|排序.{0,4}理由|推薦哪|喜歡|適合", text))
            if (qual or deep) and not plan.get("filters") and plan.get("sort") in (None, "relevance"):
                pick_n = 6 if re.search(r"優先順序|排一下|排序", text) else (4 if re.search(r"哪些|幾款", text) else 3)
                pick = self._list_pick(plan, st, det, n=pick_n)
                if pick:
                    res = await self.do_facts(pick, {**plan, "fields": ["price", "reviews", "hltb"]}, text, "advice", unknown, st)
                    if not plan.get("ref") and not re.search(r"第\s*(?:\d{1,2}|[二三]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*[款個]", text) and len(st.last_ids) > len(pick):
                        res["text"] = (
                            R.search_lead(len(pick), plan.get("filters") or {}, plan,
                                          extra=[f"上一份清單（前 {min(30, len(st.last_ids))} 款）"])
                            + NL + res["text"]
                        )
                    return await self._finish(res, st, st.last_plan or plan, t0, t_plan, who, text, keep_list=True, focus=pick, intent="advice")
            return await self._finish(self.do_list_q(plan, st), st, st.last_plan or plan, t0, t_plan, who, text, keep_list=True, intent="list_q")
        elif intent == "library":
            wk = re.search(r"(?:每週|每周|一週|一周|每星期|每個禮拜|一個禮拜)[^0-9]{0,6}(\d+(?:\.\d+)?)\s*(?:個)?\s*(?:小時|hr|h)", text)
            if wk:
                plan["weekly"] = float(wk.group(1))
            return await self._finish(self.do_library(plan, st, gids), st, plan, t0, t_plan, who, text)
        elif intent in ("facts", "compare", "advice", "news"):
            if not gids and st.focus:
                gids = st.focus[:4] if many else st.focus[:2]
            if not gids and not unknown and not (plan.get("tags_any") or plan.get("tags_all") or plan.get("filters")):
                # 「最近遊戲荒」「有什麼好玩的」：沒有遊戲也沒有條件 → 先給近兩年口碑最好的一批，再請玩家縮小範圍
                p0 = {"intent": "search", "sort": "best", "filters": {"year_min": nlu.today_tw().year - 2, "pct_min": 90, "reviews_min": 2000},
                      "tags_all": [], "tags_any": [], "tags_none": []}
                res = self.do_search(p0, st, excl, [])
                res["text"] = ("以下先列出近兩年評價較高的一批遊戲作為參考，歡迎補充喜歡的類型、遊玩人數（單人或多人）與預算上限以縮小範圍：\n"
                               + res.get("text", ""))
                res["chips"] = ["想跟朋友一起玩", "預算 300 元以內", "輕鬆好上手的遊戲"]
                return await self._finish(res, st, p0, t0, t_plan, who, text)
            if not gids and not unknown and (plan.get("tags_any") or plan.get("tags_all") or plan.get("filters")):
                # 沒講遊戲名稱、卻有條件（「預算 1000 買兩款，一款動作一款解謎」）→ 當成找遊戲
                return await self._finish(self.do_combo(plan, text, st) if re.search(r"一款.+一款", text) and len(plan.get("tags_any") or []) >= 2
                                          else self.do_search({**plan, "intent": "search"}, st, excl, unknown), st, {**plan, "intent": "search"}, t0, t_plan, who, text)
            if not gids:
                out["text"] = self.unknown_text(unknown) if unknown else "請輸入要查詢的遊戲名稱。"
            else:
                res = await self.do_facts(gids, plan, text, intent, unknown, st)
                return await self._finish(res, st, None, t0, t_plan, who, text, focus=gids, intent=intent)
        out["ms"] = {"total": round((time.time() - t0) * 1000), "plan": round(t_plan * 1000)}
        st.history.append((text, out["text"][:80]))
        return out

    async def _finish(self, res, st, plan, t0, t_plan, who, text, keep_list=False, focus=None, intent=None):
        if asyncio.iscoroutine(res):
            res = await res
        if plan is not None and not keep_list:
            if st.last_plan is not None and not plan.get("_undo") and st.last_plan.get("intent") in ("search", "similar", "count"):
                st.plan_stack = (st.plan_stack + [(st.last_plan, st.last_ids)])[-10:]
            st.last_plan = {k: v for k, v in plan.items() if k not in ("_undo", "_say")}
            st.last_ids = res.get("ids_all", res.get("ids", []))
            st.last_intent = plan.get("intent", "")
        if intent and not keep_list:
            st.last_intent = intent
        if focus:
            st.focus = focus
        elif res.get("ids"):
            st.focus = res["ids"][:3]
        res.setdefault("who", who)
        meta = res.setdefault("meta", {})
        if st.owned:                                     # 每張卡都標示玩家是否已擁有
            for c in res.get("cards") or []:
                meta.setdefault(c["appid"], {}).setdefault("owned", c["appid"] in st.owned)
        res.setdefault("intent", intent or (plan or {}).get("intent") or st.last_intent)
        res["plan"] = plan
        res["ms"] = {"total": round((time.time() - t0) * 1000), "plan": round(t_plan * 1000), "write": res.get("_write_ms", 0)}
        st.history.append((text, res.get("text", "")[:80]))
        return res

    @staticmethod
    def merge(old: dict, new: dict) -> dict:
        m = json.loads(json.dumps({k: v for k, v in old.items() if not k.startswith("_")}))
        mf = m.setdefault("filters", {})
        nf = new.get("filters") or {}
        if any(k in nf for k in ("date_min", "date_max", "year_min", "year_max")):
            for dk in ("date_min", "date_max", "year_min", "year_max"):
                mf.pop(dk, None)
        if nf.get("free") is True:
            for pk in ("price_max", "price_min", "on_sale", "discount_min"):
                mf.pop(pk, None)
        elif any(k in nf for k in ("price_max", "price_min", "on_sale", "discount_min")) and mf.get("free") is True:
            mf.pop("free", None)
        mf.update(nf)
        for k in ("tags_all", "tags_any", "tags_boost", "tags_none"):
            if new.get(k):
                if k == "tags_any":
                    m[k] = new[k]
                else:
                    m[k] = list(dict.fromkeys((m.get(k) or []) + new[k]))
        # 追問切換標籤檔位時保持互斥，避免同一標籤同時出現在含／提升權重／不含
        if new.get("tags_none"):
            ns = set(new["tags_none"])
            for k in ("tags_all", "tags_any", "tags_boost"):
                if m.get(k):
                    m[k] = [t for t in m[k] if t not in ns]
        if new.get("tags_all"):
            as_ = set(new["tags_all"])
            for k in ("tags_none", "tags_boost"):
                if m.get(k):
                    m[k] = [t for t in m[k] if t not in as_]
        if new.get("tags_boost"):
            bs = set(new["tags_boost"])
            for k in ("tags_none", "tags_all"):
                if m.get(k):
                    m[k] = [t for t in m[k] if t not in bs]
        for k in ("sort", "k", "fields"):
            if new.get(k):
                m[k] = new[k]
        if new.get("exclude"):
            lst = lambda v: [v] if isinstance(v, str) else list(v or [])       # 模型偶爾把排除項給成字串
            m["exclude"] = list(dict.fromkeys(lst(m.get("exclude")) + lst(new["exclude"])))
        m["intent"] = old.get("intent", "search")
        for k in ("_keep_owned", "_only_owned", "_only_wish", "easier"):
            if new.get(k) or (old.get(k) and not (new.get("_drop_owned") and k in ("_keep_owned", "_only_owned"))):
                m[k] = True
        return m

    # ---------- 各種意圖 ----------
    def _owned_scope(self, plan, st) -> tuple[set, list | None]:
        """（要排除的已擁有遊戲, 限定只在庫內找時的候選池）。登入玩家預設排除已擁有；只有明確問遊戲庫裡的東西才保留。"""
        if plan.get("_only_wish"):
            return set(), [a for a in st.wish if a in self.kb.games]
        if not st.owned:
            return set(), None
        if plan.get("_only_wish"):
            return set(), [a for a in st.wish if a in self.kb.games]
        if plan.get("_only_owned"):
            return set(), [a for a in st.owned if a in self.kb.games]
        if plan.get("_keep_owned"):
            return set(), None
        return set(st.owned), None

    @staticmethod
    def _fold(st, res, txt, side) -> str:
        """統計定義、免責這類句子：有附註區塊的前端放 res["notes"]，其他前端接在主文後面。"""
        side = [x for x in side if x]
        if not side:
            return txt
        if st.structured:
            res["notes"] = list(res.get("notes") or []) + side
            return txt
        return txt + "".join(f"\n（{x}）" for x in side)

    def do_search(self, plan, st, excl, unknown, count=False) -> dict:
        kb = self.kb
        # 玩家輸入的是硬性條件（打折、中文、300 元以下），沒說出口的是「要是我會感興趣的」。
        # 所以排序只有玩家明講時才照講的排；模型自己從條件推出來的價格、折扣排序不算數：登入時依契合分排，沒登入依口碑排。
        if not count:
            plan = self._sort_policy(plan, st)
        excl = set(excl) | set(self.resolve_names(plan.get("exclude") or [], [])[0]) | set(st.taste_block_ids)
        own_ex, pool = self._owned_scope(plan, st)
        excl |= own_ex
        ask_k = plan.get("k")
        pool_k = ask_k or 300
        disp_k = min(ask_k, 30) if ask_k else 30
        res = tools.search(kb, plan, pool=pool, exclude=excl, k=pool_k, auto_quality=not count)
        if not count and plan.get("sort") == "players" and res["ids"]:
            has_pl = sum(1 for a in res["ids"][:disp_k] if (kb.games[a].players or 0) > 0)
            if has_pl < min(3, len(res["ids"])):
                plan = {**plan, "sort": "reviews"}
                res = tools.search(kb, plan, pool=pool, exclude=excl, k=pool_k, auto_quality=True)
        f = plan.get("filters") or {}
        chips = R.chips(f, plan)
        if res["total"] == 0:
            zchips = [f"拿掉「{c}」" for c in chips]
            if f.get("date_min"):
                try:
                    from datetime import date as _d, timedelta as _td
                    dmin = _d.fromisoformat(str(f["date_min"]))
                    today_d = nlu.today_tw()
                    if (today_d - dmin).days < 25:
                        p30 = {**plan, "filters": {**f, "date_min": (today_d - _td(days=30)).isoformat(), "date_max": today_d.isoformat()}}
                        if tools.search(kb, p30, pool=pool, exclude=excl, k=1)["total"] > 0:
                            zchips.insert(0, "改成一個月內")
                except ValueError:
                    pass
            return {"text": self.zero_text(plan, excl, pool=pool), "cards": [], "chips": zchips, "ids": [], "ids_all": []}
        per = self._taste_rank(res, plan, st, count) if not count else None
        if count and not plan.get("sort"):
            res = tools.search(kb, {**plan, "sort": "pct"}, pool=pool, exclude=excl, k=pool_k)
        head = R.search_lead(res["total"], f, plan)
        lines = [R.line(i + 1, kb.games[a], plan.get("fields")) for i, a in enumerate(res["ids"][:disp_k])]
        side = []
        if not count and not st.owned and not plan.get("_sort_asked"):
            side.append("目前依口碑排序；登入 Steam 後，同樣的條件會依個人口味排序。")
        if plan.get("easier"):
            side.append("為了篩選出較好上手的作品，「高難度」標籤排名越靠前、或評論越常反映難度過高的遊戲，排序會越靠後。")
        if res.get("auto_pct"):
            side.append("已排除好評率低於 70% 的遊戲；若要顯示全部結果，請輸入「包含評價普通的」。")
        if own_ex:
            side.append("已排除個人遊戲庫中已擁有的遊戲；若要一併顯示，請輸入「包含已有的」。")
        txt = head + "\n" + "\n".join(lines) + self.notes(plan, unknown)
        out = {"text": "", "cards": [R.card(kb.games[a]) for a in res["ids"]], "chips": [], "ids": res["ids"], "ids_all": res["all"],
               "score": res["score"] if (plan.get("sort") or "relevance") == "relevance" and not count else None,
               "kind": "search",
               "sort": "taste" if per else (plan.get("sort") or "relevance")}
        if per:
            out["score_kind"] = "taste_pct"
        out["text"] = self._fold(st, out, txt, side)
        enrich.attach(kb, out, st, "search", plan=plan, per=per)
        if res.get("total"):
            meta = out.setdefault("meta", {})
            pool_n = len(res["all"]) if res.get("all") else int(res["total"])
            for idx, a in enumerate(res["ids"]):
                mt = meta.setdefault(a, {}).setdefault("match", {})
                mt["rank"] = idx + 1
                mt["pool"] = pool_n
        return out

    RESORT = re.compile(r"^(請|幫我|那)?(改|換)?(成|為)?[依照按用]?(.{1,8}?)(來|去)?(重新)?(排|排序|排列)(一下|吧|好了)?[。！!]?$")
    RESORT_KEYS = [(r"口味|契合|喜好|我的?喜歡", "relevance"), (r"好評率", "pct"), (r"口碑|評價|好評", "best"), (r"價格|價錢|便宜|售價", "price"),
                   (r"折扣|打折", "discount"), (r"史低", "low_gap"), (r"新|發行|上市", "newest"), (r"評論數|人氣|熱門|多人", "reviews"),
                   (r"時數|長度|時間|多長|短", "hltb")]

    def _resort(self, text: str, st) -> dict | None:
        """清單之後只說「改依價格排」「照口味排」：同一份篩選條件換排序，不在上一份 30 款裡挑。"""
        if st.last_intent not in ("search", "count") or not st.last_plan:
            return None
        m = self.RESORT.match(text.strip())
        if not m:
            return None
        key = next((k for p, k in self.RESORT_KEYS if re.search(p, m.group(4))), None)
        if key is None:
            return None
        p = {**st.last_plan, "intent": "search", "refine": True, "_rule": True}
        p.pop("_sort_asked", None)
        if key == "relevance":
            if not self._taste_ready(st):
                return {"_msg": "依口味排序需先登入 Steam，且個人遊戲庫中至少要有 3 款遊玩超過 2 小時的遊戲，因此目前先維持依口碑排序。"}
            p["sort"] = None
            say = "依你的口味重新排序同一份清單："
        else:
            p["sort"], p["_sort_asked"] = key, True
            say = f"同樣的條件，改依{R.SORT_ZH.get(key, key)}排序："
        return {**p, "_say": say}

    @staticmethod
    def _taste_ready(st) -> bool:
        from . import taste
        return taste.is_personal_ready(st.owned) and more.fuse_ok()

    def _sort_policy(self, plan: dict, st) -> dict:
        """決定清單怎麼排。明講排序（最便宜、最新、神作…）→ 照講的；否則登入依契合分（sort=relevance 交給 _taste_rank），沒登入依口碑。
        追加條件時，上一輪明講過的排序沿用。"""
        text = st.text_now
        f = plan.get("filters") or {}
        asked = bool(SORT_ASK.search(text)) or (re.search(r"便宜", text) and not f.get("price_max"))
        last = st.last_plan or {}
        # 追加條件（上一輪的條件都還在）時，上一輪明講的排序沿用
        lf, lt = set((last.get("filters") or {}).keys()), set((last.get("tags_all") or []) + (last.get("tags_any") or []))
        carried = st.last_intent in ("search", "count") and lf <= set(f.keys()) and lt <= set((plan.get("tags_all") or []) + (plan.get("tags_any") or []))
        if not asked and st.sort_asked and plan.get("sort") == st.sort_asked and (plan.get("refine") or carried):
            asked = True
        recent_hot = bool(
            (f.get("date_min") or f.get("year_min", 0) >= nlu.today_tw().year)
            and re.search(r"熱門|人氣", text)
            and not re.search(r"評論最多|評論數", text)
        )
        if recent_hot and plan.get("sort") in (None, "relevance", "reviews", "best", "newest"):
            st.sort_asked = "players"
            return {**plan, "sort": "players", "_sort_asked": True}
        if asked and plan.get("sort") not in (None, "relevance"):
            if plan.get("sort") == "reviews" and (f.get("date_min") or f.get("year_min", 0) >= nlu.today_tw().year) and re.search(r"熱門|人氣|多人", text) and not re.search(r"評論最多|評論數", text):
                plan = {**plan, "sort": "players"}
            st.sort_asked = plan["sort"]
            return {**plan, "_sort_asked": True}
        st.sort_asked = None
        if self._taste_ready(st):
            return {**plan, "sort": "relevance", "_taste_sort": True}
        # 沒登入：有類型、標籤條件時依相關度（相關度裡已含口碑），只有硬性條件時依口碑
        has_tags = plan.get("tags_all") or plan.get("tags_any")
        return {**plan, "sort": None if has_tags else "best"}

    def _taste_rank(self, res: dict, plan: dict, st, count: bool) -> dict | None:
        """登入玩家的清單：篩選後的整批候選全部依契合分（依玩家玩過的遊戲，估計會深玩這款的機率）排序。
        條件（價格、中文、標籤、評論面向）只決定誰入選，不參與排序；契合分落在這批後 30% 的，候選夠多時直接不列，避免推玩家沒興趣的。
        回傳每款的契合細項與最像的已玩遊戲；沒登入、遊戲庫太少或玩家明講其他排序時回 None，維持原排序。"""
        if count or not plan.get("_taste_sort") or len(res.get("all") or []) < 2 or not self._taste_ready(st):
            return None
        from . import fuse
        cand = res["all"]
        if plan.get("easier"):
            cand = [a for a in cand if tools.hardness(self.kb.games[a]) < 0.7] or cand
        try:
            all_ps = fuse.fused_scores(st.owned)
        except Exception:  # noqa: BLE001
            return None
        if not all_ps:
            return None
        import bisect
        others = sorted(v for a, v in all_ps.items() if a not in st.owned)
        total_unowned = max(len(others), 1)
        tv = sorted(all_ps.get(a, 0.0) for a in cand)
        L = max(len(cand) - 1, 1)
        rel_map = res.get("rel") or {}
        pool_pct, fit_u, parts = {}, {}, {}
        for a in cand:
            s_a = all_ps.get(a, 0.0)
            tp = bisect.bisect_left(tv, s_a) / L if a in all_ps else 0.0
            pool_pct[a] = tp + 1e-6 * rel_map.get(a, 0.0)
            if a in all_ps:
                above = len(others) - bisect.bisect_right(others, s_a)
                u = more.fit_score_from_top_pct(above / total_unowned)
            else:
                u = 0.0
            fit_u[a] = u
            parts[a] = {"taste": round(u, 3)}
        order = sorted(cand, key=lambda a: (-all_ps.get(a, 0.0), -rel_map.get(a, 0.0)))
        k = len(res["ids"])
        keep = [a for a in order if pool_pct[a] >= 0.3]
        if len(keep) >= k:
            order = keep
        res["ids"], res["all"] = order[:k], order
        res["score"] = {a: float(fit_u[a] + 1e-7 * rel_map.get(a, 0.0)) for a in res["ids"]}
        res["taste_cut"] = len(cand) - len(order)
        per = {}
        for i, a in enumerate(res["ids"]):
            per[a] = {"parts": parts[a]}
            if i < 10:
                try:
                    ex = fuse.explain(st.owned, a) or {}
                except Exception:  # noqa: BLE001
                    ex = {}
                sim = [x["appid"] for x in ex.get("similar_owned") or [] if x["appid"] in self.kb.games]
                if sim:
                    per[a]["basis"] = sim[:2]
        return per

    def do_similar(self, anchors, plan, st, excl, unknown) -> dict:
        kb = self.kb
        own_ex, pool = self._owned_scope(plan, st)
        personal = None          # 相似推薦純依相似度排，不參考玩家口味：同一句在不同帳號下結果一樣
        ask_k = plan.get("k")
        disp_k = ask_k or 30
        res = tools.similar(kb, anchors, plan, k=ask_k or 300, exclude=set(excl) | own_ex | set(st.taste_block_ids), personal=personal)
        chips = R.chips(plan.get("filters") or {}, plan)
        an = "、".join(R.name(kb.games[a]) for a in anchors)
        if not res["ids"]:
            return {"text": f"找不到和{an}相似、又符合條件的遊戲。" + self.zero_text(plan, set(excl) | own_ex, anchors=anchors), "cards": [], "chips": [f"拿掉「{c}」" for c in chips], "ids": [], "ids_all": []}
        lines = []
        for i, b in enumerate(res["ids"][:disp_k]):
            g = kb.games[b]
            w = res["why"][b]
            why = []
            lf = w.get("lift")
            if lf and lf[0] >= 1.5:
                why.append(f"玩過{R.name(kb.games[lf[2]])}的玩家，在這款遊戲上的平均遊玩時數為 {lf[1]:g} 小時，是一般玩家的 {lf[0]:.1f} 倍")
            elif w["coplay"] > 0.15:
                why.append("許多深度遊玩這款遊戲的玩家，也同時深度遊玩" + an)
            ct = tools.common_tags(kb, anchors[0], b)
            if ct:
                why.append("同樣是" + "、".join(R.tz(t) for t in ct))
            lines.append(R.line(i + 1, g, plan.get("fields")) + (f"\n   　{'；'.join(why)}" if why else ""))
        side = ["相似度依玩法標籤、遊戲說明，以及同時深度遊玩兩款遊戲的玩家數量計算。"
                + ("當指定多款基準遊戲時，系統會先分別計算相似度再取平均，並對同時符合多款基準特性的遊戲額外加分。" if len(anchors) > 1 else "")
                + ("為了篩選出較好上手的作品，「高難度」標籤排名越靠前、或評論越常反映難度過高的遊戲，排序會越靠後。" if plan.get("easier") else "")]
        if own_ex:
            side.append("已排除個人遊戲庫中已擁有的遊戲；若要一併顯示，請輸入「包含已有的」。")
        anchor_tags = {t for a in anchors if a in kb.games for t in kb.games[a].tags}
        extra_plan = {
            "tags_all": plan.get("tags_all") or [],
            "tags_none": plan.get("tags_none") or [],
            "tags_any": [t for t in (plan.get("tags_any") or []) if t not in anchor_tags],
            "easier": plan.get("easier"),
        }
        anchor_names = [f"《{R.name(kb.games[a])}》" for a in anchors if a in kb.games]
        sim_src = f"與{'、'.join(anchor_names)}相似" if anchor_names else f"與《{an}》相似"
        title = R.search_lead(res["total"], plan.get("filters") or {}, extra_plan, extra=[sim_src])
        txt = title + "\n" + "\n".join(lines) + self.notes(plan, unknown)
        sim_score = res["score"] if (plan.get("sort") or "relevance") == "relevance" else None
        out = {"text": "", "cards": [R.card(kb.games[b]) for b in res["ids"]], "chips": [], "ids": res["ids"], "ids_all": res["ids"],
               "kind": "similar", "anchors": list(anchors),
               "score": sim_score, **({"score_kind": "taste_pct"} if sim_score else {})}
        out["text"] = self._fold(st, out, txt, side)
        enrich.attach(kb, out, st, "similar", per=res.get("meta"), plan=plan)
        return out

    def do_combo(self, plan, text, st=None) -> dict:
        """預算內各挑一款：每個類型各列 3 款，價格加總不超過預算。"""
        kb = self.kb
        f = dict(plan.get("filters") or {})
        budget = f.pop("price_max", None)
        tags = (plan.get("tags_any") or [])[:3]
        n = len(tags)
        cap = budget / n * 1.4 if budget else None   # 每款大約分到的預算，允許一款稍貴
        lines, ids = [], []
        for t in tags:
            ff = {**f, **({"price_max": cap} if cap else {})}
            r = tools.search(kb, {"filters": ff, "tags_all": [t], "sort": "best"}, k=3, exclude=set(st.owned) if st is not None and st.owned else ())
            pick = [a for a in r["ids"] if a not in ids]
            ids += pick
            lines.append(f"**{R.tz(t)}**：" + "、".join(f"{R.name(kb.games[a])}（{R.price_s(kb.games[a]).replace('現價 ', '')}）" for a in pick))
        head = R.search_lead(len(ids), plan.get("filters") or {}, {**plan, "tags_any": tags})
        return {"text": head + NL + NL.join(lines), "cards": [R.card(kb.games[a]) for a in ids], "ids": ids, "ids_all": ids}

    def do_list_q(self, plan, st) -> dict:
        kb = self.kb
        pool = [a for a in st.last_ids if a in kb.games]
        if not pool:
            return {"text": "目前沒有上一輪的推薦清單，請先輸入想找的遊戲條件。", "cards": []}
        ref = plan.get("ref")
        if isinstance(ref, list) and ref:
            ids = [pool[i - 1] for i in ref if isinstance(i, int) and 0 < i <= len(pool)]
            fields = plan.get("fields") or ["price", "low", "reviews", "hltb", "langs", "deck", "coop"]
            lines = [self.fact_block(kb.games[a], fields) for a in ids]
            return {"text": "\n\n".join(lines), "cards": [R.card(kb.games[a]) for a in ids], "ids": ids}
        sub = {"filters": plan.get("filters") or {}, "tags_all": plan.get("tags_all"), "tags_any": plan.get("tags_any"),
               "tags_none": plan.get("tags_none"), "sort": plan.get("sort")}
        shown = pool[:30]
        res = tools.search(kb, sub, pool=shown, k=plan.get("k") or len(shown), auto_quality=False)
        if not res["ids"]:
            return {"text": "上一份清單裡沒有符合的遊戲。", "cards": []}
        lines = [R.line(i + 1, kb.games[a], plan.get("fields")) for i, a in enumerate(res["ids"])]
        head = R.search_lead(res["total"], sub.get("filters") or {}, sub, extra=[f"上一份清單（前 {len(shown)} 款）"])
        return {"text": head + "\n" + "\n".join(lines), "cards": [R.card(kb.games[a]) for a in res["ids"]], "ids": res["ids"]}

    def fact_block(self, g, fields, compact_hours: bool = False, compact_compare: bool = False) -> str:
        from . import engage
        rows = [f"**{R.name(g)}**"]
        own = getattr(self, "_owned", None) or {}
        est = None
        if any(f in ("fit_row", "pred_row", "over_row", "risk_row") for f in fields):
            est = engage.estimate(self.kb, own, g.appid)
        for f in fields:
            if f == "sales":
                rows.append(self.sales_text(g))
            elif f == "sysreq":
                rows.append(self.req_text(g))
            elif f == "aspects":
                if compact_compare:
                    dg = self.digest_raw(g.appid)
                    if dg and dg.get("verdict"):
                        rows.append("口碑重點：" + str(dg["verdict"]).strip())
                    else:
                        neg = [R.ASPECT.get(k, k) for k, (m, p, n) in sorted(g.aspects.items(), key=lambda x: -x[1][2])[:2] if n >= 2]
                        pos = [R.ASPECT.get(k, k) for k, (m, p, n) in sorted(g.aspects.items(), key=lambda x: -x[1][1])[:2] if p >= 3]
                        seg = []
                        if pos:
                            seg.append("常見稱讚：" + "、".join(pos))
                        if neg:
                            seg.append("常見抱怨：" + "、".join(neg))
                        if seg:
                            rows.append("口碑重點：" + "；".join(seg))
                else:
                    a = self.aspect_text(g)
                    if "reviews" in fields and a.startswith(R.reviews_s(g)):
                        a = a[len(R.reviews_s(g)):].lstrip("；")
                    rows.append(a)
            elif f == "recent":
                if g.recent_pct is not None and g.recent_total:
                    d = (g.recent_pct - g.pct) if g.pct is not None else None
                    rows.append(f"近 30 天好評 {g.recent_pct:g}%（{g.recent_total:,} 篇）"
                                + (f"，整體 {g.pct:g}%，近期{'高' if d > 0 else '低'} {abs(d):.1f} 個百分點" if d is not None and abs(d) >= 0.5
                                   else f"，與整體 {g.pct:g}% 相近" if d is not None else ""))
                else:
                    rows.append("沒有近 30 天的評價統計")
            elif f == "news":
                rows.append(self.news_text(g))
            elif f == "desc":
                rows.append(g.desc[:160])
            elif f == "dlc":
                d = [x for x in self.kb.games.values() if x.parent == g.appid and x.type == "dlc"]
                rows.append(f"收錄的 DLC {len(d)} 款" + ("：" + "、".join(R.name(x) for x in d[:5]) if d else ""))
            elif f == "hltb":
                if compact_compare:
                    h, src = tools.hours(g)
                    if h:
                        s = f"通關時數：主線約 {h:g} 小時" if src and src.startswith("IGDB") else f"通關時數：多數玩家約 {h:g} 小時"
                        if src and src.startswith("IGDB") and g.hltb_full and g.hltb_full <= 1000:
                            s += f"（全收集約 {g.hltb_full:g} 小時）"
                        rows.append(s)
                else:
                    rows.append(self.hours_text(g, include_personal=not compact_hours))
            elif f == "fit_row":
                if est and est.get("fit"):
                    ft = est["fit"]
                    sim = "、".join(f"《{x['name'].strip('《》')}》" for x in ft.get("similar", [])[:2])
                    rows.append(f"口味契合度：{more.fit_tier(ft['rank'])}（未擁有的 {ft['total']:,} 款裡排第 {ft['rank']:,} 名）" + (f"；最接近{sim}" if sim else ""))
                elif est and est.get("reason") == "owned":
                    rows.append(f"口味契合度：個人遊戲庫已擁有（已遊玩 {est['owned_hours']:g} 小時）")
            elif f == "pred_row":
                if est and est.get("pred"):
                    p = est["pred"]
                    if p["med"] < 1:
                        s = "個人預估時數：可能不到 1 小時"
                    elif p.get("hi"):
                        lo = "1 小時內" if p["lo"] < 1 else engage._h(p["lo"])
                        s = f"個人預估時數：約 {engage._h(p['med'])}（多數相近玩家落在 {lo}至 {engage._h(p['hi'])}）"
                    else:
                        s = f"個人預估時數：約 {engage._h(p['med'])}（通常至少 {engage._h(p['lo'])}）"
                    if est.get("typical"):
                        s += f"；同款玩家一般約 {engage._h(est['typical'])}"
                    rows.append(s)
            elif f == "over_row":
                if est and est.get("over"):
                    o = est["over"]
                    rows.append(f"超過主線機率：約 {o['p']}%（主線門檻 {engage._h(o['t'])}）")
            elif f == "risk_row":
                if est and est.get("risk"):
                    rk = est["risk"]
                    if rk["level"] in ("high", "low"):
                        rows.append(f"入坑風險：{rk['label']}（相近玩家兩週內未滿 1 小時約 {rk['bounce']}%，達一般時數約 {rk['hook']}%）")
                    else:
                        rows.append("入坑風險：中等（群體表現接近一般水準，未達兩端警示門檻）")
            elif f == "engage":
                rows += engage.lines(engage.estimate(self.kb, own, g.appid))
            elif f == "timing":
                rows.append(more.timing_text(self.kb, g))
            elif f == "hw":
                rows.append(more.hw_text(g, getattr(self, "_text", "")))
            elif f in R.FIELD_FN:
                s = R.FIELD_FN[f](g)
                if s:
                    rows.append(s)
        return "\n- ".join([rows[0]] + [r for r in rows[1:] if r])

    def _pasted_turn(self, text, st, pr) -> dict | None:
        """貼清單的三種問法：剛買的那款會玩多久、各款時數算多還是少、依清單推薦。其他問法回 None，照一般流程。"""
        from . import paste
        kb = self.kb
        head = ""
        if pr:
            timed = sum(1 for v in pr["owned"].values() if v["hours"] is not None)
            head = f"已從貼上的清單讀取 {len(pr['owned'])} 款遊戲" + (f"（其中 {timed} 款包含遊玩時數）" if timed < len(pr["owned"]) else "")
            if pr["unknown"]:
                head += "；以下名稱無法辨識，未計入清單：" + "、".join(pr["unknown"][:5])
            head += "。這份清單在本次對話中皆有效。" + NL + NL
        if pr and pr.get("target"):
            body = paste.target_text(kb, st.owned, pr["target"], pr.get("target_hours"), text)
            if body:
                g = kb.games[pr["target"]]
                return {"text": head + body, "cards": [R.card(g)], "ids": [g.appid]}
        if paste.PCT_Q.search(text) and not paste.REC_Q.search(text) and (pr or re.search(r"我的|我對|我在|我玩", text)):
            body = paste.percentile_text(kb, st.owned)
            if body:
                return {"text": head + body, "cards": [], "ids": []}
        if paste.REC_Q.search(text) and (pr or re.search(r"我的|根據我|依我|依照我", text))                 and not [h for h in self.linker.scan(text) if h["appid"] not in st.pasted]:
            km = paste.REC_K.search(text)
            plan = {"intent": "library", "lib": "recommend", "_rule": True, "filters": nlu.quick_filters(text),
                    "tags_all": [], "tags_any": [], "tags_none": nlu.neg_tags(text), "k": int(km.group(1)) if km else 10}
            res = self.do_library(dict(plan), st, [])
            res["text"] = head + res.get("text", "")
            res["_plan"] = plan
            return res
        return None

    def do_library(self, plan, st, gids) -> dict:
        return more.do_library(self.kb, plan, st, gids)

    async def do_facts(self, gids, plan, text, intent, unknown, st=None) -> dict:
        from . import engage
        kb = self.kb
        fields = list(plan.get("fields") or ["price", "low", "reviews", "hltb", "langs", "deck", "coop"])
        if intent == "news" and "news" not in fields:
            fields = ["news"] + fields
        if intent == "advice" and not REVIEW_Q.search(text):
            # 建議題的資料區只放這句話問到的東西：沒問評論就不放評論統計（計畫模型常沿用上一輪的欄位）
            fields = [f for f in fields if f not in ("aspects", "reviews", "recent")] or ["engage"]
        is_single_eval = len(gids) == 1 and (intent == "advice" or bool(ENGAGE_Q.search(text)))
        if is_single_eval and "engage" not in fields:
            fields = ["engage"] + [f for f in fields if f != "hltb"]
        if re.search(r"近期(評價|口碑|評論)|最近(的)?(評價|口碑|評論)|近\s*30\s*天|評價.{0,6}(變好|變差|回升|好轉)|(變好|好轉|回升)了?(嗎|沒)", text) and "recent" not in fields:
            fields = [f for f in fields if f != "reviews"] + ["reviews", "recent"]
        # 「往日之憶 DLC」這類別名查不到，但這款有 DLC：直接說明以它的 DLC 回答，不反問玩家
        if unknown and gids and re.search(r"DLC|資料片|擴充", text, re.I):
            dl = [x for x in kb.games.values() if x.parent == gids[0] and x.type == "dlc"]
            if dl:
                dl.sort(key=lambda x: -(x.reviews or 0))
                self._dlc_note = f"資料庫中找不到《{unknown[0]}》，以下改以評論數量最多的相關 DLC《{R.name(dl[0]).strip('《》')}》進行說明。"
                unknown = unknown[1:]
        self._text = text
        self._owned = (st.owned if st is not None else None) or {}
        extra: dict = {}
        structured = bool(st is not None and st.structured)
        if "engage" in fields or (structured and is_single_eval):
            est = [e for e in (engage.estimate(kb, self._owned, a) for a in gids[:1]) if e]
            if est:
                extra["engage"] = est
            if structured:     # 8010 有投入預估面板，資料區不再重複列文字
                fields = [f for f in fields if f != "engage"]
        if structured and len(gids[:6]) == 1 and (REVIEW_Q.search(text) or "aspects" in fields or is_single_eval):
            # 單款評估或問評論：資料區改放遊戲頁同一份「玩家口碑整理」，不放重複的分類計數
            dg = self.digest_raw(gids[0])
            if dg:
                extra["digest"] = [{"appid": gids[0], **dg}]
                fields = [f for f in fields if f != "aspects"]
        is_compare = len(gids[:6]) >= 2
        if structured and not is_compare and len(gids[:6]) == 1 and ("sales" in fields or "low" in fields or PRICE_Q.search(text)):
            g0 = kb.games[gids[0]]
            es = kb.sales.get(g0.appid, [])
            now_ts = time.time()
            pts = [e for e in es if e[0] >= now_ts - 730 * 86400][-40:] or es[-40:]
            if len(pts) >= 2 and g0.low is not None:
                rec_12m = [e for e in es if e[3] > 0 and e[0] >= now_ts - 365 * 86400]
                disp_title = R.clean(g0.name_zh) if (g0.name_zh and not R.has_simp(g0.name_zh)) else R.clean(g0.name_en)
                extra["chart"] = [{
                    "appid": g0.appid,
                    "kind": "price",
                    "evidence_id": "",
                    "title": f"{disp_title} 價格與折扣紀錄",
                    "unit": "TWD",
                    "points": [
                        {"date": time.strftime("%Y-%m-%d", time.localtime(e[0])), "value": round(e[1]), "cut": int(e[3])}
                        for e in pts
                    ],
                    "low": {
                        "date": time.strftime("%Y-%m-%d", time.localtime(g0.low_at)) if g0.low_at else "",
                        "value": round(g0.low),
                    },
                    "sales_12m": len(rec_12m),
                }]
                fields = [f for f in fields if f not in ("sales", "low")]
        if structured and not is_compare:
            # 單款卡片（SingleGameBanner）已呈現現價、好評率、標籤與主線時數；資料區僅保留未出現在卡片的補充項目
            banner_dup = {"price", "reviews", "tags"}
            if "engage" in extra:
                banner_dup.add("hltb")
            fields = [f for f in fields if f not in banner_dup]
        if is_compare:
            # 比較表不放商店英文簡介，避免落入「其他」列
            fields = [f for f in fields if f != "desc"]
        if is_compare and self._owned:
            # 多款比較且已登入：只保留玩家易讀的口味契合度與個人預估時數，避免塞滿「超過主線機率」與報表細數
            extra_rows = ["fit_row", "pred_row"]
            fields = [f for f in extra_rows if f not in fields] + [f for f in fields if f not in extra_rows]
        blocks = [self.fact_block(kb.games[a], fields, compact_hours=is_compare and bool(self._owned), compact_compare=is_compare) for a in gids[:6]]
        if st is not None and st.owned and "engage" not in extra and not is_compare:
            for i, a in enumerate(gids[:6]):
                if a in st.owned:
                    blocks[i] += f"\n- 個人遊戲庫已擁有此款遊戲（已遊玩 {st.owned[a]['hours']:g} 小時）"
        blocks = [b for b in blocks if "\n" in b]     # 只剩遊戲名稱的區塊（卡片上已經有）不送
        cards = [R.card(kb.games[a]) for a in gids[:6]]
        out: dict = {"text": "\n\n".join(blocks) + self.notes(plan, unknown), "cards": cards, "ids": gids, **extra}
        if is_compare and st is not None:
            # 多款比較卡片補齊契合分數、投入程度與風險標記，避免比較卡變成空白卡
            per: dict = {}
            scores: dict = {}
            hrs_map: dict = {}
            for a in gids[:6]:
                e = engage.estimate(kb, self._owned, a)
                if e:
                    if e.get("pred") and e["pred"].get("med") is not None:
                        hrs_map[a] = e["pred"]["med"]
                    if e.get("fit"):
                        ft = e["fit"]
                        scores[a] = round(more.fit_score_from_top_pct((ft["rank"] - 1) / max(ft["total"], 1)), 6)
                        per[a] = {"basis": [x["appid"] for x in e["fit"].get("similar", [])[:2]],
                                  "tags": [t for t in kb.games[a].tags[:8] if t not in more.GENERIC][:3]}
                    if e.get("risk") and e["risk"]["level"] in ("high", "low"):
                        per.setdefault(a, {})["note"] = (
                            f"{e['risk']['label']}：相近玩家兩週內未滿 1 小時約 {e['risk']['bounce']}%（群體統計，非個人預測）。"
                        )
            if scores:
                out["score"] = scores
                out["score_kind"] = "taste_pct"
            enrich.attach(kb, out, st, "taste" if self._owned else None, per=per, plan=plan, hours=hrs_map or None)
        qual = bool(st is not None and getattr(self, "_qual", False))
        write = intent in ("advice", "compare") or qual
        if write and st is not None and st.defer:
            # 漸進顯示：資料卡先送出，建議文字由 supplement() 接著寫
            out["_pending"] = {"kind": "advice", "gids": gids[:6], "plan": plan}
            return out
        if write:
            t1 = time.time()
            try:
                txt = await self.write_advice(gids[:6], text, plan, st)
                out["text"] = txt
                out["_write_ms"] = round((time.time() - t1) * 1000)
                return out
            except Exception:
                pass
        return out

    TRAIT_CONCERNS = {"手殘、反應不快": ["difficulty"], "只有零碎時間、很少連續玩很久": ["session"],
                      "沒玩過類魂": ["newbie", "difficulty"], "怕恐怖": ["horror"],
                      "不喜歡射擊": ["controls"], "偏好劇情": ["story"], "想輕鬆、不想有壓力": ["stress"], "容易 3D 暈": ["controls"]}

    def _concerns(self, text: str, st) -> dict:
        """這一輪的顧慮：句子裡問到的＋玩家自述帶出的；只問「那這款呢」時沿用上一輪的顧慮。"""
        det = evidence.detect(text)
        cs = list(det["concerns"])
        if not cs and st is not None and st.concerns and re.search(r"那|這款|這個|它|另一款|呢", text):
            cs = list(st.concerns)
        for t in (st.traits if st is not None else []):
            cs += self.TRAIT_CONCERNS.get(t, [])
        det["concerns"] = list(dict.fromkeys(cs))[:5]
        if st is not None and det["concerns"]:
            st.concerns = det["concerns"]
        return det

    GENERIC = re.compile(r"^(bug|bugs|lag|fps|dlc|boss|pvp|pve|mod|mods|it|rpg|mmo|ok|go|cs|ai|npc|ui|hd|vr|3d|2d|deck|steam|wiki|demo|beta|online|game|games|play)$", re.I)

    def _generic_hit(self, h: dict, text: str, st) -> bool:
        """名稱連結誤抓：句子裡的常用字（「效能跟 Bug」「DLC」）剛好是某款遊戲的名稱。加了《》就照樣當遊戲名稱。"""
        al = str(h.get("alias") or "")
        if not al or f"《{al}" in text or f"「{al}" in text:
            return False
        if self.GENERIC.match(al.strip()):
            return True
        # 短的英文單字、句子又用「它／這款」指剛剛談的遊戲：多半是在講那款的某個面向
        return al.isascii() and " " not in al.strip() and len(al.strip()) <= 5 and bool(st.focus) and bool(PRONOUN.search(text))

    @staticmethod
    def _apply_traits(plan: dict, traits: list) -> None:
        """玩家自述的條件套到找遊戲：手殘、想輕鬆、沒玩過魂 → 偏簡單；怕恐怖 → 排除恐怖標籤；需要中文 → 繁中。"""
        if any(t in traits for t in ("手殘、反應不快", "想輕鬆、不想有壓力", "沒玩過類魂")):
            plan["easier"] = True
        if "怕恐怖" in traits:
            plan["tags_none"] = list(dict.fromkeys((plan.get("tags_none") or []) + ["Horror", "Psychological Horror", "Survival Horror", "Jump Scare"]))
        if "容易 3D 暈" in traits:            # 3D 暈多半是第一人稱與快速轉鏡頭
            plan["tags_none"] = list(dict.fromkeys((plan.get("tags_none") or []) + ["FPS", "First-Person", "VR"]))
        if "英文不好、需要中文" in traits:
            plan.setdefault("filters", {}).setdefault("zh", True)

    def _control(self, text: str, st) -> dict | None:
        """「回到上一步」「只拿掉 Deck 認證」：直接改上一輪的條件重跑，不交給模型猜。
        回傳計畫（附 _say 說明改了什麼）；做不到時回 {"_msg": 說明}；不是這類句子回 None。"""
        lp = st.last_plan
        undo = UNDO.search(text) and len(text) <= 40
        if not lp or lp.get("intent") not in ("search", "similar", "count"):
            return {"_msg": "目前無法返回上一步，需先建立一份依條件篩選的遊戲清單。"} if undo else None
        if undo:
            if not st.plan_stack:
                return {"_msg": "這已經是本次對話的第一份清單，沒有更早的篩選條件可返回。"}
            prev, _ = st.plan_stack.pop()
            return {**prev, "_undo": True, "_say": "已返回上一步："}
        m = DROP.search(text)
        if not m or re.search(r"(拿掉|去掉|取消|移除|刪掉)(這|那|第)", text):
            return None
        seg = m.group(2)
        p = json.loads(json.dumps(lp))
        f = p.setdefault("filters", {})
        gone = []
        for rx, keys in DROP_KEYS:
            if re.search(rx, seg, re.I):
                hit = [k for k in keys if k in f]
                if hit:
                    gone += R.chips({k: f[k] for k in hit}, {})
                    for k in hit:
                        f.pop(k)
        # 「像素風那個限制拿掉」：放回之前排除的標籤
        back = [t for t in nlu.neg_tags("不要" + seg) if t in (p.get("tags_none") or [])]
        if back and (re.search(r"限制|條件|也可以|沒關係|放寬", text) or not gone):
            p["tags_none"] = [t for t in p["tags_none"] if t not in back]
            gone += ["排除" + R.tz(t) for t in back]
        for key in ("tags_all", "tags_any"):        # 「拿掉「獨立」」：拿掉必須有的標籤
            drop = [t for t in p.get(key) or [] if R.tz(t) in seg or t.lower() in seg.lower()]
            if drop:
                p[key] = [t for t in p[key] if t not in drop]
                gone += [R.tz(t) for t in drop]
        if not gone:
            return None
        if p.get("easier") and re.search(r"難度|簡單", seg):
            p.pop("easier")
        p.pop("refine", None)
        return {**p, "_rule": True, "_say": f"已移除「{'、'.join(dict.fromkeys(gone))}」，其餘條件維持不變："}

    def _taste_extra(self, tr: dict, text: str, st) -> None:
        """編輯口味的同一句話裡還有條件（「第 2 款不要推，剩下的只留 500 元以下」「重設口味，找有打折、繁中的」）：一起套用。"""
        f = nlu.quick_filters(text)
        if f:
            tr["filters"] = {**(tr.get("filters") or {}), **f}
        neg = nlu.neg_tags(text)
        if neg:
            tr["tags_none"] = list(dict.fromkeys((tr.get("tags_none") or []) + neg))
            if re.search(r"以後|之後|再推|不要再|別再", text):       # 「不要再推類魂」：之後的推薦都擋掉
                for t in neg:
                    st.taste_tag_block.setdefault(t, R.tz(t))
        pos = []
        for m in re.finditer(r"(多推|多一點|多來點|改推|換成|想要|想玩|要)([^，。；]{0,16})", text):
            if text[max(0, m.start() - 1):m.start()] in ("不", "別", "沒") or text[max(0, m.start() - 2):m.start()] == "不想":
                continue
            pos += [t for rx, ts in POS_STYLE if re.search(rx, m.group(2), re.I) for t in ts]
        if pos:
            tr["tags_any"] = list(dict.fromkeys(pos))
            st.taste_pos = tr["tags_any"]

    def _list_pick(self, plan, st, det, n: int = 3) -> list:
        """「這幾款裡哪款對新手友善／比較耐玩／比較少抱怨連線」：指名第幾款就用那幾款；否則依顧慮在清單前 15 款裡挑 n 款。
        挑的順序跟清單一致，回覆也會說明是從清單前幾款挑的。"""
        kb = self.kb
        pool = [a for a in st.last_ids if a in kb.games and not kb.games[a].coming_soon]
        if not pool:
            return []
        ref = plan.get("ref")
        if isinstance(ref, list) and ref:
            return [pool[i - 1] for i in ref if isinstance(i, int) and 0 < i <= len(pool)][:4]
        ords = nlu._ords(text) if (text := st.text_now) and re.search(r"第\s*(?:\d{1,2}|[二三]?十[一二三四五六七八九]?|[一二兩三四五六七八九])\s*[款個]", text) else []
        if ords:
            return [pool[i - 1] for i in ords if 0 < i <= len(pool)][:4]
        cs = det["concerns"]
        if "taste" in cs and st.owned and more.fuse_ok():
            from . import fuse
            cand = pool[:30]
            sc = fuse.fused_scores(st.owned, cand)
            if sc:
                return sorted(cand, key=lambda a: -(sc.get(a) or 0))[:n]
        if not cs:
            return pool[:n]
        pool = pool[:15]

        def bad(a):    # 越小越符合玩家的顧慮
            g = kb.games[a]
            v = 0.0
            for c in cs:
                if c in ("difficulty", "newbie", "stress"):
                    v += tools.hardness(g)
                elif c == "horror":
                    v += 1.0 if any(t in g.tags[:10] for t in evidence.CONCERNS["horror"]["tags"]) else 0.0
                elif c == "content":
                    v -= min((g.pt_med or 0) / 60, 1.0)
                else:
                    asp = evidence.CONCERNS.get(c, {}).get("aspect")
                    m, p, n = g.aspects.get(asp, (0, 0, 0)) if asp else (0, 0, 0)
                    v += n / m if m >= 5 else 0.3
            return v - 0.002 * (g.pct or 0)
        best = set(sorted(pool, key=bad)[:n])
        return [a for a in pool if a in best]

    # ---------- 漸進顯示的第二段：LLM 補充 ----------
    # 折扣寫法：資料裡的 -N% 是「減掉 N%」，模型常誤寫成「N 折」
    @staticmethod
    def _no_gap(msgs: list) -> list:
        """送給模型的資料不帶「現價比史低高 N%」，模型照抄會寫得很繞；畫面上的資料表不受影響。"""
        c = re.sub(r"，現價高出 \d+%", "", msgs[-1]["content"])
        msgs[-1]["content"] = re.sub(r"現價比史低 (NT\$[\d,]+) 高 \d+%", r"史低 ", c)
        return msgs

    DISCOUNT_RULE = (
        "折扣寫法（務必遵守）：資料裡的「-75%」代表從原價減掉 75%，只能寫成「-75%」或「降價 75%」；"
        "一律不要用「幾折」的說法（不寫「75 折」「九折」「打 75 折」）。"
        "比較現價與史低時，直接寫兩個價格（例如「現價 NT$408，史低 NT$102」），不要自己換算高低百分比或倍數。"
    )
    INSIGHT_SYS = (
        "你是懂 Steam 遊戲的朋友，正在幫玩家看這批推薦卡片、寫出真正針對他個人與這個問題的「AI 解讀」。\n"
        "寫作原則（最重要，請擺脫任何制式報表感）：\n"
        "- 上方卡片與每張小卡的標題列已經顯示了現價、好評率與個人預估時數，內文**不要**逐款重念這些數字，只在有實際比較意義時才自然帶到（例如「現在剛好是史低 NT$67」「這批裡唯一沒支援繁中的」「玩過一代的人在續作平均會投入 62.9 小時」）。\n"
        "- **不要**每款都套用同一組固定條列標籤（例如每款都寫「玩法節奏：」「玩家口碑：」「門檻與對照：」），也不要每款都用「它……」「好評 X%，稱讚……抱怨……」開頭。請依每款遊戲最關鍵的差異，用 2 到 4 句自然、有說服力的白話寫出：這款玩起來到底是什麼感覺、和玩家問的基準遊戲／條件差在哪、多數玩家實際抱怨的玩法或效能痛點是什麼（略過少數離題的廠商、股權或付費爭議），以及對照你平時愛玩的遊戲線有什麼落差或共鳴。需要對照兩三個重點時，可自然穿插 1 到 2 條簡短條列，不必每款都硬湊三條。\n"
        "- 有「玩家遊戲庫」時，用白話講清楚玩家平時常玩的類型與這批動作／類型之間的關係（只依資料標註的類型標籤對照，嚴禁猜測已玩遊戲的類型），不要每款都機械式複誦「第 N 名／共 45,443 款，約 60% 落在 X 到 Y 小時」。\n"
        "受控 Markdown 卡片格式（前端會把每段拆成遊戲小卡，請維持標題標記）：\n"
        "- 總長大約 450 到 800 字，各區塊之間以空行（\\n\\n）分隔：\n"
        "  1. 開場總覽（1 到 2 句純文字段落，不加標題）：直接回答玩家這一問最在意的重點（誰最貼近、價格或史低分布、或與他遊戲庫的整體落差）。\n"
        "  2. 逐款解讀（3 到 6 款，涵蓋前 6 款或清單全部；每款各自一個區塊）：\n"
        "     - 第一行固定寫成：### [appid:<資料中的 appid>] <遊戲名稱>｜<4 到 8 字短標籤>\n"
        "       （appid 必須完全照資料裡的 appid 填寫；短標籤點出這款的關鍵定位，例如「續作直上」「史低入門」「少女悲劇」「道龐克格擋」，不要加引號或句號）\n"
        "     - 底下直接用自然流暢的短段（或 1 句核心說明＋1 到 2 條無制式標籤的具體重點）寫完這款的判斷。\n"
        "  3. 結尾挑選建議（可選標題「### 依體驗快速挑選」）：用 2 到 4 條「- **情境**：看《遊戲名》……」幫玩家快速分流，但不替玩家做購買決定。\n"
        "- 除標題「### [appid:...] 名稱｜標籤」外，正文不可使用表格、連結、程式碼或直槓「｜」。\n"
        "文風與紅線：\n"
        "- 每句都是完整陳述句，主語、動詞與對象清楚，講完就收，不寫開場白或空話。\n"
        "- 禁止英式中文（「讓玩家進行…」「對於…」「作為…」「在…方面」「不僅…更…」）、禁止自問自答、禁止替中文名詞加英文括號、禁止中英夾雜（如 combat、build、unlock 一律寫成自然中文）、禁止使用制式模板（「像你玩過的《X》（N 小時）」「因為你深玩了」「依你深玩過的」）。\n"
        "- 嚴禁空泛套話與購買結論：不可出現「口碑突出」「相當不錯」「值得一試」「值得入手」「很適合你」「非常適合你」「優先考慮」「建議購買」「不建議買」「直接買」「先買」「不妨」「好玩」「自行評估」。\n"
        "- 不可使用會誤觸版面的前綴：「解讀：」「AI 解讀：」「最常稱讚：」「評論最常抱怨：」「約占…代表作」。\n"
        "輸出格式：\n"
        "- 只輸出 JSON：{\"note\": \"...\", \"chips\": [\"...\", \"...\", \"...\"]}。\n"
        "- note 內的數字只能來自資料，百分比一律寫成 20% 格式，不提清單與玩家遊戲庫以外的遊戲。\n"
        "- chips 固定 3 個，每個 4 到 14 字，用玩家口吻提出下一步追問。"
    )
    EMPTY_TALK = re.compile(
        r"口碑(相當|很|十分|極為)?(突出|亮眼|極佳)"
        r"|相當不錯|值得一試|值得一玩|不容錯過|強烈推薦|極具口碑|品質有保障|相當札實"
        r"|不妨|自行(決定|評估|判斷|斟酌|查詢|查閱|衡量|考量|選擇)|自己去看|去看評論|建議查|參考評論"
        r"|像你玩過的|因為你深玩了|依你深玩過的"
        r"|準備好.{0,8}(了嗎|了沒)"
    )

    def _source_bundle(self, gids: list[int]) -> list[dict]:
        """組出遊戲頁與價格紀錄來源，供後續對照解讀句子裡的引用證據。"""
        out: list[dict] = []
        for a in gids:
            g = self.kb.games.get(a)
            if g is None:
                continue
            gname = R.name(g)
            store_url = f"https://store.steampowered.com/app/{g.appid}/"
            price_s = R.price_s(g)
            low_s = R.low_s(g)
            sales_s = self.sales_text(g)
            timing_s = more.timing_text(self.kb, g)
            out.append({
                "kind": "price",
                "appid": int(g.appid),
                "game_name": gname,
                "title": f"{gname} — 價格與折扣紀錄",
                "url": store_url,
                "price_str": price_s,
                "low_str": low_s,
                "sales_text": sales_s,
                "timing_text": timing_s,
            })
            recent_s = f"近 30 天好評 {g.recent_pct:g}%（{g.recent_total:,} 篇）" if (g.recent_pct is not None and g.recent_total) else ""
            out.append({
                "kind": "game",
                "appid": int(g.appid),
                "game_name": gname,
                "title": f"{gname} — Steam 商店與評價資料",
                "url": store_url,
                "reviews_str": R.reviews_s(g),
                "recent_str": recent_s,
                "hours_str": self.hours_text(g, include_personal=False),
                "lang_str": R.lang_s(g),
                "coop_str": R.coop_s(g) or "",
                "deck_str": R.DECK.get(g.deck) or "",
                "tags": [R.tz(t) for t in g.tags[:10]],
                "desc": re.sub(r"\s+", " ", g.desc or "").strip()[:500],
                "release_date": str(g.release_date or ""),
                "developer": str(g.developer or ""),
            })
        return out

    def _insight_pack(self, ids: list, *, sources_out: list[dict] | None = None) -> list:
        """清單解讀的材料：前幾款的官方簡介、玩法標籤、正負評面向與代表原文、評論者時數。"""
        kb = self.kb
        akw = {c["aspect"]: c["kw"] for c in evidence.CONCERNS.values() if c.get("aspect")}
        tops = {a: set(kb.games[a].tags[:8]) for a in ids if a in kb.games}
        out = []
        for a in ids:
            g = kb.games.get(a)
            if g is None:
                continue
            d = {"appid": a, "名稱": R.name(g), "現價與評價": f"{R.price_s(g)}；{R.reviews_s(g)}"}
            if g.low is not None:
                d["史低紀錄"] = R.low_s(g)
            coop = R.coop_s(g)
            if coop:
                d["多人與人數"] = coop
            d["中文支援"] = R.lang_s(g)
            if g.tags:
                d["玩法標籤"] = [R.tz(t) for t in g.tags[:8]]
            if g.desc:
                d["官方簡介"] = re.sub(r"\s+", " ", g.desc).strip()[:450]
            dg = self.review_digest(a)
            if dg:
                d["玩家口碑整理"] = dg
            asp = sorted(((k, v) for k, v in (g.aspects or {}).items() if v[0] >= 3), key=lambda x: -x[1][0])[:6]
            if asp:
                d["評論面向（提到篇數：好評／負評）"] = [f"{R.ASPECT.get(k, k)}：{p}／{n}" for k, (m, p, n) in asp]
            it = [(k, v) for k, v in g.aspects.items() if v[0] >= 3]
            if it:
                k, (m, p, n) = max(it, key=lambda x: x[1][1])
                if p >= 3:
                    d["最常稱讚"] = f"{R.ASPECT.get(k, k)}（{p} 則好評、{n} 則負評提到）"
                k2, (m2, p2, n2) = max(it, key=lambda x: x[1][2])
                if n2 >= 2:
                    d["最常抱怨"] = f"{R.ASPECT.get(k2, k2)}（{n2} 則負評、{p2} 則好評提到）"
                    q = evidence.quotes(a, akw.get(k2), n_pos=0, n_neg=1, sink=sources_out)
                    if q:
                        d["抱怨原文"] = q[0]["原文"][:150]
            # 同時補齊高讚好評原文（及沒有抱怨原文時的負評原文），讓模型能同時講優點與缺點
            pos_neg = evidence.quotes(a, None, n_pos=2, n_neg=1 if "抱怨原文" in d else 2, sink=sources_out)
            for x in pos_neg:
                key = "好評原文" if x["立場"] == "推薦" else "抱怨原文"
                d[key if key not in d else key + "2"] = x["原文"][:220]
            if len(tops) > 1:
                others = set().union(*[t for b, t in tops.items() if b != a])
                own = [R.tz(t) for t in g.tags[:8] if t not in others and t not in more.GENERIC][:3]
                if own:
                    d["跟其他幾款不同的標籤"] = own
            hrs = self.hours_text(g, include_personal=False)
            if hrs and hrs != "沒有通關時數資料":
                d["遊玩時數"] = hrs
            out.append(d)
        if sources_out is not None:
            sources_out.extend(self._source_bundle(ids))
        return out

    SINGLE_FACT_SYS = (
        "你是懂 Steam 遊戲的朋友，正在為單款遊戲的查詢結果寫出自然、有細節、有資料根據的「AI 解讀」。\n"
        "規則：\n"
        "- 第一段先直接回答使用者問的核心問題（1 到 2 句），不要繞圈子，也不要重念卡片上方已經顯示的現價、好評率或總評數，只在需要對照結論時自然引用。\n"
        "- 畫面下方已有價格走勢圖與口碑整理卡片，請整合進連貫的判斷裡，不要逐條照抄或寫成制式報表：\n"
        "  1. 核心玩法與機制：講清楚玩家實際在做什麼、成長與難度來源、單人／多人體驗與語言支援（無中文或僅簡中要提醒）。\n"
        "  2. 玩家口碑取捨：同時交代玩家最常稱讚的亮點與多數玩家實際抱怨的玩法、難度、節奏或效能問題（轉述評論實例，不寫「錯誤（1 正／32 負）」這類括號計數，也略過少數離題的股權、廠商或付費爭議）。\n"
        "  3. 價格與折扣節奏：客觀整理現價離史低多近、過去 12 個月折扣頻率與折幅區間、下次特賣參考（只客觀陳述，不替玩家做購買決定）。\n"
        "  4. 跟你的遊戲庫合不合（有個人預估或玩家遊戲庫時）：用第二人稱「你」直接對話，用白話講在四萬多款裡的排行（寫「第 N 名／共 M 款」，絕不寫「前 X%」，也不要寫「模型預估」「中高度契合」「中間值」等報表詞）、相近玩家大概會玩多久（照資料寫「約 60% 落在…」）與打完主線的機會；對照最接近的已玩作品與共玩關聯，只依資料標註的遊戲類型標籤比對，嚴禁猜測或硬湊不同類型的遊戲，並點出哪個缺點最可能讓你卡關。\n"
        "- 前端會把每個「### 」小標渲染成獨立卡片，請依問題重點用 2 到 4 個「### 」小標分段，各段之間空一行。每段用自然好讀的短段或適度條列寫出重點，不必每張卡片都硬湊固定條數。全文大約 420 到 750 字，用台灣繁體中文、完整陳述句，禁止英式中文與空泛套話，嚴禁購買結論（「很適合你」「非常適合你」「值得買」「值得入手」「建議購買」「不建議買」「直接買」「先買」「優先考慮」），數字只能來自資料，百分比一律寫成 20% 格式。\n"
        "- 只輸出 JSON：{\"note\": \"...\", \"chips\": [\"...\", \"...\", \"...\"]}。"
    )
    SIMP = re.compile(r"[们这个为说没来对时会过还里发现么让该给问题戏剧体验难点觉开头运气实际应经结]")

    @classmethod
    def _insight_fallback(cls, pack: list) -> str:
        """模型寫不出來或查核不過時的保底解讀：避免機械式套版句，改以玩法標籤與評論重點整理成清楚的繁中說明。"""
        lines = []
        for d in pack[:3]:
            seg = []
            tags = [t for t in (d.get("玩法標籤") or [])[:3] if t]
            if tags:
                seg.append("主打" + "、".join(tags))
            pr = (d.get("最常稱讚") or "").split("（")[0]
            gr = (d.get("最常抱怨") or "").split("（")[0]
            if pr and pr == gr:
                seg.append(f"玩家對{pr}的評價兩極")
            else:
                if pr:
                    seg.append(f"好評多肯定{pr}")
                if gr:
                    seg.append(f"負評主要集中在{gr}")
            q = d.get("抱怨原文") or ""
            if q and re.search(r"[一-鿿]{6}", q) and len(cls.SIMP.findall(q)) < 2:
                seg.append("部分評論反映：「" + q.strip("…")[:40] + "…」")
            if seg:
                nm = d["名稱"]
                if cls.SIMP.search(nm):
                    try:
                        from opencc import OpenCC
                        nm = OpenCC("s2t").convert(nm)
                    except Exception:  # noqa: BLE001
                        pass
                lines.append(f"- **《{nm}》**：" + "，".join(seg) + "。")
        return "\n".join(lines)

    def _fallback_chips(self, ids: list, plan: dict) -> list:
        """模型沒給追問時，用資料組三個玩家可能想接著問的話（不重複已套用的條件）。"""
        f = plan.get("filters") or {}
        out = []
        if ids and ids[0] in self.kb.games:
            out.append(f"《{R.clean(self.kb.games[ids[0]].name_zh) or R.clean(self.kb.games[ids[0]].name_en)}》負評主要抱怨什麼"[:20])
        if not f.get("zh"):
            out.append("只要有繁中的")
        if not f.get("price_max"):
            out.append("300 元以內的")
        elif not f.get("discount_min"):
            out.append("現在有打折的")
        out.append("前三款哪款比較好上手")
        return out[:3]

    def _library_brief(self, st) -> str:
        if not st or not st.owned:
            return ""
        top = sorted(((a, v["hours"] or 0) for a, v in st.owned.items() if a in self.kb.games), key=lambda x: -x[1])[:8]
        items = []
        for a, h in top:
            g = self.kb.games[a]
            tgs = "／".join(R.tz(t) for t in [t for t in g.tags[:8] if t not in more.GENERIC][:3])
            items.append(f"{R.name(g)}（{h:g} 小時" + (f"，類型：{tgs}" if tgs else "") + "）")
        return "玩家遊戲庫（玩最久的，只可依括號內標註的類型對照，不可猜測玩法）：" + "、".join(items)

    def _coplay_note(self, appid: int, own: dict) -> str:
        """從跨玩家共玩圖找出玩家已深玩且與目標遊戲有顯著共玩關聯的作品，提供白話轉譯依據。
        coplay[b] 的每一筆是（c, npmi, 共同深玩人數, 時數抬升倍數, 這群人在 c 的典型時數, 樣本數），
        所以要從玩家玩過的 b 那一列找目標遊戲，倍數與時數講的才是目標遊戲。"""
        if not own or not self.kb.coplay:
            return ""
        hits = []
        for b, v in own.items():
            if (v.get("hours") or 0) < 2.0 or b not in self.kb.games:
                continue
            for c, npmi, n_co, lift, typ, _cnt in self.kb.coplay.get(b, []):
                if c == appid and n_co >= 8:
                    hits.append((npmi, b, lift, typ))
        if not hits:
            return ""
        hits.sort(reverse=True)
        _, b, lift, typ = hits[0]
        seg = f"常深玩《{R.name(self.kb.games[b])}》的玩家裡，很多人也會投入這款"
        if lift and lift >= 1.25 and typ:
            seg += f"（這群人在這款的典型時數約 {typ:g} 小時，約為一般玩家的 {lift:.1f} 倍）"
        return seg

    def _library_fit(self, gids, st, with_hours: bool = False) -> str:
        """寫建議與清單解讀用：玩家遊戲庫摘要＋每款在他口味裡的名次、最像的已玩遊戲（附類型標籤）、個人預估時數與共玩關聯。"""
        if not st or not st.owned:
            return ""
        from . import engage as _eg
        own = {a: v for a, v in st.owned.items() if a in self.kb.games}
        lines = [self._library_brief(st)]
        target_ids = [a for a in gids[:5] if a in self.kb.games]
        hrs_map = more.hours_for(own, [a for a in target_ids if a not in own]) if with_hours else {}
        for a in target_ids:
            g = self.kb.games[a]
            if a in own:
                lines.append(f"{R.name(g)}：玩家已擁有，玩了 {own[a]['hours']:g} 小時")
                continue
            try:
                fit = more.personal_fit(self.kb, own, a)
            except Exception:  # noqa: BLE001
                fit = None
            segs = []
            if fit:
                segs.append(f"口味契合{more.fit_text(fit)}")
                sim_parts = []
                for b, h in fit["similar"]:
                    gb = self.kb.games[b]
                    btags = "／".join(R.tz(t) for t in [t for t in gb.tags[:8] if t not in more.GENERIC][:3])
                    sim_parts.append(f"{R.name(gb)}（玩了 {h:g} 小時" + (f"，類型：{btags}" if btags else "") + "）")
                if sim_parts:
                    segs.append("玩家玩過最像的：" + "、".join(sim_parts))
                tags = "、".join(R.tz(t) for t in fit["tags"][:4])
                if tags:
                    segs.append(f"共同標籤：{tags}")
            p_hr = hrs_map.get(a)
            if p_hr and p_hr.get("med") is not None:
                if p_hr["med"] < 1:
                    segs.append("個人預估時數可能不到 1 小時")
                elif p_hr.get("hi"):
                    lo = "1 小時內" if (p_hr.get("lo") or 0) < 1 else _eg._h(p_hr["lo"])
                    segs.append(f"個人預估時數中間值約 {_eg._h(p_hr['med'])}（約 60% 相近玩家落在 {lo}到 {_eg._h(p_hr['hi'])}）")
                else:
                    segs.append(f"個人預估時數中間值約 {_eg._h(p_hr['med'])}")
            co = self._coplay_note(a, own)
            if co:
                segs.append(f"共玩關聯：{co}")
            if segs:
                lines.append(f"{R.name(g)}：" + "；".join(segs))
        return "玩家遊戲庫：\n" + "\n".join(x for x in lines if x) + "\n"

    @staticmethod
    def _numbers_ok(note: str, source: str) -> bool:
        """查核員：補充文字裡的每個數字都必須在資料中出現過。"""
        src = source.replace(",", "")
        for n in re.findall(r"\d+(?:\.\d+)?", note.replace(",", "")):
            if n not in src:
                return False
        return True

    @staticmethod
    def will_supplement(res: dict) -> bool:
        """supplement 這一輪會不會有解讀要寫（前端據此顯示「解讀生成中」）；判斷同 supplement 一開頭的條件。"""
        p = res.get("_pending")
        if p and p.get("kind") == "advice":
            return True
        if (res.get("plan") or {}).get("lib") == "taste" and not (res.get("plan") or {}).get("taste_edit"):
            return False          # 口味分析：卡片是玩家自己的代表作，口味分析本身就是解讀
        return not (res.get("intent") in ("chat", "oos", "general") or not res.get("text") or not res.get("ids"))

    NAME_NUM = re.compile(r"《[^》]*》|\d+[A-Za-z]+|[A-Za-z][A-Za-z.:'’ -]*\d+|[一-鿿]{1,6}\d(?=[》、，。；\s]|$)")

    def _num_clean(self, sent: str) -> str:
        """查核數字前，先拿掉 [appid:...] 標記、遊戲名稱與「3D」「4X」「戰鎚2」這類名稱裡的數字。"""
        return self.NAME_NUM.sub(" ", re.sub(r"\[appid:\d+\]", " ", sent))

    @staticmethod
    def _strip_md(text: str) -> str:
        """移除受控 Markdown 標記，供禁用詞、數字與遊戲名稱查核使用。"""
        t = re.sub(r"^\s*#{1,6}\s+", "", text, flags=re.M)
        t = re.sub(r"^\s*[-*•]\s+", "", t, flags=re.M)
        return t.replace("**", "")

    @staticmethod
    def _fix_unbalanced_bold(line: str) -> str:
        """若刪句後造成 ** 數量為奇數，清除該行殘留的 **，避免前端破版。"""
        return line.replace("**", "") if line.count("**") % 2 == 1 else line

    def _repair_inline(self, text: str, source: str, allowed: set) -> str:
        """對單行正文逐句查核，保留合法句子與行內 **粗體**。"""
        sents = [x for x in re.split(r"(?<=[。！？；])", text) if x.strip()]
        keep = []
        dropped = False
        for x in sents:
            plain = self._strip_md(x)
            # 前一句被拿掉時，靠它才看得懂的句子（「後者…」「不過…」）也一起拿掉，免得開頭懸空
            if dropped and re.match(r"\s*(後者|前者|兩者|兩款|它|其中|不過|但|而|另外|此外|同樣|也)", plain):
                continue
            dropped = False
            if self.EMPTY_TALK.search(plain) or BUY_BAD.search(plain) or not self._numbers_ok(self._num_clean(plain), source):
                dropped = True
                continue
            bad = False
            for h in self.linker.scan(plain):
                al = str(h.get("alias") or "")
                # 「堡壘」「村莊」這類兩字中文常用詞也是某些遊戲的別名：沒寫在《》裡就不算點名遊戲
                if len(al) <= 2 and re.fullmatch(r"[一-鿿]+", al) and f"《{al}" not in plain:
                    continue
                if h["appid"] not in allowed and not self.GENERIC.match(al):
                    bad = True
                    break
            if bad:
                dropped = True
            else:
                keep.append(x)
        out = self._fix_unbalanced_bold("".join(keep).strip())
        return out[:-1] + "。" if out.endswith("；") else out

    def _repair(self, note: str, source: str, allowed: set) -> str:
        """結構感知查核：保留 ### 小標與 - 條列結構，逐句剔除違規句，並自動清除底下已空掉的孤立小標。"""
        out_lines: list[str] = []
        for raw_line in note.splitlines():
            line = raw_line.strip()
            if not line:
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                continue
            m_head = re.match(r"^#{1,6}\s+(.+)$", line)
            if m_head:
                raw_head = m_head.group(1).strip()
                m_card = re.match(r"^\[appid:(\d+)\]\s*(.+?)(?:\s*[|｜]\s*(.+))?$", raw_head)
                if m_card:
                    aid = int(m_card.group(1))
                    cname = m_card.group(2).strip().replace("**", "").strip("《》")
                    badge = (m_card.group(3) or "").strip().replace("**", "")
                    if aid in allowed and cname:
                        badge_ok = self._repair_inline(badge, source, allowed) if badge else ""
                        out_lines.append(f"### [appid:{aid}] {cname}" + (f"｜{badge_ok}" if badge_ok else ""))
                    continue
                title = self._repair_inline(raw_head, source, allowed)
                if title:
                    out_lines.append(f"### {title.replace('**', '')}")
                continue
            m_bul = re.match(r"^(?:[-*•]|\d+[.)])\s+(.+)$", line)
            if m_bul:
                raw_bul = m_bul.group(1).strip()
                m_pfx = re.match(r"^(\*\*《[^》]+》\*\*[：:])\s*(.+)$", raw_bul)
                if m_pfx:
                    pfx, rest = m_pfx.group(1), m_pfx.group(2)
                    if self._repair_inline(pfx + "。", source, allowed):
                        body = self._repair_inline(rest, source, allowed)
                        if body:
                            out_lines.append(f"- {pfx}{body}")
                else:
                    body = self._repair_inline(raw_bul, source, allowed)
                    if body:
                        out_lines.append(f"- {body}")
                continue
            body = self._repair_inline(line, source, allowed)
            if body:
                out_lines.append(body)
        # 移除尾端或連續出現的孤立小標（底下沒有任何實質內容）
        pruned: list[str] = []
        for i, line in enumerate(out_lines):
            if line.startswith("### "):
                nxt = next((x for x in out_lines[i + 1:] if x), "")
                if not nxt or nxt.startswith("### "):
                    continue
            pruned.append(line)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(pruned)).strip()

    async def supplement(self, res: dict, text: str, st: State) -> dict | None:
        """第二段：建議題寫建議並附 3 個延伸追問；其他有資料的題目寫一段解讀與 3 個追問。
        模型逾時或整段查核不過時用保底解讀（每款評論重點）＋資料組的追問，不留白。"""
        p = res.get("_pending")
        t1 = time.time()
        try:
            if p and p["kind"] == "advice":
                who = "llm"
                raw_sources: list[dict] = []
                try:
                    txt = await self.write_advice(p["gids"], text, p["plan"], st, sources_out=raw_sources)
                except Exception:  # noqa: BLE001
                    raw_sources = []
                    txt = self._insight_fallback(self._insight_pack(p["gids"], sources_out=raw_sources))
                    who = "保底"
                chips = self._advice_chips(p["gids"], text, st)
                return {"kind": "advice", "text": txt, "chips": chips, "who": who, "sources": raw_sources, "ms": round((time.time() - t1) * 1000)}
            if not self.will_supplement(res):
                return None
            ids = list(res["ids"])
            if res.get("score") and not res.get("_ordered"):
                ids.sort(key=lambda x: -(res["score"].get(x) or 0))
            top_ids = ids[:6]
            card_ids = set(top_ids)
            await self._progress(st, "evidence")
            raw_sources: list[dict] = []
            pack = self._insight_pack(top_ids, sources_out=raw_sources)
            meta = res.get("meta") or {}
            cs = evidence.detect(text)["concerns"]
            akw = {c: evidence.CONCERNS[c] for c in cs}
            for d, a in zip(pack, [x for x in ids[:6] if x in self.kb.games]):
                why = (meta.get(a) or {}).get("reason")
                if why:
                    d["卡片上的理由"] = why
                g = self.kb.games[a]
                for c, cd in akw.items():         # 玩家這句問到的面向（連線、翻譯、效能…）：每款補上數字與一則原文
                    asp = cd.get("aspect")
                    if asp and asp in (g.aspects or {}):
                        m_, p_, n_ = g.aspects[asp]
                        d[f"{cd['zh']}（評論面向）"] = f"{m_} 篇提到，{p_} 正、{n_} 負"
                        q = evidence.quotes(a, cd["kw"], n_pos=1, n_neg=1, sink=raw_sources)
                        for x in q[:2]:
                            d[f"{cd['zh']}的{x['立場']}原文"] = x["原文"][:140]
            plan = res.get("plan") or {}
            anchor_ids = set(res.get("anchors") or []) | set(plan.get("_anchor_ids") or [])
            cond_plan = plan
            if anchor_ids:   # 基準遊戲自帶的標籤不算玩家附加的條件
                own_tags = {t for a in anchor_ids if a in self.kb.games for t in self.kb.games[a].tags}
                cond_plan = {"tags_all": plan.get("tags_all") or [], "tags_none": plan.get("tags_none") or [],
                             "tags_any": [t for t in (plan.get("tags_any") or []) if t not in own_tags]}
            cond = "、".join(R.filter_labels(plan.get("filters") or {}, cond_plan))
            data = json.dumps(pack, ensure_ascii=False)
            # 清單超過 6 款或清單類回答才改寫成前 6 款；比較表等少量結果保留原文
            if len(ids) > 6 or (len(ids) > 1 and res.get("intent") in ("search", "similar", "count", "library")):
                head_lines = [ln for ln in (res.get("text") or "").splitlines() if ln.strip() and not re.match(r"^\d+\.\s+", ln.strip()) and not ln.startswith("   ")][:2]
                top_lines = [R.line(i + 1, self.kb.games[a], plan.get("fields")) for i, a in enumerate(top_ids) if a in self.kb.games]
                shown = re.sub(r"\s+", " ", " ".join(head_lines + top_lines))[:1800]
            else:
                shown = re.sub(r"\s+", " ", res.get("text") or "")[:1800]
            ask_one = bool(re.search(r"哪(一)?款|哪個|哪些", text))
            single_fact = len(ids) == 1 and res.get("intent") in ("facts", "news")
            lib = self._library_fit(top_ids[:1] if single_fact else top_ids, st, with_hours=not single_fact)
            anchor_info = ""
            if anchor_ids and not single_fact:
                aparts = []
                for a_id in list(anchor_ids)[:2]:
                    ga = self.kb.games.get(a_id)
                    if ga is None:
                        continue
                    atags = "、".join(R.tz(t) for t in ga.tags[:8])
                    dga = self.review_digest(a_id)
                    gp = (dga.get("實際在玩什麼") or "") if dga else re.sub(r"\s+", " ", ga.desc or "").strip()[:180]
                    aparts.append(f"基準遊戲《{R.name(ga)}》：標籤 {atags}" + (f"；玩法：{gp}" if gp else ""))
                if aparts:
                    anchor_info = NL.join(aparts) + NL
            banner = ""          # 橫條卡、走勢圖與口碑卡片已從資料文抽離，單款解讀時須補進模型上下文與查核來源
            if single_fact and ids[0] in self.kb.games:
                g0 = self.kb.games[ids[0]]
                parts_b = [
                    f"卡片基本資訊：{R.price_s(g0)}；{R.reviews_s(g0)}；{R.low_s(g0)}",
                    f"折扣紀錄：{self.sales_text(g0)}",
                    f"折扣節奏：{more.timing_text(self.kb, g0)}",
                    f"通關時數：{self.hours_text(g0, include_personal=False)}",
                    f"語言與模式：{R.lang_s(g0)}" + (f"；{R.coop_s(g0)}" if R.coop_s(g0) else "") + (f"；{R.DECK.get(g0.deck)}" if R.DECK.get(g0.deck) else ""),
                ]
                if g0.recent_pct is not None and g0.recent_total:
                    parts_b.append(f"近 30 天評價：好評 {g0.recent_pct:g}%（{g0.recent_total:,} 篇）")
                if g0.desc:
                    parts_b.append("官方簡介：" + re.sub(r"\s+", " ", g0.desc).strip()[:600])
                if g0.tags:
                    parts_b.append("玩法標籤：" + "、".join(R.tz(t) for t in g0.tags[:10]))
                asp0 = sorted(((k, v) for k, v in (g0.aspects or {}).items() if v[0] >= 3), key=lambda x: -x[1][0])[:8]
                if asp0:
                    parts_b.append("評論面向（提到篇數：好評／負評）：" + "、".join(f"{R.ASPECT.get(k, k)} {p}／{n}" for k, (m, p, n) in asp0))
                if st.owned:      # 已登入：個人預估（時數、入坑風險、口味契合名次）一起給模型判斷「適不適合我」
                    try:
                        from . import engage as _eg
                        el = _eg.lines(_eg.estimate(self.kb, st.owned, g0.appid))
                        if el:
                            parts_b.append("個人預估：" + "；".join(el))
                    except Exception:  # noqa: BLE001
                        pass
                    co0 = self._coplay_note(g0.appid, st.owned)
                    if co0:
                        parts_b.append("共玩關聯：" + co0)
                dg0 = self.review_digest(g0.appid)
                if dg0:
                    parts_b.append("玩家口碑整理：" + json.dumps(dg0, ensure_ascii=False))
                banner = NL.join(parts_b) + NL
            msgs = [{"role": "system", "content": (self.SINGLE_FACT_SYS if single_fact else self.INSIGHT_SYS) + chr(10) + self.DISCOUNT_RULE},
                    {"role": "user", "content": f"問題：{text}{NL}套用的條件：{cond or '無'}{NL}"
                                                f"玩家自述：{'、'.join(st.traits) if st.traits else '無'}{NL}{lib}{NL}"
                                                f"{anchor_info}{banner}已顯示的卡片資料（可直接引用，不需寫「根據畫面資料」）：{shown}{NL}"
                                                f"前幾款的評論重點：{data}{NL}"
                                                + ("問題在問「哪一款」：第一句直接點名最符合條件的一款並說明原因，但不要寫購買結論。\n" if ask_one else "")
                                                + "請直接針對玩家這句話的核心需求寫解讀，語氣自然像懂遊戲的朋友聊天，不要套用固定欄位標籤，也不要重念卡片上已經顯示的現價、好評率或預估時數。"}]
            owned = set(st.owned or {})
            source = data + lib + shown + banner + anchor_info + text + cond

            names = []          # 清單題前幾張卡片的短名，查核後至少保留 3 款有效解讀
            if len(ids) >= 2:
                names = [re.split(r"[:：（(]", R.name(self.kb.games[a]))[0].strip() for a in ids[:6] if a in self.kb.games]
            partial: list = []

            def ok(t):
                d = llm.parse_json(t)
                if not isinstance(d, dict):
                    return None
                raw_note = str(d.get("note") or "").strip()
                if llm.is_error_body(raw_note):
                    return None
                note = self._repair(raw_note, source, card_ids | owned | anchor_ids)
                plain = self._strip_md(note)
                if len(plain) < 40 or len(re.findall(r"[\u4e00-\u9fff]", plain)) < 15:
                    return None
                d["note"] = note
                card_heads = lambda s: sum(1 for x in s.splitlines() if re.match(r"^#{2,3}\s+\[appid:\d+\]", x.strip()))
                bullets = lambda s: sum(1 for x in s.splitlines() if x.lstrip().startswith("- "))
                min_items = min(3, len(names))
                if names and max(card_heads(note), bullets(note)) < min_items:
                    partial.append(d)
                    return None
                return d
            self._no_gap(msgs)
            await self._progress(st, "writing")
            try:
                d, who, _ = await llm.race(msgs, combos=llm.INTERPRET + llm.FAST, validate=ok,
                                           max_tokens=1700, timeout=45, per_model=15)
                await self._progress(st, "check")
                note = str(d.get("note") or "").strip()
                chips = [] if single_fact else [str(c).strip() for c in d.get("chips") or [] if 2 <= len(str(c).strip()) <= 20][:3]
            except Exception:  # noqa: BLE001
                if partial:      # 每個模型都被刪到句子時，用缺一款的版本，仍比保底好
                    note, chips, who = partial[0]["note"], [], "部分"
                else:
                    note, chips, who = self._insight_fallback(pack), [], "保底"
            if not chips:
                chips = self._advice_chips(top_ids, text, st) if len(ids) == 1 else self._fallback_chips(top_ids, plan)
            return {"kind": "insight", "text": note, "chips": chips, "who": who, "sources": raw_sources, "ms": round((time.time() - t1) * 1000)}
        except Exception:
            return None

    def _advice_chips(self, gids: list, text: str, st: State) -> list[str]:
        """單款分析與多款比較後提供的三個延伸追問，符合規格書雙軌回應規範。"""
        out: list[str] = []
        if len(gids) == 1 and gids[0] in self.kb.games:
            g = self.kb.games[gids[0]]
            nm = R.clean(g.name_zh) or R.clean(g.name_en)
            ref = f"《{nm}》" if nm and len(nm) <= 18 else "這款遊戲"
            if not PRICE_Q.search(text):
                out.append(f"{ref}過去多久打折一次？")
            if not REVIEW_Q.search(text):
                out.append(f"{ref}負評主要抱怨什麼？")
            out.append(f"推薦幾款像{ref}的遊戲")
            if not HW_Q.search(text):
                out.append(f"{ref} Steam Deck 跑得順嗎？" if ref.endswith("》") else "這款遊戲在 Steam Deck 跑得順嗎？")
        elif len(gids) >= 2:
            out.extend(["這幾款哪款對新手最友善？", "這幾款過去打折規律怎麼樣？", "幫我再找幾款類似的遊戲"])
        return out[:3]

    def _studio_games(self, blob: str, k: int = 5) -> list:
        """回答或問題裡點到的開發商（例如 FromSoftware）在資料庫裡評論最多的本體遊戲。"""
        low = blob.lower()
        hits = []
        for g in self.kb.games.values():
            if g.parent or not g.developer:
                continue
            for dev in g.developer.split(","):
                core = re.sub(r"[,.]|(inc|ltd|co|llc|corporation|corp)", "", dev.lower()).strip()
                if len(core) >= 5 and core in low:
                    hits.append(g)
                    break
        hits.sort(key=lambda g: -(g.reviews or 0))
        out, seen = [], set()
        for g in hits:
            key = re.sub(r"[^a-z0-9]", "", (g.name_en or str(g.appid)).lower())[:14]
            if key not in seen:
                seen.add(key)
                out.append(g.appid)
        return out[:k]

    async def do_general(self, text, plan) -> dict:
        """一般遊戲知識（類型、術語）：模型寫短答，並附上資料庫裡的代表作。"""
        msgs = [{"role": "system", "content": "你是 Steam 遊戲助理，用台灣繁體中文說明遊戲類型、機制或術語這類一般知識。"
                                            "80 到 150 字，直接從主題開頭切入定義與實際玩法特徵，不加開場白，不加表情符號，不舉具體價格或統計數字。"
                                            "用清楚平實的網站說明文體：主語一致，講完事實就結束，不加「準備好挑戰了嗎」「值得一試」這類結尾。"
                                            "禁止英式中文（如「讓玩家進行…」「不僅…更…」「對於…而言」）、禁止自問自答、禁止每個中文詞後方都附帶英文括號（僅在專有名詞首次出現且必要時附一次）。"
                                            "問的是人物或工作室時，寫出所屬開發工作室的英文正式名稱（例如 FromSoftware、Kojima Productions），只列你確定是他參與的作品，不確定就不寫。"},
                {"role": "user", "content": text}]
        t1 = time.time()
        try:
            vd = lambda t: t.strip() if len(t.strip()) > 20 and not llm.is_error_body(t) and len(re.findall(r"[\u4e00-\u9fff]", t)) >= 10 else None
            ans, _, _ = await llm.race(msgs, combos=llm.INTERPRET + llm.FAST, validate=vd,
                                       max_tokens=400, timeout=20, per_model=10)
        except Exception:
            ans = "目前無法回答這個問題。"
        ans = llm.to_trad(re.sub(r"游(?=戲)", "遊", ans).replace("戰斗", "戰鬥").replace("后", "後"))
        res = {"text": ans.strip(), "cards": [], "ids": [], "_write_ms": round((time.time() - t1) * 1000)}
        # 問人物、工作室：列這家開發商的作品；問類型、術語：列該類型評論最多的作品
        is_person = bool(re.search(r"設計師|製作人|總監|創辦人|導演|工作室|開發商|遊戲公司", ans[:80]))
        ids, label = [], ""
        if is_person:
            ids, label = self._studio_games(text + " " + ans), "資料庫裡的作品"
        elif plan.get("tags_any") or plan.get("tags_all"):
            r = tools.search(self.kb, {"tags_any": plan.get("tags_any"), "tags_all": plan.get("tags_all"), "sort": "reviews"}, k=5)
            ids, label = r["ids"], "這個類型評論最多的作品"
        if ids:
            res["text"] += f"{chr(10)*2}{label}：" + "、".join(R.name(self.kb.games[a]) for a in ids)
            res["ids"] = ids
            res["cards"] = [R.card(self.kb.games[a]) for a in ids]
        return res

    # ---------- 評論原文摘錄 ----------
    ASPECT_KW = {
        "performance": r"幀|帧|卡頓|卡顿|優化|优化|掉幀|掉帧|fps|frame|stutter|optimi[sz]|lag|performance|crash",
        "bugs": r"bug|閃退|闪退|壞檔|坏档|崩潰|崩溃|crash|glitch|封號|封号|ban",
        "grind": r"肝|重複|重复|刷|farm|grind|repetit",
        "story": r"劇情|剧情|故事|角色|結局|结局|世界觀|世界观|lore|story|plot|character|ending",
        "difficulty": r"難|难|boss|死|受苦|difficult|hard|challeng|die|died|death",
        "monetization": r"內購|内购|DLC|課金|氪|抽卡|price|dlc|microtrans|worth",
        "translation": r"翻譯|翻译|中文|漢化|汉化|translat|locali",
        "content": r"內容|内容|探索|地圖|地图|支線|支线|小時|小时|hours|explor|content|map|open world",
        "online": r"連線|联机|聯機|伺服器|服务器|斷線|掉线|online|server|pvp|co-?op|multiplayer",
    }

    @staticmethod
    def _clip(text: str, kw: str | None, n: int = 230) -> str:
        t = re.sub(r"\[/?[a-z0-9*=]+[^\]]*\]", " ", text or "", flags=re.I)   # 拿掉 BBCode
        t = re.sub(r"\s+", " ", t).strip()
        if len(t) <= n:
            return t
        m = re.search(kw, t, re.I) if kw else None
        s = max(0, (m.start() - n // 3) if m else 0)
        return ("…" if s else "") + t[s:s + n].strip() + "…"

    def review_quotes(self, appid: int, per_aspect: int = 2, top: int = 3) -> dict:
        """面向的代表評論（review_aspects.quote_ids）＋最多人按讚的好評與負評，各截一段原文。

        只給模型轉述用；不逐篇標註，也不存回資料庫。"""
        try:
            r = sqlite3.connect(f"file:{DATA / 'reviews.db'}?mode=ro", uri=True)
        except Exception:
            return {}
        out: dict = {}
        seen: set = set()

        def fmt(row, kw):
            rid, lang, up, votes, hrs, text = row
            seen.add(rid)
            return {"立場": "推薦" if up else "不推薦", "評論時已玩": f"{hrs:g} 小時" if hrs else "不明",
                    "讚數": votes, "原文": self._clip(text, kw)}
        try:
            g = self.kb.games.get(appid)
            asp = sorted((g.aspects.items() if g else []), key=lambda x: -x[1][0])[:5]
            for k, (m, p, n) in asp:
                row = r.execute("SELECT quote_ids FROM review_aspects WHERE appid=? AND aspect=?", (appid, k)).fetchone()
                ids = json.loads(row[0]) if row else []
                got = []
                for i in ids:
                    q = r.execute("SELECT review_id,lang,voted_up,votes_up,playtime_at_review,text FROM reviews WHERE review_id=?",
                                  (str(i),)).fetchone()
                    if q and q[0] not in seen and len(q[5] or "") >= 20:
                        got.append(fmt(q, self.ASPECT_KW.get(k)))
                    if len(got) >= per_aspect:
                        break
                if got:
                    out[f"{R.ASPECT.get(k, k)}（{p} 篇稱讚、{n} 篇抱怨）"] = got
            for up, lab in ((1, "最多人按讚的好評"), (0, "最多人按讚的負評")):
                rows = r.execute("SELECT review_id,lang,voted_up,votes_up,playtime_at_review,text FROM reviews "
                                 "WHERE appid=? AND voted_up=? AND length(text)>=40 ORDER BY votes_up DESC LIMIT 8", (appid, up)).fetchall()
                got = [fmt(q, None) for q in rows if q[0] not in seen][:top]
                if got:
                    out[lab] = got
        finally:
            r.close()
        return out

    # ---------- 文字建議（唯一的寫作呼叫） ----------
    def evidence(self, g) -> dict:
        it = list(g.aspects.items())
        praise = [R.ASPECT.get(k, k) for k, (m, p, n) in sorted(it, key=lambda x: -x[1][1]) if p >= max(3, n)][:3]
        gripe = [R.ASPECT.get(k, k) for k, (m, p, n) in sorted(it, key=lambda x: -x[1][2]) if n >= 3][:3]
        asp_counts = [f"{R.ASPECT.get(k, k)}（好評 {p}／負評 {n}）" for k, (m, p, n) in sorted(it, key=lambda x: -x[1][0])[:6] if m >= 3]
        asp = {"評論常稱讚": praise, "評論常抱怨": gripe, "各面向篇數（只用來判斷影響高／中／低，不要照抄括號計數）": asp_counts}
        # 只客觀提供價格與史低供對照，嚴禁做購買結論
        d = {"名稱": R.name(g), "現價（只陳述，不評論）": R.price_s(g), "史低紀錄": R.low_s(g),
             "好評": R.reviews_s(g), "通關與時數": self.hours_text(g, include_personal=False),
             "標籤": [R.tz(t) for t in g.tags[:10]], "語言": R.lang_s(g), "Deck": R.DECK.get(g.deck), "多人": R.coop_s(g),
             "說明": re.sub(r"\s+", " ", g.desc or "").strip()[:500], "評論面向": asp, "發行": g.release_date, "開發": g.developer}
        if g.recent_pct is not None and g.recent_total:
            d["近 30 天評價"] = f"好評 {g.recent_pct:g}%（{g.recent_total:,} 篇）"
        return d

    @classmethod
    def review_digest(cls, appid: int) -> dict | None:
        """給寫作模型的口碑整理（中文鍵名）。沒有快取回 None。"""
        d = cls.digest_raw(appid)
        if not d:
            return None
        pt = lambda xs: [f"{x.get('title', '')}：{x.get('detail', '')}" for x in xs or [] if x.get("title")]
        return {"一句話結論": d.get("verdict", ""), "實際在玩什麼": d.get("gameplay", ""), "口碑走向": d.get("summary", ""),
                "玩家稱讚": pt(d.get("pros")), "玩家抱怨": pt(d.get("cons")),
                "適合": d.get("fit_for") or [], "不適合": d.get("not_for") or []}

    @staticmethod
    def digest_raw(appid: int) -> dict | None:
        """遊戲頁「玩家口碑整理」的同一份快取（data/review_digest.db，gp/api/review_insights.py 產生）。沒有快取回 None。"""
        p = DATA / "review_digest.db"
        if not p.exists():
            return None
        try:
            c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            try:
                row = c.execute("SELECT ver, payload FROM digest WHERE appid=?", (int(appid),)).fetchone()
            finally:
                c.close()
        except Exception:  # noqa: BLE001
            return None
        if not row or row[0] < 2:
            return None
        try:
            d = json.loads(row[1]).get("digest") or {}
        except Exception:  # noqa: BLE001
            return None
        if not d.get("pros") and not d.get("cons"):
            return None
        keep = ("verdict", "gameplay", "summary", "pros", "cons", "fit_for", "not_for", "tips")
        return {k: d.get(k) for k in keep if d.get(k)}

    async def _progress(self, st, key: str) -> None:
        cb = getattr(st, "progress", None) if st is not None else None
        if cb:
            try:
                await cb(key)
            except Exception:  # noqa: BLE001
                pass

    async def write_advice(self, gids, text, plan, st=None, *, sources_out: list[dict] | None = None) -> str:
        from . import engage
        await self._progress(st, "evidence")
        ev = [self.evidence(self.kb.games[a]) for a in gids]
        det = self._concerns(text, st)
        eng_q = bool(ENGAGE_Q.search(text))
        rev_q = bool(REVIEW_Q.search(text)) or bool(det["reviews"])
        own = (st.owned if st is not None else None) or {}
        for e, a in zip(ev, gids):
            if len(gids) <= 2:
                dg = self.review_digest(a)
                if dg:
                    e["玩家口碑整理（已由評論分析產生，優先引用）"] = dg
            if len(gids) <= 4:
                est = engage.estimate(self.kb, own, a)
                ln = engage.lines(est)
                if ln:
                    e["個人投入參考（推估數字原樣引用）"] = ln
            b = evidence.bundle(self.kb, a, det["concerns"], neg=det["neg"], recent=det["recent"],
                                general=(det["reviews"] or not det["concerns"] or len(gids) == 1), per=2 if len(gids) == 1 else 1, sink=sources_out)
            if b:
                e["證據"] = b
            g = self.kb.games[a]
            if PRICE_Q.search(text) or len(gids) <= 2:
                e["價格時機"] = more.timing_text(self.kb, g)
                if PRICE_Q.search(text) or len(gids) == 1:
                    e["過去 12 個月折扣紀錄"] = self.sales_text(g)
            if HW_Q.search(text):
                e["硬體對照"] = more.hw_text(g, text)
                e["配備需求"] = self.req_text(g)
            if det["recent"]:
                e["近期更新"] = self.news_text(g)
            if re.search(r"DLC|本體|年度版|完整版|季票", text):
                d = [x for x in self.kb.games.values() if x.parent == g.appid and x.type == "dlc"]
                e["DLC"] = [f"{R.name(x)}（{R.price_s(x)}；{R.reviews_s(x)}）" for x in d[:6]] or "資料庫裡沒有這款 DLC 的商品資料（價格、評價），請明講沒有，不要猜價格"
                q = evidence.quotes(a, r"DLC|擴充|資料片|年度版|完整版|季票|expansion|GOTY|complete edition", n_pos=2, n_neg=1, sink=sources_out)
                if q:
                    e["評論裡談 DLC 的段落"] = q
        if sources_out is not None:
            sources_out.extend(self._source_bundle(gids))
        await self._progress(st, "library")
        has_digest = any("玩家口碑整理（已由評論分析產生，優先引用）" in e for e in ev)
        asked_parts: list[str] = []
        if re.search(r"玩法|特色|機制|玩什麼", text):
            asked_parts.append("玩法特色")
        if rev_q:
            asked_parts.append("評論優缺點")
        if PRICE_Q.search(text):
            asked_parts.append("特價紀錄與價格現況")
        if HW_Q.search(text):
            asked_parts.append("硬體配備相容性")
        if eng_q or re.search(r"適合|喜歡|契合|入坑", text):
            asked_parts.append("是否適合與投入預估")
        sysm = (
            "你是懂 Steam 遊戲的朋友，請用台灣繁體中文寫出全面、具體、有資料根據的遊戲解讀。\n"
            "事實與紅線：\n"
            "- 所有數字（時數、好評率、評論數、在線人數、價格、契合名次、機率、倍數）只能來自「資料」，百分比一律寫成 20% 格式，沒有的資料直接說明缺漏，不可編造。\n"
            "- 嚴禁替玩家做購買決定：絕不出現「很適合你」「非常適合你」「優先考慮」「推薦你買」「推薦購買」「值得買」「值得購買」「值得入手」「建議購買」「可以入手」「直接入手」「安心入手」「放心入手」「閉眼入」「直接買」「先買」「必買」「買就對了」「不建議買」「不要買」。問折扣時機或帶到價格時，只客觀陳述現價、史低與過去打折節奏。\n"
            "- 嚴禁猜測玩家遊戲庫裡已玩遊戲的類型或玩法：只能根據「玩家遊戲庫」括號裡標註的實際類型標籤來對照，絕不可把視覺小說、解謎等不同類型的遊戲硬扯成動作砍殺或同類型；如果玩家常玩的遊戲裡沒有同類型，請直接說明這個落差。\n"
            "- 不要把上方卡片或面板已經顯示的現價、原價、好評率再逐項重抄一次，只在需要對照結論或回答價格問題時自然引用。\n"
            "- 玩法手感與適合族群可依準確常識與官方簡介補充，不可編造未證實的劇情細節。\n"
            "受控 Markdown 排版規則（面向完整、具體不空泛，單款深度解讀或雙款比較控制在 480 到 780 字；只問單一窄面向如純問負評時控制在 320 到 520 字）：\n"
            "- 只允許使用「### 」小標、「- 」單層條列、**粗體**與段落空行（\\n\\n）；禁止使用表格、連結、程式碼、直槓「｜」或超過三層的複雜格式。\n"
            "- **第一段先直接回答使用者問的那件事**（1 到 2 句），不要繞圈子：\n"
            "  - 問「折扣紀錄與評價」：先點出目前價格在歷史折扣中的位置與整體口碑結論（含近 30 天評價是否穩定），接著分區說明「### 玩法與核心機制」「### 玩家最常稱讚與抱怨」「### 折扣規律整理」（若有遊戲庫，最後補一段「### 跟你的遊戲庫對照」）。\n"
            "  - 問「要玩多久」：第一句先答主線、全收集與多數玩家的實際時數落點，再帶入個人預估區間與不同玩法的節奏差異。\n"
            "  - 問「負評／抱怨什麼」：第一句先總結最核心的勸退點，再用 4 到 5 條「- **重點**：具體說明對遊玩的實際影響」展開（不要寫「影響高／中／低」標籤），最後結合你的遊戲庫指出哪一點最可能讓你卡關。\n"
            "  - 問「適合新手嗎／好不好上手」：前 1 到 2 句必須直接正面回答對新手友不友善、門檻與挫敗感在哪裡（例如前中期難度、學習成本、探索或多人連線能不能降低門檻），不要在開頭先報遊戲庫排名與預估時數；接著再用「### 玩法與核心機制」「### 玩家最常稱讚與抱怨」「### 價格與折扣節奏」「### 跟你的遊戲庫合不合」分段說清楚。\n"
            "  - 問「適不適合我／推薦我玩嗎」：前 1 到 2 句先用白話講清楚這款跟你的遊玩習慣對不對味、大概會投入多少時間（自然帶出「第 N 名／共 M 款」，不要照念「中高度契合」或「模型預估」），接著同樣拆成「### 玩法與核心機制」「### 玩家最常稱讚與抱怨」（好評亮點與多數玩家實際遇到的負評問題，不可只寫負評漏掉好評）、「### 價格與折扣節奏」「### 跟你的遊戲庫合不合」（對照最接近的已玩作品與共玩關聯、相近玩家時數區間與打完主線的機會、最可能讓你卡關的地方）。\n"
            "- 玩法拆解要用白話講清楚玩家實際在做什麼、成長系統、難度來源、單人／多人體驗與中文支援提醒，不要照抄官方簡介的宣傳腔（「以…為舞台」「享受…的成就感吧」）；優缺點要寫出實際現象與玩起來的感受，不要只寫形容詞或「影響高／中／低」標籤。\n"
            "把 GP 三類核心資料用白話講到點上：\n"
            "- **玩家本人遊玩行為**：一律用「你」直接對話（不要寫第三人稱「玩家平時…」），對照你平時玩得久的類型與節奏，說明哪裡對味、哪裡落差大；不寫「像你玩過的《X》（N 小時）」這類制式模板。\n"
            "- **單款時數分布**：把主線時數、全收集時數與相近玩家時數翻譯成自然白話（講中間值時寫成「相近玩家有一半玩超過 N 小時」，不可寫成「多半」或「大多」；N 與百分比只能取自這次的資料），嚴禁出現「模型預估」「系統計算」「中間值」「中位數」「中高度契合」「高度契合」「中度契合」「契合度偏低」等報表詞，也不要推論資料沒有的停手原因。\n"
            "- **跨玩家共玩關係**：資料裡有「共玩關聯」時，直接用白話說出「常深玩《A》的玩家裡，不少人也會投入這款」，比硬湊單一標籤更有說服力。\n"
            "文風規範：\n"
            "- 每句寫成完整陳述句，主語、動詞與對象清楚，用「因為、所以、但、如果」連接，講完就收，不要開場白、不要表情符號、不要寫「第一、第二」或「理由如下：」。\n"
            "- 禁止英式中文（「讓玩家進行…」「對於…而言」「不僅…更…」）、禁止自問自答、禁止空泛套話（「相當不錯」「值得一試」「品質有保障」「劇情佳」「好玩」）。\n"
            + evidence.EVIDENCE_RULES
            + "\n把統計數字翻成一般人的說法：\n"
            "- 不要寫「錯誤（1 正／32 負）」「內容量（17 正／31 負）」這種括號計數，改寫成具體遊玩現象（只寫這款遊戲資料裡實際出現的現象，不可套用其他遊戲常見的缺點）。\n"
            "- 有「玩家口碑整理」時，優缺點以它為主，同時涵蓋好評亮點與負評痛點，濃縮成最影響實際遊玩的取捨，不逐條照抄上方卡片；負評只提多數玩家碰到的玩法、難度、節奏、操作或效能問題，略過少數離題或非玩法本身的爭議（例如企業股權變動、廠商風波、少數付費內容或個別更新爭議），除非那是壓倒性的主要負評來源。\n"
        )
        if has_digest:
            sysm += "\n注意：畫面下方會附上「玩家口碑整理」折疊卡片。AI 解讀請作為玩家的完整入口：先正面回答問題，補上核心玩法機制、好評與負評取捨以及個人對照（不要逐條照抄下方口碑卡片的原句，而是整合成連貫的判斷與適合情境）。\n"
        if asked_parts:
            sysm += f"\n使用者這一句明確問到了：{'、'.join(asked_parts)}。你的回覆必須逐一涵蓋這些項目，不可漏答任何一項。\n"
        if eng_q:
            sysm += (
                "\n這一題問的是玩家自己會不會喜歡或投入這款遊戲（會玩多久、玩不玩得下去）。"
                "有「個人投入參考」時，預估屬於群體統計與模型估計，要寫「大概」「約」，不可寫成保證；區間要照資料寫「約 60% 落在…」，不可改成「多數」。"
                "不要自行推論資料沒有的時間點或行為。\n"
            )
        prev = ""
        if st is not None and st.history:
            prev = "前文：" + "｜".join(q for q, _ in st.history[-2:]) + "\n"
        lib = self._library_fit(gids, st)
        if len(gids) > 1 and lib:
            sysm += (
                NL
                + f"這一題是在比較 {len(gids)} 款遊戲。請用全面但好掃讀的結構幫玩家看懂「差在哪、各自優缺點、哪款更貼近你的遊戲庫」："
                "第一段（2 句）直接點出這幾款最核心的玩法定位分野，並結合個人遊戲庫點出哪款的口味契合度更高（寫出名次與等級）；"
                "接著用 3 個「### 」小標分區對比："
                "「### 玩法機制與節奏對比」（用「- **《遊戲名》**：…」條列拆解各自的核心循環、成長目標、單人／多人合作差異、主線與耐玩時數）；"
                "「### 口碑亮點與主要風險」（對比各自玩家最常稱讚的特色與最常抱怨的具體問題）；"
                "「### 價格、折扣與你的遊戲庫對照」（對照各自現價與史低距離、在玩家遊戲庫裡的契合名次、最接近的已玩作品與個人預估時數，不要念「超過主線機率」「主線門檻」「模型預估中位數」這類術語）；"
                "最後用 2 到 3 句獨立段落寫出具體情境分流（例如「偏好 X 可以先看《A》；想找 Y 則看《B》」），不替玩家做購買決定。"
            )
        elif len(gids) > 1:
            sysm += (
                NL
                + f"這一題是在比較 {len(gids)} 款遊戲。第一段（2 句）直接點出這幾款最核心的玩法定位分野；"
                "接著用 3 個「### 」小標分區對比：「### 玩法機制與節奏對比」（用「- **《遊戲名》**：…」拆解核心循環、多人合作差異與時數節奏）、「### 口碑亮點與主要風險」（各自好評亮點與負評具體問題）、「### 價格與折扣參考」（現價、史低與特價節奏）；"
                "最後用 2 到 3 句情境分流收尾，不替玩家做購買決定。"
            )
        if lib:
            sysm += (
                "\n重要：已取得「玩家遊戲庫」與個人預估資料，嚴禁說「你沒有提到平時偏好的遊戲類型」「沒有提供偏好」或「請登入 Steam 帳號」。"
                "若題目問的是「適合新手嗎／好不好上手／新手推薦嗎」，第一段必須先正面回答新手會面臨的難度與上手門檻，不要在開頭先報遊戲庫排名或預估時數，個人遊戲庫對照放到最後一段再談。若題目問「適不適合我／推薦我玩嗎／會不會喜歡」，第一段再結合你的遊戲庫經驗與在四萬多款裡的排行（一律寫「第 N 名／共 M 款」，不要寫「前 X%」，也不要照念「中高度契合」等分級名詞；前 1000 名算偏前面、1000～5000 名算中間、5000 名後落差較大）與大概會玩多久給出白話方向，不要寫「如果你喜歡……就會喜歡」這類空泛條件句。\n"
                "若遊戲庫註明「玩家已擁有」某款，第一句直接說明帳號內已有這款遊戲及目前遊玩時數，不要再計算契合名次。\n"
            )
            if len(gids) == 1 and not (eng_q or re.search(r"口味|適合|喜歡|合不合|推薦我", text)):
                sysm += "\n這一題沒有主動問合不合口味：先完整回答玩家問的核心內容，最後再用一小段（2 到 3 句）補上契合名次、個人預估時數與最接近的已玩作品對照，不要放在開頭。"
        elif (eng_q or re.search(r"口味|適合|喜歡|合不合|推薦我", text)) and not HW_Q.search(text) and not has_digest:
            sysm += (
                "\n目前沒有「玩家遊戲庫」資料。不要責怪玩家沒填口味，也不要把「沒有遊戲庫資料」當作第一句開場；"
                "先直接回答問題並說明適合與不適合的族群，最後再補一句「登入 Steam 帳號或補充偏好的遊戲類型，能得到更精準的對照結果。」"
            )
        else:
            sysm += "\n目前沒有「玩家遊戲庫」資料。直接針對問題客觀回答，不要提醒玩家登入 Steam 帳號或補充偏好。"
        ev_json = json.dumps(ev, ensure_ascii=False)
        sysm += chr(10) + self.DISCOUNT_RULE
        msgs = [{"role": "system", "content": sysm},
                {"role": "user", "content": f"{prev}問題：{text}\n玩家口味：{plan.get('taste', '')}\n"
                                            f"玩家自述：{'、'.join(st.traits) if st is not None and st.traits else ''}\n"
                                            f"{lib}資料：{ev_json}"}]
        source = ev_json + lib
        allowed = set(gids) | set(own.keys())

        def ok(t):
            t = t.strip()
            if llm.is_error_body(t):
                return None
            plain = self._strip_md(t)
            if len(re.findall(r"[\u4e00-\u9fff]", plain)) < 15:
                return None
            if lib and re.search(r"(沒有|沒)(提到|提供|說明).{0,6}(偏好|類型|口味)|登入\s*Steam\s*帳號", plain):
                return None
            # 「錯誤（1 正／32 負）」這類括號計數讀起來像報表，直接移除
            t = re.sub(r"[（(]\s*\d+\s*(篇|則)?\s*正\s*[／/、，,]\s*\d+\s*(篇|則)?\s*負\s*[）)]", "", t)
            # 依規格書表 4-13：逐句查核（數字真實性、遊戲名稱邊界、禁用購買結論與前後文連貫）
            checked = self._repair(t, source, allowed)
            checked_plain = self._strip_md(checked)
            return checked if len(checked_plain) >= 40 and len(re.findall(r"[\u4e00-\u9fff]", checked_plain)) >= 15 else None
        self._no_gap(msgs)
        await self._progress(st, "writing")
        txt, who, s = await llm.race(msgs, combos=llm.INTERPRET + llm.FAST, validate=ok,
                                     max_tokens=1700, timeout=45, per_model=15)
        await self._progress(st, "check")
        return txt

    # ---------- 文字片段 ----------
    def hours_text(self, g, include_personal: bool = True) -> str:
        parts = []
        # IGDB 是少數玩家回報的；主線比評論者時數的 75 百分位還多 3 倍以上（或超過 300 小時）時，多半是沒有結局的多人遊戲或回報錯誤
        odd = bool(g.hltb_main) and (g.hltb_main > 300 or (g.pt_p75 and g.pt_n >= 50 and g.hltb_main > 3 * g.pt_p75))
        if g.pt_med:
            parts.append(f"評論者總遊玩時數：中位數 {g.pt_med:g} 小時（25% 至 75% 為 {g.pt_p25:g}–{g.pt_p75:g} 小時，共 {g.pt_n:,} 位評論者）")
        if g.hltb_main:
            ig = f"IGDB：主線 {g.hltb_main:g} 小時" + (f"、一般 {g.hltb_normal:g}" if g.hltb_normal else "") + (f"、全收集 {g.hltb_full:g}" if g.hltb_full else "")
            if odd:
                parts.append(ig + "（此數值遠高於評論者遊玩時數，可能是玩家回報誤差，或該遊戲沒有明確結局，僅供參考）")
            else:
                parts.insert(0, ig)
        own = getattr(self, "_owned", None) or {}
        if include_personal and g.appid not in own:
            p = more.hours_for(own, [g.appid]).get(g.appid) if own else None
            if p:
                typ = more.taste.typical_hours(g.appid)
                rng = more.survsvc.range_note(p).replace("｜依個人遊戲庫估計，", "")
                parts.append(f"依個人遊戲庫預估：{rng}（約 60% 的相近玩家落在此範圍）"
                             + (f"；同款遊戲玩家一般遊玩 {more.survsvc._h(typ)}" if typ else ""))
                if "r" in p and g.hltb_main and not odd:
                    po = more.taste.prob_over(g.appid, float(g.hltb_main), p["r"])
                    if po is not None:
                        parts.append(f"依個人遊戲庫推算，開始遊玩後超過主線通關時數（{g.hltb_main:g} 小時）的機率約為 {round(po * 100 / 5) * 5:.0f}%")
        return "；".join(parts) or "沒有通關時數資料"

    def sales_text(self, g) -> str:
        es = self.kb.sales.get(g.appid, [])
        now = time.time()
        rec = [e for e in es if e[3] > 0 and e[0] >= now - 365 * 86400]
        if not es:
            return "沒有台灣區價格紀錄"
        s = f"過去 12 個月打折 {len(rec)} 次"
        if rec:
            s += "：" + "、".join(f"{time.strftime('%Y-%m-%d', time.localtime(e[0]))} -{e[3]}%（{R.money(e[1])}）" for e in rec[-12:])
        return s

    def req_text(self, g) -> str:
        def one(d, lab):
            if not d:
                return ""
            return f"{lab}：{d.get('gpu') or '顯卡未列'}、記憶體 {d.get('ram_gb') or '?'} GB、CPU {d.get('cpu') or '未列'}"
        if not g.req_min and not g.req_rec:
            return "沒有系統需求資料"
        return "；".join([one(g.req_min, "最低") or "最低：未列", one(g.req_rec, "建議") or "建議：未列"])

    def aspect_text(self, g) -> str:
        if not g.aspects:
            return R.reviews_s(g)
        neg = sorted(g.aspects.items(), key=lambda x: -x[1][2])[:3]
        pos = sorted(g.aspects.items(), key=lambda x: -x[1][1])[:2]
        return (f"{R.reviews_s(g)}；評論最常抱怨：" + "、".join(f"{R.ASPECT.get(k, k)}（{n} 則）" for k, (m, p, n) in neg if n)
                + "；最常稱讚：" + "、".join(f"{R.ASPECT.get(k, k)}（{p} 則）" for k, (m, p, n) in pos if p))

    def news_text(self, g) -> str:
        c = sqlite3.connect(f"file:{DATA / 'demo.db'}?mode=ro", uri=True)
        rows = c.execute("SELECT title,date,is_update FROM news_items WHERE appid=? ORDER BY date DESC LIMIT 15", (g.appid,)).fetchall()
        c.close()
        # 只列中文或英文標題（俄文、日文等其他語言的轉載新聞玩家看不懂，也多半是重複的消息）
        rows = [r for r in rows if not re.search(r"[Ѐ-ӿ぀-ヿ가-힯]", r[0] or "")][:4]
        if not rows:
            return "沒有近期新聞資料"
        return "近期新聞：" + "；".join(f"{time.strftime('%Y-%m-%d', time.localtime(d))} {t}" for t, d, u in rows)

    def notes(self, plan, unknown) -> str:
        n = []
        dn = getattr(self, "_dlc_note", "")
        if dn:
            n.append(dn)
            self._dlc_note = ""
        if unknown:
            n.append(self.unknown_text(unknown))
        return ("\n\n" + "\n".join(n)) if n else ""

    def unknown_text(self, unknown) -> str:
        return "資料庫中找不到以下遊戲：" + "、".join(f"《{u}》" for u in unknown) + "。請提供英文名稱或 Steam 商店連結以便查詢。"

    def zero_text(self, plan, excl, anchors=None, pool=None) -> str:
        """沒有結果時，逐一拿掉條件，告訴使用者卡在哪裡（只在願望清單、遊戲庫裡找時，數的也是那個範圍）。"""
        kb = self.kb
        f = plan.get("filters") or {}
        tips = []
        done_k: set[str] = set()
        for k in list(f):
            if k in done_k:
                continue
            if k in ("date_min", "date_max"):
                done_k.update(("date_min", "date_max"))
                p2 = {**plan, "filters": {kk: vv for kk, vv in f.items() if kk not in ("date_min", "date_max")}}
                n = (tools.similar(kb, anchors, p2, k=1)["total"] if anchors else tools.search(kb, p2, pool=pool, exclude=excl, k=1)["total"])
                if n:
                    tips.append((n, f"{R.date_range_s(f)} 上架"))
                continue
            p2 = {**plan, "filters": {kk: vv for kk, vv in f.items() if kk != k}}
            n = (tools.similar(kb, anchors, p2, k=1)["total"] if anchors else tools.search(kb, p2, pool=pool, exclude=excl, k=1)["total"])
            if n:
                lab = R.chips({k: f[k]}, {}) or [k]
                tips.append((n, lab[0]))
        for key in ("tags_all", "tags_any"):
            if plan.get(key):
                p2 = {**plan, key: []}
                n = tools.search(kb, p2, pool=pool, exclude=excl, k=1)["total"]
                if n:
                    tips.append((n, "標籤（" + "／".join(R.tz(t) for t in plan[key][:3]) + "）"))
        tips.sort(key=lambda x: -x[0])
        s = ("個人願望清單中" if plan.get("_only_wish") else "個人遊戲庫中" if plan.get("_only_owned") else "") + "沒有符合所有條件的遊戲。"
        if tips:
            s += "如果放寬其中一項條件：" + "；".join(f"移除「{lab}」後共有 {n} 款" for n, lab in tips[:3]) + "。要放寬哪一項條件？"
        return s


R.ADVICE_RE = nlu.ADVICE
