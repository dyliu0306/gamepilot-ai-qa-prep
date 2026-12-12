"""知識庫：把 demo.db、reviews.db 的遊戲資料整理成記憶體裡的表，存成一個快取檔，啟動時一次載入。

用法：python -m gpa.kb            → 重建 data/cache/gpa_kb.pkl
      from gpa.kb import KB; kb = KB.load()
所有資料庫一律唯讀開啟。
"""
from __future__ import annotations

import json
import logging
import math
import os
import pickle
import sqlite3
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("gpa.kb")
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = DATA / "cache" / "gpa_kb.pkl"
VER = 5


def vectors_dir() -> Path:
    """說明向量目錄：環境變數 GPA_VECTORS_DIR（相對路徑以專案根目錄為準）> data/vectors_nv > data/vectors。
    玩法 facet（facet_gameplay.npy、facets_meta.json）永遠讀 data/vectors（標籤型向量，不換）。"""
    e = os.environ.get("GPA_VECTORS_DIR", "").strip()
    if e:
        p = Path(e)
        return p if p.is_absolute() else ROOT / p
    nv = DATA / "vectors_nv"
    return nv if (nv / "games.npy").exists() and (nv / "games_appids.npy").exists() else DATA / "vectors"


def _ro(p: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{p}?mode=ro", uri=True)


def _demo_db_path() -> Path:
    e = os.environ.get("GP_DEMO_DB", "").strip()
    return Path(e) if e else DATA / "demo.db"


def _load_odd_games_module():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from gp.data import odd_games
    return odd_games


@dataclass
class Game:
    appid: int
    name_zh: str
    name_en: str
    type: str = "game"
    parent: int | None = None
    developer: str = ""
    publisher: str = ""
    release_date: str = ""
    year: int | None = None
    coming_soon: bool = False
    early_access: bool = False
    desc: str = ""
    is_free: bool = False
    price: float | None = None          # 台灣區現價（元）
    price_initial: float | None = None
    discount: int = 0
    discount_end: float | None = None
    win: bool = True
    mac: bool = False
    linux: bool = False
    genre: str = ""
    visible: bool = True
    controller: str = ""
    workshop: bool = False
    cloud: bool = False
    achievements: int = 0
    iap: bool = False
    vr: bool = False
    deck: str = "unknown"
    coop_max: int | None = None
    pct: float | None = None            # 全部評價好評率（0–100）
    reviews: int = 0
    recent_pct: float | None = None
    recent_total: int = 0
    label: str = ""
    hltb_main: float | None = None      # IGDB 主線（小時）
    hltb_normal: float | None = None
    hltb_full: float | None = None
    zh_ui: bool = False                 # 繁中介面
    zh_audio: bool = False
    zh_sub: bool = False
    sc_ui: bool = False                 # 簡中介面
    langs: tuple = ()
    modes: frozenset = frozenset()
    tags: tuple = ()                    # 依票數排序的 Steam 標籤
    genres: tuple = ()
    low: float | None = None            # Steam 台灣區歷史最低價
    low_at: float | None = None         # 最近一次打到史低的時間
    low_cut: int | None = None
    sales_365: int = 0                  # 過去 365 天折扣次數
    players: int | None = None          # 最近一次同時在線
    last_update: float | None = None
    updates_90d: int = 0
    req_min: dict = field(default_factory=dict)
    req_rec: dict = field(default_factory=dict)
    pt_med: float | None = None         # 評論者總時數中位數（小時）
    pt_p25: float | None = None
    pt_p75: float | None = None
    pt_n: int = 0
    aspects: dict = field(default_factory=dict)   # 面向 → (提及, 正, 負)
    series: str = ""


class KB:
    def __init__(self):
        self.games: dict[int, Game] = {}
        self.tag_vocab: list[str] = []
        self.tag_df: dict[str, int] = {}
        self.aliases: list[tuple[str, int, str]] = []   # (別名, appid, 來源)
        self.sales: dict[int, list] = {}                # appid → [(時間, 價格, 原價, 折扣)]
        self.vec_ids: np.ndarray | None = None
        self.vec: np.ndarray | None = None              # 說明向量（正規化，float16）
        self.vec_play: np.ndarray | None = None         # 玩法面向（131 維）
        self.play_tags: list[str] = []
        self.coplay: dict[int, list] = {}               # appid → [(appid, npmi, 共同深玩人數, 時數抬升倍數, 這群人在 B 的典型時數, 樣本數)]
        self.built_at = 0.0
        self.ver = VER

    # ---------- 建置 ----------
    @classmethod
    def build(cls) -> "KB":
        t0 = time.time()
        kb = cls()
        c = _ro(DATA / "demo.db")
        G = kb.games
        for r in c.execute("SELECT appid,type,parent_appid,name_zh,name_en,developer,publisher,release_date,release_year,"
                           "coming_soon,early_access,short_desc,is_free,price_twd,price_initial_twd,discount_pct,windows,mac,"
                           "linux,main_genre,visible,discount_end_at FROM games"):
            g = Game(appid=r[0], type=r[1] or "game", parent=r[2], name_zh=r[3] or r[4] or "", name_en=r[4] or r[3] or "",
                     developer=r[5] or "", publisher=r[6] or "", release_date=r[7] or "", year=r[8],
                     coming_soon=bool(r[9]), early_access=bool(r[10]), desc=r[11] or "", is_free=bool(r[12]),
                     price=r[13], price_initial=r[14], discount=int(r[15] or 0), win=bool(r[16]), mac=bool(r[17]),
                     linux=bool(r[18]), genre=r[19] or "", visible=r[20] != 0, discount_end=r[21])
            G[g.appid] = g
        for r in c.execute("SELECT appid,controller,workshop,cloud_save,achievements,has_iap,vr,deck_status,coop_max FROM game_features"):
            g = G.get(r[0])
            if g:
                g.controller, g.workshop, g.cloud = r[1] or "", bool(r[2]), bool(r[3])
                g.achievements, g.iap, g.vr, g.deck, g.coop_max = int(r[4] or 0), bool(r[5]), bool(r[6]), r[7] or "unknown", r[8]
        for r in c.execute("SELECT appid,label,pct,total,recent_pct,recent_total FROM review_summary"):
            g = G.get(r[0])
            if g:
                g.label, g.pct, g.reviews, g.recent_pct, g.recent_total = r[1] or "", r[2], int(r[3] or 0), r[4], int(r[5] or 0)
        for r in c.execute("SELECT appid,hastily_s,normally_s,completely_s FROM playtime_est WHERE status='ok'"):
            g = G.get(r[0])
            if g:
                g.hltb_main, g.hltb_normal, g.hltb_full = [round(x / 3600, 1) if x else None for x in r[1:4]]
        langs = defaultdict(list)
        for a, lang, ui, au, sub in c.execute("SELECT appid,lang,interface,audio,subtitles FROM game_langs"):
            langs[a].append(lang)
            g = G.get(a)
            if g and lang == "tchinese":
                g.zh_ui, g.zh_audio, g.zh_sub = bool(ui), bool(au), bool(sub)
            elif g and lang == "schinese":
                g.sc_ui = bool(ui)
        for a, ls in langs.items():
            if a in G:
                G[a].langs = tuple(ls)
        modes = defaultdict(set)
        for a, m in c.execute("SELECT appid,mode FROM game_modes"):
            modes[a].add(m)
        for a, ms in modes.items():
            if a in G:
                G[a].modes = frozenset(ms)
        tags = defaultdict(list)
        for a, t, rk in c.execute("SELECT appid,tag,rank FROM game_tags ORDER BY appid,rank"):
            tags[a].append(t)
        df = defaultdict(int)
        for a, ts in tags.items():
            if a in G:
                G[a].tags = tuple(ts)
                for t in set(ts):
                    df[t] += 1
        kb.tag_df = dict(df)
        kb.tag_vocab = sorted(df, key=lambda t: -df[t])
        gen = defaultdict(list)
        for a, gname in c.execute("SELECT appid,genre FROM game_genres"):
            gen[a].append(gname)
        for a, gs in gen.items():
            if a in G:
                G[a].genres = tuple(gs)
        # Steam 台灣區價格事件 → 史低、折扣次數
        now = time.time()
        ev = defaultdict(list)
        for a, at, p, reg, cut in c.execute("SELECT appid,at,price_minor,regular_minor,cut FROM price_history_itad WHERE cc='TW' ORDER BY appid,at"):
            ev[a].append((at, p / 100, reg / 100, int(cut or 0)))
        for a, es in ev.items():
            g = G.get(a)
            if not g:
                continue
            kb.sales[a] = es
            low = min(e[1] for e in es)
            if g.price is not None:
                low = min(low, g.price)
            g.low = low
            hit = [e for e in es if e[1] <= low + 0.5]
            if hit:
                g.low_at, g.low_cut = hit[-1][0], hit[-1][3]
            g.sales_365 = sum(1 for e in es if e[3] > 0 and e[0] >= now - 365 * 86400)
        last = {}
        for a, p, at in c.execute("SELECT appid,players,observed_at FROM player_history ORDER BY observed_at"):
            last[a] = p
        for a, p in last.items():
            if a in G:
                G[a].players = p
        for a, lu, u90 in c.execute("SELECT appid,last_update_at,updates_90d FROM news_activity"):
            if a in G:
                G[a].last_update, G[a].updates_90d = lu, int(u90 or 0)
        for a, lv, cpu, gpu, ram, gs in c.execute("SELECT appid,level,cpu,gpu,ram_gb,gpu_score FROM game_reqs"):
            g = G.get(a)
            if g:
                d = {"cpu": cpu, "gpu": gpu, "ram_gb": ram, "gpu_score": gs}
                if lv in ("min", "minimum"):
                    g.req_min = d
                else:
                    g.req_rec = d
        for key, a, _, rel in c.execute("SELECT series_key,appid,order_hint,relation FROM series"):
            if a in G:
                G[a].series = key
        kb.aliases = [(al, a, src) for al, a, src in c.execute("SELECT alias,appid,source FROM aliases") if a in G]
        c.close()
        print(f"demo.db 完成 {len(G)} 款（{time.time() - t0:.0f}s）", flush=True)
        # 評論：面向與評論者時數分布
        r = _ro(DATA / "reviews.db")
        for a, asp, m, p, n in r.execute("SELECT appid,aspect,mentions,pos,neg FROM review_aspects"):
            if a in G:
                G[a].aspects[asp] = (int(m), int(p), int(n))
        cur, buf = None, []

        def flush():
            if cur in G and len(buf) >= 10:
                h = np.array(buf, float)   # reviews.db 的時數單位已經是小時
                G[cur].pt_p25, G[cur].pt_med, G[cur].pt_p75 = [round(float(x), 1) for x in np.quantile(h, [.25, .5, .75])]
                G[cur].pt_n = len(buf)
        for a, pf in r.execute("SELECT appid,playtime_forever FROM reviews WHERE playtime_forever>0 ORDER BY appid"):
            if a != cur:
                flush()
                cur, buf = a, []
            buf.append(pf)
        flush()
        r.close()
        print(f"reviews.db 完成（{time.time() - t0:.0f}s）", flush=True)
        kb._load_vectors()
        kb.coplay = build_coplay(G)
        kb.built_at = time.time()
        print(f"全部完成（{time.time() - t0:.0f}s）", flush=True)
        return kb

    def _load_vectors(self):
        """向量不放進快取檔，每次啟動直接從 npy 讀：換向量目錄不會吃到過期快取，快取檔也不會因此變大。
        說明向量維持 float16（45k×4096 約 372 MB），逐塊正規化；玩法 facet 對齊到說明向量的列序（沒有的列補零）。"""
        vd = vectors_dir()
        ids = np.load(vd / "games_appids.npy").astype(np.int64)
        src = np.load(vd / "games.npy", mmap_mode="r")
        v = np.empty(src.shape, np.float16)
        for s in range(0, len(v), 4096):
            c = np.asarray(src[s:s + 4096], np.float32)
            v[s:s + 4096] = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
        self.vec_ids, self.vec, self.vec_src = ids, v, str(vd.relative_to(ROOT)) if vd.is_relative_to(ROOT) else str(vd)
        meta = json.loads((DATA / "vectors" / "facets_meta.json").read_text(encoding="utf-8"))
        self.play_tags = meta.get("facets", {}).get("gameplay", {}).get("tag_list", [])
        fa = np.load(DATA / "vectors" / "games_appids.npy").astype(np.int64)
        fp = np.load(DATA / "vectors" / "facet_gameplay.npy").astype(np.float16)
        if np.array_equal(fa, ids):
            self.vec_play = fp
        else:
            pos = {int(a): i for i, a in enumerate(fa)}
            pt_idx = {t: idx for idx, t in enumerate(self.play_tags)}
            dim = fp.shape[1]
            vp = np.zeros((len(ids), dim), np.float16)
            for j, a in enumerate(ids):
                aid = int(a)
                i = pos.get(aid)
                if i is not None:
                    vp[j] = fp[i]
                elif aid in self.games and pt_idx:
                    row = np.zeros(dim, np.float32)
                    for rk, tag in enumerate(self.games[aid].tags):
                        col = pt_idx.get(tag)
                        if col is not None and col < dim:
                            row[col] = 1.0 / (1.0 + rk / 5.0)
                    nm = float(np.linalg.norm(row))
                    if nm > 0:
                        vp[j] = (row / nm).astype(np.float16)
            self.vec_play = vp
        hidden = getattr(self, "_hidden_ids", frozenset())
        if hidden:
            mask = np.array([int(a) not in hidden for a in self.vec_ids], dtype=bool)
            if not bool(mask.all()):
                self.vec_ids = self.vec_ids[mask]
                self.vec = self.vec[mask]
                self.vec_play = self.vec_play[mask]
        self.row = {int(a): i for i, a in enumerate(self.vec_ids)}

    def save(self, p: Path = CACHE):
        p.parent.mkdir(parents=True, exist_ok=True)
        keep = (self.vec, self.vec_play, self.vec_ids)
        self.vec = self.vec_play = self.vec_ids = None      # 向量不進快取
        self.__dict__.pop("_f32", None)
        self.__dict__.pop("_hidden_ids", None)
        try:
            with open(p, "wb") as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            self.vec, self.vec_play, self.vec_ids = keep

    @classmethod
    def load(cls, p: Path = CACHE) -> "KB":
        with open(p, "rb") as f:
            kb = pickle.load(f)
        if getattr(kb, "ver", 0) != VER:
            raise RuntimeError("知識庫版本不符，請重跑 python -m gpa.kb")
        kb._apply_odd_filter()
        kb._load_vectors()          # 舊快取內若含向量，這裡一律用目前的向量目錄覆蓋
        kb._post()
        kb.refresh_prices()
        return kb

    def _apply_odd_filter(self) -> int:
        """載入快取後依目前開關過濾怪遊戲（不寫入 gpa_kb.pkl，切換開關只需重啟服務）。"""
        self._hidden_ids: frozenset[int] = frozenset()
        odd = _load_odd_games_module()
        if not odd.hide_enabled():
            return 0
        hidden: set[int] = set()
        db_path = _demo_db_path()
        if db_path.exists():
            c = _ro(db_path)
            try:
                hidden.update(odd.hidden_appids(c))
            finally:
                c.close()
        force_hide, force_show = odd.load_overrides()
        hidden.update(force_hide)
        hidden.difference_update(force_show)
        for aid, g in self.games.items():
            if aid in hidden or aid in force_show:
                continue
            if odd.match_reason(
                aid, g.name_zh, g.name_en, force_hide=force_hide, force_show=force_show
            ) is not None:
                hidden.add(aid)
        for aid, g in self.games.items():
            if g.parent in hidden and aid not in force_show:
                hidden.add(aid)
        self._hidden_ids = frozenset(hidden)
        if not hidden:
            return 0
        before = len(self.games)
        self.games = {a: g for a, g in self.games.items() if a not in hidden}
        self.aliases = [(al, a, src) for al, a, src in self.aliases if a not in hidden]
        if getattr(self, "sales", None):
            self.sales = {a: es for a, es in self.sales.items() if a not in hidden}
        if getattr(self, "coplay", None):
            self.coplay = {
                a: [e for e in edges if e[0] not in hidden]
                for a, edges in self.coplay.items()
                if a not in hidden
            }
        df: dict[str, int] = defaultdict(int)
        for g in self.games.values():
            for t in set(g.tags):
                df[t] += 1
        self.tag_df = dict(df)
        self.tag_vocab = sorted(df, key=lambda t: -df[t])
        if getattr(self, "vec_ids", None) is not None:
            mask = np.array([int(a) not in hidden for a in self.vec_ids], dtype=bool)
            if not bool(mask.all()):
                self.vec_ids = self.vec_ids[mask]
                if getattr(self, "vec", None) is not None:
                    self.vec = self.vec[mask]
                if getattr(self, "vec_play", None) is not None:
                    self.vec_play = self.vec_play[mask]
                self.__dict__.pop("_f32", None)
                self.row = {int(a): i for i, a in enumerate(self.vec_ids)}
        removed = before - len(self.games)
        if removed:
            log.info("知識庫已隱蔽 %d 款怪遊戲（剩餘 %d 款）", removed, len(self.games))
        return removed

    def refresh_prices(self, min_gap_s: float = 0.0) -> int:
        """快取是建置當下的價格，排程每天會更新 demo.db：重讀現價與折扣，史低改用「價格事件最低值與新現價」重算。
        min_gap_s：距離上次重讀不到這麼久就跳過（每輪聊天都會呼叫）。回傳有變動的款數。"""
        now = time.time()
        if now - getattr(self, "_price_at", 0.0) < min_gap_s:
            return 0
        self._price_at = now
        try:
            self.add_new_games()
        except Exception:  # noqa: BLE001
            log.warning("補讀新遊戲失敗", exc_info=True)
        n = 0
        try:
            c = _ro(_demo_db_path())
            rows = c.execute("SELECT appid,price_twd,price_initial_twd,discount_pct,discount_end_at,"
                             "release_date,release_year,coming_soon FROM games").fetchall()
            c.close()
        except Exception:  # noqa: BLE001
            return 0
        sales = getattr(self, "sales", {}) or {}
        for a, p, pi, d, de, rd, ry, cs in rows:
            g = self.games.get(a)
            if g is None:
                continue
            g.release_date, g.year, g.coming_soon = rd or "", ry, bool(cs)   # 快取建置時還沒上架的，上架後要跟著改
            if g.price == p and g.discount == int(d or 0):
                continue
            g.price, g.price_initial, g.discount, g.discount_end = p, pi, int(d or 0), de
            es = sales.get(a)
            if es:
                low = min(e[1] for e in es)
                g.low = min(low, p) if p is not None else low
            n += 1
        return n

    def add_new_games(self) -> int:
        """快取建好之後才進 demo.db 的遊戲（排程每天抓新上架），補進知識庫，「一週內上架」才查得到。
        只補查詢與卡片用得到的欄位；說明向量、共玩資料要重建快取（python -m gpa.kb）才有。回傳新增款數。"""
        c = _ro(_demo_db_path())
        try:
            hidden = getattr(self, "_hidden_ids", frozenset())
            new = [a for (a,) in c.execute("SELECT appid FROM games") if a not in self.games and a not in hidden]
            if not new:
                return 0
            q = ",".join(str(int(a)) for a in new)
            add: dict[int, Game] = {}
            for r in c.execute("SELECT appid,type,parent_appid,name_zh,name_en,developer,publisher,release_date,release_year,"
                               "coming_soon,early_access,short_desc,is_free,price_twd,price_initial_twd,discount_pct,windows,mac,"
                               f"linux,main_genre,visible,discount_end_at FROM games WHERE appid IN ({q})"):
                add[r[0]] = Game(appid=r[0], type=r[1] or "game", parent=r[2], name_zh=r[3] or r[4] or "",
                                 name_en=r[4] or r[3] or "", developer=r[5] or "", publisher=r[6] or "",
                                 release_date=r[7] or "", year=r[8], coming_soon=bool(r[9]), early_access=bool(r[10]),
                                 desc=r[11] or "", is_free=bool(r[12]), price=r[13], price_initial=r[14],
                                 discount=int(r[15] or 0), win=bool(r[16]), mac=bool(r[17]), linux=bool(r[18]),
                                 genre=r[19] or "", visible=r[20] != 0, discount_end=r[21])
            for r in c.execute("SELECT appid,controller,workshop,cloud_save,achievements,has_iap,vr,deck_status,coop_max "
                               f"FROM game_features WHERE appid IN ({q})"):
                g = add[r[0]]
                g.controller, g.workshop, g.cloud = r[1] or "", bool(r[2]), bool(r[3])
                g.achievements, g.iap, g.vr, g.deck, g.coop_max = int(r[4] or 0), bool(r[5]), bool(r[6]), r[7] or "unknown", r[8]
            for r in c.execute(f"SELECT appid,label,pct,total,recent_pct,recent_total FROM review_summary WHERE appid IN ({q})"):
                g = add[r[0]]
                g.label, g.pct, g.reviews, g.recent_pct, g.recent_total = r[1] or "", r[2], int(r[3] or 0), r[4], int(r[5] or 0)
            for a, lang, ui, au, sb in c.execute(f"SELECT appid,lang,interface,audio,subtitles FROM game_langs WHERE appid IN ({q})"):
                g = add[a]
                g.langs += (lang,)
                if lang == "tchinese":
                    g.zh_ui, g.zh_audio, g.zh_sub = bool(ui), bool(au), bool(sb)
                elif lang == "schinese":
                    g.sc_ui = bool(ui)
            for a, m in c.execute(f"SELECT appid,mode FROM game_modes WHERE appid IN ({q})"):
                add[a].modes = add[a].modes | {m}
            for a, t in c.execute(f"SELECT appid,tag FROM game_tags WHERE appid IN ({q}) ORDER BY appid,rank"):
                add[a].tags += (t,)
            for a, gname in c.execute(f"SELECT appid,genre FROM game_genres WHERE appid IN ({q})"):
                add[a].genres += (gname,)
            for a, p in c.execute(f"SELECT appid,players FROM player_history WHERE appid IN ({q}) ORDER BY observed_at"):
                add[a].players = p
            odd = _load_odd_games_module()
            if odd.hide_enabled() and add:
                force_hide, force_show = odd.load_overrides()
                drop = {
                    a for a, g in add.items()
                    if (g.parent in hidden and a not in force_show)
                    or odd.match_reason(
                        a, g.name_zh, g.name_en, force_hide=force_hide, force_show=force_show
                    ) is not None
                }
                if drop:
                    for a in drop:
                        add.pop(a, None)
                    self._hidden_ids = hidden | drop
        finally:
            c.close()
        if not add:
            return 0
        self.games = {**self.games, **add}      # 整個換掉，背景執行緒走訪舊表不受影響
        return len(add)

    def _post(self):
        if getattr(self, "vec_ids", None) is not None:
            self.row = {int(a): i for i, a in enumerate(self.vec_ids)}
        self.idf = {t: math.log(len(self.games) / (1 + n)) for t, n in self.tag_df.items()}
        self.tag_lc = {t.lower(): t for t in self.tag_vocab}


def build_coplay(G: dict, min_hours: float = 2.0, min_co: int = 5, top: int = 60) -> dict:
    """深度投入共玩圖：玩家在 A 與 B 都超過「該遊戲評論者中位數」時數（且 ≥ 2 小時），記一次共玩，邊權重用 NPMI。

    資料來自 research.db 的公開遊戲庫（約 2.2 萬位玩家），只存遊戲層的匿名統計。
    """
    from scipy import sparse
    p = DATA / "research.db"
    if not p.exists():
        return {}
    t0 = time.time()
    c = _ro(p)
    med = {a: max(min_hours, g.pt_med or min_hours) for a, g in G.items()}
    sid_ix, rows, cols, hrs, deep = {}, [], [], [], []
    app_ix = {a: i for i, a in enumerate(G)}
    for sid, a, pt in c.execute("SELECT steamid,appid,playtime_forever FROM lib_obs WHERE playtime_forever>=120"):
        j = app_ix.get(a)
        if j is None:
            continue
        i = sid_ix.setdefault(sid, len(sid_ix))
        rows.append(i)
        cols.append(j)
        hrs.append(pt / 60)
        deep.append(pt / 60 >= med[a])
    c.close()
    if not rows:
        return {}
    rows, cols, hrs, deep = np.array(rows), np.array(cols), np.array(hrs, np.float32), np.array(deep)
    shape = (len(sid_ix), len(app_ix))
    # M：深玩（超過該遊戲中位數）；O：玩過 2 小時以上；L：log 時數
    M = sparse.csr_matrix((np.ones(deep.sum(), np.float32), (rows[deep], cols[deep])), shape=shape)
    O = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=shape)
    L = sparse.csr_matrix((np.log(hrs), (rows, cols)), shape=shape)
    n_users = int((np.asarray(M.sum(1)).ravel() > 0).sum())
    deg = np.asarray(M.sum(0)).ravel()
    C = (M.T @ M).tocsr()
    # 時數抬升：深玩 A 的玩家在 B 上的幾何平均時數，比上所有玩過 B 的玩家（「玩過 A 的人玩 B 也玩很久」）
    S = (M.T @ L).tocsr()
    N = (M.T @ O).tocsr()
    g_mean = np.asarray(L.sum(0)).ravel() / np.maximum(np.asarray(O.sum(0)).ravel(), 1)
    apps = list(G)
    out = {}
    for j in range(C.shape[0]):
        s, e = C.indptr[j], C.indptr[j + 1]
        nb, co = C.indices[s:e], C.data[s:e]
        keep = (nb != j) & (co >= min_co)
        nb, co = nb[keep], co[keep]
        if len(nb) == 0:
            continue
        pxy = co / n_users
        px, py = deg[j] / n_users, deg[nb] / n_users
        npmi = np.log(pxy / (px * py)) / -np.log(pxy)
        srow, nrow = S.getrow(j).toarray().ravel(), N.getrow(j).toarray().ravel()
        cnt = nrow[nb]
        m_a = srow[nb] / np.maximum(cnt, 1)
        lift = np.exp(m_a - g_mean[nb])
        typ = np.exp(m_a)
        rank = npmi + 0.15 * np.clip(np.log2(np.maximum(lift, 1e-9)), 0, 2) / 2
        o = np.argsort(-rank)[:top]
        out[apps[j]] = [(apps[nb[k]], round(float(npmi[k]), 3), int(co[k]), round(float(lift[k]), 2),
                         round(float(typ[k]), 1), int(cnt[k])) for k in o]
    print(f"共玩圖 {len(out)} 款、{n_users} 位玩家（{time.time() - t0:.0f}s）", flush=True)
    return out


if __name__ == "__main__":
    from gpa.kb import KB as _KB   # 用套件路徑建立，pickle 才能在別處載入
    kb = _KB.build()
    kb.save()
    print("已存", CACHE)
